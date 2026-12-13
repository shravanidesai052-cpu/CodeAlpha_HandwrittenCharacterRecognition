import torch
import torch.nn as nn

# 47 classes in EMNIST 'balanced' split (merges visually identical upper/lower pairs like C/c, O/o)
EMNIST_BALANCED_CLASSES = (
    "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"
)

class CharacterCNN(nn.Module):
    """
    Modern CNN for single handwritten character/digit classification (MNIST / EMNIST).
    """
    def __init__(self, num_classes: int = 47):
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 1x28x28 -> 32x14x14
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.15),

            # Block 2: 32x14x14 -> 64x7x7
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.20),

            # Block 3: 64x7x7 -> 128x3x3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.AdaptiveAvgPool2d((3, 3)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 3 * 3, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.35),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


class HandwritingCRNN(nn.Module):
    """
    Extendable Sequence Model (CNN + BiLSTM + CTC) for full word or sentence recognition.
    Input shape: (Batch, 1, 32, Width) -> Output shape: (Seq_Len, Batch, Num_Classes + 1)
    """
    def __init__(self, num_classes: int = 47, hidden_size: int = 256):
        super().__init__()
        # CNN Backbone collapses height from 32 -> 1 while preserving horizontal time-steps
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2, 2),  # H: 16

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.SiLU(inplace=True),
            nn.MaxPool2d(2, 2),  # H: 8

            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True),
            nn.MaxPool2d((2, 1), (2, 1)),  # H: 4, keep W resolution

            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True),
            nn.MaxPool2d((4, 1), (4, 1)),  # H: 1
        )
        self.rnn = nn.LSTM(
            input_size=256,
            hidden_size=hidden_size,
            num_layers=2,
            bidirectional=True,
            batch_first=False,
            dropout=0.2,
        )
        # +1 class reserved at index 0 for CTC blank token
        self.fc = nn.Linear(hidden_size * 2, num_classes + 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        conv = self.cnn(x)               # (B, 256, 1, W')
        conv = conv.squeeze(2)           # (B, 256, W')
        seq = conv.permute(2, 0, 1)      # (W', B, 256) -> (Time, Batch, Features)
        rnn_out, _ = self.rnn(seq)       # (W', B, 512)
        logits = self.fc(rnn_out)        # (W', B, num_classes + 1)
        return logits.log_softmax(2)     # Ready for nn.CTCLoss(blank=0)