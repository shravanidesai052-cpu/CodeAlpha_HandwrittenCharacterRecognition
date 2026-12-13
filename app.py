import base64
import io
import os
import cv2
import numpy as np
import torch
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from PIL import Image
from model import CharacterCNN, HandwritingCRNN, EMNIST_BALANCED_CLASSES

app = FastAPI(title="NeuroScript — Handwritten Character & Word Recognition")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "emnist_cnn.pth"

# Initialize CNN & Reference CRNN
model = CharacterCNN(num_classes=len(EMNIST_BALANCED_CLASSES)).to(DEVICE)
crnn_sequence_model = HandwritingCRNN(num_classes=len(EMNIST_BALANCED_CLASSES)).to(DEVICE)
model_trained = False
model_accuracy = 0.0

if os.path.exists(MODEL_PATH):
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state"])
    model_trained = True
    model_accuracy = checkpoint.get("accuracy", 0.0)
model.eval()


class PredictRequest(BaseModel):
    image: str
    mode: str = "single"  # "single" (character) or "word" (contour-segmented sequence)


def preprocess_roi(gray_roi: np.ndarray) -> torch.Tensor:
    """
    Centers, pads to square preserving aspect ratio, resizes to 28x28, and normalizes
    to match EMNIST/MNIST distribution.
    """
    h, w = gray_roi.shape
    size = max(h, w)
    # Add ~25% margin around character just like MNIST/EMNIST centering
    pad_size = int(size * 1.35)
    canvas = np.zeros((pad_size, pad_size), dtype=np.uint8)

    y_offset = (pad_size - h) // 2
    x_offset = (pad_size - w) // 2
    canvas[y_offset:y_offset + h, x_offset:x_offset + w] = gray_roi

    resized = cv2.resize(canvas, (28, 28), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(resized).float().unsqueeze(0).unsqueeze(0) / 255.0
    tensor = (tensor - 0.1751) / 0.3332
    return tensor.to(DEVICE), resized


def decode_base64_image(data_url: str) -> np.ndarray:
    header, encoded = data_url.split(",", 1) if "," in data_url else ("", data_url)
    img_bytes = base64.b64decode(encoded)
    pil_img = Image.open(io.BytesIO(img_bytes)).convert("L")
    arr = np.array(pil_img)
    # Auto-invert if background is white (e.g., uploaded photo/scan)
    if np.mean(arr) > 127:
        arr = 255 - arr
    return arr


@app.post("/api/predict")
async def predict(req: PredictRequest):
    gray = decode_base64_image(req.image)
    # Denoise & threshold
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, thresh = cv2.threshold(blur, 30, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid_boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w * h >= 40:  # filter tiny specks
            valid_boxes.append((x, y, w, h))

    if not valid_boxes:
        return {"text": "", "characters": [], "boxes": [], "trained": model_trained}

    # Sort left-to-right for reading order
    valid_boxes.sort(key=lambda b: b[0])

    if req.mode == "single":
        # Merge all strokes into one bounding box for single-character mode
        x_min = min(b[0] for b in valid_boxes)
        y_min = min(b[1] for b in valid_boxes)
        x_max = max(b[0] + b[2] for b in valid_boxes)
        y_max = max(b[1] + b[3] for b in valid_boxes)
        valid_boxes = [(x_min, y_min, x_max - x_min, y_max - y_min)]

    recognized_chars = []
    char_details = []

    with torch.no_grad():
        for (x, y, w, h) in valid_boxes:
            roi = thresh[y:y + h, x:x + w]
            tensor, preview_28x28 = preprocess_roi(roi)
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            top5_probs, top5_idx = torch.topk(probs, 5)

            top_char = EMNIST_BALANCED_CLASSES[top5_idx[0].item()]
            recognized_chars.append(top_char)

            # Encode 28x28 preprocessed tensor preview as base64 PNG
            _, buf = cv2.imencode(".png", preview_28x28)
            preview_b64 = base64.b64encode(buf).decode("utf-8")

            char_details.append({
                "char": top_char,
                "confidence": round(top5_probs[0].item() * 100, 1),
                "box": [int(x), int(y), int(w), int(h)],
                "preview": f"data:image/png;base64,{preview_b64}",
                "top5": [
                    {
                        "char": EMNIST_BALANCED_CLASSES[idx.item()],
                        "prob": round(p.item() * 100, 1),
                    }
                    for p, idx in zip(top5_probs, top5_idx)
                ],
            })

    return {
        "text": "".join(recognized_chars),
        "characters": char_details,
        "trained": model_trained,
        "model_accuracy": round(model_accuracy, 2),
    }


@app.get("/", response_class=HTMLResponse)
async def index():
    status_badge = (
        f'<span class="px-3 py-1 text-xs font-medium rounded-full bg-emerald-500/15 text-emerald-400 border border-emerald-500/30">EMNIST Weights Loaded ({model_accuracy:.1f}% Acc)</span>'
        if model_trained
        else '<span class="px-3 py-1 text-xs font-medium rounded-full bg-amber-500/15 text-amber-400 border border-amber-500/30">Untrained Weights — Run: python train.py</span>'
    )
    return f"""<!DOCTYPE html>
<html lang="en" class="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>NeuroScript — Handwritten Character & Word AI</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;700&display=swap" rel="stylesheet">
  <style>
    body {{ font-family: 'Inter', sans-serif; background: #090d16; color: #e2e8f0; }}
    .mono {{ font-family: 'JetBrains Mono', monospace; }}
    canvas {{ touch-action: none; cursor: crosshair; }}
  </style>
</head>
<body class="min-h-screen flex flex-col">
  <!-- Top Navbar -->
  <header class="border-b border-slate-800/80 bg-slate-950/70 backdrop-blur-md sticky top-0 z-10">
    <div class="max-w-6xl mx-auto px-6 py-4 flex flex-wrap items-center justify-between gap-4">
      <div class="flex items-center gap-3">
        <div class="w-9 h-9 rounded-xl bg-indigo-600 flex items-center justify-center font-bold text-white shadow-lg shadow-indigo-500/30">N</div>
        <div>
          <h1 class="text-lg font-bold tracking-tight text-white">NeuroScript <span class="text-indigo-400">OCR</span></h1>
          <p class="text-xs text-slate-400">CNN (EMNIST/MNIST) + CRNN Sequence Architecture</p>
        </div>
      </div>
      <div class="flex items-center gap-3">
        {status_badge}
      </div>
    </div>
  </header>

  <!-- Main Workspace -->
  <main class="max-w-6xl w-full mx-auto px-6 py-8 grid grid-cols-1 lg:grid-cols-12 gap-8 flex-1">
    <!-- Left Column: Interactive Canvas & Controls -->
    <div class="lg:col-span-7 flex flex-col gap-4">
      <div class="bg-slate-900/90 border border-slate-800 rounded-2xl p-5 shadow-xl">
        <div class="flex flex-wrap items-center justify-between gap-3 mb-4">
          <div class="flex bg-slate-950 p-1 rounded-xl border border-slate-800">
            <button id="modeSingle" onclick="setMode('single')" class="px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-indigo-600 text-white transition">Single Character</button>
            <button id="modeWord" onclick="setMode('word')" class="px-3.5 py-1.5 rounded-lg text-xs font-semibold text-slate-400 hover:text-white transition">Word / Sequence</button>
          </div>
          <div class="flex items-center gap-3">
            <label class="text-xs text-slate-400 flex items-center gap-2">
              Stroke
              <input id="brushSize" type="range" min="10" max="34" value="20" class="w-20 accent-indigo-500" />
            </label>
            <label class="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium cursor-pointer transition">
              Upload Image
              <input type="file" id="fileInput" accept="image/*" class="hidden" onchange="handleUpload(event)" />
            </label>
            <button onclick="clearCanvas()" class="px-3 py-1.5 rounded-lg bg-rose-500/15 hover:bg-rose-500/25 text-rose-400 border border-rose-500/30 text-xs font-medium transition">
              Clear
            </button>
          </div>
        </div>

        <!-- Drawing Pad -->
        <div class="relative rounded-xl overflow-hidden border-2 border-slate-800 bg-black flex justify-center">
          <canvas id="drawCanvas" width="600" height="300" class="w-full h-[300px]"></canvas>
          <div id="hintOverlay" class="pointer-events-none absolute inset-0 flex items-center justify-center text-slate-600 text-sm">
            Draw a digit, letter, or short word here...
          </div>
        </div>

        <div class="mt-4 flex items-center justify-between text-xs text-slate-400">
          <span>Supports 47 EMNIST classes (0–9, A–Z, a–z)</span>
          <button onclick="runRecognition()" class="px-5 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white font-semibold shadow-lg shadow-indigo-600/25 transition">
            Recognize Now
          </button>
        </div>
      </div>

      <!-- Architecture Card -->
      <div class="bg-slate-900/60 border border-slate-800/80 rounded-2xl p-5">
        <h3 class="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-2">Pipeline Architecture</h3>
        <div class="grid grid-cols-3 gap-3 text-xs">
          <div class="p-3 rounded-xl bg-slate-950 border border-slate-800">
            <div class="text-indigo-400 font-semibold mb-1">1. OpenCV Vision</div>
            <p class="text-slate-400">Gaussian denoise, contour ROI extraction, aspect-preserving 28×28 centering.</p>
          </div>
          <div class="p-3 rounded-xl bg-slate-950 border border-slate-800">
            <div class="text-emerald-400 font-semibold mb-1">2. Character CNN</div>
            <p class="text-slate-400">3-stage Conv2D + BatchNorm + SiLU + AdaptivePool trained on EMNIST Balanced.</p>
          </div>
          <div class="p-3 rounded-xl bg-slate-950 border border-slate-800">
            <div class="text-purple-400 font-semibold mb-1">3. CRNN Ready</div>
            <p class="text-slate-400"><code>HandwritingCRNN</code> (CNN + 2-layer BiLSTM + CTC) included in <code>model.py</code>.</p>
          </div>
        </div>
      </div>
    </div>

    <!-- Right Column: Predictions & Tensor Telemetry -->
    <div class="lg:col-span-5 flex flex-col gap-4">
      <div class="bg-slate-900/90 border border-slate-800 rounded-2xl p-6 shadow-xl flex-1 flex flex-col">
        <span class="text-xs font-semibold uppercase tracking-wider text-slate-400">Predicted Output</span>
        <div id="predictedText" class="mono text-5xl font-bold text-white mt-2 mb-6 min-h-[3.5rem] tracking-wider">
          —
        </div>

        <!-- Top-5 Confidence Bars -->
        <div class="mb-6">
          <div class="flex justify-between text-xs text-slate-400 mb-2">
            <span>Class Confidence Distribution</span>
            <span id="confidenceLabel">—</span>
          </div>
          <div id="top5Container" class="space-y-2.5">
            <p class="text-xs text-slate-500 italic">Draw on the canvas to inspect softmax probabilities.</p>
          </div>
        </div>

        <!-- Preprocessed 28x28 Tensor Inspector -->
        <div class="mt-auto pt-4 border-t border-slate-800">
          <span class="text-xs font-semibold uppercase tracking-wider text-slate-400 block mb-3">
            Segmented 28×28 Input Tensors
          </span>
          <div id="tensorStrip" class="flex flex-wrap gap-3 min-h-[64px] items-center">
            <span class="text-xs text-slate-500">No characters segmented yet.</span>
          </div>
        </div>
      </div>
    </div>
  </main>

  <script>
    const canvas = document.getElementById('drawCanvas');
    const ctx = canvas.getContext('2d');
    let drawing = false;
    let currentMode = 'single';
    let debounceTimer = null;

    function initCanvas() {{
      ctx.fillStyle = '#000000';
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.lineCap = 'round';
      ctx.lineJoin = 'round';
      ctx.strokeStyle = '#ffffff';
    }}
    initCanvas();

    function setMode(mode) {{
      currentMode = mode;
      document.getElementById('modeSingle').className = mode === 'single'
        ? 'px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-indigo-600 text-white transition'
        : 'px-3.5 py-1.5 rounded-lg text-xs font-semibold text-slate-400 hover:text-white transition';
      document.getElementById('modeWord').className = mode === 'word'
        ? 'px-3.5 py-1.5 rounded-lg text-xs font-semibold bg-indigo-600 text-white transition'
        : 'px-3.5 py-1.5 rounded-lg text-xs font-semibold text-slate-400 hover:text-white transition';
      runRecognition();
    }}

    function getCoords(e) {{
      const rect = canvas.getBoundingClientRect();
      const clientX = e.touches ? e.touches[0].clientX : e.clientX;
      const clientY = e.touches ? e.touches[0].clientY : e.clientY;
      return {{
        x: (clientX - rect.left) * (canvas.width / rect.width),
        y: (clientY - rect.top) * (canvas.height / rect.height)
      }};
    }}

    function startDraw(e) {{
      drawing = true;
      document.getElementById('hintOverlay').style.display = 'none';
      const {{ x, y }} = getCoords(e);
      ctx.beginPath();
      ctx.moveTo(x, y);
    }}

    function moveDraw(e) {{
      if (!drawing) return;
      e.preventDefault();
      const {{ x, y }} = getCoords(e);
      ctx.lineWidth = document.getElementById('brushSize').value;
      ctx.lineTo(x, y);
      ctx.stroke();
    }}

    function endDraw() {{
      if (!drawing) return;
      drawing = false;
      clearTimeout(debounceTimer);
      debounceTimer = setTimeout(runRecognition, 350);
    }}

    canvas.addEventListener('mousedown', startDraw);
    canvas.addEventListener('mousemove', moveDraw);
    window.addEventListener('mouseup', endDraw);
    canvas.addEventListener('touchstart', startDraw);
    canvas.addEventListener('touchmove', moveDraw);
    window.addEventListener('touchend', endDraw);

    function clearCanvas() {{
      initCanvas();
      document.getElementById('hintOverlay').style.display = 'flex';
      document.getElementById('predictedText').textContent = '—';
      document.getElementById('confidenceLabel').textContent = '—';
      document.getElementById('top5Container').innerHTML = '<p class="text-xs text-slate-500 italic">Draw on the canvas to inspect softmax probabilities.</p>';
      document.getElementById('tensorStrip').innerHTML = '<span class="text-xs text-slate-500">No characters segmented yet.</span>';
    }}

    function handleUpload(e) {{
      const file = e.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = (ev) => {{
        const img = new Image();
        img.onload = () => {{
          initCanvas();
          document.getElementById('hintOverlay').style.display = 'none';
          const scale = Math.min(canvas.width / img.width, canvas.height / img.height) * 0.8;
          const w = img.width * scale;
          const h = img.height * scale;
          ctx.drawImage(img, (canvas.width - w) / 2, (canvas.height - h) / 2, w, h);
          runRecognition();
        }};
        img.src = ev.target.result;
      }};
      reader.readAsDataURL(file);
    }}

    async function runRecognition() {{
      const dataUrl = canvas.toDataURL('image/png');
      const res = await fetch('/api/predict', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{ image: dataUrl, mode: currentMode }})
      }});
      const data = await res.json();

      if (!data.text) return;
      document.getElementById('predictedText').textContent = data.text;

      // Render Top-5 for the first/primary character
      const primary = data.characters[0];
      document.getElementById('confidenceLabel').textContent = `${{primary.confidence}}% top confidence`;
      document.getElementById('top5Container').innerHTML = primary.top5.map((item, idx) => `
        <div class="flex items-center gap-3 text-xs">
          <span class="mono font-bold w-5 text-center ${{idx === 0 ? 'text-indigo-400' : 'text-slate-400'}}">${{item.char}}</span>
          <div class="flex-1 h-2 bg-slate-800 rounded-full overflow-hidden">
            <div class="h-full ${{idx === 0 ? 'bg-indigo-500' : 'bg-slate-600'}} rounded-full" style="width: ${{item.prob}}%"></div>
          </div>
          <span class="mono text-slate-400 w-12 text-right">${{item.prob}}%</span>
        </div>
      `).join('');

      // Render 28x28 preprocessed tensor thumbnails
      document.getElementById('tensorStrip').innerHTML = data.characters.map(c => `
        <div class="flex flex-col items-center bg-slate-950 border border-slate-800 rounded-lg p-1.5">
          <img src="${{c.preview}}" class="w-11 h-11 rounded border border-slate-700 rendering-pixelated" />
          <span class="mono text-xs font-bold text-indigo-400 mt-1">${{c.char}}</span>
          <span class="text-[10px] text-slate-500">${{c.confidence}}%</span>
        </div>
      `).join('');
    }}
  </script>
</body>
</html>"""


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)