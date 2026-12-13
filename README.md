# ✍️ Handwritten Character Recognition

A deep learning application that recognizes handwritten digits and characters from uploaded images or user-drawn input using **Convolutional Neural Networks (CNN)** and image processing.

## 🚀 Project Overview

Handwritten Character Recognition is an AI-powered application designed to identify handwritten digits or alphabets from images. It uses image preprocessing techniques and a trained CNN model to predict the character.

This project demonstrates how computer vision and deep learning can be used to recognize handwritten text.

## ✨ Features

- 🔢 Handwritten digit recognition.
- 🔤 Character recognition support (when trained with EMNIST).
- 📤 Upload handwritten images.
- 🎨 Modern and user-friendly interface.
- 🧠 CNN-based deep learning model.
- 🖼️ Image preprocessing and normalization.
- 📊 Prediction results with confidence scores.
- ⚡ Fast character prediction.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| TensorFlow / Keras | Deep learning model |
| CNN | Image classification |
| MNIST | Handwritten digit dataset |
| EMNIST | Handwritten character dataset |
| OpenCV | Image processing |
| NumPy | Numerical operations |
| Streamlit | Web application interface |

## 🧠 How It Works

1. **Image Input:** Upload an image or draw a handwritten character.
2. **Preprocessing:** Convert the image to grayscale, resize it, normalize pixel values, and prepare it for the model.
3. **Model Prediction:** The CNN analyzes the image and predicts the most likely digit or character.
4. **Result Display:** Show the predicted character and confidence score.

## 📂 Project Structure

```text
Handwritten-Character-Recognition/
│
├── app.py
├── train.py
├── model/
│   └── character_model.keras
│
├── dataset/
│   ├── MNIST/
│   └── EMNIST/
│
├── utils/
│   └── preprocessing.py
│
├── requirements.txt
├── README.md
└── .gitignore
```

*Note: Adjust the folder structure above to match your actual project files.*

## 📦 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
```

### 2. Open the project folder

```bash
cd Handwritten-Character-Recognition
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Train the model

```bash
python train.py
```

### 7. Run the application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal.

## 📊 Dataset

**MNIST Dataset**
- Contains  handwritten digit images from 0 to 9.
- Commonly used for digit classification.

**EMNIST Dataset**
- Extends handwritten recognition to include letters and digits.
- Useful for alphabet and character classification.

Dataset references:

- [MNIST Dataset](https://www.tensorflow.org/datasets/catalog/mnist)
- [EMNIST Dataset](https://www.nist.gov/itl/products-and-services/emnist-dataset)

## 🧪 Model Architecture

The CNN model can include:

1. Convolutional Layer
2. ReLU Activation
3. Max Pooling Layer
4. Additional Convolutional Layers
5. Flatten Layer
6. Fully Connected Dense Layer
7. Softmax Output Layer

The output layer predicts the probability of each supported class.

## 📸 Screenshots

### Application Interface
<img width="1442" height="907" alt="image" src="https://github.com/user-attachments/assets/06f30081-1168-4b86-a67f-1192c0109ff3" />

### Prediction Result
<img width="1430" height="903" alt="image" src="https://github.com/user-attachments/assets/a2415995-70e1-4827-b644-ca290e4e16d7" />
<img width="1417" height="906" alt="image" src="https://github.com/user-attachments/assets/41d6bf2a-cd22-45b7-b829-3263bea54d93" />


## 🎯 Learning Outcomes

- Understanding CNN architecture.
- Working with image datasets.
- Learning image preprocessing techniques.
- Training and evaluating deep learning models.
- Building an interactive AI application.
- Integrating a machine learning model with a frontend.

## 🔮 Future Improvements

- Full-word recognition.
- Sentence-level handwritten text recognition.
- CRNN-based sequence modeling.
- Support for multiple languages.
- Improved prediction accuracy.
- Export recognized text.

## 👩‍💻 Author

**Shravani Desai**
Third-Year Computer Engineering Student – AIML

## 📌 Acknowledgement

This project was developed as part of **Handwritten Character Recognition** to explore deep learning, computer vision, and practical AI application development.

---

⭐ If you find this project interesting, consider giving the repository a star!
