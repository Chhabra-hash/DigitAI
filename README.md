# Handwritten Digit Recognition System Using Deep Neural Network (DNN)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![TensorFlow 2.21](https://img.shields.io/badge/TensorFlow-2.21.0-orange.svg)](https://tensorflow.org/)
[![Flask 3.0](https://img.shields.io/badge/Flask-3.0.2-green.svg)](https://flask.palletsprojects.com/)
[![Test Suite](https://img.shields.io/badge/pytest-16%20Passed-brightgreen.svg)](https://pytest.org/)
[![Accuracy](https://img.shields.io/badge/MNIST%20Test%20Accuracy-97.57%25-success.svg)](model/evaluation_metrics.json)

An AI-powered computer vision and deep learning web application that recognizes handwritten digits (`0` through `9`) in real time. Users can sketch digits using an interactive digital canvas with undo/clear controls or upload an image file (PNG, JPG, BMP, WEBP). The application runs automated image preprocessing (polarity detection, bounding-box aspect ratio preservation, 28×28 centering), feeds the tensor to a fully connected Deep Neural Network (DNN) built with TensorFlow/Keras, and returns predicted digits with full probability distributions.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Key Features](#key-features)
3. [Technology Stack](#technology-stack)
4. [System Architecture](#system-architecture)
5. [Deep Neural Network Architecture](#deep-neural-network-architecture)
6. [Image Preprocessing Pipeline](#image-preprocessing-pipeline)
7. [Measured Model Performance](#measured-model-performance)
8. [Project Folder Structure](#project-folder-structure)
9. [Installation & Windows Setup](#installation--windows-setup)
10. [Model Training & Evaluation](#model-training--evaluation)
11. [Running the Application](#running-the-application)
12. [Running Automated Tests](#running-automated-tests)
13. [REST API Documentation](#rest-api-documentation)
14. [How to Use the Application](#how-to-use-the-application)
15. [Troubleshooting Common Issues](#troubleshooting-common-issues)
16. [Known Limitations & Future Scope](#known-limitations--future-scope)

---

## 1. Project Overview

Recognizing human handwriting is a fundamental challenge in computer vision and artificial intelligence due to immense variations in writing styles, stroke widths, angles, and background lighting.

This project delivers a complete, locally trained, self-contained educational platform that:
- Loads and trains directly on the gold-standard **MNIST** dataset.
- Operates entirely offline without external third-party recognition APIs.
- Employs a mathematically sound Deep Neural Network (DNN) model with 784 input features, two hidden layers (128 & 64 neurons with ReLU activations), and a 10-class Softmax output layer.
- Achieves **97.57% test accuracy** on 10,000 unseen handwritten test digits.

---

## 2. Key Features

- **Interactive Digital Canvas**: Touch, mouse, and stylus friendly drawing area with adjustable brush size slider, instant stroke clearing, and 20-step undo history.
- **Image Upload Dropzone**: Drag-and-drop or file browser supporting PNG, JPEG, JPG, BMP, and WEBP with client-side image preview and validation up to 5 MB.
- **Intelligent Preprocessing Pipeline**:
  - Automatically identifies whether an image is dark-on-light (ink on paper) or light-on-dark (chalk/canvas) and normalizes polarity.
  - Detects digit bounding boxes and eliminates empty margins.
  - Scales digits to a max 20×20 bounding box preserving aspect ratio, and centers them within a 28×28 pixel frame (replicating the official MNIST standard).
- **Comprehensive Probability Visualization**: Renders full Softmax percentage distribution bars for all 10 digit classes (0–9), highlighting the winning prediction.
- **Side-by-Side 28×28 Tensor Preview**: Displays the exact preprocessed 28×28 pixel image fed into the neural network.
- **Complete Test Suite**: 16 automated tests covering unit image processing, polarities, transparency, Flask routes, edge cases, and error responses.
- **Academic Submission Ready**: Complete with formal project report (`docs/project_report.md`) and 30+ viva examination questions with detailed answers (`docs/viva_questions.md`).

---

## 3. Technology Stack

| Component | Technology | Description |
| :--- | :--- | :--- |
| **Language** | Python 3.12+ | Core programming language |
| **Deep Learning** | TensorFlow 2.21 & Keras 3.15 | Neural network construction, compilation, and inference |
| **Scientific Computing** | NumPy 1.26 | Tensor manipulation and array operations |
| **Image Processing** | Pillow (PIL) 12.2 | Resampling, cropping, compositing, and format decoding |
| **Backend Framework**| Flask 3.0 | RESTful API server and static/template hosting |
| **Frontend UI** | HTML5, CSS3, Vanilla JavaScript | Responsive single-page interface with pointer events |
| **Data Visualization**| Matplotlib 3.11 | Generates training curves and confusion matrix heatmaps |
| **Testing** | pytest 7.4 | Automated unit and integration testing |

---

## 4. System Architecture

```mermaid
flowchart TD
    subgraph Client ["Frontend User Interface (Browser)"]
        A1["Interactive HTML5 Canvas"] -->|Draw Stroke / Export Base64| B["Client Controller (script.js)"]
        A2["File Dropzone"] -->|Select Image File| B
        B -->|Fetch POST /api/predict| C["Flask REST API"]
        G["Prediction Card"] <---|Render Top Digit & Probabilities| B
        H["28x28 Tensor Preview"] <---|Display Preprocessed Base64| B
    end

    subgraph Server ["Backend Application Server (Flask)"]
        C --> D["Request Validator & File Handler"]
        D --> E["Image Preprocessing Pipeline (image_processing.py)"]
        E -->|Grayscale + Polarity Detect + Aspect Center (1, 28, 28)| F["Trained DNN Model (digit_model.keras)"]
        F -->|Softmax Probabilities [10]| C
    end
```

---

## 5. Deep Neural Network Architecture

The model is a feedforward fully connected Deep Neural Network designed specifically for 28×28 grayscale images:

```mermaid
graph LR
    In["Input Tensor<br>(28x28 pixels)"] --> Fl["Flatten Layer<br>(784 Features)"]
    Fl --> H1["Dense Hidden 1<br>(128 Neurons, ReLU)"]
    H1 --> H2["Dense Hidden 2<br>(64 Neurons, ReLU)"]
    H2 --> Out["Dense Output<br>(10 Neurons, Softmax)"]
    Out --> Pred["Probabilities P(0) ... P(9)"]
```

### Layer Details & Mathematical Foundations:
1. **Input Layer (28×28)**: Ingests normalized grayscale float32 tensors with values in `[0.0, 1.0]`.
2. **Flatten Layer**: Reshapes the 2D matrix $(28 \times 28)$ into a 1D vector of length 784 without changing values ($28 \times 28 = 784$).
3. **Dense Hidden Layer 1 (128 Neurons)**: Fully connected layer computing $Z_1 = W_1 \cdot X + b_1$. Uses **Rectified Linear Unit (ReLU)** activation:
   $$f(z) = \max(0, z)$$
   Introduces non-linearity and mitigates vanishing gradient problems.
4. **Dense Hidden Layer 2 (64 Neurons)**: Further consolidates high-level stroke representations using ReLU activation ($Z_2 = W_2 \cdot A_1 + b_2$).
5. **Output Layer (10 Neurons)**: Produces one score for each digit class (0 through 9). Uses the **Softmax** activation function:
   $$\sigma(z)_i = \frac{e^{z_i}}{\sum_{j=0}^{9} e^{z_j}}$$
   Normalizes the raw logits into a valid probability distribution where $\sum_{i=0}^9 P(i) = 1.0$ (100%).

---

## 6. Image Preprocessing Pipeline

Handwritten digits drawn by users or photographed in the real world vary drastically in stroke thickness, position, background color, and scale. Our preprocessing pipeline (`utils/image_processing.py`) performs the following deterministic sequence:

1. **Decoding & Format Normalization**: Accepts raw base64 data URLs, multipart file streams, or PIL images.
2. **Alpha Compositing**: If an image contains an alpha channel (transparency), it is intelligently composited onto a contrasting background.
3. **Grayscale Conversion**: Image is transformed from RGB/RGBA to single-channel 8-bit luminance (`L`).
4. **Polarity Detection & Inversion**: Perimeter pixels along all 4 edges are sampled. If the mean perimeter intensity $> 127$ (indicating light paper background with dark ink), the image is mathematically inverted (`255 - pixel`). This guarantees light digits on dark background, strictly matching MNIST.
5. **Background Thresholding**: Low-intensity ambient noise ($< 35$) is zeroed out to prevent camera sensor grain or paper texture from being mistaken for stroke data.
6. **Bounding-Box Extraction**: Finds the exact bounding coordinates $(x_{\min}, y_{\min}, x_{\max}, y_{\max})$ containing stroke pixels. If no stroke is detected, raises a clear validation error.
7. **Aspect-Ratio Preserved Resizing**: The cropped digit is resized with Lanczos anti-aliasing so its maximum dimension is 20 pixels, maintaining original stroke proportions without distortion.
8. **Centering on 28×28 Canvas**: The 20px digit is placed directly at the geometric center of a blank 28×28 black canvas.
9. **Pixel Normalization**: Scaled to float32 range `[0.0, 1.0]` by dividing by 255.0.
10. **Tensor Shaping**: Reshaped to `(1, 28, 28)` for input to the DNN.

---

## 7. Measured Model Performance

Evaluated on the full 10,000 independent MNIST test dataset samples:

- **Overall Test Accuracy**: **97.57%**
- **Overall Test Loss**: **0.0944**
- **Training Samples**: 60,000
- **Validation Split**: 10% (54,000 train / 6,000 validation)
- **Epochs**: 10
- **Batch Size**: 64
- **Optimizer**: Adam ($\text{learning rate} = 0.001$)
- **Loss Function**: Sparse Categorical Cross-Entropy

### Per-Class Test Accuracy Breakdown:
| Digit | Total Test Samples | Correct Predictions | Accuracy |
| :---: | :---: | :---: | :---: |
| **0** | 980 | 967 | **98.67%** |
| **1** | 1135 | 1123 | **98.94%** |
| **2** | 1032 | 1005 | **97.38%** |
| **3** | 1010 | 973 | **96.34%** |
| **4** | 982 | 969 | **98.68%** |
| **5** | 892 | 871 | **97.65%** |
| **6** | 958 | 937 | **97.81%** |
| **7** | 1028 | 998 | **97.08%** |
| **8** | 974 | 949 | **97.43%** |
| **9** | 1009 | 965 | **95.64%** |

Generated analytics plots are saved at:
- `static/images/training_metrics.png` (Training & Validation Curves)
- `static/images/confusion_matrix.png` (10x10 Test Set Confusion Matrix)

---

## 8. Project Folder Structure

```
handwritten recogonition system/
│
├── app.py                      # Main Flask application & REST API routes
├── train_model.py              # Script to build, train, and save the DNN model
├── evaluate_model.py           # Evaluates model on test data & generates confusion matrix
├── requirements.txt            # Project Python dependencies
├── README.md                   # Comprehensive project documentation
├── .gitignore                  # Git ignore rules for virtual environments & cache
│
├── model/                      # Trained model artifacts & performance metrics
│   ├── digit_model.keras       # Native Keras format trained DNN model
│   ├── training_history.json   # Epoch-by-epoch loss and accuracy metrics
│   └── evaluation_metrics.json # Full test metrics and per-class accuracies
│
├── dataset/                    # Dataset documentation
│   └── README.md               # Details on MNIST dataset characteristics & loading
│
├── utils/                      # Reusable utility modules
│   ├── __init__.py             # Utils package initialization
│   └── image_processing.py     # Preprocessing, centering, polarity & base64 decoding
│
├── templates/                  # Frontend HTML templates
│   └── index.html              # Responsive single-page interface
│
├── static/                     # Static web assets
│   ├── css/
│   │   └── style.css           # Modern design system & responsive styling
│   ├── js/
│   │   └── script.js           # Canvas drawing, touch events, upload & API fetch logic
│   └── images/
│       ├── training_metrics.png # Training vs validation accuracy and loss graphs
│       └── confusion_matrix.png # Confusion matrix heatmap for 10,000 test digits
│
├── tests/                      # Automated test suite (pytest)
│   ├── __init__.py             # Tests package initialization
│   ├── test_preprocessing.py   # Unit tests for image preprocessing & edge cases
│   └── test_api.py             # Integration tests for Flask routes & predictions
│
└── docs/                       # Academic documentation
    ├── project_report.md       # Full formal college project report
    └── viva_questions.md       # 30+ viva examination questions with answers
```

---

## 9. Installation & Windows Setup

### Prerequisites
- Windows 10 or 11 (64-bit)
- Python 3.10 to 3.12 installed ([python.org](https://www.python.org/downloads/))
- Git installed (optional, for version control)

### Step 1: Clone or Open the Workspace Directory
Open PowerShell or Command Prompt and navigate to the project directory:
```powershell
cd "c:\Users\Acer\OneDrive\Desktop\handwritten recogonition system"
```

### Step 2: Create and Activate a Virtual Environment
```powershell
# Create a virtual environment named 'venv'
python -m venv venv

# Activate the virtual environment on Windows PowerShell
.\venv\Scripts\Activate.ps1

# (If using standard Command Prompt cmd.exe instead):
# .\venv\Scripts\activate.bat
```

> **Note for PowerShell execution policy**: If you see a script execution warning, enable local script execution for the current user:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

### Step 3: Install Required Dependencies
```powershell
pip install -r requirements.txt
```

---

## 10. Model Training & Evaluation

The trained model (`model/digit_model.keras`) is already generated and included in this repository. However, you can retrain or re-evaluate it at any time with a single command.

### To Train the Model:
```powershell
python train_model.py --epochs 10 --batch-size 64 --val-split 0.1
```
This will:
1. Download/load MNIST dataset.
2. Train the 4-layer Deep Neural Network.
3. Save the model to `model/digit_model.keras`.
4. Save loss and accuracy curves to `static/images/training_metrics.png`.
5. Save metrics to `model/training_history.json`.

### To Evaluate the Model:
```powershell
python evaluate_model.py
```
This will:
1. Evaluate test accuracy and loss over all 10,000 test images.
2. Compute the 10×10 confusion matrix.
3. Save the confusion matrix plot to `static/images/confusion_matrix.png`.
4. Output the per-digit classification breakdown in your terminal.

---

## 11. Running the Application

Launch the Flask development server:
```powershell
python app.py
```

You will see output similar to:
```
[INFO] Model successfully loaded from 'model\digit_model.keras'.
 * Serving Flask app 'app'
 * Debug mode: off
 * Running on http://127.0.0.1:5000 (Press CTRL+C to quit)
```

Open your browser and navigate to:
```
http://127.0.0.1:5000
```

---

## 12. Running Automated Tests

Run the complete test suite using `pytest`:
```powershell
pytest -v
```

Expected output:
```
tests/test_api.py::test_home_page_renders PASSED
tests/test_api.py::test_health_check_endpoint PASSED
tests/test_api.py::test_model_info_endpoint PASSED
tests/test_api.py::test_predict_endpoint_valid_base64 PASSED
tests/test_api.py::test_predict_endpoint_valid_file_upload PASSED
tests/test_api.py::test_predict_empty_payload PASSED
tests/test_api.py::test_predict_invalid_file_extension PASSED
tests/test_api.py::test_predict_blank_image PASSED
tests/test_api.py::test_missing_model_behavior PASSED
tests/test_preprocessing.py::test_preprocessing_output_shape_and_range PASSED
tests/test_preprocessing.py::test_rgb_and_grayscale_handling PASSED
tests/test_preprocessing.py::test_transparent_canvas_handling PASSED
tests/test_preprocessing.py::test_polarity_normalization PASSED
tests/test_preprocessing.py::test_base64_data_url_input PASSED
tests/test_preprocessing.py::test_empty_blank_image_rejection PASSED
tests/test_preprocessing.py::test_corrupt_or_invalid_image_rejection PASSED

============================= 16 passed in 17.56s =============================
```

---

## 13. REST API Documentation

### 1. `GET /api/health`
Health check endpoint reporting model status and evaluated test accuracy.

**Response (200 OK):**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_path": "model/digit_model.keras",
  "load_error": null,
  "metrics": {
    "test_accuracy": 97.57,
    "test_loss": 0.0944,
    "test_samples": 10000,
    "train_samples": 60000
  }
}
```

### 2. `GET /api/model-info`
Provides comprehensive architectural details, layer configurations, and metrics.

**Response (200 OK):**
```json
{
  "success": true,
  "framework": "TensorFlow / Keras",
  "dataset": "MNIST",
  "input_shape": "28x28 grayscale (784 features)",
  "optimizer": "Adam",
  "loss_function": "Sparse Categorical Cross-Entropy",
  "architecture": [
    {"layer": "Input", "details": "28x28 grayscale pixel array"},
    {"layer": "Flatten", "details": "Converts 2D 28x28 matrix to 784 1D feature vector"},
    {"layer": "Dense Hidden 1", "details": "128 neurons, ReLU activation function"},
    {"layer": "Dense Hidden 2", "details": "64 neurons, ReLU activation function"},
    {"layer": "Dense Output", "details": "10 neurons (classes 0-9), Softmax activation function"}
  ]
}
```

### 3. `POST /api/predict`
Accepts an image via Base64 JSON or Multipart file upload and returns predicted digit with probabilities.

**Option A - JSON Payload (Canvas Drawing):**
```json
{
  "image": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAA..."
}
```

**Option B - Multipart Form Data (File Upload):**
`file`: binary image file (`image/png`, `image/jpeg`, etc.)

**Successful Response (200 OK):**
```json
{
  "success": true,
  "predicted_digit": 7,
  "confidence": 98.52,
  "probabilities": {
    "0": 0.02,
    "1": 0.05,
    "2": 0.12,
    "3": 0.18,
    "4": 0.01,
    "5": 0.03,
    "6": 0.01,
    "7": 98.52,
    "8": 0.35,
    "9": 0.71
  },
  "preprocessed_image": "data:image/png;base64,..."
}
```

**Error Response (400 Bad Request):**
```json
{
  "success": false,
  "error": "Empty or blank image. Please draw or upload a clearly visible digit."
}
```

---

## 14. How to Use the Application

1. **Draw a Digit**:
   - Click the **Digital Canvas** tab in the workspace.
   - Adjust the **Brush Size** slider (12px–24px recommended).
   - Draw any digit from `0` to `9` using your mouse or touch screen.
   - Click **Predict Digit**.
   - Use **Undo** if you make a mistake, or **Clear** to reset the surface.
   - Try the sample buttons (`3`, `7`, `8`, `0`) for quick demonstration!

2. **Upload an Image**:
   - Switch to the **Upload Image** tab.
   - Drag & drop a digit image file or click **Browse Files**.
   - Click **Predict Uploaded Digit**.

3. **Inspect the Output**:
   - View the predicted digit in the large display badge.
   - Examine the confidence score and the 10-class horizontal probability bars.
   - Check the **Preprocessed Tensor (28×28)** preview to see how the system centered and normalized your handwriting!

---

## 15. Troubleshooting Common Issues

1. **`ModuleNotFoundError: No module named 'tensorflow'`**:
   Ensure your virtual environment is activated before launching `app.py` or `pytest`. Run:
   ```powershell
   .\venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **`ValueError: numpy.dtype size changed`**:
   TensorFlow 2.x and Pandas require NumPy 1.x (`<2.0.0`). Run:
   ```powershell
   pip install "numpy<2" "contourpy<1.4"
   ```

3. **Digit Misclassified on Uploaded Photo**:
   - Ensure the image contains a single digit clearly in the frame.
   - If using paper photography, avoid heavy shadows across the number.
   - Thick stroke markers (like Sharpies or ballpoint pens) yield superior recognition over faint pencil marks.

4. **Port 5000 is Already in Use**:
   Run on an alternate port:
   ```powershell
   $env:PORT="5001"
   python app.py
   ```

---

## 16. Known Limitations & Future Scope

### Current Limitations:
- The system is calibrated for single isolated digits (`0`–`9`). It does not perform multi-digit segmentation (e.g. recognizing the sequence "1234").
- Very light pencil strokes on dark grey paper may require manual contrast adjustment.

### Future Scope:
- **Convolutional Neural Network (CNN)** integration: Compare DNN with a CNN architecture (Conv2D + MaxPooling) to demonstrate translation invariance.
- **Multi-Digit OCR Segmentation**: Use OpenCV contour detection or bounding box projection to parse phone numbers or mathematical equations.
- **Export Prediction History**: Allow exporting predictions to PDF or CSV reports.
