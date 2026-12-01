# Viva Voce Examination Questions & Answers
## Handwritten Digit Recognition System Using Deep Neural Network (DNN)

This document contains 35 comprehensive, structured viva questions and answers designed to prepare students for college evaluations, oral project defenses, and technical interviews.

---

### Category 1: Project Overview & System Architecture

#### Q1. What is the core objective of your project?
**Answer:**  
The objective is to build a complete, end-to-end Handwritten Digit Recognition System that classifies handwritten numerical digits from `0` to `9` in real time. It utilizes a Deep Neural Network (DNN) trained on the MNIST dataset, an image preprocessing pipeline (handling polarity, cropping, and aspect-ratio preserved centering), a Flask REST backend, and an interactive HTML5 digital canvas frontend.

#### Q2. What is the high-level architecture of your application?
**Answer:**  
The application follows a client-server architecture:
1. **Client Tier**: HTML5 Canvas, CSS3, and JavaScript capture user drawing strokes or uploaded image files and send them asynchronously via `fetch` to the backend.
2. **Server Tier**: Flask exposes REST API endpoints (`/api/predict`, `/api/health`, `/api/model-info`). It decodes input images, runs preprocessing via Pillow and NumPy, and interfaces with the deep learning model.
3. **Model Tier**: A trained TensorFlow/Keras Deep Neural Network model (`model/digit_model.keras`) performs forward inference and returns a 10-dimensional Softmax probability vector.

#### Q3. Why did you choose a native `.keras` format over legacy `.h5` format?
**Answer:**  
In Keras 3 and modern TensorFlow (>= 2.13), the `.keras` zip-archive format is the official standard. Unlike legacy HDF5 (`.h5`), `.keras` safely encapsulates the complete model architecture, layer configurations, compiled optimizer state, and weights in a robust, standardized format without security risks associated with arbitrary pickle deserialization.

---

### Category 2: Machine Learning & Deep Neural Network (DNN)

#### Q4. What is a Deep Neural Network (DNN)? How does it differ from a Single-Layer Perceptron?
**Answer:**  
A Deep Neural Network is an Artificial Neural Network containing two or more hidden layers between the input and output layers. A Single-Layer Perceptron has no hidden layers and can only learn linearly separable functions (like AND or OR), failing on non-linear problems like XOR. A DNN utilizes hidden layers with non-linear activation functions to approximate complex non-linear mathematical mappings.

#### Q5. Describe the exact architecture of your DNN model.
**Answer:**  
- **Input Layer**: Accepts 28×28 grayscale images (values normalized between 0.0 and 1.0).
- **Flatten Layer**: Flattens the 2D matrix ($28 \times 28$) into a 1D vector of 784 input features.
- **Hidden Layer 1**: Dense fully connected layer with 128 neurons and ReLU activation.
- **Hidden Layer 2**: Dense fully connected layer with 64 neurons and ReLU activation.
- **Output Layer**: Dense layer with 10 neurons (one per class 0–9) and Softmax activation.

#### Q6. What is the difference between a Deep Neural Network (DNN) and a Convolutional Neural Network (CNN)?
**Answer:**  
- **DNN (Fully Connected / Dense)**: Treats input pixels as independent features in a flattened 1D array (784 features). It does not inherently preserve the 2D spatial arrangement of pixels, meaning translation of a digit requires explicit preprocessing or extensive data augmentation. However, for clean, centered 28×28 digits like MNIST, DNNs are lightweight, train very quickly, and achieve $>97\%$ accuracy with low compute overhead.
- **CNN**: Uses convolutional filter kernels that slide across the 2D grid to capture local spatial features (edges, curves, loops) and pooling layers to achieve translation invariance. CNNs have higher parameter efficiency for complex natural images but require more memory and compute time.

#### Q7. What are the total trainable parameters in your model? Can you calculate them?
**Answer:**  
Yes:
1. **Flatten Layer**: 0 parameters (only reshapes the tensor).
2. **Dense Hidden Layer 1 (128 neurons)**: $(784 \text{ inputs} \times 128 \text{ neurons}) + 128 \text{ biases} = 100,352 + 128 = 100,480$.
3. **Dense Hidden Layer 2 (64 neurons)**: $(128 \text{ inputs} \times 64 \text{ neurons}) + 64 \text{ biases} = 8,192 + 64 = 8,256$.
4. **Dense Output Layer (10 neurons)**: $(64 \text{ inputs} \times 10 \text{ neurons}) + 10 \text{ biases} = 640 + 10 = 650$.
- **Total Trainable Parameters**: $100,480 + 8,256 + 650 = 109,386$ parameters.

---

### Category 3: Activation Functions & Mathematics

#### Q8. What is the ReLU activation function? Why is it preferred over Sigmoid in hidden layers?
**Answer:**  
ReLU (Rectified Linear Unit) is defined as:
$$f(z) = \max(0, z)$$
**Advantages over Sigmoid**:
1. **Prevents Vanishing Gradients**: For positive inputs, the derivative is constant ($1.0$), so gradients do not vanish during backpropagation across multiple layers.
2. **Computational Efficiency**: Calculating $\max(0, z)$ requires simple thresholding, whereas Sigmoid requires an expensive exponential operation $\frac{1}{1 + e^{-z}}$.
3. **Sparse Representation**: Neurons with negative inputs output 0, inducing sparsity and improving generalization.

#### Q9. What is the Softmax activation function and where is it used?
**Answer:**  
Softmax is applied to the output layer for multi-class classification. It converts raw real-valued logits $z_i$ into normalized probabilities:
$$\sigma(z)_i = \frac{e^{z_i}}{\sum_{j=0}^{K-1} e^{z_j}}$$
Properties:
1. Every output probability lies strictly between 0.0 and 1.0 ($0 \le P_i \le 1$).
2. The sum of all probabilities equals exactly 1.0 ($\sum P_i = 1.0$), allowing direct interpretation as confidence percentages.

#### Q10. What is Forward Propagation?
**Answer:**  
Forward propagation is the mathematical process by which input data passes through the neural network to generate a prediction. For each layer $l$, the pre-activation $Z^{[l]}$ is computed by multiplying the inputs with the weight matrix and adding the bias vector ($Z^{[l]} = W^{[l]} A^{[l-1]} + b^{[l]}$), followed by the activation function ($A^{[l]} = g(Z^{[l]})$), until reaching the output layer.

#### Q11. What is Backpropagation?
**Answer:**  
Backpropagation (backward propagation of errors) is the algorithm used to train neural networks. Using the mathematical Chain Rule of calculus, it computes the partial derivatives of the loss function with respect to every weight ($\frac{\partial \mathcal{L}}{\partial W}$) and bias ($\frac{\partial \mathcal{L}}{\partial b}$) in the network, working backward from the output layer to the input layer.

---

### Category 4: Training, Loss, & Optimization

#### Q12. What loss function was used and why?
**Answer:**  
We used **Sparse Categorical Cross-Entropy**.  
- It measures the divergence between the true probability distribution (where the true class is 1 and all others are 0) and the predicted Softmax distribution:
  $$\mathcal{L} = -\sum_{i} y_i \log(\hat{y}_i) = -\log(\hat{y}_{\text{true}})$$
- **Why Sparse?**: The ground-truth labels in MNIST are integers (`0` through `9`), not one-hot encoded vectors (`[0, 0, 1, 0...]`). Sparse Categorical Cross-Entropy computes cross-entropy directly using integer labels without requiring extra memory for one-hot encoding.

#### Q13. What optimizer did you use and how does it work?
**Answer:**  
We used the **Adam (Adaptive Moment Estimation)** optimizer.  
Adam combines the benefits of two optimization extensions:
1. **Momentum**: Tracks exponentially decaying moving averages of past gradients to accelerate along consistent directions and dampen oscillations.
2. **RMSProp**: Scales learning rates adaptively based on the squared magnitude of recent gradients, allowing parameters with sparse gradients to make larger updates.

#### Q14. What are Epochs and Batch Size? What values did you configure?
**Answer:**  
- **Epoch**: One complete forward and backward pass through the entire training dataset. We trained for **10 epochs**.
- **Batch Size**: The number of training samples processed before updating network weights. We used a batch size of **64**.
- With 54,000 training samples and batch size 64, each epoch consists of $\lceil 54,000 / 64 \rceil = 844$ mini-batch updates.

#### Q15. What is the difference between Training Loss and Validation Loss?
**Answer:**  
- **Training Loss**: Error measured on the samples the model is currently learning from during backpropagation.
- **Validation Loss**: Error measured on a withheld portion of the data (10% in our project) after each epoch. The model does not learn from validation data; it serves as an unbiased benchmark to monitor generalization and detect overfitting.

#### Q16. What is Overfitting and how do you recognize it?
**Answer:**  
Overfitting occurs when a model memorizes idiosyncrasies and noise in the training set rather than learning generalized features. It is diagnosed when training loss continues to decrease and training accuracy increases, while validation loss starts rising and validation accuracy stagnates or drops. In our model, validation loss remained stable around ~0.10, indicating good generalization without overfitting.

---

### Category 5: Dataset & Image Preprocessing

#### Q17. What is the MNIST dataset? Who created it?
**Answer:**  
MNIST (Modified National Institute of Standards and Technology) was created by Yann LeCun, Corinna Cortes, and Christopher J.C. Burges by modifying and normalizing original NIST datasets. It consists of 70,000 $28 \times 28$ grayscale images of handwritten digits (60,000 training and 10,000 testing).

#### Q18. Why must pixel values be normalized from [0, 255] to [0.0, 1.0]?
**Answer:**  
Raw 8-bit image pixels range from 0 to 255. Normalizing by dividing by 255.0 scales them into $[0.0, 1.0]$:
1. Keeps numerical values small, preventing gradient explosion or overflow during matrix multiplications.
2. Ensures that gradient descent moves smoothly toward the minimum on a symmetric, well-conditioned error surface.

#### Q19. Explain your image preprocessing pipeline in detail.
**Answer:**  
When an image is received from the canvas or an upload:
1. **Alpha Channel Handling**: Transparent canvas drawings are composited onto a contrasting solid background.
2. **Grayscale Conversion**: Converted to single-channel 8-bit luminance.
3. **Polarity Detection**: Boundary perimeter pixels are analyzed. If perimeter mean $> 127$ (indicating dark ink on white paper), the image is inverted so that the digit is bright on a dark background, matching MNIST convention.
4. **Noise Thresholding**: Values $< 35$ are zeroed out to eliminate background grain.
5. **Bounding Box Detection**: Locates the exact stroke envelope.
6. **Aspect-Ratio Resizing**: Fits the cropped digit into a maximum $20 \times 20$ box preserving original proportions without distortion.
7. **Centering**: Centers the 20px digit inside a fresh $28 \times 28$ black canvas.
8. **Normalization**: Scales intensities to $[0.0, 1.0]$ and formats tensor shape to `(1, 28, 28)`.

#### Q20. Why do we not stretch every digit directly to 28×28?
**Answer:**  
Directly stretching a bounding box to $28 \times 28$ alters the aspect ratio. For example, a tall thin digit `1` would be horizontally stretched into a thick block, causing the network to confuse it with other shapes. In MNIST, digits are scaled to fit within a $20 \times 20$ pixel bounding box preserving their natural width-to-height ratio, leaving a 4-pixel padding margin around the borders.

---

### Category 6: Performance & Evaluation Metrics

#### Q21. What were your model's measured performance results?
**Answer:**  
Evaluated on the 10,000 independent MNIST test samples:
- **Test Accuracy**: **97.57%**
- **Test Loss**: **0.0944**
- **Total Correct Classifications**: 9,757 / 10,000
- **Total Misclassifications**: 243 / 10,000

#### Q22. What is a Confusion Matrix? What does it reveal?
**Answer:**  
A Confusion Matrix is a square matrix of size $N \times N$ (where $N = 10$ for digits 0–9) comparing true ground-truth labels (rows) against predicted labels (columns). The diagonal elements represent correct predictions (True Positives for each digit), while off-diagonal elements show specific confusion patterns (e.g. how many times digit `9` was incorrectly predicted as `4` or `7`).

#### Q23. Which digit had the highest accuracy and which had the lowest?
**Answer:**  
- **Highest Accuracy**: Digit `1` at **98.94%** (1,123 correct out of 1,135) due to its simple, distinct vertical stroke geometry.
- **Lowest Accuracy**: Digit `9` at **95.64%** (965 correct out of 1,009) due to occasional structural similarities with open-loop `4`s or rounded `7`s.

---

### Category 7: Flask Backend & Web APIs

#### Q24. How does Flask load the deep learning model without crashing or reloading on every request?
**Answer:**  
The model is loaded **once globally** into server memory during application startup:
```python
_MODEL = tf.keras.models.load_model("model/digit_model.keras")
```
When requests arrive at `POST /api/predict`, the route handler reuses this pre-loaded global model instance for inference. This ensures instant response times (under 100ms) and prevents memory leaks or server lockups.

#### Q25. What API endpoints are implemented in your Flask backend?
**Answer:**  
1. `GET /`: Renders the single-page application (`index.html`).
2. `GET /api/health`: Health-check endpoint returning server status (`healthy` or `degraded`), model load status, and test metrics.
3. `GET /api/model-info`: Returns detailed layer specifications, activation functions, optimizer, and performance data.
4. `POST /api/predict`: Ingests a digit image (either as a Base64 JSON payload or multipart file upload) and returns the predicted digit, confidence percentage, full probability distribution, and preprocessed tensor preview.

#### Q26. How do you handle file uploads securely in Flask?
**Answer:**  
1. **File Size Capping**: Configured `MAX_CONTENT_LENGTH = 5 * 1024 * 1024` (5MB limit) to prevent denial-of-service (DoS) via memory exhaustion.
2. **File Extension Whitelisting**: Restricted strictly to allowed image extensions (`png`, `jpg`, `jpeg`, `bmp`, `webp`).
3. **In-Memory Stream Processing**: Files are processed in memory using `BytesIO` without storing temporary files on disk, preventing arbitrary file execution or disk clutter.

---

### Category 8: Frontend & User Experience

#### Q27. How does the HTML5 Canvas capture drawing strokes?
**Answer:**  
The canvas uses modern Pointer Events (`pointerdown`, `pointermove`, `pointerup`, `pointercancel`):
1. On `pointerdown`, `isDrawing` is set to `true`, and the starting coordinates $(x, y)$ are recorded using `getBoundingClientRect()` to account for canvas scaling.
2. On `pointermove`, if `isDrawing` is true, `lineTo(x, y)` and `stroke()` draw a smooth line with `lineCap = "round"` and `lineJoin = "round"`.
3. CSS property `touch-action: none;` prevents accidental page scrolling while drawing on mobile devices.

#### Q28. How is the canvas drawing sent to the Python backend?
**Answer:**  
The canvas content is exported to a Base64 data URL using the browser's native API:
```javascript
const canvasDataUrl = canvas.toDataURL("image/png");
```
This string is sent to the backend as a JSON payload: `{"image": canvasDataUrl}` using the native JavaScript `fetch()` API with `async/await`.

#### Q29. How does the Undo feature work on the canvas?
**Answer:**  
The frontend maintains an in-memory stack of canvas frame snapshots:
- After every completed stroke, `ctx.getImageData()` saves the pixel state to `strokeHistory`.
- When the user clicks **Undo**, the current state is popped from the array, and the previous state is restored via `ctx.putImageData()`.

---

### Category 9: Software Testing & Quality Assurance

#### Q30. Why did you write automated tests with pytest?
**Answer:**  
Automated testing ensures that every critical pipeline component behaves correctly and does not break during refactoring. Our 16 automated tests verify:
- Preprocessing output tensor shape `(1, 28, 28)` and normalization range `[0.0, 1.0]`.
- Proper handling of RGB, Grayscale, and RGBA transparent formats.
- Correct rejection of blank canvases and corrupt images with HTTP 400.
- Proper functioning of `/api/health`, `/api/model-info`, and `/api/predict` endpoints.

#### Q31. How do you test the Flask API without running a separate server process?
**Answer:**  
Using Flask's built-in `test_client()` fixture in pytest:
```python
@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client
```
This simulates real HTTP requests directly through the WSGI pipeline in memory.

---

### Category 10: Advanced & Theoretical Questions

#### Q32. What is the difference between Batch Gradient Descent, Stochastic Gradient Descent (SGD), and Mini-Batch Gradient Descent?
**Answer:**  
- **Batch Gradient Descent**: Calculates gradients using the entire training dataset (60,000 images) per update. Stable but computationally slow and memory-intensive.
- **Stochastic Gradient Descent (SGD)**: Updates weights after every single sample. Very fast, but updates fluctuate noisily, making convergence erratic.
- **Mini-Batch Gradient Descent**: Updates weights after processing a small subset of samples (batch size of 64 in our project). Balances computational speed with stable convergence and leverages vectorized GPU/CPU SIMD operations.

#### Q33. Why did you set random seeds in `train_model.py`?
**Answer:**  
Neural network weight initialization and dataset shuffling rely on pseudo-random number generators. By fixing seeds across Python (`random.seed(42)`), NumPy (`np.random.seed(42)`), and TensorFlow (`tf.random.set_seed(42)`), we guarantee experimental reproducibility so that subsequent runs produce the exact same model weights and accuracy metrics.

#### Q34. How does the model perform if a user inputs the letter 'A' or a triangle instead of a digit?
**Answer:**  
Because the model has an output layer constrained to 10 neurons with Softmax activation, it will classify any input as one of the digits 0 through 9 with probabilities summing to 100%. If a user inputs non-digit shapes, the model will output low, dispersed confidence scores across multiple digits (e.g. classifying a triangle as `4` or `7` with 30-40% confidence). Future scope includes adding an "Out-of-Distribution" (OOD) rejection threshold.

#### Q35. What is the single most valuable engineering takeaway from this project?
**Answer:**  
The most critical takeaway is that **model architecture alone does not determine real-world performance—preprocessing and alignment do**. Without the perimeter polarity detector and bounding-box aspect-ratio centering, even a 99% accurate model fails on user sketches because real-world handwriting differs in scale and contrast from MNIST benchmark standards. Bridging that domain gap is what transforms a theoretical model into a working application.
