# Handwritten OCR System

A hybrid OCR system using **PyTorch** for model training and **C++** with **ONNX Runtime** and **OpenCV** for high-performance inference.

## Features
- **CNN Architecture**: Simple and effective Convolutional Neural Network trained on MNIST/EMNIST.
- **High-Performance Inference**: C++ engine using ONNX Runtime for model execution.
- **Preprocessing**: Robust image preprocessing using OpenCV (segmentation, merging of broken strokes, and normalization) to prepare handwritten characters for the MNIST-style model.
- **Dual Support**: Supports both MNIST (digits) and EMNIST (alphanumeric) models. Only the MNIST model is included; train the EMNIST one yourself (see below).

## Project Structure
- `cpp/`: C++ inference engine source code and build files.
- `model/`: Python scripts for dataset handling, model training, and ONNX export.
- `samples/`: Test images and generated MNIST rows for verification.

## Prerequisites

### Python Environment
```bash
pip install -r requirements.txt
```

### C++ Environment
- CMake 3.16+ and a C++17 compiler
- OpenCV 4.x
- ONNX Runtime

## Usage

### 1. Training the Model (optional)
A trained digit model is already in `model/`. To retrain, run the scripts from inside `model/`:
```bash
cd model
python train_mnist.py
# Or for alphanumeric character support (creates emnist_alnum.onnx)
python train_emnist_alnum.py
```

### 2. Building the C++ Engine
From the project root:
```bash
cmake -S cpp -B build
cmake --build build
```

### 3. Running Inference
From the project root:
```bash
./build/handwriting_ocr model/mnist_cnn.onnx samples/mnist_tests/test1_mnist.png
```

For the EMNIST model, also pass its class list:
```bash
./build/handwriting_ocr model/emnist_alnum.onnx image.png model/emnist_alnum_classes.txt
```

The system detects individual characters, preprocesses them, and prints the recognized text, one output line per line of text. It also saves `debug_boxes.png` and `digit_*.png` in the current directory for inspection.

**Limitation:** characters that touch each other are read as one.
