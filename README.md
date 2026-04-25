# Handwritten OCR System

A hybrid OCR system using **PyTorch** for model training and **C++** with **ONNX Runtime** and **OpenCV** for high-performance inference.

## Features
- **CNN Architecture**: Simple and effective Convolutional Neural Network trained on MNIST/EMNIST.
- **High-Performance Inference**: C++ engine using ONNX Runtime for model execution.
- **Preprocessing**: Robust image preprocessing using OpenCV (segmentation, deskewing, and normalization) to prepare handwritten characters for the MNIST-style model.
- **Dual Support**: Supports both standard MNIST (digits) and EMNIST (alphanumeric) datasets.

## Project Structure
- `cpp/`: C++ inference engine source code and build files.
- `model/`: Python scripts for dataset handling, model training, and ONNX export.
- `samples/`: Test images and generated MNIST rows for verification.

## Prerequisites

### Python Environment
- PyTorch
- torchvision
- onnx
- Pillow
- numpy

### C++ Environment
- OpenCV 4.x
- ONNX Runtime

## Usage

### 1. Training the Model
Navigate to the `model/` directory and run either script to train and export the ONNX model:
```bash
python model/train_mnist.py
# Or for alphanumeric character support
python model/train_emnist_alnum.py
```

### 2. Building the C++ Engine
From the project root:
```bash
mkdir build && cd build
cmake ..
cmake --build .
```

### 3. Running Inference
Run the compiled executable providing the model path and an image:
```bash
./handwriting_ocr model/mnist_cnn.onnx samples/test1_mnist.png
```

The system will detect individual characters, preprocess them, and output the recognized sequence.
