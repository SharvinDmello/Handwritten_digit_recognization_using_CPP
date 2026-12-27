import numpy as np
import cv2
import onnxruntime as ort

def preprocess_digit(img28):
    # img28: 28x28 uint8, digit white on black
    img28 = img28.astype(np.float32) / 255.0
    img28 = img28[None, None, :, :]  # [1,1,28,28]
    return img28

def main():
    onnx_path = "mnist_cnn.onnx"
    img_path = "../samples/mnist_tests/test1_mnist.png"

    # load image
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print("Failed to load", img_path)
        return

    h, w = img.shape
    print("MNIST row image shape:", img.shape)

    # assume 5 digits horizontally concatenated: 28 x (5*28)
    num_digits = 5
    digit_width = w // num_digits

    session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])

    preds = []
    for i in range(num_digits):
        x0 = i * digit_width
        x1 = x0 + digit_width
        crop = img[:, x0:x1]

        inp = preprocess_digit(crop)
        outputs = session.run(["logits"], {"input": inp})[0]
        pred = int(outputs.argmax(axis=1)[0])
        preds.append(pred)

    print("ONNX predictions on test1_mnist.png:", preds)

if __name__ == "__main__":
    main()
