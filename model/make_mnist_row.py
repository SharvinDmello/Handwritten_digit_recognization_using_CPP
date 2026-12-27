import os
import numpy as np
from torchvision import datasets, transforms
from PIL import Image

def main():
    os.makedirs("../samples/mnist_tests", exist_ok=True)

    transform = transforms.ToTensor()
    test_ds = datasets.MNIST(
        root="./data",
        train=False,
        download=True,
        transform=transform
    )

    indices = [0, 1, 2, 3, 4]
    digits = []
    labels = []
    for idx in indices:
        x, y = test_ds[idx]
        arr = (x.squeeze(0).numpy() * 255).astype(np.uint8)
        digits.append(arr)
        labels.append(int(y))

    row = np.concatenate(digits, axis=1)

    img = Image.fromarray(row, mode="L")
    out_path = "../samples/mnist_tests/test1_mnist.png"
    img.save(out_path)

    print("Saved:", out_path)
    print("Labels (ground truth):", labels)

if __name__ == "__main__":
    main()
