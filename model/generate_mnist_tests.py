import os
import numpy as np
from torchvision import datasets
from PIL import Image
import random

SAVE_DIR = "../samples/mnist_tests"
os.makedirs(SAVE_DIR, exist_ok=True)

# Load test MNIST
test_ds = datasets.MNIST(
    root="./data",
    train=False,
    download=True
)

def make_image(sequence, idx):
    digits = []
    for lab in sequence:
        # randomly find an example matching the label
        candidates = (test_ds.targets == lab).nonzero().flatten().tolist()
        digits.append(test_ds.data[random.choice(candidates)].numpy())

    row = np.concatenate(digits, axis=1)
    img = Image.fromarray(row, mode="L")
    img.save(f"{SAVE_DIR}/{''.join(map(str, sequence))}_{idx}.png")

def generate_tests(num_images=10, length=5):
    for i in range(num_images):
        seq = [random.randint(0, 9) for _ in range(length)]
        make_image(seq, i)
        print(f"Saved {''.join(map(str, seq))}_{i}.png")

if __name__ == "__main__":
    generate_tests(num_images=15, length=5)
