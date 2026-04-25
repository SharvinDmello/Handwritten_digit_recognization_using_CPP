import os
import numpy as np
from torchvision import datasets, transforms
from PIL import Image
import random

SAVE_DIR = "../samples/mnist_tests"
os.makedirs(SAVE_DIR, exist_ok=True)

# Load test MNIST
transform = transforms.ToTensor()
test_ds = datasets.MNIST(
    root="./data",
    train=False,
    download=True,
    transform=transform
)

def make_image(sequence, idx):
    digits = []
    for lab in sequence:
        # randomly find an example matching the label
        candidates = [i for i in range(len(test_ds)) if test_ds[i][1] == lab]
        choice = random.choice(candidates)
        img, _ = test_ds[choice]
        arr = (img.squeeze(0).numpy() * 255).astype(np.uint8)
        digits.append(arr)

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
