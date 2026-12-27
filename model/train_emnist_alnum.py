import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.datasets import EMNIST
import onnx

class EMNISTCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, 1, 1)
        self.conv2 = nn.Conv2d(32, 64, 3, 1, 1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(64 * 14 * 14, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x

# EMNIST images are stored transposed. This is a named function, not a lambda, so
# DataLoader workers can pickle it on Windows and macOS.
def fix_orientation(img):
    return transforms.functional.hflip(transforms.functional.rotate(img, -90))

def get_emnist_loaders(batch_size=128):
    transform = transforms.Compose([
        fix_orientation,
        transforms.ToTensor(),
    ])

    train_ds = EMNIST(
        root="./data_emnist",
        split="balanced",
        train=True,
        download=True,
        transform=transform
    )

    test_ds = EMNIST(
        root="./data_emnist",
        split="balanced",
        train=False,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=2)

    # Save class mapping for C++ inference
    classes = train_ds.classes
    os.makedirs(".", exist_ok=True)
    with open("emnist_alnum_classes.txt", "w") as f:
        for c in classes:
            f.write(str(c) + "\n")
    print("Saved EMNIST class mapping to emnist_alnum_classes.txt")
    print("Number of classes:", len(classes))

    return train_loader, test_loader, len(classes)

def train(model, device, train_loader, epochs=5, lr=1e-3):
    criterion = nn.CrossEntropyLoss()
    optimiz = optim.Adam(model.parameters(), lr=lr)

    model.to(device)
    model.train()

    for epoch in range(1, epochs + 1):
        run_loss = 0.0
        for i, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)
            optimiz.zero_grad()
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimiz.step()
            run_loss += loss.item()

            if (i + 1) % 100 == 0:
                print(f"Epoch [{epoch}/{epochs}] Step [{i+1}/{len(train_loader)}] "
                      f"Loss: {run_loss / 100:.4f}")
                run_loss = 0.0

def evaluate(model, device, test_loader):
    model.to(device)
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            preds = out.argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    acc = correct / total
    print(f"EMNIST Balanced test accuracy: {acc * 100:.2f}%")
    return acc

def export_onnx(model, device, path="emnist_alnum.onnx"):
    model.eval()
    dummy = torch.randn(1, 1, 28, 28, device=device)
    torch.onnx.export(
        model,
        dummy,
        path,
        input_names=["input"],
        output_names=["logits"],
        opset_version=18,
        dynamic_axes=None,
        do_constant_folding=True,
    )
    print("Exported EMNIST ONNX to", path)
    onnx_model = onnx.load(path)
    onnx.checker.check_model(onnx_model)
    print("ONNX model check passed.")

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    train_loader, test_loader, num_classes = get_emnist_loaders(batch_size=128)
    model = EMNISTCNN(num_classes=num_classes)

    train(model, device, train_loader, epochs=5, lr=1e-3)
    evaluate(model, device, test_loader)

    export_onnx(model, device, path="emnist_alnum.onnx")

if __name__ == "__main__":
    main()
