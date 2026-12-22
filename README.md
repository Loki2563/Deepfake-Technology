# Deepfake-Technology
Deepfake Technology – AI-based face manipulation, detection, applications, challenges and research.
"""
Simple deepfake detector (for learning).

Folders:  data/real/*.mp4   data/fake/*.mp4
Install:  pip install torch torchvision opencv-python pillow
Train:    python deepfake_detector.py train data
Test:     python deepfake_detector.py predict video.mp4
"""
import random
import sys
from pathlib import Path

import cv2
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models, transforms

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_FILE = "detector.pt"
FACE_FINDER = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
PREPARE = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def get_faces(video_path, count=16):
    """Take evenly spaced frames and crop the largest face in each."""
    video = cv2.VideoCapture(str(video_path))
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    faces = []
    for i in range(count):
        video.set(cv2.CAP_PROP_POS_FRAMES, i * total // count)
        ok, frame = video.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found = FACE_FINDER.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
        if len(found) == 0:
            continue
        x, y, w, h = max(found, key=lambda f: f[2] * f[3])
        face = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2RGB)
        faces.append(PREPARE(Image.fromarray(face)))
    video.release()
    return faces


def build_model(pretrained):
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    return model.to(DEVICE)


def load_data(videos):
    images, labels = [], []
    for path, label in videos:
        for face in get_faces(path):
            images.append(face)
            labels.append(float(label))
    if not images:
        sys.exit("No faces found. Check your videos.")
    return TensorDataset(torch.stack(images), torch.tensor(labels))


def train(folder, epochs=5):
    train_set, test_set = [], []
    for name, label in (("real", 0), ("fake", 1)):
        videos = sorted(Path(folder, name).glob("*.mp4"))
        if len(videos) < 5:
            sys.exit(f"Put at least 5 videos in {folder}/{name}")
        random.Random(42).shuffle(videos)
        cut = int(0.8 * len(videos))  # split by video, not by frame
        train_set += [(v, label) for v in videos[:cut]]
        test_set += [(v, label) for v in videos[cut:]]

    loader = DataLoader(load_data(train_set), batch_size=16, shuffle=True)
    test_loader = DataLoader(load_data(test_set), batch_size=16)
    model = build_model(pretrained=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(epochs):
        model.train()
        for x, y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x.to(DEVICE)).squeeze(1), y.to(DEVICE))
            loss.backward()
            optimizer.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in test_loader:
                guess = (model(x.to(DEVICE)).squeeze(1) > 0).float().cpu()
                correct += (guess == y).sum().item()
                total += len(y)
        print(f"Epoch {epoch + 1}: test accuracy {correct / total:.1%}")

    torch.save(model.state_dict(), MODEL_FILE)


def predict(video_path):
    faces = get_faces(video_path)
    if not faces:
        sys.exit("No face found.")
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(MODEL_FILE, map_location=DEVICE))
    model.eval()
    with torch.no_grad():
        score = torch.sigmoid(model(torch.stack(faces).to(DEVICE))).mean().item()
    print(f"Fake score: {score:.2f} ->", "FAKE" if score > 0.5 else "REAL")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("train", "predict"):
        sys.exit(__doc__)
    {"train": train, "predict": predict}[sys.argv[1]](sys.argv[2])"""
Simple deepfake detector (for learning).

Folders:  data/real/*.mp4   data/fake/*.mp4
Install:  pip install torch torchvision opencv-python pillow
Train:    python deepfake_detector.py train data
Test:     python deepfake_detector.py predict video.mp4
"""
import random
import sys
from pathlib import Path

import cv2
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models, transforms

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_FILE = "detector.pt"
FACE_FINDER = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
PREPARE = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def get_faces(video_path, count=16):
    """Take evenly spaced frames and crop the largest face in each."""
    video = cv2.VideoCapture(str(video_path))
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    faces = []
    for i in range(count):
        video.set(cv2.CAP_PROP_POS_FRAMES, i * total // count)
        ok, frame = video.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found = FACE_FINDER.detectMultiScale(gray, 1.1, 5, minSize=(60, 60))
        if len(found) == 0:
            continue
        x, y, w, h = max(found, key=lambda f: f[2] * f[3])
        face = cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2RGB)
        faces.append(PREPARE(Image.fromarray(face)))
    video.release()
    return faces


def build_model(pretrained):
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, 1)
    return model.to(DEVICE)


def load_data(videos):
    images, labels = [], []
    for path, label in videos:
        for face in get_faces(path):
            images.append(face)
            labels.append(float(label))
    if not images:
        sys.exit("No faces found. Check your videos.")
    return TensorDataset(torch.stack(images), torch.tensor(labels))


def train(folder, epochs=5):
    train_set, test_set = [], []
    for name, label in (("real", 0), ("fake", 1)):
        videos = sorted(Path(folder, name).glob("*.mp4"))
        if len(videos) < 5:
            sys.exit(f"Put at least 5 videos in {folder}/{name}")
        random.Random(42).shuffle(videos)
        cut = int(0.8 * len(videos))  # split by video, not by frame
        train_set += [(v, label) for v in videos[:cut]]
        test_set += [(v, label) for v in videos[cut:]]

    loader = DataLoader(load_data(train_set), batch_size=16, shuffle=True)
    test_loader = DataLoader(load_data(test_set), batch_size=16)
    model = build_model(pretrained=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(epochs):
        model.train()
        for x, y in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x.to(DEVICE)).squeeze(1), y.to(DEVICE))
            loss.backward()
            optimizer.step()

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for x, y in test_loader:
                guess = (model(x.to(DEVICE)).squeeze(1) > 0).float().cpu()
                correct += (guess == y).sum().item()
                total += len(y)
        print(f"Epoch {epoch + 1}: test accuracy {correct / total:.1%}")

    torch.save(model.state_dict(), MODEL_FILE)


def predict(video_path):
    faces = get_faces(video_path)
    if not faces:
        sys.exit("No face found.")
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(MODEL_FILE, map_location=DEVICE))
    model.eval()
    with torch.no_grad():
        score = torch.sigmoid(model(torch.stack(faces).to(DEVICE))).mean().item()
    print(f"Fake score: {score:.2f} ->", "FAKE" if score > 0.5 else "REAL")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("train", "predict"):
        sys.exit(__doc__)
    {"train": train, "predict": predict}[sys.argv[1]](sys.argv[2])
