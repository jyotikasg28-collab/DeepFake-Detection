import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import timm

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", DEVICE)

# -----------------------------
# CONFIG
# -----------------------------
DATA_DIR = "ai_dataset"   # <-- change if different
BATCH_SIZE = 16
NUM_EPOCHS = 10
LR = 1e-4
MODEL_OUT = "ai_detector_effnet.pth"

# -----------------------------
# DATA TRANSFORMS
# -----------------------------
train_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(5),
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# -----------------------------
# DATASETS & DATALOADERS
# -----------------------------
train_dir = os.path.join(DATA_DIR, "train")
val_dir = os.path.join(DATA_DIR, "val")

train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
val_ds = datasets.ImageFolder(val_dir, transform=val_tf)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

class_names = train_ds.classes
print("Classes:", class_names)  # should be ['ai', 'real'] or ['real', 'ai']

# We will assume:
#   class 0 -> REAL
#   class 1 -> AI
# (This depends on folder name sorting: ai, real → 0=ai,1=real. Check print above.)


# -----------------------------
# MODEL: EfficientNet-B0 backbone
# -----------------------------
model = timm.create_model("efficientnet_b0", pretrained=True)
in_features = model.classifier.in_features
model.classifier = nn.Linear(in_features, 2)  # binary: real vs ai
model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LR)


def run_epoch(loader, train=True):
    if train:
        model.train()
    else:
        model.eval()

    epoch_loss = 0.0
    correct = 0
    total = 0

    for images, labels in loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        if train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(train):
            outputs = model(images)
            loss = criterion(outputs, labels)

            if train:
                loss.backward()
                optimizer.step()

        epoch_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    return epoch_loss / total, correct / total


best_val_acc = 0.0

for epoch in range(1, NUM_EPOCHS + 1):
    train_loss, train_acc = run_epoch(train_loader, train=True)
    val_loss, val_acc = run_epoch(val_loader, train=False)

    print(f"Epoch {epoch}/{NUM_EPOCHS} "
          f"| Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} "
          f"| Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}")

    # Save best model
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), MODEL_OUT)
        print(f"✅ Saved best model to {MODEL_OUT} (val_acc={val_acc:.4f})")

print("Training finished. Best val acc:", best_val_acc)
print(f"Final model weights saved as: {MODEL_OUT}")
