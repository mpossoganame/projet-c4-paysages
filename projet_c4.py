import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, Subset
from torchvision import datasets, transforms
from pathlib import Path
import random

# --- 1. Configuration ---
device = torch.device("cpu")
print(f"Mode : {device} (entraînement rapide)")

# --- 2. Transformations ultra-légères (64x64) ---
transform_fast = transforms.Compose([
    transforms.Resize((64, 64)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# --- 3. Chargement des données ---
data_dir = Path(".")

if not (data_dir / "seg_train").exists():
    print(f"ERREUR : Le dossier seg_train n'existe pas dans {data_dir.absolute()}")
    exit()

full_train_dataset = datasets.ImageFolder(root=data_dir / "seg_train", transform=transform_fast)
test_dataset = datasets.ImageFolder(root=data_dir / "seg_test", transform=transform_fast)

# --- 4. RÉDUCTION À 20% DES DONNÉES ---
indices = list(range(len(full_train_dataset)))
random.shuffle(indices)
subset_indices = indices[:int(0.2 * len(full_train_dataset))]
full_train_dataset = Subset(full_train_dataset, subset_indices)
print(f"Dataset réduit à {len(full_train_dataset)} images (20%).")

# --- 5. Division 80/20 pour la validation ---
train_size = int(0.8 * len(full_train_dataset))
val_size = len(full_train_dataset) - train_size
train_dataset, val_dataset = random_split(full_train_dataset, [train_size, val_size])

# --- 6. DataLoaders ---
batch_size = 32
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

print(f"Classes : {test_dataset.classes}")
print(f"Train : {len(train_dataset)}, Val : {len(val_dataset)}")

# --- 7. Le CNN ultra-simplifié (2 blocs) ---
class FastCNN(nn.Module):
    def __init__(self, num_classes=6):
        super(FastCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 16 * 16, 128),
            nn.ReLU(),
            nn.Linear(128, num_classes)
        )
    def forward(self, x):
        return self.classifier(self.features(x))

model = FastCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# --- 8. Fonction d'entraînement ---
def train_model(model, train_loader, val_loader, criterion, optimizer, epochs=2):
    train_losses, val_losses, val_accuracies = [], [], []
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        train_loss = running_loss / len(train_loader)
        train_losses.append(train_loss)
        
        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                val_loss += criterion(outputs, labels).item()
                _, predicted = torch.max(outputs, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        val_loss /= len(val_loader)
        val_acc = 100 * correct / total
        val_losses.append(val_loss)
        val_accuracies.append(val_acc)
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")
    return train_losses, val_losses, val_accuracies

# --- 9. Lancer l'entraînement ---
print("\n--- Entraînement rapide du CNN (2 époques) ---")
print("Cela devrait prendre moins de 5 minutes.")
train_losses, val_losses, val_accs = train_model(model, train_loader, val_loader, criterion, optimizer, epochs=2)

print("\nEntraînement terminé !")