import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
from pathlib import Path
import time

# --- PARAMÈTRES ---
IMAGE_SIZE = 224
NUM_EPOCHS = 5
BATCH_SIZE = 16
LEARNING_RATE = 0.001

device = torch.device("cpu")
print(f"Mode : {device} (Transfer Learning - ResNet18)")
print("⚠️ Cela peut prendre 1h30 à 2h30 sur CPU. Ne fermez pas le terminal !")

# --- 1. Transformations pour ResNet18 (224x224 + normalisation ImageNet) ---
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

data_dir = Path(".")

if not (data_dir / "seg_train").exists():
    print(f"ERREUR : Le dossier seg_train n'existe pas.")
    exit()

# --- 2. Chargement des données ---
full_train_dataset = datasets.ImageFolder(root=data_dir / "seg_train", transform=transform)
test_dataset = datasets.ImageFolder(root=data_dir / "seg_test", transform=transform)

train_size = int(0.8 * len(full_train_dataset))
val_size = len(full_train_dataset) - train_size
train_dataset, val_dataset = random_split(full_train_dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"Classes : {test_dataset.classes}")
print(f"Train : {len(train_dataset)}, Val : {len(val_dataset)}")

# --- 3. Charger ResNet18 pré-entraîné ---
print("Chargement de ResNet18 pré-entraîné...")
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

# Geler tous les paramètres (on ne ré-entraîne pas les couches de convolution)
for param in model.parameters():
    param.requires_grad = False

# Remplacer la couche finale (fc) pour nos 6 classes
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 6)

model = model.to(device)

# --- 4. Optimiseur (uniquement pour la nouvelle couche) ---
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE)

# --- 5. Entraînement ---
def train_model(model, train_loader, val_loader, criterion, optimizer, epochs):
    train_losses, val_losses, val_accuracies = [], [], []
    best_acc = 0.0
    
    for epoch in range(epochs):
        start_time = time.time()
        model.train()
        running_loss = 0.0
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
            
            if (i+1) % 100 == 0:
                print(f"  Batch {i+1}/{len(train_loader)} - Loss: {loss.item():.4f}")
        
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
        
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), "resnet18_intel.pth")
            print(f"  ⭐ Nouveau meilleur modèle sauvegardé ({val_acc:.2f}%)")
        
        elapsed = time.time() - start_time
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}% | Temps: {elapsed:.1f}s")
    
    print(f"\nMeilleure précision : {best_acc:.2f}%")
    return train_losses, val_losses, val_accuracies

print(f"\n--- Transfer Learning avec ResNet18 ---")
train_losses, val_losses, val_accs = train_model(model, train_loader, val_loader, criterion, optimizer, NUM_EPOCHS)

print("\nEntraînement terminé ! Le modèle est sauvegardé dans 'resnet18_intel.pth'")