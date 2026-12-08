import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms, models
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np
import time

# --- PARAMÈTRES ---
IMAGE_SIZE = 224
NUM_EPOCHS = 5
BATCH_SIZE = 16
LEARNING_RATE = 0.001
DATA_DIR = Path(".") # Le script est exécuté depuis le dossier 'archive'

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Mode : {device}")

# --- 1. PRÉPARATION DES DONNÉES ---
# Transformations : Entraînement (avec augmentation) + Test (sans)
transform_train = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

transform_test = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

if not (DATA_DIR / "seg_train").exists():
    print(f"ERREUR : Le dossier seg_train n'existe pas dans {DATA_DIR.absolute()}")
    exit()

# On charge le dataset avec les transformations d'entraînement
full_train_dataset = datasets.ImageFolder(root=DATA_DIR / "seg_train", transform=transform_train)
# Le dataset de test utilise les transformations de test (sans augmentation)
test_dataset = datasets.ImageFolder(root=DATA_DIR / "seg_test", transform=transform_test)

# Division Train / Validation (80% / 20%)
train_size = int(0.8 * len(full_train_dataset))
val_size = len(full_train_dataset) - train_size
train_dataset, val_dataset = random_split(full_train_dataset, [train_size, val_size])

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"Classes : {test_dataset.classes}")
print(f"Train : {len(train_dataset)}, Val : {len(val_dataset)}, Test : {len(test_dataset)}")

# --- 2. MODÈLE RESNET18 (TRANSFER LEARNING) ---
print("Chargement de ResNet18...")
model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

# Geler les couches de convolution
for param in model.parameters():
    param.requires_grad = False

# Remplacer la couche finale (6 classes)
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 6)
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.fc.parameters(), lr=LEARNING_RATE)

# --- 3. ENTRAÎNEMENT ---
def train_model(model, train_loader, val_loader, criterion, optimizer, epochs):
    train_losses, val_losses, val_accuracies = [], [], []
    best_acc = 0.0
    
    for epoch in range(epochs):
        start_time = time.time()
        
        # Entraînement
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
        
        # Validation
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

print(f"\n--- Entraînement ({NUM_EPOCHS} époques) ---")
train_losses, val_losses, val_accs = train_model(model, train_loader, val_loader, criterion, optimizer, NUM_EPOCHS)

# --- 4. ÉVALUATION FINALE & ANALYSE DES ERREURS ---
print("\n--- Évaluation sur le jeu de test ---")

# Charger le meilleur modèle
model.load_state_dict(torch.load("resnet18_intel.pth", map_location=device))
model.eval()

all_preds = []
all_labels = []
all_probs = []

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        probs = torch.nn.functional.softmax(outputs, dim=1)
        _, predicted = torch.max(outputs, 1)
        
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

# Calcul de l'accuracy finale
test_acc = 100 * np.mean(np.array(all_preds) == np.array(all_labels))
print(f"Précision sur le jeu de test : {test_acc:.2f}%")

# --- 5. MATRICE DE CONFUSION ---
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=test_dataset.classes, 
            yticklabels=test_dataset.classes)
plt.xlabel('Prédit', fontsize=12)
plt.ylabel('Réel', fontsize=12)
plt.title(f'Matrice de confusion - ResNet18 (Accuracy: {test_acc:.2f}%)', fontsize=14)
plt.tight_layout()
plt.savefig("matrice_confusion.png", dpi=150)
print("✅ Matrice de confusion sauvegardée dans 'matrice_confusion.png'")
plt.show()

# --- 6. EXEMPLES D'ERREURS ---
# On cherche 5 images mal classées
errors = []
for i in range(len(all_preds)):
    if all_preds[i] != all_labels[i]:
        errors.append(i)
        if len(errors) == 5:
            break

fig, axes = plt.subplots(1, 5, figsize=(15, 4))
fig.suptitle("Exemples d'images mal classées", fontsize=16)

for idx, ax in zip(errors, axes):
    # Récupérer l'image originale (sans normalisation pour l'affichage)
    img_tensor, _ = test_dataset[idx]
    img = img_tensor.permute(1, 2, 0).numpy()
    # Dénormalisation
    img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
    img = np.clip(img, 0, 1)
    
    real_class = test_dataset.classes[all_labels[idx]]
    pred_class = test_dataset.classes[all_preds[idx]]
    confidence = all_probs[idx][all_preds[idx]] * 100
    
    ax.imshow(img)
    ax.set_title(f"Réel : {real_class}\nPrédit : {pred_class}\n({confidence:.1f}%)", fontsize=10)
    ax.axis('off')

plt.tight_layout()
plt.savefig("exemples_erreurs.png", dpi=150)
print("✅ Exemples d'erreurs sauvegardés dans 'exemples_erreurs.png'")
plt.show()

print("\n--- Terminé ! ---")
print("Les images 'matrice_confusion.png' et 'exemples_erreurs.png' sont prêtes pour le rapport.")