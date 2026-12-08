import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np

# --- PARAMÈTRES ---
IMAGE_SIZE = 224
BATCH_SIZE = 16
DATA_DIR = Path(".")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Mode : {device}")

# --- CHARGEMENT DES DONNÉES ---
transform_test = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

test_dataset = datasets.ImageFolder(root=DATA_DIR / "seg_test", transform=transform_test)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

print(f"Classes : {test_dataset.classes}")

# --- CHARGEMENT DU MODÈLE ---
model = models.resnet18(weights=None)
num_features = model.fc.in_features
model.fc = nn.Linear(num_features, 6)
model.load_state_dict(torch.load("resnet18_intel.pth", map_location=device))
model = model.to(device)
model.eval()

print("Modèle chargé !")

# --- ÉVALUATION ---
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

test_acc = 100 * np.mean(np.array(all_preds) == np.array(all_labels))
print(f"Précision sur le jeu de test : {test_acc:.2f}%")

# --- MATRICE DE CONFUSION ---
cm = confusion_matrix(all_labels, all_preds)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=test_dataset.classes, 
            yticklabels=test_dataset.classes)
plt.xlabel('Prédit')
plt.ylabel('Réel')
plt.title(f'Matrice de confusion - ResNet18 (Accuracy: {test_acc:.2f}%)')
plt.tight_layout()
plt.savefig("matrice_confusion.png", dpi=150)
plt.close() # <-- Ferme le graphique proprement
print("✅ Matrice de confusion sauvegardée !")

# --- EXEMPLES D'ERREURS ---
errors = []
for i in range(len(all_preds)):
    if all_preds[i] != all_labels[i]:
        errors.append(i)
        if len(errors) == 5:
            break

fig, axes = plt.subplots(1, 5, figsize=(15, 4))
fig.suptitle("Exemples d'images mal classées")

for idx, ax in zip(errors, axes):
    img_tensor, _ = test_dataset[idx]
    img = img_tensor.permute(1, 2, 0).numpy()
    img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
    img = np.clip(img, 0, 1)
    
    real_class = test_dataset.classes[all_labels[idx]]
    pred_class = test_dataset.classes[all_preds[idx]]
    
    ax.imshow(img)
    ax.set_title(f"Réel : {real_class}\nPrédit : {pred_class}")
    ax.axis('off')

plt.tight_layout()
plt.savefig("exemples_erreurs.png", dpi=150)
plt.close() # <-- Ferme le graphique proprement
print("✅ Exemples d'erreurs sauvegardés !")

print("\n--- TERMINÉ ! Les images sont prêtes. ---")