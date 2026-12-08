import os
import shutil
from pathlib import Path
import json

# --- Configuration ---
BASE_DIR = Path("C:/Users/issak/Downloads/ProjCnn")
PROJECT_NAME = "projet-c4-paysages"
PROJECT_DIR = BASE_DIR / PROJECT_NAME

print("🚀 Création de la structure du projet...")

# --- 1. Création des dossiers ---
dossiers = [
    PROJECT_DIR,
    PROJECT_DIR / "notebooks",
    PROJECT_DIR / "src",
    PROJECT_DIR / "app",
    PROJECT_DIR / "rapport",
    PROJECT_DIR / "data",
]

for dossier in dossiers:
    dossier.mkdir(parents=True, exist_ok=True)
    print(f"  ✅ Dossier créé : {dossier}")

# --- 2. Création du README.md ---
readme_content = """# Projet C4 - Classification de Paysages (Intel Image Classification)

## Description
Ce projet classifie automatiquement des images de paysages en 6 catégories :
- Buildings (Bâtiments)
- Forest (Forêt)
- Glacier
- Mountain (Montagne)
- Sea (Mer)
- Street (Rue)

## Résultats
- **CNN de base** : 67.44% de précision
- **ResNet18 (Transfer Learning)** : **90.84%** de précision

## Application déployée
[Lien de l'application Streamlit](à compléter)

## Installation
```bash
pip install -r requirements.txt