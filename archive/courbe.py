import matplotlib.pyplot as plt

# Vos données d'entraînement (extraites de vos logs)
epochs = [1, 2, 3, 4, 5]
val_acc = [90.20, 89.92, 90.84, 90.77, 89.60]

# Création du graphique
plt.figure(figsize=(8, 5))
plt.plot(epochs, val_acc, marker='o', color='b', linewidth=2, markersize=8, label='Validation Accuracy')

# Mise en forme
plt.title("Courbe d'apprentissage - ResNet18 (Accuracy)", fontsize=14)
plt.xlabel("Époques", fontsize=12)
plt.ylabel("Précision (%)", fontsize=12)
plt.xticks(epochs)
plt.grid(True, linestyle='--', alpha=0.7)
plt.axhline(y=90, color='r', linestyle='--', label='Objectif (90%)')
plt.legend()

# Sauvegarde de l'image
plt.savefig("courbe_apprentissage.png", dpi=150)
plt.close() # Évite les bugs d'affichage
print("✅ Courbe sauvegardée dans 'courbe_apprentissage.png'")