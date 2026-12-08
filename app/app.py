import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import os

# --- Configuration de la page ---
st.set_page_config(page_title="Classification de Paysages", page_icon="🏞️", layout="wide")

# --- CSS personnalisé ---
st.markdown("""
<style>
    .stApp { background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%); color: #f8fafc; }
    h1, h2, h3 { color: #38bdf8 !important; }
    .glass-card {
        background: rgba(30, 41, 59, 0.7);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 15px;
        padding: 20px;
        backdrop-filter: blur(10px);
        margin-bottom: 20px;
    }
</style>
""", unsafe_allow_html=True)

# --- Chargement du modèle ---
@st.cache_resource
def load_model():
    model = models.resnet18(weights=None)
    num_features = model.fc.in_features
    model.fc = nn.Linear(num_features, 6)
    
    # Recherche robuste du fichier modèle
    # On cherche dans le dossier actuel, puis dans le dossier parent (racine)
    possible_paths = [
        "resnet18_intel.pth",
        os.path.join(os.path.dirname(__file__), "resnet18_intel.pth"),
        os.path.join(os.path.dirname(__file__), "..", "resnet18_intel.pth"),
        "/mount/src/projet-c4-paysages/app/resnet18_intel.pth",
        "/mount/src/projet-c4-paysages/resnet18_intel.pth"
    ]
    
    model_path = None
    for path in possible_paths:
        if os.path.exists(path):
            model_path = path
            break
    
    if model_path is None:
        st.error(f"Modèle introuvable. Chemins testés : {possible_paths}")
        st.stop()
    
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model.eval()
    return model

model = load_model()

# --- Transformations ---
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# --- Classes ---
classes = ['buildings', 'forest', 'glacier', 'mountain', 'sea', 'street']
classes_fr = ['Bâtiments', 'Forêt', 'Glacier', 'Montagne', 'Mer', 'Rue']

# --- Interface ---
st.title("🏞️ Classification de Paysages")
st.markdown("### Projet C4 - Master 2 TALN")
st.markdown("**GANAME Issaka & BAMBARA Cheick** - Dr Souleymane TIEMTORE")
st.markdown("---")

st.markdown("""
<div class="glass-card">
    <h3>📤 Déposez une image de paysage</h3>
    <p>Le modèle reconnaîtra automatiquement le type de paysage (bâtiments, forêt, glacier, montagne, mer, rue).</p>
</div>
""", unsafe_allow_html=True)

uploaded_file = st.file_uploader("Choisir une image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.image(image, caption='Image téléchargée', use_container_width=True)
    
    with col2:
        # Prédiction
        img_tensor = transform(image).unsqueeze(0)
        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            predicted_class = torch.argmax(probabilities).item()
            confidence = probabilities[predicted_class].item() * 100
        
        st.markdown(f"""
        <div class="glass-card" style="text-align: center;">
            <h3>🎯 Prédiction</h3>
            <div style="font-size: 3rem; font-weight: bold; color: #38bdf8;">{classes_fr[predicted_class]}</div>
            <div style="font-size: 1.5rem; color: #94a3b8;">Confiance : {confidence:.2f}%</div>
        </div>
        """, unsafe_allow_html=True)
        
        # Top 3 des prédictions
        st.markdown("#### Top 3 des prédictions")
        top3_probs, top3_indices = torch.topk(probabilities, 3)
        for i in range(3):
            idx = top3_indices[i].item()
            prob = top3_probs[i].item() * 100
            st.progress(prob / 100, text=f"{classes_fr[idx]} : {prob:.2f}%")