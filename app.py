import streamlit as st
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights
from PIL import Image

# =========================
# 1. CONFIG
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

classes = [
    'Blight',
    'Common_Rust',
    'Gray_Leaf_Spot',
    'Healthy'
]

# =========================
# 2. MODEL
# =========================
@st.cache_resource
def load_model():
    weights = ResNet50_Weights.DEFAULT
    model = resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(
        torch.load("maizediseasemodel_final.pth", map_location=device)
    )
    model.to(device)
    model.eval()
    return model

model = load_model()

# =========================
# 3. TRANSFORM
# =========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# =========================
# 4. DISEASE INFO
# =========================
disease_info = {
    "Blight": {
        "description": "Blight causes large, irregularly shaped lesions on leaves that can lead to significant yield loss.",
        "treatment": "Apply fungicides (mancozeb or metalaxyl), remove infected plant debris, and ensure good drainage.",
        "emoji": "🟫"
    },
    "Common_Rust": {
        "description": "Common rust appears as small, circular to elongated brown pustules on both leaf surfaces.",
        "treatment": "Use resistant varieties, apply fungicides early, and avoid overhead irrigation.",
        "emoji": "🟠"
    },
    "Gray_Leaf_Spot": {
        "description": "Gray leaf spot produces rectangular, grayish lesions that run parallel to leaf veins.",
        "treatment": "Rotate crops, use resistant hybrids, and apply fungicides when disease pressure is high.",
        "emoji": "⬜"
    },
    "Healthy": {
        "description": "The plant appears healthy with no visible signs of disease.",
        "treatment": "Maintain good agricultural practices — proper irrigation, fertilization, and pest monitoring.",
        "emoji": "✅"
    }
}

# =========================
# 5. UI
# =========================
st.set_page_config(
    page_title="Maize Disease Classifier",
    page_icon="🌽",
    layout="centered"
)

st.title("🌽 Maize Disease Classifier")
st.write("Upload a maize leaf image to identify the disease and get treatment advice.")

uploaded_file = st.file_uploader(
    "Choose an image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", use_column_width=True)

    with st.spinner("Analyzing the image..."):
        img_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = torch.softmax(outputs, dim=1)[0]
            confidence, predicted_idx = torch.max(probabilities, 0)

    predicted_class = classes[predicted_idx.item()]
    confidence_pct = confidence.item() * 100
    info = disease_info[predicted_class]

    st.markdown("---")
    st.subheader(f"{info['emoji']} Prediction: **{predicted_class.replace('_', ' ')}**")
    st.progress(confidence.item())
    st.caption(f"Confidence: {confidence_pct:.1f}%")

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**📋 Description**")
        st.info(info["description"])

    with col2:
        st.markdown("**💊 Recommended Action**")
        st.success(info["treatment"])

    st.markdown("---")
    st.subheader("📊 All Class Probabilities")
    for i, cls in enumerate(classes):
        prob = probabilities[i].item()
        st.write(f"**{cls.replace('_', ' ')}**: {prob * 100:.1f}%")
        st.progress(prob)
