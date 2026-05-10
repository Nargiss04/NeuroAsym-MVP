import os
import urllib.request

MODEL_URL = "https://huggingface.co/Nargismail/neuroasym-resnet18/resolve/main/neuroasym_resnet18.pth"
MODEL_PATH = "neuroasym_resnet18.pth"

if not os.path.exists(MODEL_PATH):
    urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)

import streamlit as st
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2

st.set_page_config(page_title="NeuroAsym MVP", layout="wide")

device = "cuda" if torch.cuda.is_available() else "cpu"

@st.cache_resource
def load_model():
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model.load_state_dict(torch.load("neuroasym_resnet18.pth", map_location=device))
    model.to(device)
    model.eval()
    return model

model = load_model()

transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=3),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
])

classes = ["Demented", "Normal"]

def create_asymmetry_map(image):
    img = np.array(image.convert("L"))
    img = cv2.resize(img, (224, 224))

    left = img[:, :112]
    right = img[:, 112:]
    right_flipped = cv2.flip(right, 1)

    asym = cv2.absdiff(left, right_flipped)
    asym_full = np.concatenate([asym, cv2.flip(asym, 1)], axis=1)
    return asym_full

st.title("🧠 NeuroAsym MVP")
st.write("Interpretable AI prototype for early detection of neurodegenerative diseases.")

uploaded_file = st.file_uploader(
    "Upload a brain MRI image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    image = Image.open(uploaded_file)

    tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(tensor)
        probs = torch.softmax(output, dim=1)
        confidence, pred = torch.max(probs, 1)

    label = classes[pred.item()]
    confidence = confidence.item()

    asym_map = create_asymmetry_map(image)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original MRI")
        st.image(image, use_container_width=True)

    with col2:
        st.subheader("Hemispheric Asymmetry Map")
        st.image(asym_map, clamp=True, use_container_width=True)

    st.subheader("Prediction Result")
    st.metric("Prediction", label)
    st.metric("Confidence", f"{confidence:.4f}")

    st.info("This is a research prototype and not a clinical diagnostic tool.")

