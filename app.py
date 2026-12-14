from keras.applications.efficientnet_v2 import (
    preprocess_input as effnet_preprocess,
)
from keras.applications.resnet50 import preprocess_input as resnet_preprocess
from keras.applications.vgg16 import preprocess_input as vgg16_preprocess
import numpy as np
from PIL import Image
import streamlit as st
import tensorflow as tf

st.set_page_config(page_title="Cats vs. Dogs Classifier", layout="centered")
st.title("Cats vs. Dogs Classifier (.h5 Models)")

# Update paths to match your saved .h5 files
MODEL_CONFIGS = {
    "Custom CNN": {
        "path": "custom_cnn.h5",
        "img_size": (256, 256),
        "preprocess": lambda x: x / 255.0,
    },
    "VGG16": {
        "path": "vgg16_model.h5",
        "img_size": (224, 224),
        "preprocess": vgg16_preprocess,
    },
    "ResNet50": {
        "path": "resnet50_model.h5",
        "img_size": (224, 224),
        "preprocess": resnet_preprocess,
    },
    "EfficientNetV2B0": {
        "path": "efficientnetv2b0_model.h5",
        "img_size": (224, 224),
        "preprocess": effnet_preprocess,
    },
}


@st.cache_resource
def load_h5_model(path: str):
  # compile=False avoids custom/metric deserialization issues during inference
  return tf.keras.models.load_model(path, compile=False)


selected_model_name = st.selectbox("Choose a model", list(MODEL_CONFIGS.keys()))
uploaded_file = st.file_uploader(
    "Upload a cat or dog image", type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
  cfg = MODEL_CONFIGS[selected_model_name]
  img = Image.open(uploaded_file).convert("RGB")
  st.image(img, caption="Uploaded Image", use_container_width=True)

  # Resize and prepare batch (keep 0-255 float32 before backbone preprocessing)
  resized = img.resize(cfg["img_size"])
  arr = np.asarray(resized, dtype=np.float32)
  batch = np.expand_dims(arr, axis=0)
  batch = cfg["preprocess"](batch)

  model = load_h5_model(cfg["path"])
  preds = model.predict(batch, verbose=0)

  # Handle both binary sigmoid (shape: (1, 1)) and 2-class softmax (shape: (1, 2))
  if preds.shape[-1] == 1:
    prob_dog = float(preds[0][0])
    prob_cat = 1.0 - prob_dog
  else:
    prob_cat = float(preds[0][0])
    prob_dog = float(preds[0][1])

  pred_label = "Dog" if prob_dog >= prob_cat else "Cat"
  confidence = max(prob_dog, prob_cat) * 100.0

  st.subheader(f"Prediction: {pred_label} ({confidence:.2f}%)")
  st.write(f"Cat probability: `{prob_cat * 100:.2f}%` | Dog probability: `{prob_dog * 100:.2f}%`")