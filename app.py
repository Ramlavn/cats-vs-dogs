import os
import warnings

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.vgg16 import preprocess_input as vgg_preprocess

tf.get_logger().setLevel("ERROR")

st.set_page_config(
    page_title="Computer Vision Project Group 23 — Cats vs. Dogs",
    page_icon="🐾",
    layout="wide",
)

MODEL_CONFIGS = {
    "Custom CNN": {
        "path": "cnn_model.h5",
        "img_size": (256, 256),
        "preprocess": lambda x: x,
        "invert_probs": False,
    },
    "VGG16": {
        "path": "vgg16_model.h5",
        "img_size": (224, 224),
        "preprocess": vgg_preprocess,
        "invert_probs": False,
    },
    "ResNet50": {
        "path": "resnet50_model.h5",
        "img_size": (224, 224),
        "preprocess": resnet_preprocess,
        "invert_probs": False,
    },
}


@st.cache_resource(show_spinner="Loading Custom CNN, VGG16, and ResNet50 models...")
def load_all_models():
    custom_objects = {
        "preprocess_input": resnet_preprocess,
        "resnet_preprocess": resnet_preprocess,
        "vgg_preprocess": vgg_preprocess,
    }
    loaded = {}
    errors = {}

    for name, cfg in MODEL_CONFIGS.items():
        try:
            loaded[name] = tf.keras.models.load_model(
                cfg["path"],
                custom_objects=custom_objects,
                compile=False,
            )
        except Exception as e:
            errors[name] = str(e)

    return loaded, errors


def resolve_target_size(model, fallback_size):
    input_shape = getattr(model, "input_shape", None)
    if isinstance(input_shape, list) and input_shape:
        input_shape = input_shape[0]
    if input_shape and len(input_shape) >= 4:
        height, width = input_shape[1], input_shape[2]
        if height is not None and width is not None:
            return (int(width), int(height))
    return fallback_size


def predict_for_model(
    model,
    fallback_size,
    preprocess_fn,
    pil_image: Image.Image,
    invert_probs: bool = False,
):
    target_size = resolve_target_size(model, fallback_size)
    img = pil_image.convert("RGB").resize(target_size)
    arr = np.asarray(img, dtype=np.float32)
    arr = np.expand_dims(arr, axis=0)
    arr_proc = preprocess_fn(arr.copy())

    tensor = tf.convert_to_tensor(arr_proc, dtype=tf.float32)
    outputs = model(tensor, training=False)
    if isinstance(outputs, (list, tuple)):
        outputs = outputs[0]
    raw_pred = np.asarray(outputs)[0]

    # Standard mapping: raw sigmoid near 0 -> Cat, near 1 -> Dog
    if raw_pred.shape[-1] == 1:
        dog_prob = float(raw_pred[0])
        cat_prob = 1.0 - dog_prob
    else:
        cat_prob = float(raw_pred[0])
        dog_prob = float(raw_pred[1])

    if invert_probs:
        cat_prob, dog_prob = dog_prob, cat_prob

    cat_prob = min(max(cat_prob, 0.0), 1.0)
    dog_prob = min(max(dog_prob, 0.0), 1.0)
    label = "Dog 🐶" if dog_prob >= cat_prob else "Cat 🐱"
    confidence = max(dog_prob, cat_prob)

    return label, confidence, cat_prob, dog_prob, target_size


st.title("Computer Vision Project Group 23")
st.subheader("🐾 Cats vs. Dogs — Multi-Model Probability Comparison")
st.write(
    "Upload an image to compare predictions and probability scores across "
    "**Custom CNN**, **VGG16**, and **ResNet50**."
)

models, load_errors = load_all_models()

with st.expander("Model Loading Status", expanded=bool(load_errors)):
    for name in MODEL_CONFIGS:
        if name in models:
            st.success(f"**{name}**: Loaded")
        else:
            st.error(f"**{name}**: Failed to load — {load_errors.get(name, 'Unknown error')}")

uploaded_file = st.file_uploader(
    "Choose a cat or dog image...",
    type=["jpg", "jpeg", "png", "webp"],
)

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    col_img, col_res = st.columns([1, 2.5])
    with col_img:
        st.image(image, caption=f"Uploaded: {uploaded_file.name}", width="stretch")

    with col_res:
        st.subheader("Predictions Across All Models")
        cols = st.columns(len(MODEL_CONFIGS))
        chart_records = []

        for col, (name, cfg) in zip(cols, MODEL_CONFIGS.items()):
            with col:
                st.markdown(f"### {name}")
                if name not in models:
                    st.error("Model not loaded")
                    chart_records.append({
                        "Model": name,
                        "Cat (%)": 0.0,
                        "Dog (%)": 0.0,
                    })
                    continue

                try:
                    with st.spinner(f"Running {name}..."):
                        label, confidence, cat_prob, dog_prob, used_size = predict_for_model(
                            models[name],
                            cfg["img_size"],
                            cfg["preprocess"],
                            image,
                            invert_probs=cfg.get("invert_probs", False),
                        )
                    st.metric(
                        label="Prediction",
                        value=label,
                        delta=f"{confidence * 100:.2f}% confidence",
                    )
                    st.caption(f"Input size: {used_size[0]}×{used_size[1]}")
                    st.write(f"**Cat:** {cat_prob * 100:.2f}%")
                    st.progress(cat_prob)
                    st.write(f"**Dog:** {dog_prob * 100:.2f}%")
                    st.progress(dog_prob)

                    chart_records.append({
                        "Model": name,
                        "Cat (%)": round(cat_prob * 100, 2),
                        "Dog (%)": round(dog_prob * 100, 2),
                    })
                except Exception as e:
                    st.error(f"Prediction error: {e}")
                    chart_records.append({
                        "Model": name,
                        "Cat (%)": 0.0,
                        "Dog (%)": 0.0,
                    })

        with st.spinner("Generating probability chart..."):
            st.markdown("### Probability Bar Chart (Custom CNN → VGG16 → ResNet50)")
            chart_df = pd.DataFrame(chart_records).set_index("Model")
            st.bar_chart(chart_df, width="stretch")