import json
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image

OUTPUT_DIR = "/content/outputs"
MODEL_PATH = os.path.join(OUTPUT_DIR, "final_model.keras")
CLASS_NAMES = ["Healthy", "Mosaic", "RedRot", "Rust", "Yellow"]
CLASS_NAMES_PATH = os.path.join(OUTPUT_DIR, "class_names.json")
if os.path.exists(CLASS_NAMES_PATH):
    with open(CLASS_NAMES_PATH, "r") as f:
        CLASS_NAMES = json.load(f)
NUM_CLIENTS = 5
IMG_SIZE = (224, 224)

st.set_page_config(page_title="Sugarcane Disease Detection", layout="wide")
st.title("🌾 Sugarcane Disease Detection Dashboard")

@st.cache_resource
def load_trained_model():
    if not os.path.exists(MODEL_PATH):
        return None
    # compile=False avoids loading unnecessary optimizer/loss state for inference.
    return tf.keras.models.load_model(MODEL_PATH, compile=False)

def make_gradcam(model, input_tensor, class_index):
    """Create a Grad-CAM heatmap using the last MobileNetV2 convolution layer."""
    backbone = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            try:
                layer.get_layer("Conv_1")
                backbone = layer
                break
            except ValueError:
                continue

    if backbone is None:
        raise ValueError("Could not find the MobileNetV2 backbone / Conv_1 layer.")

    conv_layer = backbone.get_layer("Conv_1")
    grad_model = tf.keras.Model(
        inputs=model.inputs,
        outputs=[conv_layer.output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(input_tensor, training=False)
        class_score = predictions[:, class_index]

    grads = tape.gradient(class_score, conv_outputs)
    if grads is None:
        raise ValueError("Grad-CAM gradients could not be calculated.")

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)
    heatmap = tf.maximum(heatmap, 0)

    max_value = tf.reduce_max(heatmap)
    heatmap = tf.where(max_value > 0, heatmap / (max_value + 1e-8), heatmap)
    return heatmap.numpy()

menu = st.sidebar.radio(
    "Navigation",
    ["Dashboard Overview", "Live Image Prediction"]
)
st.sidebar.markdown("---")
st.sidebar.info("MobileNetV2 image classifier")

if menu == "Dashboard Overview":
    c1, c2, c3 = st.columns(3)
    c1.metric("Configured Farms", NUM_CLIENTS)
    c2.metric("Model", "MobileNetV2")
    c3.metric("Input Size", "224 × 224")

    st.subheader("Farm status")
    for i in range(1, NUM_CLIENTS + 1):
        manifest_path = os.path.join(OUTPUT_DIR, f"client_{i}.json")
        count = 0
        if os.path.exists(manifest_path):
            try:
                with open(manifest_path, "r") as file:
                    count = len(json.load(file))
            except (OSError, json.JSONDecodeError):
                st.warning(f"Could not read {manifest_path}")
        st.write(f"Farm {i}: {count} images")

    st.subheader("Training results")
    for filename in [
        "fl_vs_centralized.png",
        "privacy_utility.png",
        "confusion_centralized.png"
    ]:
        image_path = os.path.join(OUTPUT_DIR, filename)
        if os.path.exists(image_path):
            st.image(image_path, caption=filename, use_container_width=True)
        else:
            st.info(f"{filename} has not been generated.")

elif menu == "Live Image Prediction":
    st.subheader("📸 Live Sugarcane Leaf Prediction")
    st.write("Upload a sugarcane leaf image to predict its class.")

    uploaded_file = st.file_uploader(
        "Choose a leaf image",
        type=["jpg", "jpeg", "png"]
    )

    if uploaded_file is not None:
        try:
            raw_image = Image.open(uploaded_file).convert("RGB")
            resized_img = raw_image.resize(IMG_SIZE, Image.Resampling.BILINEAR)

            st.markdown("### Step 1: Uploaded image")
            st.image(raw_image, caption="Original leaf image", width=300)

            st.markdown("### Step 2: Resized image")
            st.image(resized_img, caption="224 × 224 image", width=300)

            # IMPORTANT:
            # build_model() contains MobileNetV2 preprocess_input internally.
            # Therefore pass RGB pixels in the 0–255 range; do not divide by 255.
            img_array = np.asarray(resized_img, dtype=np.float32)  # RGB, 0..255; matches training
            input_tensor = np.expand_dims(img_array, axis=0)

            st.markdown("### Step 3: Model input")
            st.write(f"Tensor shape: `{input_tensor.shape}`")
            st.write(
                f"Pixel range: {img_array.min():.1f} to "
                f"{img_array.max():.1f} (0–255)"
            )

            model = load_trained_model()
            if model is None:
                st.error(
                    "Model file not found. Run the training and model-saving "
                    "cells first. Expected file: outputs/final_model.keras"
                )
            else:
                with st.spinner("Predicting disease..."):
                    predictions = model.predict(input_tensor, verbose=0)[0]

                if len(predictions) != len(CLASS_NAMES):
                    st.error(
                        f"Model returned {len(predictions)} outputs, but "
                        f"{len(CLASS_NAMES)} classes are configured. "
                        "Check CLASS_NAMES and the model's final layer."
                    )
                else:
                    predictions = np.asarray(predictions, dtype=np.float32)
                    predicted_index = int(np.argmax(predictions))
                    predicted_class = CLASS_NAMES[predicted_index]
                    confidence = float(predictions[predicted_index]) * 100

                    st.markdown("### Step 4: Prediction probabilities")
                    st.json({
                        CLASS_NAMES[i]: float(predictions[i])
                        for i in range(len(CLASS_NAMES))
                    })

                    fig, ax = plt.subplots(figsize=(7, 3))
                    ax.bar(CLASS_NAMES, predictions)
                    ax.set_ylabel("Probability")
                    ax.set_ylim(0, 1)
                    ax.set_title("Disease prediction probabilities")
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)

                    st.markdown("### Step 5: Final result")
                    if predicted_class == "Healthy":
                        st.success(
                            f"Healthy leaf predicted "
                            f"({confidence:.2f}% confidence)."
                        )
                    else:
                        st.warning(
                            f"{predicted_class} disease predicted "
                            f"({confidence:.2f}% confidence)."
                        )

                    if confidence < 60:
                        st.warning("Low confidence. Try a clear, close-up leaf photo with good lighting; the model may not recognize this image reliably.")
                    st.caption("Prediction is a model estimate, not a laboratory diagnosis.")

                    st.markdown("### Step 6: Explainable AI (Grad-CAM)")
                    try:
                        heatmap = make_gradcam(
                            model, input_tensor, predicted_index
                        )
                        heatmap = cv2.resize(heatmap, IMG_SIZE)
                        heatmap_uint8 = np.uint8(255 * heatmap)
                        heatmap_color = cv2.applyColorMap(
                            heatmap_uint8, cv2.COLORMAP_JET
                        )
                        heatmap_color = cv2.cvtColor(
                            heatmap_color, cv2.COLOR_BGR2RGB
                        )

                        original = np.asarray(resized_img, dtype=np.uint8)
                        overlay = cv2.addWeighted(
                            original, 0.6, heatmap_color, 0.4, 0
                        )

                        col1, col2 = st.columns(2)
                        with col1:
                            st.image(
                                resized_img,
                                caption="Original leaf",
                                use_container_width=True
                            )
                        with col2:
                            st.image(
                                overlay,
                                caption="Grad-CAM heatmap overlay",
                                use_container_width=True
                            )
                    except Exception as exc:
                        st.warning(
                            "Prediction succeeded, but Grad-CAM could not "
                            f"be generated: {exc}"
                        )

        except Exception as exc:
            st.error(f"Could not process this image: {exc}")
