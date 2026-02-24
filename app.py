import streamlit as st
import numpy as np
import cv2
import tensorflow as tf
import matplotlib.pyplot as plt

# ------------------ PAGE CONFIG ------------------
st.set_page_config(
    page_title="DermaVision AI",
    page_icon="🩺",
    layout="wide"
)

# ------------------ HIDE STREAMLIT HEADER ------------------
st.markdown("""
<style>
header[data-testid="stHeader"] {
    display: none !important;
}
div[data-testid="stAppViewContainer"] > .main {
    padding-top: 0rem !important;
}
</style>
""", unsafe_allow_html=True)

# ------------------ CACHE MODEL (FAST TOGGLE) ------------------
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("skin_model.h5")

model = load_model()

# ------------------ SESSION STATE ------------------
if "theme" not in st.session_state:
    st.session_state.theme = "Light"

if "show_about" not in st.session_state:
    st.session_state.show_about = False

theme = st.session_state.theme

# ------------------ THEME COLORS ------------------
if theme == "Dark":
    background_color = "#0E1117"
    text_color = "white"
    caption_color = "#9ca3af"
else:
    background_color = "#FFFFFF"
    text_color = "#111111"
    caption_color = "#6b7280"

# ------------------ GLOBAL STYLES ------------------
st.markdown(f"""
<style>

/* ---------------- MAIN BACKGROUND ---------------- */

[data-testid="stAppViewContainer"] {{
    background-color: {background_color};
}}

h1, h2, h3, h4, h5, h6, p, div, span, label {{
    color: {text_color} !important;
}}


/* ---------------- UPLOAD BOX ---------------- */

/* Outer Upload Container */
[data-testid="stFileUploader"] > div {{
    background-color: {"#2b2f3a" if theme=="Dark" else "#ffffff"} !important;
    border-radius: 12px !important;
    padding: 16px !important;
    border: 2px dashed {"#3b4252" if theme=="Dark" else "#d6dce5"} !important;
    transition: all 0.3s ease-in-out;
}}

/* Hover Effect */
[data-testid="stFileUploader"] > div:hover {{
    box-shadow: 0 0 18px rgba(25,118,210,0.25);
    transform: translateY(-3px);
}}

/* Remove inner unwanted background */
[data-testid="stFileUploader"] section {{
    background-color: transparent !important;
    border: none !important;
}}

/* Icon Square Container */
[data-testid="stFileUploader"] section div:first-child {{
    background-color: {"#1e222d" if theme=="Dark" else "#f3f4f6"} !important;
    border-radius: 6px !important;
    padding: 8px !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
}}

/* Upload Cloud Icon */
[data-testid="stFileUploader"] svg {{
    fill: {"white" if theme=="Dark" else "#111111"} !important;
    stroke: {"white" if theme=="Dark" else "#111111"} !important;
    width: 20px !important;
    height: 20px !important;
    display: block !important;
}}

/* Upload Text */
[data-testid="stFileUploader"] span,
[data-testid="stFileUploader"] small {{
    color: {"white" if theme=="Dark" else "#111111"} !important;
}}

/* Browse Button */
[data-testid="stFileUploader"] button {{
    background-color: #1976D2 !important;
    color: white !important;
    border-radius: 8px !important;
}}

[data-testid="stFileUploader"] button:hover {{
    background-color: #1565C0 !important;
}}


/* ---------------- NAVBAR BUTTONS ---------------- */

/* About Button */
div.stButton:nth-of-type(1) > button {{
    background-color: #dbeafe !important;
    color: #111111 !important;
    border-radius: 12px !important;
    padding: 8px 18px !important;
    font-weight: 600 !important;
    border: none !important;
}}

/* Force all inner elements inside button to black */
div.stButton:nth-of-type(1) > button * {{
    color: #111111 !important;
}}


/* Theme Button */
div.stButton:nth-of-type(2) > button {{
    background-color: #ede9fe !important;
    color: #111111 !important;
    border-radius: 12px !important;
    padding: 8px 18px !important;
    font-weight: 600 !important;
    border: none !important;
}}

div.stButton:nth-of-type(2) > button * {{
    color: #111111 !important;
}}


</style>
""", unsafe_allow_html=True)


# ------------------ NAVBAR ------------------
nav1, nav2 = st.columns([8, 2])

with nav1:
    st.markdown(f"""
        <div style="display:flex; align-items:center; gap:15px;">
            <span style="font-size:46px;">🩺</span>
            <div>
                <div style="font-size:36px; font-weight:800; color:{text_color}; line-height:1.1;">
                    DermaVision AI
                </div>
                <div style="font-size:16px; color:{caption_color}; margin-top:4px;">
                    Deep Learning-Based Skin Disease Detection System
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

with nav2:
    colA, colB = st.columns(2)

    with colA:
        if st.button("ℹ About"):
            st.session_state.show_about = not st.session_state.show_about

    with colB:
        if st.button("🌙 Dark" if theme=="Light" else "☀ Light"):
            st.session_state.theme = "Dark" if theme=="Light" else "Light"

st.markdown("---")

# ------------------ ABOUT SECTION ------------------
if st.session_state.show_about:
    st.markdown("## ℹ About DermaVision AI")
    st.write("""
    DermaVision AI is a deep learning-based skin lesion classification system 
    built using Transfer Learning (MobileNetV2).

    It predicts the type of skin disease from dermatoscopic images.
    """)
    st.markdown("### 📌 Supported Classes")
    st.write("• Melanocytic Nevus (Common Mole)")
    st.write("• Melanoma (Skin Cancer)")
    st.write("• Basal Cell Carcinoma")
    st.write("• Actinic Keratosis")
    st.write("• Benign Keratosis")
    st.markdown("---")

# ------------------ MAIN CONTENT ------------------
st.title("Skin Disease Detection")

class_names = [
    "Melanocytic Nevus (Common Mole)",
    "Melanoma (Skin Cancer)",
    "Basal Cell Carcinoma",
    "Actinic Keratosis",
    "Benign Keratosis"
]

col1, col2 = st.columns(2)

with col1:
    uploaded_file = st.file_uploader("Upload Skin Lesion Image", type=["jpg", "png"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    img_resized = cv2.resize(img, (224, 224))
    img_normalized = img_resized / 255.0
    img_input = np.reshape(img_normalized, (1, 224, 224, 3))

    with st.spinner("🔍 Analyzing skin lesion..."):
        prediction = model.predict(img_input)
        predicted_class = np.argmax(prediction)
        confidence = np.max(prediction)

    with col1:
        st.image(img, caption="Uploaded Image", width=400)

    with col2:
        st.success(f"### 🧠 Prediction: {class_names[predicted_class]}")
        st.info(f"### 📊 Confidence: {round(float(confidence)*100,2)} %")

        st.markdown("### 🔎 Class Probabilities")
        fig, ax = plt.subplots()
        ax.barh(class_names, prediction[0])
        ax.set_xlim(0, 1)
        st.pyplot(fig)

st.markdown("---")
st.warning("⚠ This AI model is for educational purposes only.")
st.markdown("<center>Built using TensorFlow & Streamlit</center>", unsafe_allow_html=True)