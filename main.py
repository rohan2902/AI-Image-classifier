import cv2
import numpy as np
import streamlit as st 
from keras.applications.mobilenet_v2 import(
    MobileNetV2,
    preprocess_input,
    decode_predictions
)
from PIL import Image

def load_model():
    model = MobileNetV2(weights="imagenet")
    return model

def preprocess_image(image):
    img = np.array(image)
    img = cv2.resize(img, (224, 224))
    img = preprocess_input(img)
    img = np.expand_dims(img, axis=0)
    return img

def classify_image(model, image):
    try:
        preprocessed_image = preprocess_image(image)
        predictions = model.predict(preprocessed_image)
        decode = decode_predictions(predictions, top=3)[0]
        return decode
    except Exception as e:
        st.error(f"Error classifying image: {str(e)}")
        return None

def main():
    st.set_page_config(page_title="AI Image Classifier", page_icon="🪁", layout="centered")

    # Inject Dark Professional Theme
    st.markdown("""
        <style>
        .stApp {
            background-color: #121212;
            color: #E0E0E0;
            font-family: 'Segoe UI', sans-serif;
        }
        h1, h2, h3, h4 {
            color: #FFFFFF;
            font-weight: 600;
        }
        [data-testid="stSidebar"] {
            background-color: #1E1E1E;
        }
        .stButton>button {
            background-color: #1976D2;
            color: #FFFFFF;
            border-radius: 6px;
            padding: 0.5em 1em;
            font-weight: 500;
            border: none;
            transition: 0.3s;
        }
        .stButton>button:hover {
            background-color: #1565C0;
        }
        .stTextInput>div>div>input {
            background-color: #1E1E1E;
            color: #E0E0E0;
            border-radius: 6px;
            border: 1px solid #333;
            padding: 0.4em;
        }
        .stFileUploader>div>div {
            background-color: #1E1E1E;
            border: 1px dashed #444;
            border-radius: 6px;
            color: #E0E0E0;
        }
        a {
            color: #64B5F6;
            text-decoration: none;
        }
        a:hover {
            color: #2196F3;
            text-decoration: underline;
        }
        </style>
    """, unsafe_allow_html=True)

    st.title("💼 AI Image Classifier")
    st.write("Upload an image and let AI identify what is in it!")

    @st.cache_resource
    def load_cache_model():
        return load_model()
    
    model = load_cache_model()

    uploaded_file = st.file_uploader("Choose your image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)
        btn = st.button("Classify Image")

        if btn:
            with st.spinner("Analyzing Image..."):
                image = Image.open(uploaded_file)
                predictions = classify_image(model, image)

                if predictions:
                    st.subheader("Predictions")
                    for _, label, score in predictions:
                        st.write(f"***{label}***: {score:.2%}")

if __name__ == "__main__":
    main()
