import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
from PIL import Image
import os

# --------------------------
# Page Config
# --------------------------
st.set_page_config(page_title="AI Emotion Detector", layout="centered")

# --------------------------
# Custom UI Styling
# --------------------------
st.markdown("""
<style>

/* Background */
.stApp {
    background: linear-gradient(135deg, #667eea, #764ba2);
    font-family: 'Segoe UI', sans-serif;
}

/* Glass container */
.block-container {
    background: rgba(255, 255, 255, 0.08);
    padding: 2rem;
    border-radius: 20px;
    backdrop-filter: blur(12px);
    box-shadow: 0 8px 32px rgba(0,0,0,0.2);
}

/* Title */
.title {
    text-align: center;
    font-size: 45px;
    color: white;
    font-weight: bold;
}

/* Subtitle */
.subtitle {
    text-align: center;
    color: #f1f1f1;
    font-size: 18px;
    margin-bottom: 20px;
}

/* Upload box */
[data-testid="stFileUploader"] {
    background-color: rgba(255,255,255,0.15);
    padding: 20px;
    border-radius: 15px;
    border: 2px dashed #ccc;
}

/* Result card */
.result-card {
    background: white;
    color: black;
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    box-shadow: 0px 4px 15px rgba(0,0,0,0.2);
    margin-top: 10px;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #1e1e2f;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# --------------------------
# Header
# --------------------------
st.markdown('<div class="title">😊 AI Emotion Detection</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Upload an image and let AI detect emotions instantly</div>', unsafe_allow_html=True)

# --------------------------
# Sidebar
# --------------------------
st.sidebar.title("⚙️ Instructions")
st.sidebar.markdown("""
1. Upload an image with a clear face  
2. The model will detect faces  
3. Emotions + smart responses will appear  
""")

# --------------------------
# Load Model
# --------------------------
@st.cache_resource
def load_emotion_model():
    model_path = os.path.join(os.getcwd(), "emotion_model.h5")
    if not os.path.exists(model_path):
        st.error("❌ Model file not found!")
        return None
    return load_model(model_path)

model = load_emotion_model()
if model is None:
    st.stop()

# --------------------------
# Emotion Labels
# --------------------------
emotions = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# --------------------------
# Smart Response Function
# --------------------------
def get_response(emotion):
    responses = {
        "Happy": "🔥 Keep going! You're doing great!",
        "Sad": "❤️ Take a break and relax",
        "Angry": "😌 Calm down, try deep breathing",
        "Fear": "😮 Stay calm, you're safe",
        "Disgust": "🤔 Try to think positive",
        "Surprise": "😲 Wow! That’s interesting!",
        "Neutral": "👍 Stay focused and consistent"
    }
    return responses.get(emotion, "Stay focused 👍")

# --------------------------
# File Upload
# --------------------------
uploaded_file = st.file_uploader("📤 Upload an image", type=["jpg", "png", "jpeg"])

if uploaded_file:
    image = Image.open(uploaded_file).convert('RGB')

    # Show Image
    st.subheader("🖼️ Uploaded Image")
    st.image(image, use_column_width=True)

    # Convert to OpenCV
    img = np.array(image)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Face Detection
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    if len(faces) == 0:
        st.warning("😕 No face detected!")
    else:
        st.subheader("🧠 Detection Results")

        for (x, y, w, h) in faces:
            face = gray[y:y+h, x:x+w]
            face = cv2.resize(face, (48, 48))
            face = face / 255.0
            face = np.reshape(face, (1, 48, 48, 1))

            # Prediction
            prediction = model.predict(face)
            emotion = emotions[np.argmax(prediction)]
            confidence = np.max(prediction)
            response = get_response(emotion)

            col1, col2 = st.columns([1, 2])

            with col1:
                st.image(
                    image.crop((x, y, x+w, y+h)),
                    caption=f"{emotion}",
                    use_column_width=True
                )

            with col2:
                st.markdown(f"""
                <div class="result-card">
                    <h2>{emotion}</h2>
                    <p>{response}</p>
                </div>
                """, unsafe_allow_html=True)

                st.progress(float(confidence))
                st.caption(f"Confidence: {confidence*100:.2f}%")

else:
    st.info("⬆️ Upload an image to start emotion detection")