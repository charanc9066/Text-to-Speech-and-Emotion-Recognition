import streamlit as st
import numpy as np
import librosa
import time
from gtts import gTTS
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import pickle
from sklearn.preprocessing import LabelEncoder
import os

# -------------------------------
# Load Models (Cached)
# -------------------------------
@st.cache_resource
def load_audio_model(path):
    return load_model(path)

@st.cache_resource
def load_text_model(path):
    return load_model(path)

@st.cache_resource
def load_tokenizer(path):
    with open(path, 'rb') as handle:
        return pickle.load(handle)

@st.cache_resource
def load_label_encoder(path):
    with open(path, 'rb') as handle:
        label_encoder = pickle.load(handle)
        label_encoder.fit(['angry', 'disgust', 'fear', 'happy', 'neutral', 'pleasant_surprise', 'sad'])
        return label_encoder

# -------------------------------
# File Paths
# -------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

audio_model_path = os.path.join(BASE_DIR, "my_model.keras")
text_model_path = os.path.join(BASE_DIR, "Emotion_Recognition_Text_new.keras")
tokenizer_path = os.path.join(BASE_DIR, "tokenizer.pkl")
label_encoder_path = os.path.join(BASE_DIR, "label_encoder.pkl")

# -------------------------------
# Load Resources
# -------------------------------
audio_model = load_audio_model(audio_model_path)
text_model = load_text_model(text_model_path)
tokenizer = load_tokenizer(tokenizer_path)
label_encoder = load_label_encoder(label_encoder_path)

# -------------------------------
# Emotion Prediction (Audio)
# -------------------------------
def predict_audio_emotion(audio_file):
    try:
        y, sr = librosa.load(audio_file, sr=None)
        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
        mfccs_scaled = np.mean(mfccs.T, axis=0)
        mfccs_scaled = mfccs_scaled.reshape(1, 40, 1)
        prediction = audio_model.predict(mfccs_scaled)
        emotion_index = np.argmax(prediction, axis=1)[0]
        return emotion_index
    except Exception as e:
        st.error(f"Audio Prediction Error: {e}")
        return None

# -------------------------------
# Text Preprocessing
# -------------------------------
def normalized_sentence(sentence):
    return sentence.lower()

def preprocess_sentence(sentence, tokenizer):
    sentence = normalized_sentence(sentence)
    sentence = tokenizer.texts_to_sequences([sentence])
    sentence = pad_sequences(sentence, maxlen=229, truncating='pre')
    return sentence

# -------------------------------
# Emotion Prediction (Text)
# -------------------------------
def predict_text_emotion(sentence, model, tokenizer):
    preprocessed_sentence = preprocess_sentence(sentence, tokenizer)
    prediction = model.predict(preprocessed_sentence)
    predicted_label_index = np.argmax(prediction, axis=-1)[0]

    emotions_mapping = {
        0: 'fear',
        1: 'joy',
        2: 'anger',
        3: 'love',
        4: 'sadness',
        5: 'surprise'
    }

    return emotions_mapping.get(predicted_label_index, 'neutral')

# -------------------------------
# Google Text-to-Speech (gTTS)
# -------------------------------
def text_to_speech(text):
    output_path = "output.mp3"
    try:
        tts = gTTS(text=text, lang='en')
        tts.save(output_path)
        return output_path
    except Exception as e:
        st.error(f"TTS Error: {e}")
        return None

# -------------------------------
# UI Styling
# -------------------------------
light_mode_css = """
<style>
.main { background-color: #f5f5f5; color: #333; }
.stButton>button {
    background-color: #4CAF50;
    color: white;
    border-radius: 12px;
    padding: 10px 24px;
    border: none;
}
</style>
"""

dark_mode_css = """
<style>
.main { background-color: #1e1e1e; color: white; }
.stButton>button {
    background-color: #4CAF50;
    color: white;
    border-radius: 12px;
    padding: 10px 24px;
    border: none;
}
</style>
"""

if "theme" not in st.session_state:
    st.session_state.theme = "Light"

def toggle_theme():
    st.session_state.theme = "Dark" if st.session_state.theme == "Light" else "Light"
    st.rerun()

# -------------------------------
# Streamlit App UI
# -------------------------------
st.title("🎧 Emotion Recognition & Text-to-Speech App")

if st.session_state.theme == "Dark":
    st.markdown(dark_mode_css, unsafe_allow_html=True)
else:
    st.markdown(light_mode_css, unsafe_allow_html=True)

if st.button("🌞 Light Mode" if st.session_state.theme == "Light" else "🌙 Dark Mode"):
    toggle_theme()

# -------------------------------
# Audio Emotion Section
# -------------------------------
st.header("🎙️ Predict Emotion from Audio")
audio_file = st.file_uploader("Upload WAV file", type=["wav"])

if audio_file:
    emotion_index = predict_audio_emotion(audio_file)
    target_names = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'pleasant_surprise', 'sad']
    if emotion_index is not None:
        st.success(f"Predicted Emotion: {target_names[emotion_index]}")

# -------------------------------
# Text to Speech Section
# -------------------------------
st.header("🗣️ Text-to-Speech")

text = st.text_area("Enter your text")

auto_detect = st.checkbox("Detect emotion automatically from text")

if auto_detect:
    if st.button("🎤 Generate Speech"):
        predicted_emotion = predict_text_emotion(text, text_model, tokenizer)
        st.write(f"Predicted Emotion: {predicted_emotion}")

        audio_path = text_to_speech(text)
        if audio_path:
            with open(audio_path, "rb") as f:
                st.audio(f.read(), format="audio/mp3")
else:
    emotion = st.selectbox("Select Emotion",
                           ['neutral', 'fear😨', 'joy😂', 'anger😡', 'love', 'sadness', 'surprise'])

    if st.button("🎤 Generate Speech"):
        audio_path = text_to_speech(text)
        if audio_path:
            with open(audio_path, "rb") as f:
                st.audio(f.read(), format="audio/mp3")

# -------------------------------
# Footer
# -------------------------------
st.markdown("---")
st.write("✅ Developed by CodeWrapper")
