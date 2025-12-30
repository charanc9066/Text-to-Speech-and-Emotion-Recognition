from tensorflow.keras.models import load_model

# Load your .keras model
model = load_model("Emotion_Recognition_Text_new.keras")

# Save as .h5 file
model.save("Emotion_Recognition_Text_new.h5")

print("✅ Conversion complete! Created Emotion_Recognition_Text_new.h5")
