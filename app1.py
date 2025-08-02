from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from io import BytesIO
from PIL import Image

# ✅ Load the trained model
model = load_model("crop_disease_model.h5", compile=False)
IMG_SIZE = 224

# ✅ Get class names (folder names inside dataset/)
class_names = sorted(os.listdir("dataset"))

# ✅ Remedies dictionary (expand as needed)
remedies = {
    "Tomato___Late_blight": "Apply fungicide and avoid overhead irrigation.",
    "Tomato___Early_blight": "Remove affected leaves. Use copper-based spray.",
    "Tomato___healthy": "Your crop is healthy. No action needed.",
    "Apple___Black_rot": "Use fungicide and remove infected fruits.",
    "Corn_(maize)___Common_rust_": "Spray appropriate fungicides early.",
    "Potato___Early_blight": "Use certified disease-free seeds and apply appropriate fungicides.",
    # Add more as needed...
}

# ✅ Initialize Flask app
app = Flask(__name__)

@app.route('/')
def home():
    return "🌿 Crop Care Flask API is running!"

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({"error": "No image provided"}), 400

    img_file = request.files['image']

    # Load and preprocess image
    img = Image.open(BytesIO(img_file.read())).convert("RGB")
    img = img.resize((IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Make prediction
    prediction = model.predict(img_array)
    idx = np.argmax(prediction[0])
    disease = class_names[idx]
    confidence = float(prediction[0][idx]) * 100
    remedy = remedies.get(disease, "Remedy not found.")

    # Return prediction
    return jsonify({
        "disease": disease,
        "confidence": round(confidence, 2),
        "remedy": remedy
    })

# ✅ This makes the app run when you do `python app.py`
if __name__ == '__main__':
    print("🚀 Starting Flask server...")
    app.run(host='0.0.0.0', port=5000, debug=True)


