from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
import os
from PIL import Image

# Load model (assumes saved in same folder)
model = load_model("crop_disease_model.h5", compile=False)
IMG_SIZE = 224

# Get class names (assumes dataset folder structure)
class_names = sorted(os.listdir("dataset"))

# Remedies dictionary
remedies = {
    "Tomato___Late_blight": "Apply fungicide and avoid overhead irrigation.",
    "Tomato___Early_blight": "Remove affected leaves. Use copper-based spray.",
    "Tomato___healthy": "Your crop is healthy. No action needed.",
    "Apple___Black_rot": "Use fungicide and remove infected fruits.",
    "Corn_(maize)___Common_rust_": "Spray appropriate fungicides early.",
}

# 🔄 Replace this with your image path
image_path = "test_images/my_leaf.jpg"

# Load and preprocess image
img = Image.open(image_path).convert("RGB")
img = img.resize((IMG_SIZE, IMG_SIZE))
img_array = image.img_to_array(img) / 255.0
img_array = np.expand_dims(img_array, axis=0)

# Predict
prediction = model.predict(img_array)
idx = np.argmax(prediction[0])
disease = class_names[idx]
confidence = float(prediction[0][idx]) * 100
remedy = remedies.get(disease, "Remedy not found.")

# Output result
print("\n🔍 Prediction Result")
print("----------------------------")
print(f" Disease   : {disease}")
print(f" Confidence: {confidence:.2f}%")
print(f" Remedy    : {remedy}")
