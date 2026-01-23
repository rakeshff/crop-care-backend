# Crop Care Detection – Plant Disease Classification using CNN

## Overview
A machine learning–based web application to detect crop leaf diseases
using Convolutional Neural Networks (CNN). The system classifies plant
leaf images into healthy or diseased categories and provides suggested
remedies for detected diseases.

## Technologies Used
- Python
- TensorFlow / Keras
- OpenCV
- NumPy, Pandas
- Flask (Backend)
- CNN (Deep Learning)

## Features
- Classifies plant leaf images as healthy or diseased
- Supports multiple crop disease classes
- Trained on a large image dataset
- Flask-based backend for prediction
- Ready for cloud deployment

## Project Structure
dataset/ -> Training dataset
test_images/ -> Sample test images
train_model.py -> CNN model training script
predict_leaf.py -> Prediction logic
app1.py -> Flask backend
requirements.txt -> Project dependencies


## Model Details
- CNN architecture built using TensorFlow/Keras
- Trained on 50,000+ images
- Achieved accuracy above 92%
- Supports detection of 35+ disease classes

## How to Run
1. Install Python 3.x
2. Install dependencies:
   pip install -r requirements.txt

3. Train the model:
   python train_model.py

4. Run the Flask app:
   python app1.py


## Use Case
This system helps farmers and agricultural professionals identify crop
diseases early and take preventive measures to improve yield.

## Author
Rakesh Hebbar
