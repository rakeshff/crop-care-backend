# Crop Care Detection – Plant Disease Classification using CNN

## 📌 Project Overview
Crop Care Detection is a machine learning–based application developed to identify plant leaf diseases using Convolutional Neural Networks (CNN).  
The system takes an image of a plant leaf as input and classifies it as healthy or diseased. It also provides suggested remedies for the detected disease.

This project aims to help farmers and agricultural professionals detect crop diseases at an early stage and take preventive actions to improve crop yield and reduce losses.

The application integrates deep learning with a Flask-based backend to provide an easy-to-use interface for prediction.

---

## 🎯 Objectives
- To automate the detection of crop leaf diseases using image processing and deep learning  
- To reduce dependency on manual inspection by experts  
- To improve accuracy in identifying plant diseases  
- To assist farmers with early diagnosis and remedy suggestions  
- To demonstrate the practical application of Machine Learning and CNN  

---

## 🧠 Key Concepts Used
- Machine Learning
- Deep Learning (CNN – Convolutional Neural Network)
- Image Processing
- Data Preprocessing
- Model Training and Evaluation
- Flask Backend Integration

---

## 🛠 Technologies Used
- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Pandas
- Flask (Backend)
- CNN (Deep Learning)
- Git & GitHub

---

## 🗂 Project Structure
Crop-Care-Detection/
├── dataset/ -> Training dataset
├── test_images/ -> Sample test images
├── train_model.py -> CNN model training script
├── predict_leaf.py -> Disease prediction logic
├── app1.py -> Flask backend application
├── requirements.txt -> Project dependencies
├── Procfile.txt -> Deployment configuration
├── screenshots/ -> Application screenshots
└── README.md


---

## 🌿 Dataset Description
The dataset consists of thousands of plant leaf images belonging to different categories:
- Healthy leaves
- Diseased leaves (multiple disease classes)

The dataset was cleaned, resized, normalized, and split into:
- Training set
- Validation set
- Testing set

More than **50,000+ images** were used for training and testing the model.

---

## ⚙ CNN Model Architecture
The CNN model includes:
- Convolution layers for feature extraction
- Max-pooling layers for dimensionality reduction
- Fully connected dense layers for classification
- Softmax activation for multi-class output

The model was trained using TensorFlow/Keras and optimized for better accuracy and reduced overfitting.

---

## 🔑 Features
- Upload plant leaf images for prediction
- Classifies healthy and unhealthy leaves
- Supports multiple crop disease classes
- Provides remedy suggestions for detected diseases
- Flask-based backend for easy interaction
- High prediction accuracy
- Scalable and modular architecture

---

## 🔄 Application Flow
1. User uploads an image of a plant leaf  
2. Image is preprocessed (resize, normalization)  
3. CNN model predicts the disease class  
4. Result is displayed on the web interface  
5. Suggested remedy is shown  
6. Output can be used for further action  

---

## 🧪 Model Performance
- Training Accuracy: Above 92%
- Supports detection of more than 35 disease classes
- Low false prediction rate
- Efficient image classification

---

## ⚙ How to Run the Project

### Prerequisites
- Python 3.x
- pip
- Virtual environment (optional but recommended)

### Steps
1. Clone the repository:
   git clone https://github.com/rakeshff/Crop-Care-Detection.git


2. Install dependencies:
   pip install -r requirements.txt


3. Train the model:
   python train_model.py

4. Run the Flask application:
   python app1.py

5. Open browser and go to:
   http://127.0.0.1:5000



---

## ☁ Deployment
The project is configured for deployment using:
- Flask
- Render (tensorflow-cpu)
- Procfile configuration

This makes the application accessible remotely.

---

## 🧪 Testing
- Tested using multiple sample images
- Verified accuracy for different crops
- Manual and automated testing performed

---

## 🚀 Future Enhancements
- Mobile application integration
- Real-time camera image detection
- Integration with IoT sensors
- More crop varieties and diseases
- Improved UI design
- Cloud-based analytics dashboard

---

## 📈 Learning Outcomes
- Hands-on experience with CNN and TensorFlow
- Understanding of image classification
- Experience in Flask backend development
- Data preprocessing and training
- Deployment of ML models
- Practical exposure to ML project lifecycle

---

## 👨‍💻 Author
**Rakesh Hebbar**  
Software Engineer Trainee | Python | Machine Learning | CNN | Flask  

GitHub: https://github.com/rakeshff  

---

## 📜 License
This project is developed for educational and learning purposes only.
