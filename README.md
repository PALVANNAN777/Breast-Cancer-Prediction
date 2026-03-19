# 🧠 Breast Cancer Prediction Web App

A simple Machine Learning web application that predicts whether a tumor is **Benign (Non-Cancerous)** or **Malignant (Cancerous)** using a KNN model.

---

## 🚀 Features
- KNN (K-Nearest Neighbors) model
- Uses top 5 important features
- Real-time prediction via web interface
- Built with Flask (Python backend)
- Clean UI using HTML & CSS

---

## 🛠️ Tech Stack
- Python
- Flask
- Scikit-learn
- Pandas, NumPy
- HTML, CSS

---

## 📊 Model Details
- Algorithm: KNN (k=5)
- Feature Scaling: StandardScaler
- Accuracy: ~96%

### 🔑 Features Used:
- concave points_worst  
- perimeter_worst  
- concave points_mean  
- radius_worst  
- perimeter_mean  

---

## ▶️ How to Run the Project

```bash
cd ~/Documents/breast_cancer_app
source venv/bin/activate
python app.py
```

Then open your browser and go to:

http://127.0.0.1:5000

Sample Test Inputs
🟢 Benign
0.008, 78, 0.004, 10.8, 68
🔴 Malignant
0.25, 200, 0.16, 28, 135

📹 Demo Video
(https://drive.google.com/file/d/1sztGqTEAa84reL5g6Z7030K1OmrhbwzS/view?usp=sharing)

📁 Project Structure
breast_cancer_app/
│── app.py
│── breast_cancer_knn_model.pkl
│── scaler.pkl
│
├── templates/
│   └── index.html
│
└── static/
    └── style.css
    
🎓 Learning Outcome

Model training & evaluation
Feature selection using correlation
Model deployment using Flask
Debugging real-world ML issues
    
