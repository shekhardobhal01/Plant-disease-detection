# 🌿 Plant Disease Detection System

An AI-powered web application that detects plant leaf diseases using **Machine Learning (Random Forest)** and **Deep Learning (CNN)** models, integrated with an interactive **Streamlit dashboard**.

---

## 🚀 Features

* 🌱 Detects plant diseases from leaf images
* 🤖 Uses both ML and Deep Learning models
* 📊 Interactive Streamlit dashboard
* 📈 Performance visualization (Confusion Matrix, Accuracy, Reports)
* 🔄 ML vs CNN comparison
* 🧪 Real-time image prediction

---

## 🧠 Technologies Used

* Python
* TensorFlow / Keras
* Scikit-learn
* OpenCV
* NumPy, Pandas, Matplotlib
* Streamlit

---

## 📂 Project Structure

```
plant-disease-detection/
│
├── app/
│   └── streamlit_app.py
│
├── src/
│   ├── preprocessing.py
│   ├── segmentation.py
│   ├── feature_extraction.py
│   ├── train.py
│   └── train_cnn.py
│
├── models/
│   ├── cnn_model.keras
│   ├── model.pkl
│   └── scaler.pkl
│
├── data/
│   └── raw/
│       ├── healthy/
│       └── diseased/
│
├── requirements.txt
└── README.md
```

---

## ⚙️ How It Works

1. Image Input
2. Preprocessing
3. Segmentation
4. Feature Extraction
5. Model Prediction (ML / CNN)
6. Output Result on Dashboard

---

## 📊 Models Used

### 🔹 Machine Learning (Random Forest)

* Feature-based classification
* Accuracy: ~91%
* Uses handcrafted features (color, texture, shape)

### 🔹 Deep Learning (CNN)

* Automatic feature extraction
* Accuracy: ~95%
* Better performance for image classification

---

## 🧪 How to Run the Project

### 1️⃣ Install Dependencies

```
pip install -r requirements.txt
```

### 2️⃣ Train CNN Model

```
python src/train_cnn.py
```

### 3️⃣ Train ML Model

```
python src/train.py
```

### 4️⃣ Run Streamlit App

```
streamlit run app/streamlit_app.py
```

---

## 📸 Input Example

Upload a plant leaf image and the system will predict:

* ✅ Healthy
* ❌ Diseased

---

## 📈 Results

* CNN Accuracy: **~95%**
* Random Forest Accuracy: **~91%**
* Balanced precision & recall

---

## 🎯 Objective

To build an AI-based system for **early detection of plant diseases**, helping improve agricultural productivity and reduce crop loss.

---

## 🔥 Future Improvements

* Multi-class disease detection
* Mobile app integration
* Real-time camera detection
* Advanced deep learning models (ResNet, EfficientNet)

---

## 👨‍💻 Author

**Shekhar Dobhal**

---

## ⭐ If you like this project

Give it a ⭐ on GitHub!
