import os

if not os.path.exists("models/model.pkl"):
    print("Model not found! Run main.py first")

import pickle
from src.preprocessing import load_image
from src.segmentation import segment_leaf
from src.feature_extraction import extract_features

# load model
with open("models/model.pkl", "rb") as f:
    model = pickle.load(f)

# load scaler
with open("models/scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

def predict_image(path):
    img = load_image(path)

    if img is None:
        return "Image not found"

    seg = segment_leaf(img)
    features = extract_features(seg)

    features = scaler.transform([features])

    pred = model.predict(features)

    return "Healthy" if pred[0] == 0 else "Diseased"


# test
result = predict_image("test.jpg")
print("Prediction:", result)