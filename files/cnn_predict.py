import tensorflow as tf
import numpy as np
import cv2

# load model
model = tf.keras.models.load_model("models/cnn_model.keras")

def predict_image(path):
    img = cv2.imread(path)
    img = cv2.resize(img, (128,128))
    img = img / 255.0

    img = np.reshape(img, (1,128,128,3))

    pred = model.predict(img)

    return "Healthy" if pred[0][0] < 0.5 else "Diseased"


result = predict_image("test.jpg")
print("Prediction:", result)