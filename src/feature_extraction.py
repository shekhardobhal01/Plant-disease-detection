#Leaf ka color important hota hai (healthy vs diseased)
def color_features(image):
    mean = image.mean(axis=(0,1))   # average color
    std = image.std(axis=(0,1))     # color variation

    return list(mean) + list(std)

import mahotas
import cv2
#Disease = texture change (spots, roughness)

def texture_features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    haralick = mahotas.features.haralick(gray).mean(axis=0)

    return haralick.tolist()

#Leaf shape bhi useful hota hai
def shape_features(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    moments = cv2.moments(gray)
    hu = cv2.HuMoments(moments).flatten()

    return hu.tolist()

#combine all features into one vector
def extract_features(image):
    return (
        color_features(image) +
        texture_features(image) +
        shape_features(image)
    )