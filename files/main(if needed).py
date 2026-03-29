from src.preprocessing import load_image
import os

data = []
labels = []

for label in ["healthy", "diseased"]:
    folder = f"data/raw/{label}"

    for file in os.listdir(folder):

        # sirf image files lo
        if not (file.endswith(".jpg") or file.endswith(".png") or file.endswith(".JPG")):
            continue

        path = os.path.join(folder, file)

        print("Loading:", path)

        img = load_image(path)

        if img is not None:
            data.append(img)
            labels.append(0 if label == "healthy" else 1)

print("Total images loaded:", len(data))


#step 2: segmentation

from src.preprocessing import load_image
from src.segmentation import segment_leaf
import os
import cv2

folder = "data/raw/healthy"
image_name = os.listdir(folder)[0]

path = os.path.join(folder, image_name)

print("Loading:", path)

img = load_image(path)

if img is not None:
    seg = segment_leaf(img)

    # save output image
    cv2.imwrite("segmented.jpg", seg)

    print("Segmented image saved as segmented.jpg")
    
#step 3: feature extraction

from src.preprocessing import load_image
from src.segmentation import segment_leaf
from src.feature_extraction import extract_features
import os

folder = "data/raw/healthy"
image_name = os.listdir(folder)[0]

path = os.path.join(folder, image_name)

img = load_image(path)

if img is not None:
    seg = segment_leaf(img)

    features = extract_features(seg)

    print("Feature vector length:", len(features))
    print("First 10 features:", features[:10])