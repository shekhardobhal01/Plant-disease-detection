import cv2

def load_image(path):
    image=cv2.imread(path)
    
    if image is None:
        print(f'Error: Image not found at {path}')
        return None
    
    image=cv2.resize(image,(226,226))
    return image