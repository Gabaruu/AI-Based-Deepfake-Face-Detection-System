import cv2
import numpy as np

def preprocess_face(face_img, target_size=(128, 128)):
    """
    Resizes and normalizes a face image.
    """
    try:
        # Resize
        face_img = cv2.resize(face_img, target_size)
        # Convert to RGB if needed
        if len(face_img.shape) == 2: # Gray
            face_img = cv2.cvtColor(face_img, cv2.COLOR_GRAY2RGB)
        elif face_img.shape[2] == 4: # RGBA
            face_img = cv2.cvtColor(face_img, cv2.COLOR_RGBA2RGB)
        
        # Normalize to [0, 1]
        face_img = face_img.astype('float32') / 255.0
        # Add batch dimension
        face_img = np.expand_dims(face_img, axis=0)
        return face_img
    except Exception as e:
        print(f"Error in preprocessing: {e}")
        return None
