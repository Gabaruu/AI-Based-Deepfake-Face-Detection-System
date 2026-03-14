import cv2
from mtcnn import MTCNN

class FaceDetector:
    def __init__(self):
        self.detector = MTCNN()

    def detect_faces(self, image):
        """
        Detects faces in an image and returns bounding boxes and cropped faces.
        """
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        results = self.detector.detect_faces(image_rgb)
        
        faces = []
        for result in results:
            x, y, w, h = result['box']
            # Ensure coordinates are positive
            x, y = max(0, x), max(0, y)
            face = image_rgb[y:y+h, x:x+w]
            faces.append({
                'box': [x, y, w, h],
                'face': face,
                'confidence': result['confidence']
            })
        
        return faces

def get_face_detector():
    return FaceDetector()
