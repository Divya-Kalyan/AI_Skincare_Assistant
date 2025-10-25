import os
import cv2
import numpy as np
import mediapipe as mp
from PIL import Image, ImageEnhance
import logging
from typing import Tuple, Dict, List, Optional

logger = logging.getLogger(__name__)

class FaceProcessor:
    """Simplified face preprocessing for CNN using MediaPipe and OpenCV."""

    def __init__(self, target_size: Tuple[int, int] = (224, 224)):
        self.target_size = target_size

        # MediaPipe
        self.mp_face_detection = mp.solutions.face_detection
        self.mp_face_mesh = mp.solutions.face_mesh

        try:
            self.face_detection = self.mp_face_detection.FaceDetection(
                model_selection=1, min_detection_confidence=0.7
            )
        except Exception as e:
            logger.warning(f"FaceDetection init failed: {e}")
            self.face_detection = None

        try:
            self.face_mesh = self.mp_face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=0.7
            )
        except Exception as e:
            logger.warning(f"FaceMesh init failed: {e}")
            self.face_mesh = None

        # Simple skin region indices
        self.skin_regions = {
            'forehead': [10, 151, 9],
            'left_cheek': [116, 117, 118],
            'right_cheek': [345, 346, 347],
            'nose': [1, 2, 5],
            'chin': [18, 175, 199]
        }

    def detect_face(self, image: np.ndarray) -> Optional[Dict]:
        if self.face_detection is None:
            return None
        try:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            results = self.face_detection.process(rgb)
            if not results.detections:
                return None
            det = max(results.detections, key=lambda x: x.score[0])
            bbox = det.location_data.relative_bounding_box
            h, w, _ = image.shape
            x, y, bw, bh = int(bbox.xmin*w), int(bbox.ymin*h), int(bbox.width*w), int(bbox.height*h)
            return {'bbox': (x, y, bw, bh), 'confidence': float(det.score[0])}
        except Exception as e:
            logger.debug(f"detect_face failed: {e}")
            return None

    def extract_face(self, image: np.ndarray) -> np.ndarray:
        info = self.detect_face(image)
        if info is None:
            return cv2.resize(image, self.target_size)
        x, y, w, h = info['bbox']
        face = image[y:y+h, x:x+w]
        if face.size == 0:
            return cv2.resize(image, self.target_size)
        return cv2.resize(face, self.target_size)

    def preprocess_for_cnn(self, image: np.ndarray, augment: bool = False) -> np.ndarray:
        try:
            resized = cv2.resize(image, self.target_size)
            normalized = self.normalize_lighting(resized)
            if augment:
                normalized = self._augment(normalized)
            return cv2.cvtColor(normalized, cv2.COLOR_BGR2RGB).astype(np.float32)/255.0
        except Exception as e:
            logger.debug(f"preprocess_for_cnn failed: {e}")
            return np.zeros((*self.target_size, 3), dtype=np.float32)

    def normalize_lighting(self, image: np.ndarray) -> np.ndarray:
        try:
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
            l = clahe.apply(l)
            return cv2.cvtColor(cv2.merge([l,a,b]), cv2.COLOR_LAB2BGR)
        except Exception:
            return image

    def _augment(self, image: np.ndarray) -> np.ndarray:
        img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if np.random.rand() < 0.5:
            img = ImageEnhance.Brightness(img).enhance(np.random.uniform(0.8,1.2))
        if np.random.rand() < 0.5:
            img = ImageEnhance.Contrast(img).enhance(np.random.uniform(0.8,1.2))
        if np.random.rand() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

    def process_image(self, image_path: str, augment: bool = False) -> dict:
        try:
            img = cv2.imread(image_path)
            if img is None:
                return {'success': False, 'error': 'Could not load image'}
            face_crop = self.extract_face(img)
            cnn_input = self.preprocess_for_cnn(face_crop, augment=augment)
            return {'success': True, 'cnn_input': cnn_input}
        except Exception as e:
            return {'success': False, 'error': str(e)}

# Quick local test
if __name__ == "__main__":
    processor = FaceProcessor()
    test_path = "face.jpg"
    if os.path.exists(test_path):
        r = processor.process_image(test_path)
        if r['success']:
            print("✅ Success:", r['cnn_input'].shape)
        else:
            print("❌ Failed:", r.get('error'))
    else:
        print("Test image missing:", test_path)
