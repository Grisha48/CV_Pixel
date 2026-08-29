# face_embedder.py — ArcFace-эмбеддинги лиц (insightface w600k_r50.onnx)
# Нужны для re-ID: склейка фрагментов трека одного человека в одну персону,
# чтобы счётчик "уникальных людей" не раздувался на каждом развороте головы.
import logging
from typing import Optional
from pathlib import Path

import numpy as np
import cv2

logger = logging.getLogger(__name__)

MODEL_INPUT = 112


class OnnxFaceEmbedder:
    """512-мерный эмбеддинг лица; косинус >0.4 — почти наверняка тот же человек"""

    def __init__(self, model_path: Optional[str] = None):
        import onnxruntime as ort

        if model_path is None:
            base = Path(__file__).resolve().parent / 'models'
            # MobileFaceNet (~2 мс CPU) предпочтительнее r50 (~25 мс)
            for name in ('w600k_mbf.onnx', 'w600k_r50.onnx'):
                if (base / name).is_file():
                    model_path = str(base / name)
                    break
        if model_path is None or not Path(model_path).is_file():
            raise FileNotFoundError(
                "w600k_mbf.onnx / w600k_r50.onnx not found in models/ "
                "(insightface buffalo bundle)")

        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        logger.info(f"ONNX face embedder initialized: {model_path}")

    def embed(self, face_bgr: np.ndarray) -> Optional[np.ndarray]:
        """face_bgr — квадратный кроп лица (без большого контекста)"""
        if face_bgr is None or face_bgr.size == 0:
            return None
        h, w = face_bgr.shape[:2]
        if min(h, w) < 36:
            return None
        side = min(h, w)
        y0, x0 = (h - side) // 2, (w - side) // 2
        sq = face_bgr[y0:y0 + side, x0:x0 + side]
        blob = cv2.dnn.blobFromImage(
            sq, scalefactor=1.0 / 127.5, size=(MODEL_INPUT, MODEL_INPUT),
            mean=(127.5, 127.5, 127.5), swapRB=True)
        v = self.session.run(None, {self.input_name: blob})[0][0].astype(np.float64)
        n = np.linalg.norm(v)
        if n < 1e-6:
            return None
        return v / n
