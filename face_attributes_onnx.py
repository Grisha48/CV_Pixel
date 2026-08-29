# face_attributes_onnx.py — возраст/пол через insightface genderage.onnx
# Лёгкая замена DeepFace: модель 1.3 МБ, ~0.5 мс на лицо на CPU,
# без TensorFlow. Интерфейс совместим с FaceAttributeAnalyzer
# (analyze_batch -> список словарей), эмоции не считает (None).
import logging
from typing import List, Optional, Dict, Any
from pathlib import Path

import numpy as np
import cv2

logger = logging.getLogger(__name__)

MODEL_INPUT = 96  # genderage.onnx expects 96x96


class OnnxAttributeAnalyzer:
    """
    Возраст и пол по кропу лица (insightface buffalo_l genderage).
    Препроцессинг повторяет insightface Attribute: окно ~1.5x бокса лица,
    RGB, без нормализации (mean=0, std=1).
    """

    def __init__(self, model_path: Optional[str] = None, age_bias: float = 0.0, **_ignored):
        """
        age_bias: аддитивная калибровка возраста (модель систематически
        завышает на нашей фишай-камере; поправка меряется по ground truth)
        """
        import onnxruntime as ort
        self.age_bias = float(age_bias)

        if model_path is None:
            model_path = str(Path(__file__).resolve().parent / 'models' / 'genderage.onnx')
        if not Path(model_path).is_file():
            raise FileNotFoundError(
                f"genderage.onnx not found at {model_path}. "
                "Download: https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_l.zip"
            )

        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

        self.total_calls = 0
        logger.info(f"ONNX genderage initialized: {model_path}")

    @staticmethod
    def _preprocess(crop_bgr: np.ndarray) -> Optional[np.ndarray]:
        """Center square crop -> 96x96 RGB blob (NCHW float32, raw 0..255)"""
        if crop_bgr is None or crop_bgr.size == 0:
            return None
        h, w = crop_bgr.shape[:2]
        if min(h, w) < 24:
            return None
        # Центральный квадрат: кроп из пайплайна уже содержит лицо с паддингом,
        # что приближает окно 1.5x из insightface.
        side = min(h, w)
        y0 = (h - side) // 2
        x0 = (w - side) // 2
        sq = crop_bgr[y0:y0 + side, x0:x0 + side]
        blob = cv2.dnn.blobFromImage(
            sq, scalefactor=1.0, size=(MODEL_INPUT, MODEL_INPUT),
            mean=(0.0, 0.0, 0.0), swapRB=True
        )
        return blob

    def _predict_one(self, crop_bgr: np.ndarray) -> Optional[Dict[str, Any]]:
        blob = self._preprocess(crop_bgr)
        if blob is None:
            return None
        pred = self.session.run(self.output_names, {self.input_name: blob})[0][0]
        # pred: [female_score, male_score, age/100]
        g = np.asarray(pred[:2], dtype=np.float64)
        g = np.exp(g - g.max())
        g /= g.sum()  # softmax -> вероятности
        gender = 'Man' if int(np.argmax(g)) == 1 else 'Woman'
        age = float(pred[2]) * 100.0 + self.age_bias
        return {
            'age': age,
            'gender': gender,
            'gender_conf': float(g.max()),
            'gender_scores': {'Woman': float(g[0]), 'Man': float(g[1])},
            'dominant_emotion': None,
            'emotion_scores': {}
        }

    def analyze_batch(self, crops_bgr: List[np.ndarray]) -> List[Optional[Dict[str, Any]]]:
        results = []
        for crop in crops_bgr:
            self.total_calls += 1
            try:
                results.append(self._predict_one(crop))
            except Exception as e:
                logger.debug(f"genderage failed: {e}")
                results.append(None)
        return results
