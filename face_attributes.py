# face_attributes.py - ТОЛЬКО DeepFace (всё в одном!)
import logging
from typing import List, Optional, Dict, Any
import numpy as np
import cv2
import os

os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

logger = logging.getLogger(__name__)


class FaceAttributeAnalyzer:
    """
    DeepFace analyzer - возраст, пол, эмоции в одной модели!
    """

    def __init__(
        self,
        actions: List[str] = ('age', 'gender', 'emotion'),
        detector_backend: str = 'skip',
        enforce_detection: bool = False
    ):
        from deepface import DeepFace
        self.DeepFace = DeepFace
        
        self.actions = list(actions)
        self.detector_backend = detector_backend
        self.enforce_detection = enforce_detection
        
        self.total_calls = 0
        self.successful_calls = 0
        
        logger.info(f"DeepFace initialized (actions: {self.actions})")
        logger.info("DeepFace will analyze: Age, Gender, Emotion on GPU")

    @staticmethod
    def _to_rgb(img_bgr: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    def _normalize_result(self, res: Dict[str, Any]) -> Dict[str, Any]:
        if isinstance(res, list):
            if len(res) == 0:
                return None
            res = res[0]
        
        age = res.get("age", None)
        dom_gender = res.get("dominant_gender", None)
        gender_scores = res.get("gender", {}) if isinstance(res.get("gender"), dict) else {}
        dom_emotion = res.get("dominant_emotion", None)
        emotion_scores = res.get("emotion", {}) if isinstance(res.get("emotion"), dict) else {}
        
        # Нормализация gender
        if dom_gender:
            if dom_gender.lower() in ['male', 'man', 'm']:
                dom_gender = 'Man'
            elif dom_gender.lower() in ['female', 'woman', 'w', 'f']:
                dom_gender = 'Woman'
        
        return {
            "age": float(age) if age is not None else None,
            "gender": dom_gender,
            "gender_scores": gender_scores,
            "dominant_emotion": str(dom_emotion).lower() if dom_emotion else None,
            "emotion_scores": {k.lower(): float(v) for k, v in emotion_scores.items()} if emotion_scores else {}
        }

    def _analyze_single(self, crop_bgr: np.ndarray) -> Optional[Dict[str, Any]]:
        self.total_calls += 1
        
        if crop_bgr is None or crop_bgr.size == 0:
            return None

        h, w = crop_bgr.shape[:2]
        if min(h, w) < 48:
            logger.debug(f"[{self.total_calls}] Too small: {w}x{h}")
            return None

        logger.info(f"[{self.total_calls}] Analyzing {w}x{h} face...")

        try:
            rgb = self._to_rgb(crop_bgr)
            
            result = self.DeepFace.analyze(
                img_path=rgb,
                actions=self.actions,
                detector_backend=self.detector_backend,
                enforce_detection=self.enforce_detection,
                silent=True
            )
            
            normalized = self._normalize_result(result)
            
            if normalized:
                self.successful_calls += 1
                
                # Правильное форматирование для логов
                age_val = normalized.get('age')
                age_str = f"{age_val:.0f}" if age_val is not None else "N/A"
                
                logger.info(f"[{self.total_calls}] ✓ age={age_str}, "
                        f"gender={normalized.get('gender', 'N/A')}, "
                        f"emotion={normalized.get('dominant_emotion', 'N/A')}")
                return normalized
            
            return None
                
        except Exception as e:
            logger.error(f"[{self.total_calls}] ✗ {e}")
            return None

    def analyze_batch(self, crops_bgr: List[np.ndarray]) -> List[Optional[Dict[str, Any]]]:
        """
        Батч-анализ кропов лиц через DeepFace.
        Важно: передаём BGR-массивы (как из OpenCV), детектор пропускаем.
        """
        if not crops_bgr:
            return []

        try:
            # Батчевый вызов DeepFace: список np.ndarray (BGR)
            results = self.DeepFace.analyze(
                img_path=crops_bgr,              # список изображений (np.ndarray, BGR)
                actions=self.actions,            # например: ['age','gender','emotion']
                detector_backend='skip',         # лицевой детектор отключён — уже кропы
                align=False,                     # не пытаться выравнивать
                enforce_detection=False,         # не падать, если что-то «не лицо»
                silent=True
            )

            # ---- Нормализация форматов ответа под разные версии DeepFace ----
            if isinstance(results, list):
                outs = results
            elif isinstance(results, dict):
                if 'result' in results and isinstance(results['result'], list):
                    outs = results['result']
                elif any(k.startswith('instance_') for k in results.keys()):
                    # Встречается формат: {'instance_1': {...}, 'instance_2': {...}, ...}
                    try:
                        outs = [results[k] for k in sorted(
                            (kk for kk in results.keys() if kk.startswith('instance_')),
                            key=lambda s: int(s.split('_')[-1])
                        )]
                    except Exception:
                        outs = [v for k, v in sorted(results.items()) if k.startswith('instance_')]
                else:
                    # На всякий случай, если пришёл одиночный dict
                    outs = [results]
            else:
                # Совсем экзотика: приводим к списку из одного
                outs = [results]

            # ---- Приводим каждый элемент к вашему унифицированному виду ----
            normalized = []
            for r in outs:
                try:
                    normalized.append(self._normalize_result(r))
                except Exception:
                    normalized.append(None)
            return normalized

        except Exception as e:
            if hasattr(self, "logger"):
                self.logger.exception("DeepFace batch analyze failed; fallback to single.", exc_info=e)
            # Fallback: по одному кропу
            return [self._analyze_single(crop) for crop in crops_bgr]
