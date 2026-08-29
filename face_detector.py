# face_detector.py - Professional YOLO Face Detector with YOLOv11 support
import logging
from typing import List, Tuple, Optional
import numpy as np
import torch
from pathlib import Path

logger = logging.getLogger(__name__)


class FaceDetector:
    """
    Professional YOLO-based face detector with support for:
    - YOLOv8 face models
    - YOLOv11 face models (latest, best accuracy)
    - GPU acceleration
    - Configurable confidence threshold
    """
    
    SUPPORTED_MODELS = {
        'yolov8n-face': {
            'url': 'https://github.com/derronqi/yolov8-face/releases/download/v0.0.0/yolov8n-face.pt',
            'description': 'YOLOv8 Nano - Fast, good for real-time',
            'min_ultralytics': '8.0.0'
        },
        'yolov8m-face': {
            'url': 'https://github.com/akanametov/yolo-face/releases/download/v0.0.0/yolov8m-face.pt',
            'description': 'YOLOv8 Medium - Balanced speed/accuracy',
            'min_ultralytics': '8.0.0'
        },
        'yolov11n-face': {
            'url': 'https://github.com/akanametov/yolo-face/releases/download/v0.0.0/yolov11n-face.pt',
            'description': 'YOLOv11 Nano - Latest, best accuracy',
            'min_ultralytics': '8.3.0'
        },
        'yolov11s-face': {
            'url': 'https://github.com/akanametov/yolo-face/releases/download/v0.0.0/yolov11s-face.pt',
            'description': 'YOLOv11 Small - Better accuracy',
            'min_ultralytics': '8.3.0'
        },
        'yolov11m-face': {
            'url': 'https://github.com/akanametov/yolo-face/releases/download/v0.0.0/yolov11m-face.pt',
            'description': 'YOLOv11 Medium - High accuracy',
            'min_ultralytics': '8.3.0'
        }
    }

    def __init__(
        self,
        model_name: str = 'yolov11n-face',
        conf_threshold: float = 0.5,
        device: str = 'cuda',
        model_path: Optional[str] = None,
        fp16: bool = True,
        **kwargs
    ):
        """
        Initialize YOLO face detector

        Args:
            model_name: Model to use (see SUPPORTED_MODELS); ignored if model_path given
            conf_threshold: Detection confidence threshold (0-1)
            device: 'cuda' or 'cpu'
            model_path: Path to local .pt weights (takes priority over model_name)
        """
        self.model_name = model_name
        self.conf_threshold = conf_threshold
        self.device = device
        self.model_path = model_path
        self.fp16 = fp16 and device == 'cuda'

        if model_path is None:
            # Validate model name for auto-download
            if model_name not in self.SUPPORTED_MODELS:
                available = ', '.join(self.SUPPORTED_MODELS.keys())
                raise ValueError(f"Model '{model_name}' not supported. Available: {available}")
            self._check_ultralytics_version()
        elif not Path(model_path).is_file():
            raise FileNotFoundError(f"Face model not found: {model_path}")

        # Load model
        self.model = self._load_model()

        # Warmup
        self._warmup()

        logger.info(f"✓ Face detector ready: {model_path or model_name}")
        logger.info(f"  Confidence threshold: {conf_threshold}")
        logger.info(f"  Device: {device}")

    def _check_ultralytics_version(self):
        """Check if ultralytics version is compatible"""
        try:
            from ultralytics import __version__
            from packaging import version
            
            current = version.parse(__version__)
            required = version.parse(self.SUPPORTED_MODELS[self.model_name]['min_ultralytics'])
            
            if current < required:
                raise RuntimeError(
                    f"Model '{self.model_name}' requires ultralytics >= {required}, "
                    f"but you have {current}. Run: pip install --upgrade ultralytics"
                )
            
            logger.info(f"ultralytics version: {__version__}")
            
        except ImportError:
            raise RuntimeError("ultralytics not installed. Run: pip install ultralytics")

    def _load_model(self):
        """Load YOLO model from local path or with auto-download"""
        from ultralytics import YOLO

        if self.model_path is not None:
            logger.info(f"Loading local face model: {self.model_path}")
            model = YOLO(str(self.model_path))
            if self.device == 'cuda' and torch.cuda.is_available():
                model.to('cuda')
                logger.info("✓ Model on GPU")
            else:
                logger.info("✓ Model on CPU")
            return model

        import requests

        model_info = self.SUPPORTED_MODELS[self.model_name]
        model_path = Path.home() / '.cache' / 'yolo-face' / f'{self.model_name}.pt'

        # Download if not exists
        if not model_path.exists():
            logger.info(f"Downloading {self.model_name}...")
            logger.info(f"  URL: {model_info['url']}")
            
            model_path.parent.mkdir(parents=True, exist_ok=True)
            
            response = requests.get(model_info['url'], stream=True)
            response.raise_for_status()
            
            total_size = int(response.headers.get('content-length', 0))
            
            with open(model_path, 'wb') as f:
                downloaded = 0
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    downloaded += len(chunk)
                    if total_size:
                        progress = (downloaded / total_size) * 100
                        print(f"\r  Progress: {progress:.1f}%", end='', flush=True)
            print()  # New line after progress
            
            logger.info(f"✓ Model downloaded to {model_path}")
        
        # Load model
        logger.info(f"Loading {self.model_name}...")
        model = YOLO(str(model_path))
        
        # Move to device
        if self.device == 'cuda' and torch.cuda.is_available():
            model.to('cuda')
            logger.info("✓ Model on GPU")
        else:
            logger.info("✓ Model on CPU")
        
        return model

    def _warmup(self):
        """Warmup model with dummy input"""
        logger.info("Warming up model...")
        dummy = np.zeros((640, 640, 3), dtype=np.uint8)
        _ = self.detect(dummy)
        logger.info("✓ Warmup complete")

    @torch.no_grad()
    def detect_tensor(self, batch_u8_bgr, max_det: int = 64):
        """
        GPU-frontend batch detection: preprocessing (RGB, resize, pad, /255)
        runs on the GPU, no per-frame CPU work.

        Args:
            batch_u8_bgr: (B, 3, H, W) uint8 BGR tensor on the model's device,
                          full-resolution, already rotated upright
            max_det: max detections per frame

        Returns:
            List (per frame) of (x1, y1, x2, y2, conf) in full-resolution coords
        """
        try:
            from ultralytics.utils.nms import non_max_suppression
        except ImportError:  # older ultralytics
            from ultralytics.utils.ops import non_max_suppression
        import torch.nn.functional as F

        B, _, H, W = batch_u8_bgr.shape
        scale = 640.0 / max(H, W)
        nh, nw = int(round(H * scale)), int(round(W * scale))

        t = batch_u8_bgr[:, [2, 1, 0]].float().div_(255.0)
        t = F.interpolate(t, size=(nh, nw), mode='bilinear', align_corners=False)
        # pad bottom/right to a multiple of 32 so the box mapping stays trivial
        ph = (32 - nh % 32) % 32
        pw = (32 - nw % 32) % 32
        if ph or pw:
            t = F.pad(t, (0, pw, 0, ph), value=0.447)

        raw = self.model.model  # underlying (fused) DetectionModel
        with torch.autocast('cuda', dtype=torch.float16, enabled=self.fp16):
            preds = raw(t)
        if isinstance(preds, (list, tuple)):
            preds = preds[0]
        preds = preds.float()
        dets = non_max_suppression(
            preds, conf_thres=self.conf_threshold, iou_thres=0.45, max_det=max_det)

        out = []
        for d in dets:
            if d is None or len(d) == 0:
                out.append([])
                continue
            d = d.float().cpu().numpy()
            boxes = d[:, :4] / scale
            boxes[:, 0::2] = boxes[:, 0::2].clip(0, W - 1)
            boxes[:, 1::2] = boxes[:, 1::2].clip(0, H - 1)
            out.append([
                (int(b[0]), int(b[1]), int(b[2]), int(b[3]), float(c))
                for b, c in zip(boxes, d[:, 4]) if b[2] > b[0] and b[3] > b[1]
            ])
        return out

    def detect(
        self,
        frame: np.ndarray,
        return_crops: bool = False
    ) -> List[Tuple[int, int, int, int, float]]:
        """
        Detect faces in frame
        
        Args:
            frame: Input image (BGR)
            return_crops: If True, return face crops as well
            
        Returns:
            List of (x1, y1, x2, y2, confidence) tuples
            Or List of ((x1, y1, x2, y2, conf), crop) if return_crops=True
        """
        # Run detection
        results = self.model.predict(
            frame,
            conf=self.conf_threshold,
            verbose=False,
            device=self.device
        )[0]
        
        detections = []
        
        if results.boxes is not None and len(results.boxes) > 0:
            boxes = results.boxes.xyxy.cpu().numpy()  # x1, y1, x2, y2
            confs = results.boxes.conf.cpu().numpy()
            
            for box, conf in zip(boxes, confs):
                x1, y1, x2, y2 = map(int, box)
                
                # Validate box
                if x2 <= x1 or y2 <= y1:
                    continue
                
                if return_crops:
                    crop = frame[y1:y2, x1:x2].copy()
                    detections.append(((x1, y1, x2, y2, float(conf)), crop))
                else:
                    detections.append((x1, y1, x2, y2, float(conf)))
        
        return detections

    def detect_batch(
        self,
        frames: List[np.ndarray],
        return_crops: bool = False
    ) -> List[List[Tuple[int, int, int, int, float]]]:
        """
        Batch detection (faster for multiple frames)
        
        Args:
            frames: List of images
            return_crops: Return crops or not
            
        Returns:
            List of detection lists (one per frame)
        """
        # YOLO batch inference
        results = self.model.predict(
            frames,
            conf=self.conf_threshold,
            verbose=False,
            device=self.device
        )
        
        all_detections = []
        
        for frame, result in zip(frames, results):
            frame_detections = []
            
            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes.xyxy.cpu().numpy()
                confs = result.boxes.conf.cpu().numpy()
                
                for box, conf in zip(boxes, confs):
                    x1, y1, x2, y2 = map(int, box)
                    
                    if x2 <= x1 or y2 <= y1:
                        continue
                    
                    if return_crops:
                        crop = frame[y1:y2, x1:x2].copy()
                        frame_detections.append(((x1, y1, x2, y2, float(conf)), crop))
                    else:
                        frame_detections.append((x1, y1, x2, y2, float(conf)))
            
            all_detections.append(frame_detections)
        
        return all_detections

    def get_crops(
        self,
        frame: np.ndarray,
        boxes: List[Tuple[int, int, int, int]]
    ) -> List[np.ndarray]:
        """
        Extract face crops from boxes
        
        Args:
            frame: Input image
            boxes: List of (x1, y1, x2, y2) boxes
            
        Returns:
            List of face crops
        """
        crops = []
        for x1, y1, x2, y2 in boxes:
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
            
            if x2 > x1 and y2 > y1:
                crop = frame[y1:y2, x1:x2].copy()
                crops.append(crop)
        
        return crops


# Convenience function
def create_face_detector(
    model_name: str = 'yolov11n-face',
    conf_threshold: float = 0.5,
    device: str = 'cuda'
) -> FaceDetector:
    """
    Create face detector with specified model
    
    Recommended models:
    - 'yolov11n-face': Latest, best accuracy, fast (RECOMMENDED)
    - 'yolov11s-face': Better accuracy, slightly slower
    - 'yolov8n-face': Older, but very fast
    """
    return FaceDetector(
        model_name=model_name,
        conf_threshold=conf_threshold,
        device=device
    )