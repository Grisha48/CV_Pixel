"""
Main pipeline for gaze tracking in videos + DeepFace attributes
Combines face detection, tracking, head pose estimation, and age/gender/emotion analysis
"""
import cv2
import numpy as np
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional
from dataclasses import dataclass, asdict
from collections import defaultdict
import logging
from tqdm import tqdm
import torch

from face_detector import FaceDetector
from byte_tracker import ByteTracker, STrack
from head_pose_estimator import HeadPoseEstimator
from face_attributes import FaceAttributeAnalyzer  # <— NEW

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class TrackMetrics:
    """Metrics for a single track"""
    track_id: int
    total_frames: int
    frames_looking_at_camera: int
    time_looking_at_camera: float  # seconds
    percentage_looking_at_camera: float
    first_frame: int
    last_frame: int
    average_yaw: float
    average_pitch: float
    average_roll: float
    # NEW: attributes summary
    average_age: Optional[float]
    gender_mode: Optional[str]
    top_emotion: Optional[str]
    emotion_distribution: Dict[str, float]


@dataclass
class VideoMetrics:
    """Overall video processing metrics"""
    input_file: str
    output_file: str
    total_frames: int
    fps: float
    processing_time: float
    processing_fps: float
    total_tracks: int
    tracks: List[TrackMetrics]


class GazeTrackingPipeline:
    """Main pipeline for gaze tracking in videos"""

    def __init__(
        self,
        face_model_path: Optional[str] = None,
        device: str = 'cuda',
        batch_size: int = 8,
        yaw_threshold: float = 15.0,
        pitch_threshold: float = 10.0,
        # DeepFace attributes:
        enable_attributes: bool = True,
        attr_stride: int = 6,               # считать раз в N кадров на трек
        attr_smooth_alpha: float = 0.5,     # EMA сглаживание
        min_face_size: int = 80,            # минимальный размер кропа (min(h, w))
        deepface_backend: str = 'skip',     # 'skip' т.к. кропы уже готовы
        rotate: int = 0,                    # 0/90/180/270 — поворот кадра по часовой (камера сумки стоит боком)
        attrs_backend: str = 'onnx',        # 'onnx' (genderage, быстрый) | 'deepface' (age/gender/emotion, тяжёлый)
        detect_stride: int = 2              # обрабатывать каждый N-й кадр (пропущенные не декодируются)
    ):
        """
        Initialize gaze tracking pipeline

        Args:
            face_model_path: Path to YOLOv8-face weights
            device: Device for inference
            batch_size: Batch size for processing
            yaw_threshold: Yaw threshold for "looking at camera"
            pitch_threshold: Pitch threshold for "looking at camera"
            enable_attributes: включить/выключить расчёт возраста/пола/эмоций
            attr_stride: считать атрибуты не на каждом кадре, а раз в N
            attr_smooth_alpha: коэффициент EMA для сглаживания
            min_face_size: игнорировать слишком маленькие лица
            deepface_backend: backend DeepFace (рекомендуется 'skip')
        """
        self.device = device
        self.batch_size = batch_size
        self.yaw_threshold = yaw_threshold
        self.pitch_threshold = pitch_threshold

        if rotate not in (0, 90, 180, 270):
            raise ValueError("rotate must be 0, 90, 180 or 270")
        self._rotate_code = {
            0: None,
            90: cv2.ROTATE_90_CLOCKWISE,
            180: cv2.ROTATE_180,
            270: cv2.ROTATE_90_COUNTERCLOCKWISE
        }[rotate]
        # torch.rot90 k equivalent (np/torch rot90 k=1 is counter-clockwise)
        self._torch_rot_k = {0: 0, 90: 3, 180: 2, 270: 1}[rotate]

        self.detect_stride = max(1, int(detect_stride))

        self.enable_attributes = enable_attributes
        self.attr_stride = max(1, int(attr_stride))
        self.attr_smooth_alpha = float(attr_smooth_alpha)
        self.min_face_size = int(min_face_size)
        self.deepface_backend = deepface_backend

        # Check CUDA availability
        if device == 'cuda' and not torch.cuda.is_available():
            logger.warning("CUDA not available, falling back to CPU")
            self.device = 'cpu'
        else:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            logger.info(f"Using device: {self.device}")
            if self.device == 'cuda':
                logger.info(f"GPU: {torch.cuda.get_device_name()}")
                logger.info(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

        # Initialize components
        logger.info("Initializing face detector...")
        self.face_detector = FaceDetector(
            model_path=face_model_path,
            device=self.device,
            conf_threshold=0.5
        )

        logger.info("Initializing tracker...")
        # Параметры подобраны на реальных записях сумок (A/B, 2026-08-29):
        # камера трясётся — Калман-экстраполяция вредит, мягкий IoU-гейт и
        # длинный буфер дают вдвое меньше фрагментации ID.
        # track_buffer подобран как 2.4 с реального времени (60 кадров @25fps);
        # при прореженной детекции пересчитывается в обработанные кадры.
        # match_thresh мягче при stride>1: лица сдвигаются сильнее между
        # обрабатываемыми кадрами.
        self.tracker = ByteTracker(
            track_thresh=0.5,
            track_buffer=max(15, 60 // self.detect_stride),
            match_thresh=0.9 if self.detect_stride == 1 else 0.95,
            use_kalman=False
        )

        logger.info("Initializing head pose estimator...")
        self.head_pose_estimator = HeadPoseEstimator(
            device=self.device
        )

        # Attribute analyzer: ONNX genderage (fast, age+gender) or DeepFace (adds emotion)
        self.attr_analyzer = None
        if self.enable_attributes:
            if attrs_backend == 'onnx':
                from face_attributes_onnx import OnnxAttributeAnalyzer
                logger.info("Initializing ONNX genderage attribute analyzer...")
                self.attr_analyzer = OnnxAttributeAnalyzer()
            else:
                logger.info("Initializing DeepFace attribute analyzer...")
                self.attr_analyzer = FaceAttributeAnalyzer(
                    actions=('age', 'gender', 'emotion'),
                    detector_backend=self.deepface_backend,
                    enforce_detection=False
                )

        # Track data storage
        # Добавляем контейнер для атрибутов:
        # - EMA возраста (float)
        # - гистограмма пола (голосование по dominant_gender)
        # - EMA распределения эмоций (dict[str->float])
        # - last_attr_frame (последний кадр, когда считали DeepFace)
        self.track_data: Dict[int, Dict[str, Any]] = defaultdict(lambda: {
            'frames': [],
            'poses': [],
            'looking_at_camera': [],
            'boxes': [],
            'attr': {
                'age_ema': None,
                'gender_votes': {'Man': 0, 'Woman': 0},
                'emotion_ema': {},          # dict: emotion -> score (EMA)
                'last_attr_frame': -10**9
            }
        })

    def process_video(
        self,
        input_path: str,
        output_path: str,
        save_visualization: bool = True,
        show_progress: bool = True
    ) -> VideoMetrics:
        """
        Process video file and generate metrics

        Args:
            input_path: Path to input video
            output_path: Path to output video
            save_visualization: Whether to save annotated video
            show_progress: Whether to show progress bar

        Returns:
            VideoMetrics object with processing results
        """
        logger.info(f"Processing video: {input_path}")
        start_time = time.time()

        # Open video
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {input_path}")

        # Get video properties.
        # Raw .h264 elementary streams (bag camera chunks) carry no reliable
        # fps/frame-count metadata — fall back to the known camera rate.
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps != fps or fps <= 0 or fps > 240:
            logger.warning(f"Unreliable FPS from container ({fps}), assuming 25")
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames <= 0:
            total_frames = 0  # unknown (raw stream)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if self._rotate_code in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
            width, height = height, width

        logger.info(f"Video info: {width}x{height}, {fps} FPS, {total_frames} frames")

        # Prepare output video writer
        out_writer = None
        if save_visualization:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out_writer = cv2.VideoWriter(
                output_path, fourcc, fps / self.detect_stride, (width, height))

        # Process frames
        frame_buffer = []
        frame_indices = []

        progress_bar = tqdm(total=total_frames or None, desc="Processing frames") if show_progress else None

        # Fast path: rotation + all model preprocessing happen on the GPU;
        # frames are read unrotated. CPU path rotates each frame here.
        use_fast = self.device == 'cuda'

        frame_idx = 0
        while True:
            # Пропускаемые кадры только захватываем (grab) — без декодирования
            # в BGR это в разы дешевле; frame_idx всегда считает РЕАЛЬНЫЕ кадры,
            # так что все тайминги в метриках остаются честными.
            if frame_idx % self.detect_stride != 0:
                if not cap.grab():
                    break
                if progress_bar is not None:
                    progress_bar.update(1)
                frame_idx += 1
                continue

            ret, frame = cap.read()
            if not ret:
                break

            if not use_fast and self._rotate_code is not None:
                frame = cv2.rotate(frame, self._rotate_code)

            frame_buffer.append(frame)
            frame_indices.append(frame_idx)

            if len(frame_buffer) >= self.batch_size:
                if use_fast:
                    self._process_frame_batch_fast(frame_buffer, frame_indices, out_writer)
                else:
                    self._process_frame_batch(frame_buffer, frame_indices, out_writer)
                frame_buffer = []
                frame_indices = []

            if progress_bar is not None:
                progress_bar.update(1)

            frame_idx += 1

        # Flush the tail batch (frame count from the container can't be trusted)
        if frame_buffer:
            if use_fast:
                self._process_frame_batch_fast(frame_buffer, frame_indices, out_writer)
            else:
                self._process_frame_batch(frame_buffer, frame_indices, out_writer)

        total_frames = frame_idx

        # Cleanup
        cap.release()
        if out_writer:
            out_writer.release()

        if progress_bar is not None:
            progress_bar.close()

        # Calculate metrics
        processing_time = time.time() - start_time
        metrics = self._calculate_metrics(
            input_path, output_path, total_frames, fps, processing_time
        )

        logger.info(f"Processing completed in {processing_time:.2f} seconds")
        logger.info(f"Processing FPS: {metrics.processing_fps:.2f}")

        return metrics

    @staticmethod
    def _attr_window(bbox, frame_h: int, frame_w: int):
        """insightface-style genderage window: square of 1.5x the face box"""
        x1, y1, x2, y2 = bbox
        w, h = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        half = max(w, h) * 1.5 / 2
        ax1 = max(0, int(cx - half))
        ay1 = max(0, int(cy - half))
        ax2 = min(frame_w, int(cx + half))
        ay2 = min(frame_h, int(cy + half))
        return ax1, ay1, ax2, ay2

    def _process_frame_batch_fast(
        self,
        frames: List[np.ndarray],
        frame_indices: List[int],
        out_writer: Optional[cv2.VideoWriter] = None
    ):
        """
        GPU-frontend batch processing: frames are uploaded once as a uint8
        tensor; rotation, detector preprocessing and pose preprocessing all
        run on the GPU. Per-frame CPU work is only decode + tracker update.
        """
        batch = torch.from_numpy(np.stack(frames)).to('cuda', non_blocking=True)
        batch = batch.permute(0, 3, 1, 2)  # B,C,H,W uint8 BGR
        if self._torch_rot_k:
            batch = torch.rot90(batch, self._torch_rot_k, dims=(2, 3))
        batch = batch.contiguous()
        _, _, fh, fw = batch.shape

        detections = self.face_detector.detect_tensor(batch)

        # Pass 1: tracker per frame (sequential, cheap) + collect ALL pose crops
        # across the batch so the pose network runs once per batch, not per frame.
        frame_tracks: List[List[STrack]] = []
        all_crops = []
        crop_counts = []
        for bi, frame_dets in enumerate(detections):
            if frame_dets:
                boxes = np.array([[x1, y1, x2, y2] for x1, y1, x2, y2, _ in frame_dets])
                scores = np.array([conf for *_, conf in frame_dets])
            else:
                boxes = np.empty((0, 4))
                scores = np.empty((0,))

            tracks = self.tracker.update(boxes, scores)

            valid_tracks: List[STrack] = []
            n = 0
            for track in tracks:
                x1, y1, x2, y2 = track.bbox.astype(int)
                x1i, y1i = max(0, x1 - 20), max(0, y1 - 20)
                x2i, y2i = min(fw, x2 + 20), min(fh, y2 + 20)
                if x2i > x1i and y2i > y1i:
                    all_crops.append(batch[bi, :, y1i:y2i, x1i:x2i])
                    valid_tracks.append(track)
                    n += 1
            frame_tracks.append(valid_tracks)
            crop_counts.append(n)

        all_poses = self.head_pose_estimator.estimate_batch_gpu(all_crops) if all_crops else []

        # Pass 2: distribute results, attributes, viz
        pose_ptr = 0
        for bi, frame_idx in enumerate(frame_indices):
            valid_tracks = frame_tracks[bi]
            poses = all_poses[pose_ptr:pose_ptr + crop_counts[bi]]
            pose_ptr += crop_counts[bi]

            # Attributes (age/gender) on stride, 1.5x window, CPU (модель лёгкая)
            if self.enable_attributes and self.attr_analyzer is not None and valid_tracks:
                crops_for_attr, tracks_for_attr = [], []
                for track in valid_tracks:
                    x1, y1, x2, y2 = track.bbox.astype(int)
                    if min(x2 - x1, y2 - y1) < self.min_face_size:
                        continue
                    last_f = self.track_data[track.track_id]['attr']['last_attr_frame']
                    if frame_idx - last_f >= self.attr_stride or last_f < 0:
                        ax1, ay1, ax2, ay2 = self._attr_window((x1, y1, x2, y2), fh, fw)
                        crop_np = batch[bi, :, ay1:ay2, ax1:ax2].permute(1, 2, 0).cpu().numpy()
                        crops_for_attr.append(np.ascontiguousarray(crop_np))
                        tracks_for_attr.append(track)
                if crops_for_attr:
                    analyzed = self.attr_analyzer.analyze_batch(crops_for_attr)
                    for tr, res in zip(tracks_for_attr, analyzed):
                        self._update_track_attributes(tr.track_id, frame_idx, res)

            # Visualization needs a CPU frame — rotate lazily (demo mode only)
            vis_frame = None
            if out_writer:
                vis_frame = frames[bi]
                if self._rotate_code is not None:
                    vis_frame = cv2.rotate(vis_frame, self._rotate_code)

            for (track, pose) in zip(valid_tracks, poses):
                yaw, pitch, roll = pose
                looking_at_camera = HeadPoseEstimator.is_looking_at_camera(
                    yaw, pitch, self.yaw_threshold, self.pitch_threshold
                )
                tdata = self.track_data[track.track_id]
                tdata['frames'].append(frame_idx)
                tdata['poses'].append((yaw, pitch, roll))
                tdata['looking_at_camera'].append(looking_at_camera)
                tdata['boxes'].append(track.bbox)

                if vis_frame is not None:
                    self._draw_track_info(
                        frame=vis_frame, track=track,
                        yaw=yaw, pitch=pitch, roll=roll,
                        looking_at_camera=looking_at_camera,
                        attrs=self._current_attrs_snapshot(track.track_id)
                    )

            if out_writer and vis_frame is not None:
                out_writer.write(vis_frame)

    def _process_frame_batch(
        self,
        frames: List[np.ndarray],
        frame_indices: List[int],
        out_writer: Optional[cv2.VideoWriter] = None
    ):
        """Process batch of frames"""
        # Batch face detection
        detections = self.face_detector.detect_batch(frames)

        # Process each frame
        for frame, frame_idx, frame_detections in zip(frames, frame_indices, detections):
            # Convert detections to boxes and scores format for tracker
            if frame_detections:
                boxes = np.array([[x1, y1, x2, y2] for x1, y1, x2, y2, _ in frame_detections])
                scores = np.array([conf for _, _, _, _, conf in frame_detections])
            else:
                boxes = np.empty((0, 4))
                scores = np.empty((0,))
            
            # Update tracker
            tracks = self.tracker.update(boxes, scores)

            # Prepare crops for head pose and attributes
            face_crops: List[np.ndarray] = []
            valid_tracks: List[STrack] = []

            for track in tracks:
                x1, y1, x2, y2 = track.bbox.astype(int)

                pad = 20
                x1i = max(0, x1 - pad)
                y1i = max(0, y1 - pad)
                x2i = min(frame.shape[1], x2 + pad)
                y2i = min(frame.shape[0], y2 + pad)

                face_crop = frame[y1i:y2i, x1i:x2i]
                if face_crop.size > 0:
                    face_crops.append(face_crop)
                    valid_tracks.append(track)

            # Batch head pose estimation
            poses: List[Tuple[float, float, float]] = []
            if face_crops:
                poses = self.head_pose_estimator.estimate_batch(face_crops)

            # Optionally: compute attributes (DeepFace) for a subset by stride
            attr_results: Dict[int, Optional[Dict[str, float]]] = {}
            if self.enable_attributes and self.attr_analyzer is not None and face_crops:
                crops_for_attr: List[np.ndarray] = []
                tracks_for_attr: List[STrack] = []

                # Выбираем только треки, которым пора обновить атрибуты
                for track, crop in zip(valid_tracks, face_crops):
                    h, w = crop.shape[:2]
                    if min(h, w) < self.min_face_size:
                        continue  # слишком маленькое лицо — пропускаем
                    last_f = self.track_data[track.track_id]['attr']['last_attr_frame']
                    if frame_idx - last_f >= self.attr_stride or last_f < 0:
                        ax1, ay1, ax2, ay2 = self._attr_window(
                            track.bbox, frame.shape[0], frame.shape[1])
                        crops_for_attr.append(frame[ay1:ay2, ax1:ax2])
                        tracks_for_attr.append(track)

                if crops_for_attr:
                    analyzed = self.attr_analyzer.analyze_batch(crops_for_attr)
                    for tr, res in zip(tracks_for_attr, analyzed):
                        self._update_track_attributes(tr.track_id, frame_idx, res)

            # Process results: store and draw
            for (track, pose) in zip(valid_tracks, poses):
                yaw, pitch, roll = pose
                looking_at_camera = HeadPoseEstimator.is_looking_at_camera(
                    yaw, pitch, self.yaw_threshold, self.pitch_threshold
                )

                tdata = self.track_data[track.track_id]
                tdata['frames'].append(frame_idx)
                tdata['poses'].append((yaw, pitch, roll))
                tdata['looking_at_camera'].append(looking_at_camera)
                tdata['boxes'].append(track.bbox)

                if out_writer:
                    self._draw_track_info(
                        frame=frame,
                        track=track,
                        yaw=yaw,
                        pitch=pitch,
                        roll=roll,
                        looking_at_camera=looking_at_camera,
                        attrs=self._current_attrs_snapshot(track.track_id)
                    )

            if out_writer:
                out_writer.write(frame)

    def _ema_update(self, prev: Optional[float], new: Optional[float]) -> Optional[float]:
        if new is None:
            return prev
        if prev is None:
            return float(new)
        return self.attr_smooth_alpha * float(new) + (1.0 - self.attr_smooth_alpha) * float(prev)

    def _ema_update_dist(self, prev: Dict[str, float], new: Dict[str, float]) -> Dict[str, float]:
        # нормализуем new
        s = sum(float(v) for v in new.values()) or 1.0
        new_norm = {k: float(v) / s for k, v in new.items()}

        # объединяем ключи
        keys = set(prev.keys()) | set(new_norm.keys())
        out = {}
        for k in keys:
            pv = prev.get(k, 0.0)
            nv = new_norm.get(k, 0.0)
            out[k] = self.attr_smooth_alpha * nv + (1.0 - self.attr_smooth_alpha) * pv
        # нормализация
        s2 = sum(out.values()) or 1.0
        for k in out:
            out[k] /= s2
        return out

    def _update_track_attributes(self, track_id: int, frame_idx: int, res: Optional[Dict[str, any]]):
        attr = self.track_data[track_id]['attr']
        attr['last_attr_frame'] = frame_idx

        if res is None:
            return

        # age EMA
        attr['age_ema'] = self._ema_update(attr.get('age_ema'), res.get('age'))

        # gender voting (по dominant_gender)
        dom_gender = res.get('gender', None) or res.get('dominant_gender', None)
        if isinstance(dom_gender, str) and dom_gender in ('Man', 'Woman'):
            attr['gender_votes'][dom_gender] = attr['gender_votes'].get(dom_gender, 0) + 1

        # emotions EMA
        emo_scores = res.get('emotion_scores', {})
        if isinstance(emo_scores, dict) and emo_scores:
            attr['emotion_ema'] = self._ema_update_dist(attr.get('emotion_ema', {}), emo_scores)

    def _current_attrs_snapshot(self, track_id: int) -> Dict[str, Optional[str]]:
        """Снимок для рисования и краткой подписи"""
        attr = self.track_data[track_id]['attr']
        age = attr.get('age_ema', None)

        gv = attr.get('gender_votes', {})
        gender_mode = None
        if gv:
            # mode по голосам
            gender_mode = max(gv.items(), key=lambda x: x[1])[0] if (gv.get('Man', 0) + gv.get('Woman', 0)) > 0 else None

        emo = attr.get('emotion_ema', {})
        top_emotion = None
        top_emotion_p = None
        if emo:
            top_emotion, top_emotion_p = max(emo.items(), key=lambda x: x[1])

        return {
            'age': f"{age:.0f}" if isinstance(age, (int, float)) else None,
            'gender': gender_mode,
            'top_emotion': f"{top_emotion} ({top_emotion_p:.2f})" if top_emotion is not None else None
        }

    def _draw_track_info(
        self,
        frame: np.ndarray,
        track: STrack,
        yaw: float,
        pitch: float,
        roll: float,
        looking_at_camera: bool,
        attrs: Optional[Dict[str, Optional[str]]] = None
    ):
        """Draw tracking, pose, and attributes on frame"""
        x1, y1, x2, y2 = track.bbox.astype(int)

        # Color based on gaze direction
        color = (0, 255, 0) if looking_at_camera else (0, 0, 255)

        # Draw bounding box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Draw track ID
        label = f"ID: {track.track_id}"
        cv2.putText(frame, label, (x1, max(0, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Pose
        pose_text = f"Y:{yaw:.1f} P:{pitch:.1f}"
        cv2.putText(frame, pose_text, (x1, y2 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

        # Attributes line
        if attrs:
            parts = []
            if attrs.get('gender'):
                parts.append('M' if attrs['gender'] == 'Man' else 'F')
            if attrs.get('age'):
                parts.append(f"{attrs['age']}y")
            if attrs.get('top_emotion'):
                parts.append(attrs['top_emotion'])
            if parts:
                cv2.putText(frame, " | ".join(parts), (x1, y2 + 38),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2)

        # Draw head pose axis
        center = ((x1 + x2) // 2, (y1 + y2) // 2)
        HeadPoseEstimator.draw_axis_custom(frame, yaw, pitch, roll, center, size=50)

    def _calculate_metrics(
        self,
        input_path: str,
        output_path: str,
        total_frames: int,
        fps: float,
        processing_time: float
    ) -> VideoMetrics:
        """Calculate final metrics"""
        track_metrics: List[TrackMetrics] = []

        for track_id, data in self.track_data.items():
            if len(data['frames']) == 0:
                continue

            frames_looking = sum(bool(x) for x in data['looking_at_camera'])
            total_track_frames = len(data['frames'])

            poses_array = np.array(data['poses'])
            avg_yaw = float(poses_array[:, 0].mean()) if poses_array.size else 0.0
            avg_pitch = float(poses_array[:, 1].mean()) if poses_array.size else 0.0
            avg_roll = float(poses_array[:, 2].mean()) if poses_array.size else 0.0

            # Attributes summary
            attr = data.get('attr', {})
            avg_age = float(attr.get('age_ema')) if attr.get('age_ema') is not None else None

            gv = attr.get('gender_votes', {})
            gender_mode = None
            if gv and (gv.get('Man', 0) + gv.get('Woman', 0) > 0):
                gender_mode = max(gv.items(), key=lambda x: x[1])[0]

            emo = attr.get('emotion_ema', {})
            top_emotion = None
            if emo:
                top_emotion = max(emo.items(), key=lambda x: x[1])[0]
            emotion_distribution = {k: float(v) for k, v in emo.items()} if emo else {}

            track_metric = TrackMetrics(
                track_id=track_id,
                total_frames=total_track_frames,
                frames_looking_at_camera=frames_looking,
                time_looking_at_camera=frames_looking * self.detect_stride / fps if fps > 0 else 0.0,
                percentage_looking_at_camera=(frames_looking / total_track_frames) * 100 if total_track_frames > 0 else 0.0,
                first_frame=int(min(data['frames'])),
                last_frame=int(max(data['frames'])),
                average_yaw=avg_yaw,
                average_pitch=avg_pitch,
                average_roll=avg_roll,
                average_age=avg_age,
                gender_mode=gender_mode,
                top_emotion=top_emotion,
                emotion_distribution=emotion_distribution
            )
            track_metrics.append(track_metric)

        track_metrics.sort(key=lambda x: x.track_id)

        return VideoMetrics(
            input_file=input_path,
            output_file=output_path,
            total_frames=total_frames,
            fps=fps,
            processing_time=processing_time,
            processing_fps=(total_frames / processing_time) if processing_time > 0 else 0.0,
            total_tracks=len(track_metrics),
            tracks=track_metrics
        )

    # ------------------------- Бизнес-отчёт (v2) -------------------------

    AGE_GROUPS = ((0, 17, '<18'), (18, 24, '18-24'), (25, 34, '25-34'),
                  (35, 44, '35-44'), (45, 54, '45-54'), (55, 200, '55+'))

    MIN_PERSON_SECONDS = 0.5    # короче — считаем шумом (brief_detections)
    MIN_GLANCE_SECONDS = 0.2    # порог "взглянул"
    MIN_ENGAGED_SECONDS = 1.0   # порог "вовлечён"
    MIN_GENDER_VOTES = 2        # минимум измерений для вердикта по полу
    MIN_GENDER_CONF = 0.6       # доля голосов за победивший пол

    @staticmethod
    def _smooth_bool(seq: List[bool]) -> List[bool]:
        """Медиана по окну 3 — убирает мерцание вокруг порога углов"""
        if len(seq) < 3:
            return list(seq)
        out = [seq[0]]
        for i in range(1, len(seq) - 1):
            out.append((seq[i - 1] + seq[i] + seq[i + 1]) >= 2)
        out.append(seq[-1])
        return out

    @classmethod
    def _age_group(cls, age: Optional[float]) -> Optional[str]:
        if age is None:
            return None
        for lo, hi, name in cls.AGE_GROUPS:
            if lo <= age <= hi:
                return name
        return None

    def build_report(self, metrics: VideoMetrics) -> Dict[str, Any]:
        """Отчёт по аудитории: сколько людей, кто и сколько секунд смотрел."""
        fps = metrics.fps or 25.0
        dt = self.detect_stride / fps  # секунд на один обработанный кадр

        people = []
        brief = 0
        for tid, d in self.track_data.items():
            n_samples = len(d['frames'])
            if n_samples == 0:
                continue
            time_in_frame = n_samples * dt
            if time_in_frame < self.MIN_PERSON_SECONDS:
                brief += 1
                continue

            look = self._smooth_bool([bool(x) for x in d['looking_at_camera']])
            attention_s = sum(look) * dt

            # самый длинный непрерывный взгляд
            best_run = run = 0
            for v in look:
                run = run + 1 if v else 0
                best_run = max(best_run, run)

            attr = d.get('attr', {})
            gv = attr.get('gender_votes', {})
            votes = gv.get('Man', 0) + gv.get('Woman', 0)
            gender = None
            if votes >= self.MIN_GENDER_VOTES:
                top, cnt = max(gv.items(), key=lambda x: x[1])
                if cnt / votes >= self.MIN_GENDER_CONF:
                    gender = 'male' if top == 'Man' else 'female'

            age = attr.get('age_ema')
            poses = np.array(d['poses']) if d['poses'] else np.zeros((0, 3))

            people.append({
                'person_id': tid,
                'appeared_at_s': round(min(d['frames']) / fps, 2),
                'left_at_s': round(max(d['frames']) / fps, 2),
                'time_in_frame_s': round(time_in_frame, 2),
                'attention_s': round(attention_s, 2),
                'attention_share_pct': round(100 * attention_s / time_in_frame, 1),
                'max_continuous_look_s': round(best_run * dt, 2),
                'gender': gender,
                'age': round(float(age)) if age is not None else None,
                'age_group': self._age_group(age),
                'avg_yaw_deg': round(float(poses[:, 0].mean()), 1) if len(poses) else None,
                'avg_pitch_deg': round(float(poses[:, 1].mean()), 1) if len(poses) else None,
            })

        people.sort(key=lambda p: -p['attention_s'])

        viewers = [p for p in people if p['attention_s'] >= self.MIN_GLANCE_SECONDS]
        engaged = [p for p in people if p['attention_s'] >= self.MIN_ENGAGED_SECONDS]
        total_attention = sum(p['attention_s'] for p in people)

        by_gender = {'male': 0, 'female': 0, 'unknown': 0}
        by_age: Dict[str, int] = {}
        for p in people:
            by_gender[p['gender'] or 'unknown'] += 1
            if p['age_group']:
                by_age[p['age_group']] = by_age.get(p['age_group'], 0) + 1

        duration_s = metrics.total_frames / fps if fps else 0.0
        return {
            'video': {
                'file': metrics.input_file,
                'duration_s': round(duration_s, 1),
                'camera_fps': round(fps, 2),
                'frames': metrics.total_frames,
                'detect_stride': self.detect_stride,
            },
            'processing': {
                'time_s': round(metrics.processing_time, 2),
                'fps': round(metrics.processing_fps, 1),
                'realtime_factor': round(metrics.processing_fps / fps, 1) if fps else None,
            },
            'audience': {
                'unique_people': len(people),
                'brief_detections_filtered': brief,
                'viewers': len(viewers),
                'engaged_viewers_1s_plus': len(engaged),
                'view_rate_pct': round(100 * len(viewers) / len(people), 1) if people else 0.0,
                'total_attention_s': round(total_attention, 1),
                'avg_attention_per_viewer_s': round(
                    sum(p['attention_s'] for p in viewers) / len(viewers), 2) if viewers else 0.0,
                'attention_s_per_minute': round(total_attention / (duration_s / 60), 2) if duration_s else 0.0,
                'by_gender': by_gender,
                'by_age_group': dict(sorted(by_age.items())),
            },
            'people': people,
        }

    def save_metrics(self, metrics: VideoMetrics, output_path: str):
        """Save audience report (v2) to JSON file"""
        report = self.build_report(metrics)
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2, ensure_ascii=False, default=str)
        logger.info(f"Report saved to {output_path}")


def main():
    """Main function for CLI usage"""
    import argparse

    parser = argparse.ArgumentParser(description='Gaze Tracking Pipeline with DeepFace attributes')
    parser.add_argument('input', help='Input video path')
    parser.add_argument('--output', default='output.mp4', help='Output video path')
    parser.add_argument('--metrics', default='metrics.json', help='Metrics JSON path')
    default_face_model = Path(__file__).resolve().parent / 'yolov11n-face.pt'
    parser.add_argument('--face-model',
                        default=str(default_face_model) if default_face_model.is_file() else None,
                        help='Path to YOLO face model (.pt)')
    parser.add_argument('--device', default='cuda', help='Device (cuda/cpu)')
    parser.add_argument('--batch-size', type=int, default=8, help='Batch size')
    parser.add_argument('--yaw-threshold', type=float, default=15.0, help='Yaw threshold')
    parser.add_argument('--pitch-threshold', type=float, default=10.0, help='Pitch threshold')

    # NEW: attributes args
    parser.add_argument('--no-attrs', action='store_true', help='Disable DeepFace attributes')
    parser.add_argument('--attr-stride', type=int, default=6, help='Frames between DeepFace evaluations per track')
    parser.add_argument('--attr-alpha', type=float, default=0.5, help='EMA smoothing alpha for attributes [0..1]')
    parser.add_argument('--min-face', type=int, default=80, help='Minimal face crop size (pixels)')
    parser.add_argument('--df-backend', default='skip', help='DeepFace detector backend (use "skip")')
    parser.add_argument('--attrs-backend', default='onnx', choices=['onnx', 'deepface'],
                        help='Age/gender backend: onnx (fast, default) or deepface (adds emotion)')

    parser.add_argument('--no-viz', action='store_true', help='Skip visualization')
    parser.add_argument('--rotate', type=int, default=0, choices=[0, 90, 180, 270],
                        help='Rotate frames clockwise before processing (bag cameras are mounted sideways)')
    parser.add_argument('--detect-stride', type=int, default=2,
                        help='Process every N-th frame (skipped frames are not even decoded)')

    args = parser.parse_args()

    # Initialize pipeline
    pipeline = GazeTrackingPipeline(
        face_model_path=args.face_model,
        device=args.device,
        batch_size=args.batch_size,
        yaw_threshold=args.yaw_threshold,
        pitch_threshold=args.pitch_threshold,
        enable_attributes=not args.no_attrs,
        attr_stride=args.attr_stride,
        attr_smooth_alpha=args.attr_alpha,
        min_face_size=args.min_face,
        deepface_backend=args.df_backend,
        rotate=args.rotate,
        attrs_backend=args.attrs_backend,
        detect_stride=args.detect_stride
    )

    # Process video
    metrics = pipeline.process_video(
        args.input,
        args.output,
        save_visualization=not args.no_viz
    )

    # Save metrics
    pipeline.save_metrics(metrics, args.metrics)

    # Print summary
    print("\n" + "="*50)
    print("PROCESSING SUMMARY")
    print("="*50)
    print(f"Total tracks detected: {metrics.total_tracks}")
    print(f"Processing FPS: {metrics.processing_fps:.2f}")
    print(f"Processing time: {metrics.processing_time:.2f} seconds")

    # Атрибуты (топ-5 треков по времени взгляда на камеру)
    print("\nTop 5 tracks by time looking at camera:")
    sorted_tracks = sorted(metrics.tracks,
                           key=lambda x: x.time_looking_at_camera,
                           reverse=True)[:5]

    for track in sorted_tracks:
        attr_line = []
        if track.gender_mode:
            attr_line.append('M' if track.gender_mode == 'Man' else 'F')
        if track.average_age is not None:
            attr_line.append(f"{track.average_age:.0f}y")
        if track.top_emotion:
            attr_line.append(track.top_emotion)
        attr_str = (" | " + ", ".join(attr_line)) if attr_line else ""
        print(f"  Track {track.track_id}: {track.time_looking_at_camera:.2f}s "
              f"({track.percentage_looking_at_camera:.1f}%){attr_str}")


if __name__ == "__main__":
    main()
