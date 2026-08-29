"""
Head pose estimation using official SixDRepNet package
Simplified and more reliable implementation
"""
import numpy as np
from typing import List, Tuple, Optional
import cv2
import logging
import torch

# Import official SixDRepNet
from sixdrepnet import SixDRepNet

logger = logging.getLogger(__name__)


class HeadPoseEstimator:
    """Head pose estimation using official SixDRepNet package"""
    
    def __init__(
        self,
        device: str = 'cuda',
        img_size: int = 224,
        fp16: bool = True
    ):
        """
        Initialize head pose estimator
        
        Args:
            device: Device for inference ('cuda' or 'cpu')
            img_size: Input image size for the model
        """
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.img_size = img_size
        self.fp16 = fp16 and self.device == 'cuda'
        
        # Initialize official SixDRepNet model
        # Weights are automatically downloaded
        logger.info("Initializing SixDRepNet (weights will be auto-downloaded)...")
        self.model = SixDRepNet()
        
        logger.info("HeadPoseEstimator initialized successfully")
        
    def estimate_pose(self, face_img: np.ndarray) -> Tuple[float, float, float]:
        """
        Estimate head pose from face image
        
        Args:
            face_img: Face image (H, W, C) in BGR format
            
        Returns:
            yaw, pitch, roll angles in degrees
        """
        try:
            # The official model expects BGR image and returns pitch, yaw, roll
            pitch, yaw, roll = self.model.predict(face_img)

            # predict() returns 1-element arrays; np.asarray().ravel()[0]
            # stays compatible with numpy 2.x scalar-conversion rules
            return (float(np.asarray(yaw).ravel()[0]),
                    float(np.asarray(pitch).ravel()[0]),
                    float(np.asarray(roll).ravel()[0]))

        except Exception as e:
            logger.warning(f"Pose estimation failed: {e}, returning zeros")
            return 0.0, 0.0, 0.0
    
    def estimate_batch(self, face_imgs: List[np.ndarray]) -> List[Tuple[float, float, float]]:
        """
        Estimate head poses for batch of face images.
        Runs a single batched forward pass through the underlying network;
        falls back to per-image predict() if the package internals differ.

        Args:
            face_imgs: List of face images (BGR)

        Returns:
            List of (yaw, pitch, roll) tuples
        """
        if not face_imgs:
            return []

        try:
            return self._estimate_batch_fast(face_imgs)
        except Exception as e:
            logger.warning(f"Batched pose estimation failed ({e}), falling back to per-image")
            return [self.estimate_pose(img) for img in face_imgs]

    @torch.no_grad()
    def estimate_batch_gpu(self, crops_u8_bgr: List["torch.Tensor"]) -> List[Tuple[float, float, float]]:
        """
        Head pose from GPU-resident crops: (3, h, w) uint8 BGR tensor slices.
        Replicates the package preprocessing (short-side resize + center crop
        to 224, ImageNet normalization) entirely on the GPU.
        """
        import torch.nn.functional as F
        from sixdrepnet import utils as sixd_utils

        if not crops_u8_bgr:
            return []

        net = self.model.model
        device = next(net.parameters()).device
        if not hasattr(self, '_norm_mean'):
            self._norm_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(3, 1, 1)
            self._norm_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(3, 1, 1)

        prepped, idxs = [], []
        for i, c in enumerate(crops_u8_bgr):
            if c is None or c.numel() == 0 or c.shape[1] < 8 or c.shape[2] < 8:
                continue
            _, h, w = c.shape
            side = min(h, w)
            y0, x0 = (h - side) // 2, (w - side) // 2
            sq = c[[2, 1, 0], y0:y0 + side, x0:x0 + side].float().div_(255.0)
            sq = F.interpolate(sq.unsqueeze(0), size=(224, 224),
                               mode='bilinear', align_corners=False)[0]
            prepped.append((sq - self._norm_mean) / self._norm_std)
            idxs.append(i)

        out = [(0.0, 0.0, 0.0)] * len(crops_u8_bgr)
        if prepped:
            with torch.autocast('cuda', dtype=torch.float16, enabled=self.fp16):
                rot = net(torch.stack(prepped))
            rot = rot.float()
            euler = sixd_utils.compute_euler_angles_from_rotation_matrices(rot) * 180.0 / np.pi
            e = euler.cpu().numpy()
            for j, i in enumerate(idxs):
                out[i] = (float(e[j, 1]), float(e[j, 0]), float(e[j, 2]))  # yaw, pitch, roll
        return out

    def _estimate_batch_fast(self, face_imgs: List[np.ndarray]) -> List[Tuple[float, float, float]]:
        """Single forward pass for all crops via sixdrepnet internals"""
        from PIL import Image
        from sixdrepnet import utils as sixd_utils

        net = self.model.model            # underlying torch module
        transform = self.model.transformations
        device = next(net.parameters()).device

        tensors = []
        for img in face_imgs:
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            tensors.append(transform(Image.fromarray(rgb)))
        batch = torch.stack(tensors).to(device)

        with torch.no_grad():
            rot_mats = net(batch)
            euler = sixd_utils.compute_euler_angles_from_rotation_matrices(rot_mats) * 180.0 / np.pi
            euler = euler.cpu().numpy()

        # euler columns: pitch, yaw, roll -> return (yaw, pitch, roll)
        return [(float(e[1]), float(e[0]), float(e[2])) for e in euler]
    
    @staticmethod
    def is_looking_at_camera(
        yaw: float, 
        pitch: float, 
        yaw_threshold: float = 15.0,
        pitch_threshold: float = 10.0
    ) -> bool:
        """
        Check if person is looking at camera based on head pose
        
        Args:
            yaw: Yaw angle in degrees
            pitch: Pitch angle in degrees
            yaw_threshold: Maximum yaw deviation for "looking at camera"
            pitch_threshold: Maximum pitch deviation for "looking at camera"
            
        Returns:
            True if looking at camera
        """
        return abs(yaw) <= yaw_threshold and abs(pitch) <= pitch_threshold
    
    @staticmethod
    def draw_axis(img: np.ndarray, yaw: float, pitch: float, roll: float, 
                  center: Optional[Tuple[int, int]] = None, size: int = 100) -> np.ndarray:
        """
        Draw 3D axis on image to visualize head pose
        Uses the official SixDRepNet draw_axis method
        
        Args:
            img: Input image
            yaw, pitch, roll: Angles in degrees
            center: Center point for drawing (if None, uses image center)
            size: Size of the axis
            
        Returns:
            Image with drawn axis
        """
        # Use the official model's draw_axis method
        # Note: official method expects pitch, yaw, roll order
        model = SixDRepNet()
        return model.draw_axis(img, yaw, pitch, roll)
    
    @staticmethod
    def draw_axis_custom(img: np.ndarray, yaw: float, pitch: float, roll: float, 
                        center: Tuple[int, int], size: int = 100) -> np.ndarray:
        """
        Custom draw 3D axis on image (fallback method)
        
        Args:
            img: Input image
            yaw, pitch, roll: Angles in degrees
            center: Center point for drawing
            size: Size of the axis
            
        Returns:
            Image with drawn axis
        """
        pitch_rad = pitch * np.pi / 180
        yaw_rad = -(yaw * np.pi / 180)
        roll_rad = roll * np.pi / 180
        
        # 3D axis points
        axes_3d = np.array([
            [size, 0, 0],    # X-axis (red)
            [0, size, 0],    # Y-axis (green)
            [0, 0, size]     # Z-axis (blue)
        ])
        
        # Rotation matrix
        Rx = np.array([
            [1, 0, 0],
            [0, np.cos(pitch_rad), -np.sin(pitch_rad)],
            [0, np.sin(pitch_rad), np.cos(pitch_rad)]
        ])
        
        Ry = np.array([
            [np.cos(yaw_rad), 0, np.sin(yaw_rad)],
            [0, 1, 0],
            [-np.sin(yaw_rad), 0, np.cos(yaw_rad)]
        ])
        
        Rz = np.array([
            [np.cos(roll_rad), -np.sin(roll_rad), 0],
            [np.sin(roll_rad), np.cos(roll_rad), 0],
            [0, 0, 1]
        ])
        
        R = Rz @ Ry @ Rx
        axes_3d_rot = axes_3d @ R.T
        
        # Project to 2D
        axes_2d = axes_3d_rot[:, :2] + center
        
        # Draw axes
        img_copy = img.copy()
        colors = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]  # BGR: red, green, blue
        
        for i, (axis_2d, color) in enumerate(zip(axes_2d, colors)):
            cv2.arrowedLine(
                img_copy,
                tuple(center),
                tuple(axis_2d.astype(int)),
                color,
                thickness=3,
                tipLength=0.2
            )
        
        return img_copy
