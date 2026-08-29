"""
ByteTrack implementation for face tracking
Based on: https://github.com/ifzhang/ByteTrack

2026-08-28: association logic fixed (index alignment, lost aging, confirmation).
2026-08-29: constant-velocity Kalman filter added — boxes are predicted forward
before IoU matching, which keeps IDs stable for moving pedestrians filmed from
a moving bag.
"""
import numpy as np
from typing import List, Tuple, Optional
import lap
import logging

logger = logging.getLogger(__name__)

# Track states
NEW = 0
TRACKED = 1
LOST = 2
REMOVED = 3


class KalmanFilterXYAH:
    """
    Constant-velocity Kalman filter over (cx, cy, aspect, h) — the standard
    ByteTrack/DeepSORT formulation. Uncertainties are scaled by box height.
    """

    def __init__(self):
        ndim, dt = 4, 1.0
        self._motion_mat = np.eye(2 * ndim)
        for i in range(ndim):
            self._motion_mat[i, ndim + i] = dt
        self._update_mat = np.eye(ndim, 2 * ndim)

        self._std_weight_position = 1.0 / 20
        self._std_weight_velocity = 1.0 / 160

    def initiate(self, measurement: np.ndarray):
        mean_pos = measurement
        mean_vel = np.zeros_like(mean_pos)
        mean = np.r_[mean_pos, mean_vel]

        h = measurement[3]
        std = [
            2 * self._std_weight_position * h,
            2 * self._std_weight_position * h,
            1e-2,
            2 * self._std_weight_position * h,
            10 * self._std_weight_velocity * h,
            10 * self._std_weight_velocity * h,
            1e-5,
            10 * self._std_weight_velocity * h,
        ]
        covariance = np.diag(np.square(std))
        return mean, covariance

    def predict(self, mean: np.ndarray, covariance: np.ndarray):
        h = mean[3]
        std_pos = [
            self._std_weight_position * h,
            self._std_weight_position * h,
            1e-2,
            self._std_weight_position * h,
        ]
        std_vel = [
            self._std_weight_velocity * h,
            self._std_weight_velocity * h,
            1e-5,
            self._std_weight_velocity * h,
        ]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))

        mean = self._motion_mat @ mean
        covariance = self._motion_mat @ covariance @ self._motion_mat.T + motion_cov
        return mean, covariance

    def update(self, mean: np.ndarray, covariance: np.ndarray, measurement: np.ndarray):
        h = mean[3]
        std = [
            self._std_weight_position * h,
            self._std_weight_position * h,
            1e-1,
            self._std_weight_position * h,
        ]
        innovation_cov = np.diag(np.square(std))

        projected_mean = self._update_mat @ mean
        projected_cov = self._update_mat @ covariance @ self._update_mat.T + innovation_cov

        kalman_gain = np.linalg.solve(
            projected_cov.T, (covariance @ self._update_mat.T).T
        ).T
        innovation = measurement - projected_mean

        new_mean = mean + kalman_gain @ innovation
        new_covariance = covariance - kalman_gain @ projected_cov @ kalman_gain.T
        return new_mean, new_covariance


def _tlbr_to_xyah(tlbr: np.ndarray) -> np.ndarray:
    w = tlbr[2] - tlbr[0]
    h = tlbr[3] - tlbr[1]
    return np.array([tlbr[0] + w / 2, tlbr[1] + h / 2, w / max(h, 1e-6), h])


def _xyah_to_tlbr(xyah: np.ndarray) -> np.ndarray:
    cx, cy, a, h = xyah
    w = a * h
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


class STrack:
    """Single track representation"""

    _count = 0
    shared_kalman = KalmanFilterXYAH()
    use_kf = True    # set by ByteTracker(use_kalman=...)
    vel_damp = 1.0   # velocity damping in predict (bag cameras shake; <1 softens extrapolation)

    def __init__(self, bbox: np.ndarray, score: float):
        self.bbox = np.asarray(bbox, dtype=np.float64)  # xyxy (last measurement)
        self.score = float(score)
        self.track_id = 0

        self.is_activated = False
        self.state = NEW
        self.frame_id = 0
        self.start_frame = 0
        self.tracklet_len = 0

        self.mean: Optional[np.ndarray] = None
        self.covariance: Optional[np.ndarray] = None

    @property
    def tlbr(self):
        """Current position: Kalman estimate when available, else raw bbox"""
        if self.mean is not None:
            return _xyah_to_tlbr(self.mean[:4])
        return self.bbox.copy()

    @staticmethod
    def next_id():
        STrack._count += 1
        return STrack._count

    def predict(self):
        """Advance the Kalman state one frame"""
        if self.mean is None:
            return
        mean = self.mean.copy()
        if self.state != TRACKED:
            mean[4:6] = 0  # lost tracks: no velocity drift
        else:
            mean[4:6] *= STrack.vel_damp
        self.mean, self.covariance = self.shared_kalman.predict(mean, self.covariance)

    def activate(self, frame_id: int):
        """Start a new track. Only activated immediately on the very first frame;
        otherwise it stays unconfirmed until re-matched on the next frame."""
        self.track_id = self.next_id()
        if STrack.use_kf:
            self.mean, self.covariance = self.shared_kalman.initiate(_tlbr_to_xyah(self.bbox))
        self.tracklet_len = 0
        self.state = TRACKED
        self.is_activated = frame_id == 1
        self.frame_id = frame_id
        self.start_frame = frame_id

    def re_activate(self, new_track: "STrack", frame_id: int):
        if self.mean is not None:
            self.mean, self.covariance = self.shared_kalman.update(
                self.mean, self.covariance, _tlbr_to_xyah(new_track.bbox))
        self.bbox = new_track.bbox
        self.score = new_track.score
        self.tracklet_len = 0
        self.state = TRACKED
        self.is_activated = True
        self.frame_id = frame_id

    def update(self, new_track: "STrack", frame_id: int):
        if self.mean is not None:
            self.mean, self.covariance = self.shared_kalman.update(
                self.mean, self.covariance, _tlbr_to_xyah(new_track.bbox))
        self.bbox = new_track.bbox
        self.score = new_track.score
        self.tracklet_len += 1
        self.frame_id = frame_id
        self.state = TRACKED
        self.is_activated = True

    def mark_lost(self):
        self.state = LOST

    def mark_removed(self):
        self.state = REMOVED


class ByteTracker:
    """ByteTrack tracker for face tracking"""

    def __init__(
        self,
        track_thresh: float = 0.5,
        track_buffer: int = 30,
        match_thresh: float = 0.8,
        min_box_area: float = 10.0,
        use_kalman: bool = True
    ):
        """
        Args:
            track_thresh: high/low detection split threshold
            track_buffer: frames to keep lost tracks before removal
            match_thresh: IoU-distance threshold for the first association
            min_box_area: minimum box area to consider
        """
        self.track_thresh = track_thresh
        self.det_thresh = track_thresh + 0.1  # threshold for starting new tracks
        self.track_buffer = track_buffer
        self.match_thresh = match_thresh
        self.min_box_area = min_box_area

        STrack.use_kf = use_kalman

        self.frame_id = 0
        self.tracked_stracks: List[STrack] = []
        self.lost_stracks: List[STrack] = []

        logger.info(f"ByteTracker initialized (kalman={use_kalman})")

    def update(self, boxes: np.ndarray, scores: np.ndarray) -> List[STrack]:
        """
        Update tracker with new detections.

        Args:
            boxes: (N, 4) xyxy detections
            scores: (N,) confidences

        Returns:
            List of active (confirmed) tracks
        """
        self.frame_id += 1

        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)

        # Area filter applied to boxes AND scores together: everything below
        # stays index-aligned.
        if len(boxes):
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            keep = areas > self.min_box_area
            boxes, scores = boxes[keep], scores[keep]

        high_mask = scores >= self.track_thresh
        low_mask = (scores >= 0.1) & ~high_mask

        dets = [STrack(b, s) for b, s in zip(boxes[high_mask], scores[high_mask])]
        dets_low = [STrack(b, s) for b, s in zip(boxes[low_mask], scores[low_mask])]

        unconfirmed = [t for t in self.tracked_stracks if not t.is_activated]
        tracked = [t for t in self.tracked_stracks if t.is_activated]

        activated: List[STrack] = []
        refind: List[STrack] = []

        # --- Kalman prediction for every candidate track ---
        pool = tracked + self.lost_stracks
        for t in pool + unconfirmed:
            t.predict()

        # --- First association: high-score dets vs tracked + lost ---
        dists = self._iou_distance(pool, dets)
        matches, u_pool, u_det = self._linear_assignment(dists, thresh=self.match_thresh)

        for ipool, idet in matches:
            track, det = pool[ipool], dets[idet]
            if track.state == TRACKED:
                track.update(det, self.frame_id)
                activated.append(track)
            else:
                track.re_activate(det, self.frame_id)
                refind.append(track)

        # --- Second association: low-score dets vs remaining *tracked* only ---
        r_tracked = [pool[i] for i in u_pool if pool[i].state == TRACKED]
        dists = self._iou_distance(r_tracked, dets_low)
        matches, u_rtracked, _ = self._linear_assignment(dists, thresh=0.5)

        for irt, idet in matches:
            r_tracked[irt].update(dets_low[idet], self.frame_id)
            activated.append(r_tracked[irt])

        # Tracked tracks that survived neither association become lost.
        for i in u_rtracked:
            r_tracked[i].mark_lost()

        # --- Unconfirmed tracks vs remaining high-score dets ---
        rem_dets = [dets[i] for i in u_det]
        dists = self._iou_distance(unconfirmed, rem_dets)
        matches, u_unconfirmed, u_det2 = self._linear_assignment(dists, thresh=0.7)

        for iunc, idet in matches:
            unconfirmed[iunc].update(rem_dets[idet], self.frame_id)
            activated.append(unconfirmed[iunc])
        for i in u_unconfirmed:
            unconfirmed[i].mark_removed()

        # --- New tracks from still-unmatched confident detections ---
        for i in u_det2:
            det = rem_dets[i]
            if det.score < self.det_thresh:
                continue
            det.activate(self.frame_id)
            activated.append(det)

        # --- Rebuild lists and age lost tracks (every frame, incl. empty) ---
        lost = [t for t in pool if t.state == LOST]
        for t in lost:
            if self.frame_id - t.frame_id > self.track_buffer:
                t.mark_removed()
        self.lost_stracks = [t for t in lost if t.state == LOST]

        self.tracked_stracks = [t for t in activated + refind if t.state == TRACKED]

        return [t for t in self.tracked_stracks if t.is_activated]

    @staticmethod
    def _iou_distance(tracks_a: List[STrack], tracks_b: List[STrack]) -> np.ndarray:
        """1 - IoU matrix between two track lists (Kalman-predicted positions)"""
        if len(tracks_a) == 0 or len(tracks_b) == 0:
            return np.zeros((len(tracks_a), len(tracks_b)))

        boxes_a = np.array([t.tlbr for t in tracks_a])
        boxes_b = np.array([t.tlbr for t in tracks_b])
        return 1 - ByteTracker._box_iou_batch(boxes_a, boxes_b)

    @staticmethod
    def _box_iou_batch(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
        area_a = (boxes_a[:, 2] - boxes_a[:, 0]) * (boxes_a[:, 3] - boxes_a[:, 1])
        area_b = (boxes_b[:, 2] - boxes_b[:, 0]) * (boxes_b[:, 3] - boxes_b[:, 1])

        lt = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
        rb = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])

        wh = np.clip(rb - lt, 0, None)
        inter = wh[:, :, 0] * wh[:, :, 1]

        union = area_a[:, None] + area_b[None, :] - inter
        return inter / (union + 1e-7)

    @staticmethod
    def _linear_assignment(dist_matrix: np.ndarray, thresh: float) -> Tuple:
        """Hungarian assignment with cost limit; returns (matches, unmatched_a, unmatched_b)"""
        if dist_matrix.size == 0:
            return (np.empty((0, 2), dtype=int),
                    np.arange(dist_matrix.shape[0]),
                    np.arange(dist_matrix.shape[1]))

        _, x, y = lap.lapjv(np.ascontiguousarray(dist_matrix), extend_cost=True, cost_limit=thresh)

        matches = np.array([[ix, mx] for ix, mx in enumerate(x) if mx >= 0], dtype=int)
        if matches.size == 0:
            matches = np.empty((0, 2), dtype=int)
        unmatched_a = np.where(np.asarray(x) < 0)[0]
        unmatched_b = np.where(np.asarray(y) < 0)[0]
        return matches, unmatched_a, unmatched_b
