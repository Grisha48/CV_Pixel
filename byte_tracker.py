"""
ByteTrack implementation for face tracking
Based on: https://github.com/ifzhang/ByteTrack
"""
import numpy as np
from typing import List, Tuple, Optional
import lap
from scipy.spatial.distance import cdist
import logging

logger = logging.getLogger(__name__)


class STrack:
    """Single track representation"""
    
    shared_kalman = None
    _count = 0
    
    def __init__(self, bbox: np.ndarray, score: float):
        """Initialize a single track"""
        self.bbox = bbox  # xyxy format
        self.score = score
        self.track_id = 0
        
        self.is_activated = False
        self.state = 0  # 0: New, 1: Tracked, 2: Lost, 3: Removed
        self.frame_id = 0
        self.start_frame = 0
        
        # Tracking history
        self.tracklet_len = 0
        self.time_since_update = 0
        
        # For smooth tracking
        self.mean = None
        self.covariance = None
        
    @property
    def tlbr(self):
        """Get current position in tlbr format"""
        return self.bbox.copy()
    
    @staticmethod
    def next_id():
        """Generate next track ID"""
        STrack._count += 1
        return STrack._count
    
    def activate(self, frame_id: int):
        """Activate a new track"""
        self.track_id = self.next_id()
        self.tracklet_len = 0
        self.state = 1
        self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id
        
    def re_activate(self, new_track, frame_id: int):
        """Reactivate a lost track"""
        self.bbox = new_track.bbox
        self.score = new_track.score
        self.tracklet_len = 0
        self.state = 1
        self.is_activated = True
        self.frame_id = frame_id
        self.time_since_update = 0
        
    def update(self, new_track, frame_id: int):
        """Update track with new detection"""
        self.bbox = new_track.bbox
        self.score = new_track.score
        self.tracklet_len += 1
        self.frame_id = frame_id
        self.time_since_update = 0
        self.state = 1
        
    def mark_lost(self):
        """Mark track as lost"""
        self.state = 2
        
    def mark_removed(self):
        """Mark track as removed"""
        self.state = 3


class ByteTracker:
    """ByteTrack tracker for face tracking"""
    
    def __init__(
        self,
        track_thresh: float = 0.5,
        track_buffer: int = 30,
        match_thresh: float = 0.8,
        min_box_area: float = 10.0
    ):
        """
        Initialize ByteTracker
        
        Args:
            track_thresh: Tracking confidence threshold
            track_buffer: Frames to keep lost tracks
            match_thresh: Matching threshold for track association
            min_box_area: Minimum box area to consider
        """
        self.track_thresh = track_thresh
        self.track_buffer = track_buffer
        self.match_thresh = match_thresh
        self.min_box_area = min_box_area
        
        self.frame_id = 0
        self.tracked_stracks: List[STrack] = []
        self.lost_stracks: List[STrack] = []
        self.removed_stracks: List[STrack] = []
        
        logger.info("ByteTracker initialized")
        
    def update(self, boxes: np.ndarray, scores: np.ndarray) -> List[STrack]:
        """
        Update tracker with new detections
        
        Args:
            boxes: Detection boxes (N, 4) in xyxy format
            scores: Detection scores (N,)
            
        Returns:
            List of active tracks
        """
        self.frame_id += 1
        activated_stracks = []
        refind_stracks = []
        lost_stracks = []
        removed_stracks = []
        
        if len(boxes) == 0:
            return self.tracked_stracks
        
        # Create detections
        detections = []
        for box, score in zip(boxes, scores):
            if self._get_box_area(box) > self.min_box_area:
                detections.append(STrack(box, score))
        
        # Separate high and low score detections
        remain_inds = scores > self.track_thresh
        inds_low = scores > 0.1
        inds_high = scores < self.track_thresh
        
        inds_second = np.logical_and(inds_low, inds_high)
        dets = [detections[i] for i, flag in enumerate(remain_inds) if flag]
        dets_second = [detections[i] for i, flag in enumerate(inds_second) if flag]
        
        # Association with existing tracks
        unconfirmed = []
        tracked_stracks = []
        for track in self.tracked_stracks:
            if not track.is_activated:
                unconfirmed.append(track)
            else:
                tracked_stracks.append(track)
        
        # First association with high score detections
        strack_pool = tracked_stracks + self.lost_stracks
        dists = self._iou_distance(strack_pool, dets)
        matches, u_track, u_detection = self._linear_assignment(dists, thresh=self.match_thresh)
        
        for itracked, idet in matches:
            track = strack_pool[itracked]
            det = dets[idet]
            if track.state == 1:  # Tracked
                track.update(det, self.frame_id)
                activated_stracks.append(track)
            else:  # Lost
                track.re_activate(det, self.frame_id)
                refind_stracks.append(track)
        
        # Second association with low score detections
        if len(dets_second) > 0:
            r_tracked_stracks = [strack_pool[i] for i in u_track if strack_pool[i].state == 1]
            dists = self._iou_distance(r_tracked_stracks, dets_second)
            matches, u_track, u_detection_second = self._linear_assignment(dists, thresh=0.5)
            
            for itracked, idet in matches:
                track = r_tracked_stracks[itracked]
                det = dets_second[idet]
                track.update(det, self.frame_id)
                activated_stracks.append(track)
        
        # Process unmatched tracks
        for it in u_track:
            track = strack_pool[it]
            if track.state != 2:  # Not lost
                track.mark_lost()
                lost_stracks.append(track)
        
        # Process unconfirmed tracks
        detections = [dets[i] for i in u_detection]
        dists = self._iou_distance(unconfirmed, detections)
        matches, u_unconfirmed, u_detection = self._linear_assignment(dists, thresh=0.7)
        
        for itracked, idet in matches:
            unconfirmed[itracked].update(detections[idet], self.frame_id)
            activated_stracks.append(unconfirmed[itracked])
        
        for it in u_unconfirmed:
            track = unconfirmed[it]
            track.mark_removed()
            removed_stracks.append(track)
        
        # Initialize new tracks
        for inew in u_detection:
            track = detections[inew]
            if track.score < self.track_thresh:
                continue
            track.activate(self.frame_id)
            activated_stracks.append(track)
        
        # Update lost tracks
        for track in self.lost_stracks:
            track.time_since_update += 1
            if track.time_since_update > self.track_buffer:
                track.mark_removed()
                removed_stracks.append(track)
        
        # Update tracked lists
        self.tracked_stracks = [t for t in self.tracked_stracks if t.state == 1]
        self.tracked_stracks = self._joint_stracks(self.tracked_stracks, activated_stracks)
        self.tracked_stracks = self._joint_stracks(self.tracked_stracks, refind_stracks)
        self.lost_stracks = self._sub_stracks(self.lost_stracks, self.tracked_stracks)
        self.lost_stracks.extend(lost_stracks)
        self.lost_stracks = self._sub_stracks(self.lost_stracks, self.removed_stracks)
        self.removed_stracks.extend(removed_stracks)
        
        # Filter by tracklet length
        output_stracks = [track for track in self.tracked_stracks if track.is_activated]
        
        return output_stracks
    
    @staticmethod
    def _iou_distance(tracks_a: List[STrack], tracks_b: List[STrack]) -> np.ndarray:
        """Calculate IoU distance matrix between two lists of tracks"""
        if len(tracks_a) == 0 or len(tracks_b) == 0:
            return np.zeros((len(tracks_a), len(tracks_b)))
        
        boxes_a = np.array([t.tlbr for t in tracks_a])
        boxes_b = np.array([t.tlbr for t in tracks_b])
        
        ious = ByteTracker._box_iou_batch(boxes_a, boxes_b)
        return 1 - ious
    
    @staticmethod
    def _box_iou_batch(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
        """Calculate IoU between two sets of boxes"""
        def box_area(box):
            return (box[2] - box[0]) * (box[3] - box[1])
        
        area_a = np.array([box_area(box) for box in boxes_a])
        area_b = np.array([box_area(box) for box in boxes_b])
        
        lt = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
        rb = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
        
        wh = np.clip(rb - lt, 0, None)
        inter = wh[:, :, 0] * wh[:, :, 1]
        
        union = area_a[:, None] + area_b[None, :] - inter
        return inter / (union + 1e-7)
    
    @staticmethod
    def _linear_assignment(dist_matrix: np.ndarray, thresh: float) -> Tuple:
        """Perform linear assignment with threshold"""
        if dist_matrix.size == 0:
            return np.empty((0, 2), dtype=int), tuple(range(dist_matrix.shape[0])), tuple(range(dist_matrix.shape[1]))
        
        matches, unmatched_a, unmatched_b = [], [], []
        
        # Use lap.lapjv for Hungarian algorithm
        cost, x, y = lap.lapjv(dist_matrix, extend_cost=True, cost_limit=thresh)
        
        for ix, mx in enumerate(x):
            if mx >= 0:
                matches.append([ix, mx])
        
        unmatched_a = np.where(x < 0)[0]
        unmatched_b = np.where(y < 0)[0]
        
        matches = np.array(matches)
        return matches, unmatched_a, unmatched_b
    
    @staticmethod
    def _joint_stracks(tlista: List[STrack], tlistb: List[STrack]) -> List[STrack]:
        """Join two track lists"""
        exists = {}
        res = []
        for t in tlista:
            exists[t.track_id] = 1
            res.append(t)
        for t in tlistb:
            if t.track_id not in exists:
                exists[t.track_id] = 1
                res.append(t)
        return res
    
    @staticmethod
    def _sub_stracks(tlista: List[STrack], tlistb: List[STrack]) -> List[STrack]:
        """Subtract tlistb from tlista"""
        stracks = {}
        for t in tlista:
            stracks[t.track_id] = t
        for t in tlistb:
            if t.track_id in stracks:
                del stracks[t.track_id]
        return list(stracks.values())
    
    @staticmethod
    def _get_box_area(box: np.ndarray) -> float:
        """Calculate box area"""
        return (box[2] - box[0]) * (box[3] - box[1])
