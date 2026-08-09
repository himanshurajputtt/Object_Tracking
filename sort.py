"""
sort.py — A compact, dependency-light implementation of SORT
(Simple Online and Realtime Tracking).

Core ideas (Bewley et al., 2016), reimplemented from scratch:
  1. Each tracked object's bounding box is modeled with a constant-velocity
     Kalman filter (state: cx, cy, area, aspect_ratio + their velocities).
  2. On every frame, predicted tracker boxes are matched to new detection
     boxes using IoU cost + the Hungarian algorithm.
  3. Matched tracks are updated (Kalman correct step), unmatched detections
     spawn new tracks, and tracks that go unmatched for too long are deleted.

Dependencies: numpy, scipy (for linear_sum_assignment / Hungarian algorithm).
"""

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou_batch(bb_test, bb_gt):
    """
    Vectorized IoU between two sets of boxes in [x1, y1, x2, y2] format.
    bb_test: (N, 4), bb_gt: (M, 4) -> returns (N, M) IoU matrix.
    """
    bb_test = np.expand_dims(bb_test, 1)   # (N, 1, 4)
    bb_gt = np.expand_dims(bb_gt, 0)       # (1, M, 4)

    xx1 = np.maximum(bb_test[..., 0], bb_gt[..., 0])
    yy1 = np.maximum(bb_test[..., 1], bb_gt[..., 1])
    xx2 = np.minimum(bb_test[..., 2], bb_gt[..., 2])
    yy2 = np.minimum(bb_test[..., 3], bb_gt[..., 3])

    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    inter = w * h

    area_test = (bb_test[..., 2] - bb_test[..., 0]) * (bb_test[..., 3] - bb_test[..., 1])
    area_gt = (bb_gt[..., 2] - bb_gt[..., 0]) * (bb_gt[..., 3] - bb_gt[..., 1])

    union = area_test + area_gt - inter
    union = np.maximum(union, 1e-6)
    return inter / union


def bbox_to_z(bbox):
    """Convert [x1,y1,x2,y2] -> [cx,cy,s,r] (center, area, aspect ratio)."""
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]
    cx = bbox[0] + w / 2.0
    cy = bbox[1] + h / 2.0
    s = max(w * h, 1e-6)
    r = w / max(h, 1e-6)
    return np.array([cx, cy, s, r]).reshape((4, 1))


def z_to_bbox(z, score=None):
    """Convert [cx,cy,s,r] -> [x1,y1,x2,y2] (optionally append a score)."""
    s, r = max(z[2], 1e-6), max(z[3], 1e-6)
    w = np.sqrt(s * r)
    h = s / w
    x1 = z[0] - w / 2.0
    y1 = z[1] - h / 2.0
    x2 = z[0] + w / 2.0
    y2 = z[1] + h / 2.0
    if score is None:
        return np.array([x1, y1, x2, y2]).reshape((1, 4))
    return np.array([x1, y1, x2, y2, score]).reshape((1, 5))


class KalmanBoxTracker:
    """
    Tracks a single object's bounding box with a constant-velocity Kalman
    filter over state [cx, cy, s, r, vcx, vcy, vs] (aspect ratio r has no
    velocity term — it's assumed roughly constant, as in the original SORT).
    """
    count = 0

    def __init__(self, bbox, cls_id=None, cls_name=None):
        ndim, dt = 7, 1.0

        # State transition matrix (constant velocity model)
        self.F = np.eye(ndim)
        for i in range(3):
            self.F[i, i + 4] = dt

        # Measurement matrix: we observe cx, cy, s, r directly
        self.H = np.zeros((4, ndim))
        for i in range(4):
            self.H[i, i] = 1.0

        # Process / measurement noise (tuned like the reference implementation)
        self.Q = np.eye(ndim) * 1.0
        self.Q[4:, 4:] *= 0.01
        self.Q[-1, -1] *= 0.01  # aspect-ratio-velocity term unused but kept small

        self.R = np.eye(4)
        self.R[2:, 2:] *= 10.0  # less certain about area/ratio measurements

        self.P = np.eye(ndim) * 10.0
        self.P[4:, 4:] *= 1000.0  # high initial uncertainty on velocities

        self.x = np.zeros((ndim, 1))
        self.x[:4] = bbox_to_z(bbox)

        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0
        self.cls_id = cls_id
        self.cls_name = cls_name

    def predict(self):
        if (self.x[6] + self.x[2]) <= 0:
            self.x[6] = 0.0
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        bbox = z_to_bbox(self.x[:4].flatten())
        self.history.append(bbox)
        return bbox

    def update(self, bbox, cls_id=None, cls_name=None):
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1

        z = bbox_to_z(bbox)
        y = z - (self.H @ self.x)               # innovation
        S = self.H @ self.P @ self.H.T + self.R  # innovation covariance
        K = self.P @ self.H.T @ np.linalg.inv(S)  # Kalman gain

        self.x = self.x + K @ y
        self.P = (np.eye(self.P.shape[0]) - K @ self.H) @ self.P

        if cls_id is not None:
            self.cls_id = cls_id
            self.cls_name = cls_name

    def get_state(self):
        return z_to_bbox(self.x[:4].flatten())


def associate_detections_to_trackers(detections, trackers, iou_threshold=0.3):
    """
    Assign detections to tracked objects via IoU + the Hungarian algorithm.
    Returns matches, unmatched_detections, unmatched_trackers (all arrays of indices).
    """
    if len(trackers) == 0:
        return (np.empty((0, 2), dtype=int),
                np.arange(len(detections)),
                np.empty((0,), dtype=int))

    if len(detections) == 0:
        return (np.empty((0, 2), dtype=int),
                np.empty((0,), dtype=int),
                np.arange(len(trackers)))

    iou_matrix = iou_batch(detections, trackers)
    row_ind, col_ind = linear_sum_assignment(-iou_matrix)  # maximize IoU

    matches = []
    unmatched_dets = []
    unmatched_trks = []

    matched_rows, matched_cols = set(), set()
    for r, c in zip(row_ind, col_ind):
        if iou_matrix[r, c] >= iou_threshold:
            matches.append([r, c])
            matched_rows.add(r)
            matched_cols.add(c)

    for d in range(len(detections)):
        if d not in matched_rows:
            unmatched_dets.append(d)
    for t in range(len(trackers)):
        if t not in matched_cols:
            unmatched_trks.append(t)

    matches = np.array(matches) if len(matches) > 0 else np.empty((0, 2), dtype=int)
    return matches, np.array(unmatched_dets), np.array(unmatched_trks)


class Sort:
    """
    Main SORT multi-object tracker.

    Usage:
        tracker = Sort(max_age=30, min_hits=3, iou_threshold=0.3)
        tracks = tracker.update(detections)  # detections: (N,6) [x1,y1,x2,y2,score,cls_id]

    Returns an (M, 7) array per frame: [x1,y1,x2,y2,track_id,score,cls_id]
    """

    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0
        self.class_names = {}  # track_id -> class name for display convenience

    def update(self, detections):
        """
        detections: np.ndarray of shape (N, 6): [x1, y1, x2, y2, score, cls_id]
                    (cls_id may be float; pass an empty (0,6) array if none)
        """
        self.frame_count += 1

        if detections is None or len(detections) == 0:
            detections = np.empty((0, 6))

        # Predict new locations for existing trackers
        trks = np.zeros((len(self.trackers), 5))
        to_delete = []
        for t, trk in enumerate(self.trackers):
            pos = trk.predict()[0]
            trks[t, :4] = pos
            trks[t, 4] = 0
            if np.any(np.isnan(pos)):
                to_delete.append(t)
        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        for t in reversed(to_delete):
            self.trackers.pop(t)

        det_boxes = detections[:, :4]
        matches, unmatched_dets, unmatched_trks = associate_detections_to_trackers(
            det_boxes, trks[:, :4] if len(trks) else trks, self.iou_threshold
        )

        # Update matched trackers with assigned detections
        for m in matches:
            det_idx, trk_idx = int(m[0]), int(m[1])
            cls_id = detections[det_idx, 5] if detections.shape[1] > 5 else None
            self.trackers[trk_idx].update(detections[det_idx, :4], cls_id=cls_id)

        # Create new trackers for unmatched detections
        for i in unmatched_dets:
            cls_id = detections[i, 5] if detections.shape[1] > 5 else None
            trk = KalmanBoxTracker(detections[i, :4], cls_id=cls_id)
            self.trackers.append(trk)

        # Build output, then prune dead trackers (collect indices first —
        # never mutate the list while iterating over it).
        ret = []
        dead_indices = []
        for idx, trk in enumerate(self.trackers):
            d = trk.get_state()[0]
            if trk.time_since_update < 1 and (
                trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits
            ):
                score = 1.0
                cls_id = trk.cls_id if trk.cls_id is not None else -1
                ret.append(np.concatenate((d, [trk.id + 1, score, cls_id])).reshape(1, -1))
            if trk.time_since_update > self.max_age:
                dead_indices.append(idx)

        for idx in reversed(dead_indices):
            self.trackers.pop(idx)

        if len(ret) > 0:
            return np.concatenate(ret)
        return np.empty((0, 7))
