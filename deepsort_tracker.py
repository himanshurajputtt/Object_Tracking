"""
deepsort_tracker.py — thin wrapper around the `deep-sort-realtime` package
so it exposes the same simple `update(detections)` interface as sort.Sort.

Deep SORT extends SORT by adding an appearance embedding (a small CNN,
here MobileNet by default) to the matching cost, alongside motion (Kalman
filter + Mahalanobis distance) and IoU. This makes it much more robust to
occlusion and objects crossing paths than plain SORT.

Install with: pip install deep-sort-realtime
"""

import numpy as np

try:
    from deep_sort_realtime.deepsort_tracker import DeepSort as _DeepSortImpl
    _HAS_DEEPSORT = True
except ImportError:
    _HAS_DEEPSORT = False


class DeepSortTracker:
    """
    Wraps deep_sort_realtime.DeepSort to accept the same detection format
    used elsewhere in this project: (N, 6) arrays of
    [x1, y1, x2, y2, score, cls_id].

    update(detections, frame) -> (M, 7) array [x1,y1,x2,y2,track_id,score,cls_id]
    (frame is required: Deep SORT needs the raw image to compute appearance
    embeddings for each detection crop.)
    """

    def __init__(self, max_age=30, n_init=3, max_iou_distance=0.7,
                 embedder="mobilenet", class_names=None):
        if not _HAS_DEEPSORT:
            raise ImportError(
                "deep-sort-realtime is not installed. Run:\n"
                "    pip install deep-sort-realtime\n"
                "or choose --tracker sort instead."
            )
        self.tracker = _DeepSortImpl(
            max_age=max_age,
            n_init=n_init,
            max_iou_distance=max_iou_distance,
            embedder=embedder,
            half=True,
            bgr=True,
            embedder_gpu=True,
        )
        self.class_names = class_names or {}

    def update(self, detections, frame):
        """
        detections: (N, 6) ndarray [x1, y1, x2, y2, score, cls_id]
        frame: BGR image (np.ndarray) the detections came from
        """
        if detections is None or len(detections) == 0:
            raw_detections = []
        else:
            raw_detections = []
            for x1, y1, x2, y2, score, cls_id in detections:
                w, h = x2 - x1, y2 - y1
                # deep_sort_realtime expects ([left, top, w, h], confidence, class)
                raw_detections.append(([x1, y1, w, h], float(score), int(cls_id)))

        tracks = self.tracker.update_tracks(raw_detections, frame=frame)

        ret = []
        for t in tracks:
            if not t.is_confirmed():
                continue
            x1, y1, x2, y2 = t.to_ltrb()
            track_id = int(t.track_id)
            cls_id = t.get_det_class() if t.get_det_class() is not None else -1
            score = t.get_det_conf() if t.get_det_conf() is not None else 1.0
            ret.append([x1, y1, x2, y2, track_id, score, cls_id])

        if len(ret) == 0:
            return np.empty((0, 7))
        return np.array(ret)
