#!/usr/bin/env python3
"""
detect_and_track.py — Real-time object detection + tracking.

Pipeline:
    OpenCV video capture (webcam or file)
        -> YOLO detection per frame (Ultralytics YOLOv8)
        -> SORT or Deep SORT multi-object tracking
        -> bounding boxes + class label + persistent track ID drawn live

Usage examples:
    # Webcam, SORT tracker, YOLOv8-nano
    python detect_and_track.py --source 0 --tracker sort

    # Video file, Deep SORT tracker, larger model, save annotated output
    python detect_and_track.py --source input.mp4 --tracker deepsort \
        --model yolov8s.pt --output tracked_output.mp4

    # Restrict to specific classes (COCO ids), raise confidence threshold
    python detect_and_track.py --source 0 --classes 0 2 --conf 0.5
    (0 = person, 2 = car in the default COCO class list)

Press 'q' to quit the live window.
"""

import argparse
import time
import sys

import cv2
import numpy as np

from sort import Sort

try:
    from ultralytics import YOLO
    _HAS_ULTRALYTICS = True
except ImportError:
    _HAS_ULTRALYTICS = False


# A distinct, stable color per track ID (not per class) so a given object
# keeps the same color across frames, which makes tracking visually obvious.
def color_for_id(track_id):
    np.random.seed(int(track_id) * 7 + 3)
    return tuple(int(c) for c in np.random.randint(60, 255, size=3))


def parse_args():
    p = argparse.ArgumentParser(description="Real-time object detection & tracking")
    p.add_argument("--source", type=str, default="0",
                    help="Video source: webcam index (e.g. 0) or path/URL to a video file")
    p.add_argument("--model", type=str, default="yolov8n.pt",
                    help="Ultralytics YOLO weights (e.g. yolov8n.pt, yolov8s.pt, yolov8m.pt, "
                         "or a custom-trained .pt file). Downloaded automatically if not present.")
    p.add_argument("--tracker", type=str, default="sort", choices=["sort", "deepsort"],
                    help="Tracking algorithm to use")
    p.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold")
    p.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold for detector")
    p.add_argument("--classes", type=int, nargs="*", default=None,
                    help="Restrict detection to these COCO class ids (space-separated). "
                         "Omit to detect all 80 COCO classes.")
    p.add_argument("--max-age", type=int, default=30,
                    help="Frames a track may go unmatched before deletion")
    p.add_argument("--min-hits", type=int, default=3,
                    help="Consecutive matches needed before a track is confirmed (SORT only)")
    p.add_argument("--iou-thresh", type=float, default=0.3,
                    help="IoU threshold used for detection<->track matching")
    p.add_argument("--output", type=str, default=None,
                    help="Optional path to save the annotated video (e.g. out.mp4)")
    p.add_argument("--no-display", action="store_true",
                    help="Don't open a live preview window (useful for headless/server runs)")
    p.add_argument("--device", type=str, default=None,
                    help="Force device for YOLO inference, e.g. 'cpu', '0' (first GPU)")
    return p.parse_args()


def open_source(source):
    """Webcam index if source is a bare integer string, else treat as file/URL path."""
    try:
        idx = int(source)
        cap = cv2.VideoCapture(idx)
    except ValueError:
        cap = cv2.VideoCapture(source)
    return cap


def main():
    args = parse_args()

    if not _HAS_ULTRALYTICS:
        print("ERROR: ultralytics is not installed. Run:\n    pip install ultralytics",
              file=sys.stderr)
        sys.exit(1)

    print(f"[init] Loading YOLO model: {args.model}")
    model = YOLO(args.model)
    class_names = model.names  # dict: cls_id -> class name (COCO by default)

    print(f"[init] Opening video source: {args.source}")
    cap = open_source(args.source)
    if not cap.isOpened():
        print(f"ERROR: could not open video source '{args.source}'", file=sys.stderr)
        sys.exit(1)

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # --- Set up tracker ---
    deepsort = None
    if args.tracker == "sort":
        tracker = Sort(max_age=args.max_age, min_hits=args.min_hits,
                        iou_threshold=args.iou_thresh)
    else:
        from deepsort_tracker import DeepSortTracker
        deepsort = DeepSortTracker(max_age=args.max_age, n_init=args.min_hits,
                                    class_names=class_names)

    # --- Optional video writer ---
    writer = None
    if args.output:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.output, fourcc, fps_in, (width, height))
        print(f"[init] Saving annotated output to: {args.output}")

    frame_idx = 0
    t_start = time.time()
    fps_smooth = None

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("[info] End of stream / cannot read frame.")
                break
            frame_idx += 1
            t0 = time.time()

            # ---- 1. Detection ----
            results = model.predict(
                frame, conf=args.conf, iou=args.iou, classes=args.classes,
                device=args.device, verbose=False,
            )[0]

            if results.boxes is not None and len(results.boxes) > 0:
                xyxy = results.boxes.xyxy.cpu().numpy()
                conf = results.boxes.conf.cpu().numpy()
                cls = results.boxes.cls.cpu().numpy()
                dets = np.concatenate(
                    [xyxy, conf.reshape(-1, 1), cls.reshape(-1, 1)], axis=1
                )
            else:
                dets = np.empty((0, 6))

            # ---- 2. Tracking ----
            if args.tracker == "sort":
                tracks = tracker.update(dets)  # [x1,y1,x2,y2,id,score,cls_id]
            else:
                tracks = deepsort.update(dets, frame)

            # ---- 3. Draw ----
            for x1, y1, x2, y2, track_id, score, cls_id in tracks:
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
                track_id = int(track_id)
                cls_id = int(cls_id)
                label_name = class_names.get(cls_id, str(cls_id)) if cls_id >= 0 else "obj"
                color = color_for_id(track_id)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                label = f"ID {track_id} | {label_name} {score:.2f}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(frame, (x1, max(0, y1 - th - 8)), (x1 + tw + 4, y1), color, -1)
                cv2.putText(frame, label, (x1 + 2, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

            # ---- FPS overlay ----
            dt = time.time() - t0
            inst_fps = 1.0 / dt if dt > 0 else 0.0
            fps_smooth = inst_fps if fps_smooth is None else (0.9 * fps_smooth + 0.1 * inst_fps)
            cv2.putText(frame, f"FPS: {fps_smooth:.1f}  Tracks: {len(tracks)}",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

            if writer is not None:
                writer.write(frame)

            if not args.no_display:
                cv2.imshow("Detection + Tracking (press 'q' to quit)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    print("[info] Quit requested by user.")
                    break

    finally:
        elapsed = time.time() - t_start
        print(f"[done] Processed {frame_idx} frames in {elapsed:.1f}s "
              f"({frame_idx / elapsed if elapsed > 0 else 0:.1f} avg FPS)")
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
