# Real-Time Object Detection & Tracking

YOLO (Ultralytics) detection + SORT or Deep SORT tracking on a webcam or
video file, with live bounding boxes, class labels, and persistent track IDs.

## Files

| File                    | Purpose                                                             |
|-------------------------|----------------------------------------------------------------------|
| `detect_and_track.py`   | Main script: video I/O, detection, tracking, drawing, saving        |
| `sort.py`                | From-scratch SORT tracker (Kalman filter + Hungarian/IoU matching) |
| `deepsort_tracker.py`   | Wrapper around `deep-sort-realtime` for appearance-based tracking   |
| `requirements.txt`      | Python dependencies                                                  |

## 1. Install

```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The first run of `detect_and_track.py` auto-downloads the chosen YOLO weights
(e.g. `yolov8n.pt`, ~6 MB) from Ultralytics.

If you only want the lightweight SORT tracker and not Deep SORT, you can
skip `deep-sort-realtime` — comment that line out of `requirements.txt`
before installing.

## 2. Run

**Webcam, SORT tracker (fast, motion-only):**
```bash
python detect_and_track.py --source 0 --tracker sort
```

**Video file, Deep SORT tracker (appearance-based, more robust to occlusion):**
```bash
python detect_and_track.py --source input.mp4 --tracker deepsort \
    --model yolov8s.pt --output tracked_output.mp4
```

**Only track people and cars, higher confidence threshold:**
```bash
python detect_and_track.py --source 0 --classes 0 2 --conf 0.5
```
(COCO class ids: `0`=person, `2`=car, `3`=motorcycle, `5`=bus, `7`=truck, etc.
Run `python -c "from ultralytics import YOLO; print(YOLO('yolov8n.pt').names)"`
to see the full 80-class list.)

**Headless server run (no display window), just save the annotated video:**
```bash
python detect_and_track.py --source input.mp4 --output out.mp4 --no-display
```

Press **`q`** in the preview window to stop a live run.

## 3. Key options

| Flag            | Default      | Meaning                                                        |
|------------------|--------------|------------------------------------------------------------------|
| `--source`       | `0`          | Webcam index or path/URL to a video file                        |
| `--model`        | `yolov8n.pt` | YOLO weights: `n`/`s`/`m`/`l`/`x` = speed↔accuracy tradeoff      |
| `--tracker`      | `sort`       | `sort` (fast, IoU+motion) or `deepsort` (appearance + motion)    |
| `--conf`         | `0.35`       | Minimum detection confidence                                    |
| `--classes`      | all          | Restrict to specific COCO class ids                             |
| `--max-age`      | `30`         | Frames a track survives without a matching detection            |
| `--min-hits`     | `3`          | Consecutive matches before a track ID is confirmed (SORT)       |
| `--output`       | none         | Path to save the annotated video                                 |
| `--device`       | auto         | Force `cpu` or a GPU index like `0`                              |

## How it works

1. **Capture** — `cv2.VideoCapture` reads frames from a webcam index or a
   video file/URL.
2. **Detect** — each frame is passed to a pre-trained YOLOv8 model
   (`ultralytics`), which returns bounding boxes, confidence scores, and
   class ids in a single forward pass.
3. **Track**
   - **SORT** (`sort.py`): every detection is matched to existing tracks by
     IoU using the Hungarian algorithm; matched tracks are corrected with a
     constant-velocity Kalman filter, unmatched detections spawn new tracks,
     and tracks unmatched for `--max-age` frames are dropped. Fast, CPU-only,
     good when objects don't cross paths often.
   - **Deep SORT** (`deepsort_tracker.py`): adds a CNN appearance embedding
     per detection so tracks survive brief occlusions and crossing paths
     better than motion/IoU alone, at extra compute cost.
4. **Draw & display** — each track's box is drawn in a color derived from its
   ID (stable across frames), labeled `ID <n> | <class> <confidence>`, an FPS
   counter is overlaid, and the frame is shown live and/or written to disk.

## Notes

- Running against a live webcam requires a GUI-capable environment (this
  script uses `cv2.imshow`); use `--no-display --output out.mp4` on a
  headless server.
- For custom-trained detectors, just point `--model` at your own `.pt`
  weights file — the rest of the pipeline is unchanged.
