# Motion Detection and Object Identification System

A computer vision application that detects moving objects in real-time using
background subtraction, then identifies what those objects are using the YOLOv8
neural network. It works with uploaded video files or a live webcam feed, and
draws labeled bounding boxes around whatever is moving.

## Team

| Name             | ID         |
| ---------------- | ---------- |
| Mohannad Zayan   | 241015843  |
| Shadin Osama     | 241016157  |
| Nourhan Ahmed    | 241016561  |

## Files

| File                 | Purpose                                                                |
| -------------------- | ---------------------------------------------------------------------- |
| `motion_detector.py` | Core backend: motion detection, object identification, label smoothing |
| `app.py`             | GUI frontend: buttons, status badge, video display loop                |
| `requirements.txt`   | Python dependencies                                                    |

## How It Works

1. Each video frame is converted to blurred grayscale.
2. A slowly-updating background model is maintained using weighted averaging.
3. The difference between the current frame and the background is thresholded to produce a binary mask.
4. Contours in the mask are found; small ones are discarded as noise.
5. Green bounding boxes are drawn around significant motion regions.
6. When motion is detected, YOLOv8 runs on the frame to identify objects.
7. Only YOLO detections that overlap with motion regions are kept (static background objects are ignored).
8. A rolling history window smooths the labels so they don't flicker between frames.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

> **Note:** The system requires the `tkinter` module. On Ubuntu/Debian, install it with:
> `sudo apt install python3-tk`

## Run

```bash
python app.py
```

- **Open Video** - pick a `.mp4`, `.avi`, `.mov`, or `.mkv` file.
- **Use Webcam** - start live detection from your camera.
- **Stop** - stop the current feed.

---

## Problems Faced and Solutions

### 1. Python Environment Compatibility

**Problem:** The project was developed on a laptop and ran fine, but on a
different PC running Python 3.14, `pip install` refused to install packages
globally with the error `externally-managed-environment`.

**Solution:** Modern Debian/Ubuntu systems enforce PEP 668, which prevents
system-wide pip installs. We solved this by using a virtual environment
(`python3 -m venv venv`), which isolates dependencies from the system Python.

### 2. Missing `tkinter` Module

**Problem:** After creating the virtual environment and installing all
dependencies, running the app produced `ModuleNotFoundError: No module named
'tkinter'`. The `tkinter` module is part of the Python standard library but is
not always bundled on Linux.

**Solution:** Install the system package `python3-tk` via
`sudo apt install python3-tk`. This provides the Tcl/Tk bindings that
`customtkinter` depends on.

### 3. Motion Status Lingered Too Long

**Problem:** After a person or object stopped moving, the status badge continued
showing "Motion Detected" for roughly 5 seconds before switching to "No motion".

**Solution:** The delay came from two factors working together. First, the
background learning rate (`accumulateWeighted` alpha) was set to `0.02`, meaning
the background adapted very slowly — it kept "seeing" differences long after
movement stopped. We increased it to `0.05` so the background catches up faster.
Second, the cooldown counter was set to 15 frames. We reduced it to 8 frames,
giving a natural ~0.25 second linger that prevents flicker without the long
delay.

### 4. YOLO Label Flickering (Car / Truck / Bus / Unidentified)

**Problem:** When a single vehicle crossed the frame, the on-screen label would
rapidly cycle between "Car", "Truck", "Bus", and "Unidentified" because YOLO's
confidence scores fluctuate frame-to-frame.

**Solution:** We implemented a multi-layered smoothing system:
- A **rolling history window** (25 frames) collects YOLO predictions over time.
- A **majority vote** selects the single most common label from the window.
- **Hysteresis** prevents switching: a new label must beat the current one by a
  margin of +4 votes before the display changes.
- The first confident detection is accepted **immediately** so there is no
  ramp-up delay.

### 5. Static Objects Being Labeled

**Problem:** YOLO detected and labeled parked cars in the background even though
they were not moving. When a moving car passed in front of parked ones, all
nearby cars received labels.

**Solution:** We added an **overlap filter** between YOLO bounding boxes and
motion contour regions. A YOLO detection is only kept if its bounding box shares
at least 50% overlap with a motion region. This ensures only actively moving
objects are identified, while static background objects are ignored.

### 6. Noisy Green Motion Boxes

**Problem:** Dozens of small green rectangles flickered across the frame from
minor pixel changes (lighting shifts, compression artifacts, slight camera
vibration).

**Solution:** Increased the `min_area` threshold from 800 to 3000 pixels. Only
contours covering a substantial area are drawn, filtering out the small noisy
blobs while still catching real moving objects.

### 7. "Unidentified" Overriding Confirmed Labels

**Problem:** Even after the system correctly identified an object (e.g., "Car"),
it would flip back to "Unidentified" on frames where YOLO's confidence dipped
below the threshold.

**Solution:** Two changes: (1) Once a stable label is established, the
`_update_stable` method no longer allows the `uncertain` flag to override it.
(2) Low-confidence YOLO detections no longer draw any box or label on the video
frame — only confident identifications produce visual annotations.

### 8. Fragmented Motion Boxes on a Single Person

**Problem:** A single moving person produced multiple small green boxes
(one for the arm, one for the torso, one for the head) that jittered and
snapped around independently instead of forming a clean single outline.

**Solution:** Two layered fixes: (1) Increased the mask dilation from 2 to 6
iterations so nearby motion pixels merge into one solid blob before contour
detection. (2) Added a new `_merge_boxes` helper that iteratively combines any
two bounding boxes that overlap or sit within 30 pixels of each other. One
moving person now produces one clean green box.

### 9. Two Overlapping Boxes per Object (Motion + Identification)

**Problem:** Every moving object got **two** boxes drawn around it — the green
motion box and the orange YOLO identification box — cluttering the frame.

**Solution:** Restructured the drawing logic so each object gets exactly one
box. When YOLO confidently identifies an object inside a motion region, the
motion region is "claimed" and skipped — only the orange YOLO box with its
label is drawn. Motion regions with no confident identification still get the
green box as a fallback.

### 10. Small Objects (Phone, Keys) Masked by Larger Objects (Person)

**Problem:** When a user held a phone up to the webcam, only the "Person" label
appeared — the phone was ignored. The label smoother was picking a single
winner per frame, so "Person" (high confidence) always beat "Cell Phone"
(moderate confidence).

**Solution:** Three combined changes: (1) `_update_stable` now keeps **every**
label that passes the vote threshold instead of picking one winner, so Person
and Cell Phone can coexist. (2) Each confident YOLO detection draws its own
box at its own coordinates, so the person-sized and phone-sized boxes render
separately. (3) The overlap threshold was loosened from 50% to 35% so small
objects nested inside a larger motion region still pass the filter.

### 11. Detecting Too Much Subtle Motion

**Problem:** The system was over-sensitive — small shifts, slight breathing
movements, and pixel-level artifacts all triggered motion detection and
caused label flicker.

**Solution:** Raised both the pixel-difference threshold (25 → 40) and the
minimum contour area (3,000 → 6,000 pixels). Only substantial, visible
movement now registers as motion; subtle changes are ignored.

---

## Function Reference

### `motion_detector.py` — `MotionDetector` class

#### `__init__(self, min_area=6000, cooldown_frames=8, confidence=0.45)`

Initializes the detector with tunable parameters:
- `min_area`: Minimum contour area in pixels. Contours smaller than this are
  treated as noise and ignored.
- `cooldown_frames`: How many frames the "Motion Detected" status persists after
  the last real motion, preventing the status from flickering off and on.
- `confidence`: The YOLOv8 confidence threshold. Detections above this get a
  named label; detections below are treated as uncertain.

Also loads the YOLOv8 nano model (`yolov8n.pt`) and initializes the rolling
history deque (capacity 25 frames) used for label smoothing.

#### `_merge_boxes(self, boxes, pad=30)`

Combines a list of bounding boxes into a smaller set of merged boxes, so that
a single moving object fragmented into several contours produces one clean
outline.

**Logic:**
1. Pop the first box off the list and treat it as the current "working" box.
2. Loop over all remaining boxes. If any one overlaps the working box or sits
   within `pad` pixels of it, expand the working box to cover both, remove the
   other from the list, and mark `changed = True`.
3. Repeat until a full pass completes with no changes — this handles chains of
   boxes that only merge after an intermediate merge enables them.
4. Add the final merged box to the output list and move on to the next
   unprocessed box.

#### `_to_gray(self, frame)`

Converts a BGR color frame to a blurred grayscale image. The Gaussian blur
(21x21 kernel) smooths out small pixel-level noise so that only meaningful
brightness changes survive into the motion detection pipeline.

#### `_boxes_overlap(self, a, b)`

Determines whether two bounding boxes overlap significantly. Each box is a tuple
`(x, y, width, height)`.

**Logic:**
1. Compute the intersection rectangle by taking the max of the left/top edges
   and the min of the right/bottom edges.
2. If the intersection has zero or negative area, return `False` immediately.
3. Otherwise, compute the intersection area and compare it to 35% of the
   smaller box's area. This threshold ensures that a YOLO detection must be
   substantially inside a motion region to count as "moving" — a parked car
   whose box barely clips the edge of a motion contour is filtered out, but
   small objects (like a phone) nested inside a larger motion region still
   pass the filter.

#### `process(self, frame)`

The main pipeline — called once per video frame. Returns a tuple of
`(annotated_frame, motion_detected, stable_objects, uncertain)`.

**Step-by-step logic:**

1. **Grayscale conversion:** Calls `_to_gray()` on the input frame.

2. **Background initialization:** On the very first frame, stores the grayscale
   image as the background model (converted to float for precision) and returns
   early with no motion.

3. **Background update:** Uses `cv2.accumulateWeighted` to blend 5% of the
   current frame into the background. This lets the background adapt to gradual
   lighting changes without reacting to fast-moving objects.

4. **Difference and threshold:** Computes the absolute difference between the
   background and the current frame, then applies a binary threshold (value 40)
   to isolate strong changes. `cv2.dilate` is run with 6 iterations to
   aggressively expand the white regions so fragmented motion regions from one
   object merge into a single blob.

5. **Contour detection, filtering, and merging:**
   Every contour in the binary mask is iterated over; contours with an area
   below `min_area` (6,000 pixels) are discarded as noise. The surviving boxes
   are then passed through `_merge_boxes()` to combine any that overlap or sit
   close together — so a single person fragmented into head/torso/arm contours
   becomes one unified green box.

6. **Cooldown counter:** If motion was found, the counter resets to
   `cooldown_frames` (8). Otherwise, it decrements by 1 each frame until it
   reaches 0. Motion is reported as active as long as the counter is above 0.

7. **YOLO object identification (nested loop):**
   This runs only when motion is active in the current frame:
   - The outer loop iterates over YOLO result batches (typically one).
   - The inner loop iterates over each detected bounding box within a result.
   - For each detection, it converts YOLO's `(x1, y1, x2, y2)` format to
     `(x, y, w, h)` format, then collects the indices of all motion boxes it
     overlaps using `_boxes_overlap` (35% threshold).
   - If the detection does **not** overlap any motion region, it is a static
     background object and is skipped.
   - If the confidence is above the threshold (0.45), the detection's own
     YOLO box, class name, and confidence are stored in `confident_detections`
     and every matched motion box is marked as "claimed".
   - If the confidence is below the threshold, `frame_uncertain` is set to
     `True` but nothing is drawn.

8. **Drawing boxes (two-phase):**
   - For each motion box **not** claimed by a confident identification, draw
     the green motion box.
   - For each confident detection, draw the orange YOLO box with the label
     (e.g. `Car 87%`) at the YOLO box's actual coordinates. This ensures each
     identified object gets exactly one correctly-sized box — never a duplicate
     green + orange pair.

9. **History and smoothing:** The frame's detections are appended to the rolling
   history, and `_update_stable()` is called to determine the smoothed output.
   When motion ends (counter hits 0), the history is cleared for a fresh start
   on the next motion event.

#### `_update_stable(self)`

Determines the stable (smoothed) set of labels to report from the rolling
history. Multiple labels can be active at once (e.g. "Person" and "Cell Phone").

**Logic:**
1. Counts how many **frames** each object name appears in across the history.
   Uses `set(objects)` per frame so a single frame with multiple of the same
   object counts as 1 vote, not 2.
2. Any label appearing in at least **8 of the last 25 frames** becomes stable
   and is added to the output list.
3. **First identification:** If no label has crossed the vote threshold yet
   and the stable list is empty, the first confident detection is accepted
   immediately — no ramp-up delay.
4. **Uncertain suppression:** If any stable label is already set, the uncertain
   flag is forced to `False` — the system never drops back to "Unidentified"
   while it has confidently identified something.

---

### `app.py` — `App` class

#### `__init__(self)`

Builds the GUI window using CustomTkinter:
- Sets the window title, size, and minimum dimensions.
- Creates three buttons: Open Video, Use Webcam, and Stop.
- Creates a status badge with a colored dot and text label.
- Creates a video display frame with a placeholder message.

#### `open_video(self)`

Opens a file dialog filtered to video formats (`.mp4`, `.avi`, `.mov`, `.mkv`).
If the user selects a file, it creates an OpenCV `VideoCapture` from the file
path and passes it to `start()`.

#### `use_webcam(self)`

Creates an OpenCV `VideoCapture` on device 0 (the default camera) and passes it
to `start()`.

#### `start(self, capture)`

Stops any currently running feed, creates a fresh `MotionDetector` instance
(resetting all state), stores the new capture source, hides the placeholder
text, and begins the frame update loop.

#### `stop(self)`

Releases the OpenCV capture object, resets the status badge to "Waiting for
input...", and restores the placeholder text in the video area.

#### `update_frame(self)`

The main display loop, called every 30ms via `self.after()`:
1. Reads one frame from the capture source. If the read fails (end of video or
   camera error), calls `stop()`.
2. Passes the frame through `detector.process()` to get the annotated frame and
   motion status.
3. Updates the status badge color and text.
4. Converts the frame from BGR (OpenCV) to RGB (PIL), scales it to fit the
   display area while preserving aspect ratio using `thumbnail()` with LANCZOS
   resampling, and converts it to a Tkinter-compatible `PhotoImage`.
5. Schedules itself to run again in 30ms, creating a continuous loop.

#### `set_status(self, text, color)`

Updates the status badge: sets the label text and changes the dot color. Called
by `update_frame()` to reflect the current motion state.

## Tuning

| Parameter         | Default | Effect                                              |
| ----------------- | ------- | --------------------------------------------------- |
| `min_area`        | 6000    | Raise to ignore smaller movements                   |
| `cooldown_frames` | 8       | Raise for longer "Motion Detected" linger           |
| `confidence`      | 0.45    | Lower to identify more objects (more false labels)  |
| Threshold value   | 40      | Pixel-diff cutoff. Lower to catch subtler motion    |
| Dilate iterations | 6       | Raise to merge fragmented motion regions more       |
| Merge pad         | 30 px   | Max gap between boxes that still merge into one     |
| Overlap threshold | 0.35    | Fraction of a YOLO box that must sit over motion    |
| Background alpha  | 0.05    | Raise for faster background adaptation              |
| History size      | 25      | Smoothing window length                             |
| Vote threshold    | 8       | Frames a label needs to appear in to become stable  |
