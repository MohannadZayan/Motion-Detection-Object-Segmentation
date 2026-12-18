# Motion Detection and Movement Analysis System

A simple computer vision app that detects moving objects by comparing
consecutive video frames. It works with an uploaded video file **or** your
laptop's live webcam, and draws green boxes around whatever is moving.

## Files

| File                  | What it does                                                        |
| --------------------- | ------------------------------------------------------------------ |
| `motion_detector.py`  | The core logic: compares two frames and finds the moving regions.  |
| `app.py`              | The window (GUI) with the buttons, status text, and video display. |
| `requirements.txt`    | The Python libraries this project needs.                           |

## How it works (the short version)

1. Read the video one frame at a time.
2. Convert each frame to blurred grayscale (color is not needed for motion).
3. Subtract the previous frame from the current one — this is **frame differencing**.
4. Turn the strong differences white and everything else black (a "mask").
5. Find the white blobs and draw a green box around each one big enough to matter.
6. If any box was drawn, show "Motion Detected".

## Setup

Install the required libraries (run this once):

```powershell
pip install -r requirements.txt
```

## Run

```powershell
python app.py
```

Then click:

- **Open Video** — pick a video file from your computer.
- **Use Webcam** — turn on your laptop camera for live detection.
- **Stop** — stop the current video or camera.

## Tuning

Open `motion_detector.py` and change `min_area` (default `800`):

- **Lower** it to detect smaller movements.
- **Raise** it to ignore small movements and only catch big ones.
