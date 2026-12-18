from collections import Counter, deque

import cv2
from ultralytics import YOLO


class MotionDetector:
    """
    Detects motion by comparing each new frame to a learned background,
    then identifies moving objects using YOLOv8.

    A cooldown counter prevents the status from snapping off the instant
    movement stops — it stays "Motion Detected" for a few extra frames.
    """

    def __init__(self, min_area=3000, cooldown_frames=8, confidence=0.60):
        self.min_area = min_area
        self.cooldown_frames = cooldown_frames
        self.confidence = confidence

        self.background = None
        self.motion_counter = 0

        self.model = YOLO("yolov8n.pt")

        self._history = deque(maxlen=25)
        self._stable_objects = []
        self._stable_uncertain = False

    def _to_gray(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        return gray

    def _boxes_overlap(self, a, b):
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        ix1, iy1 = max(ax, bx), max(ay, by)
        ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
        if ix2 <= ix1 or iy2 <= iy1:
            return False
        intersection = (ix2 - ix1) * (iy2 - iy1)
        return intersection > 0.5 * min(aw * ah, bw * bh)

    def process(self, frame):
        """
        Compare this frame to the background and identify moving objects.

        Returns:
            frame      – the frame with boxes drawn around movement / objects
            motion     – True if something moved (or the cooldown is active)
            objects    – list of identified object names (above confidence)
            uncertain  – True if something was detected below confidence
        """
        gray = self._to_gray(frame)

        if self.background is None:
            self.background = gray.astype("float")
            return frame, False, [], False

        cv2.accumulateWeighted(gray, self.background, 0.05)

        bg_uint8 = cv2.convertScaleAbs(self.background)
        difference = cv2.absdiff(bg_uint8, gray)
        _, mask = cv2.threshold(difference, 25, 255, cv2.THRESH_BINARY)
        mask = cv2.dilate(mask, None, iterations=2)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )

        motion_boxes = []
        motion_in_this_frame = False
        for contour in contours:
            if cv2.contourArea(contour) < self.min_area:
                continue
            motion_in_this_frame = True
            box = cv2.boundingRect(contour)
            motion_boxes.append(box)
            cv2.rectangle(
                frame,
                (box[0], box[1]),
                (box[0] + box[2], box[1] + box[3]),
                (0, 255, 0), 2,
            )

        if motion_in_this_frame:
            self.motion_counter = self.cooldown_frames
        else:
            self.motion_counter = max(0, self.motion_counter - 1)

        frame_objects = []
        frame_uncertain = False

        if motion_in_this_frame:
            results = self.model(frame, verbose=False)
            for result in results:
                for box in result.boxes:
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = box.xyxy[0].int().tolist()
                    yolo_box = (x1, y1, x2 - x1, y2 - y1)

                    if not any(self._boxes_overlap(yolo_box, mb) for mb in motion_boxes):
                        continue

                    cls_name = self.model.names[int(box.cls[0])].title()

                    if conf >= self.confidence:
                        label = f"{cls_name} {conf:.0%}"
                        frame_objects.append(cls_name)
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 180, 255), 2)
                        (tw, th), _ = cv2.getTextSize(
                            label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2,
                        )
                        cv2.rectangle(
                            frame, (x1, y1 - th - 10), (x1 + tw + 6, y1),
                            (0, 180, 255), -1,
                        )
                        cv2.putText(
                            frame, label, (x1 + 3, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
                        )
                    else:
                        frame_uncertain = True

            self._history.append((frame_objects, frame_uncertain))
            self._update_stable()
        elif self.motion_counter == 0:
            self._history.clear()
            self._stable_objects = []
            self._stable_uncertain = False

        return frame, self.motion_counter > 0, self._stable_objects, self._stable_uncertain

    def _update_stable(self):
        """Pick the single most common label, with hysteresis to prevent flipping."""
        counts = Counter()
        any_uncertain = False
        for objects, uncertain in self._history:
            for name in objects:
                counts[name] += 1
            if uncertain:
                any_uncertain = True

        if counts:
            best, best_count = counts.most_common(1)[0]
            current = self._stable_objects[0] if self._stable_objects else None

            if current is None:
                # No label yet — accept the first confident detection immediately
                self._stable_objects = [best]
                self._stable_uncertain = False
                return

            if best_count >= 5:
                if current and current in counts:
                    if best != current and best_count < counts[current] + 4:
                        return
                self._stable_objects = [best]
                self._stable_uncertain = False
                return

        if not self._stable_objects:
            self._stable_uncertain = any_uncertain
        else:
            self._stable_uncertain = False
