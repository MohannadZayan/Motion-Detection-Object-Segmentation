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

    def __init__(self, min_area=6000, cooldown_frames=8, confidence=0.45):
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

    def _merge_boxes(self, boxes, pad=30):
        """Merge boxes that overlap or sit within `pad` pixels of each other."""
        if not boxes:
            return []

        remaining = [list(b) for b in boxes]
        merged = []
        while remaining:
            x, y, w, h = remaining.pop(0)
            changed = True
            while changed:
                changed = False
                for other in list(remaining):
                    ox, oy, ow, oh = other
                    if (x < ox + ow + pad and ox < x + w + pad and
                            y < oy + oh + pad and oy < y + h + pad):
                        nx = min(x, ox)
                        ny = min(y, oy)
                        nw = max(x + w, ox + ow) - nx
                        nh = max(y + h, oy + oh) - ny
                        x, y, w, h = nx, ny, nw, nh
                        remaining.remove(other)
                        changed = True
            merged.append((x, y, w, h))
        return merged

    def _boxes_overlap(self, a, b):
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        ix1, iy1 = max(ax, bx), max(ay, by)
        ix2, iy2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
        if ix2 <= ix1 or iy2 <= iy1:
            return False
        intersection = (ix2 - ix1) * (iy2 - iy1)
        return intersection > 0.35 * min(aw * ah, bw * bh)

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
        _, mask = cv2.threshold(difference, 40, 255, cv2.THRESH_BINARY)
        mask = cv2.dilate(mask, None, iterations=6)

        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
        )

        raw_boxes = [
            cv2.boundingRect(c) for c in contours
            if cv2.contourArea(c) >= self.min_area
        ]
        motion_boxes = self._merge_boxes(raw_boxes)
        motion_in_this_frame = len(motion_boxes) > 0

        if motion_in_this_frame:
            self.motion_counter = self.cooldown_frames
        else:
            self.motion_counter = max(0, self.motion_counter - 1)

        frame_objects = []
        frame_uncertain = False
        claimed_motion = set()
        confident_detections = []

        if motion_in_this_frame:
            results = self.model(frame, verbose=False)
            for result in results:
                for box in result.boxes:
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = box.xyxy[0].int().tolist()
                    yolo_box = (x1, y1, x2 - x1, y2 - y1)

                    matching = [
                        i for i, mb in enumerate(motion_boxes)
                        if self._boxes_overlap(yolo_box, mb)
                    ]
                    if not matching:
                        continue

                    cls_name = self.model.names[int(box.cls[0])].title()

                    if conf >= self.confidence:
                        frame_objects.append(cls_name)
                        for i in matching:
                            claimed_motion.add(i)
                        confident_detections.append((yolo_box, cls_name, conf))
                    else:
                        frame_uncertain = True

            self._history.append((frame_objects, frame_uncertain))
            self._update_stable()
        elif self.motion_counter == 0:
            self._history.clear()
            self._stable_objects = []
            self._stable_uncertain = False

        # Draw green boxes only for motion regions that didn't get a YOLO label
        for i, box in enumerate(motion_boxes):
            if i in claimed_motion:
                continue
            cv2.rectangle(
                frame,
                (box[0], box[1]),
                (box[0] + box[2], box[1] + box[3]),
                (0, 255, 0), 2,
            )

        # Draw the identification box+label on top of the motion box
        for box, cls_name, conf in confident_detections:
            x, y, w, h = box
            label = f"{cls_name} {conf:.0%}"
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 180, 255), 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(
                frame, (x, y - th - 10), (x + tw + 6, y),
                (0, 180, 255), -1,
            )
            cv2.putText(
                frame, label, (x + 3, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2,
            )

        return frame, self.motion_counter > 0, self._stable_objects, self._stable_uncertain

    def _update_stable(self):
        """Keep every label that appears consistently across recent frames."""
        counts = Counter()
        any_uncertain = False
        for objects, uncertain in self._history:
            for name in set(objects):
                counts[name] += 1
            if uncertain:
                any_uncertain = True

        # Any label seen in at least 8 of the last 25 frames is stable.
        stable = [name for name, c in counts.most_common() if c >= 8]

        if stable:
            self._stable_objects = stable
            self._stable_uncertain = False
        elif counts and not self._stable_objects:
            # No label has crossed the vote threshold yet — accept the first
            # confident detection immediately so there is no ramp-up delay.
            self._stable_objects = [counts.most_common(1)[0][0]]
            self._stable_uncertain = False
        elif not self._stable_objects:
            self._stable_uncertain = any_uncertain
        else:
            # Existing labels no longer meet threshold — keep them briefly
            # (the history will clear them naturally when motion ends).
            self._stable_uncertain = False
