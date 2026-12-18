import cv2
from ultralytics import YOLO


class MotionDetector:
    """
    Detects motion by comparing each new frame to a learned background,
    then identifies moving objects using YOLOv8.

    A cooldown counter prevents the status from snapping off the instant
    movement stops — it stays "Motion Detected" for a few extra frames.
    """

    def __init__(self, min_area=800, cooldown_frames=8, confidence=0.70):
        self.min_area = min_area
        self.cooldown_frames = cooldown_frames
        self.confidence = confidence

        self.background = None
        self.motion_counter = 0

        self.model = YOLO("yolov8n.pt")
        self._cached_objects = []
        self._cached_uncertain = False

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
        return intersection > 0.3 * min(aw * ah, bw * bh)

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

        detected_objects = []
        uncertain = False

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
                        detected_objects.append(cls_name)
                        color = (0, 180, 255)
                    else:
                        label = f"? {conf:.0%}"
                        uncertain = True
                        color = (100, 100, 200)

                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    (tw, th), _ = cv2.getTextSize(
                        label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1,
                    )
                    cv2.rectangle(
                        frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1,
                    )
                    cv2.putText(
                        frame, label, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1,
                    )

            self._cached_objects = detected_objects
            self._cached_uncertain = uncertain
        elif self.motion_counter > 0:
            detected_objects = self._cached_objects
            uncertain = self._cached_uncertain

        return frame, self.motion_counter > 0, detected_objects, uncertain
