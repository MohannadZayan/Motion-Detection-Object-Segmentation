import cv2


class MotionDetector:
    """
    Detects motion by comparing each new frame to a learned background.

    Instead of comparing frame N to frame N-1 (which flickers when you
    pause), we keep a "background" image that updates slowly.  Anything
    that differs from that background is treated as movement.

    A cooldown counter prevents the status from snapping off the instant
    movement stops — it stays "Motion Detected" for a few extra frames.
    """

    def __init__(self, min_area=800, cooldown_frames=15):
        # Changes smaller than this (in pixels) are ignored as noise.
        self.min_area = min_area
        # How many frames "Motion Detected" lingers after the last real motion.
        self.cooldown_frames = cooldown_frames

        # The slowly-updating background image (grayscale, float).
        self.background = None
        # Counts down from cooldown_frames to 0 after motion stops.
        self.motion_counter = 0

    def _to_gray(self, frame):
        """Turn a color frame into a smooth grayscale image."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        return gray

    def process(self, frame):
        """
        Compare this frame to the background.

        Returns:
            frame        - the same frame, now with green boxes around movement
            motion_found - True if something moved (or the cooldown is active)
        """
        gray = self._to_gray(frame)

        # First frame: use it as the initial background.
        if self.background is None:
            # Store as float so the weighted average stays precise.
            self.background = gray.astype("float")
            return frame, False

        # Slowly blend the current frame into the background.
        # 0.02 means: 2% new frame + 98% old background each time.
        # This lets the background adapt to lighting changes without
        # reacting to quick movement.
        cv2.accumulateWeighted(gray, self.background, 0.02)

        # Compare the current frame to the stable background.
        bg_uint8 = cv2.convertScaleAbs(self.background)
        difference = cv2.absdiff(bg_uint8, gray)

        # Keep only strong changes.
        _, mask = cv2.threshold(difference, 25, 255, cv2.THRESH_BINARY)

        # Grow the white areas so each moving object is one solid blob.
        mask = cv2.dilate(mask, None, iterations=2)

        # Find the outline of every white blob.
        contours, _ = cv2.findContours(
            mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        # Draw a box around each blob that is big enough.
        motion_in_this_frame = False
        for contour in contours:
            if cv2.contourArea(contour) < self.min_area:
                continue
            motion_in_this_frame = True
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Cooldown: keep reporting motion for a few frames after it stops.
        if motion_in_this_frame:
            self.motion_counter = self.cooldown_frames
        else:
            self.motion_counter = max(0, self.motion_counter - 1)

        return frame, self.motion_counter > 0
