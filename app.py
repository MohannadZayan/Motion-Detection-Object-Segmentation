import customtkinter as ctk
from tkinter import filedialog

import cv2
from PIL import Image, ImageTk

from motion_detector import MotionDetector

# Dark modern theme
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")


class App(ctk.CTk):
    """A modern window that plays a video (or the webcam) and highlights motion."""

    def __init__(self):
        super().__init__()
        self.title("Motion Detection and Movement Analysis System")
        self.geometry("900x700")
        self.minsize(700, 500)

        self.detector = MotionDetector()
        self.capture = None

        # ── Title bar ──
        title = ctk.CTkLabel(
            self, text="Motion Detection System",
            font=ctk.CTkFont(size=24, weight="bold"),
        )
        title.pack(pady=(20, 5))

        subtitle = ctk.CTkLabel(
            self, text="Upload a video or use your webcam to detect movement",
            font=ctk.CTkFont(size=13), text_color="gray",
        )
        subtitle.pack(pady=(0, 15))

        # ── Buttons row ──
        buttons = ctk.CTkFrame(self, fg_color="transparent")
        buttons.pack(pady=5)

        ctk.CTkButton(
            buttons, text="📂  Open Video", command=self.open_video,
            width=160, height=38, font=ctk.CTkFont(size=14),
        ).pack(side="left", padx=8)

        ctk.CTkButton(
            buttons, text="📷  Use Webcam", command=self.use_webcam,
            width=160, height=38, font=ctk.CTkFont(size=14),
            fg_color="#2ecc71", hover_color="#27ae60",
        ).pack(side="left", padx=8)

        ctk.CTkButton(
            buttons, text="⏹  Stop", command=self.stop,
            width=120, height=38, font=ctk.CTkFont(size=14),
            fg_color="#e74c3c", hover_color="#c0392b",
        ).pack(side="left", padx=8)

        # ── Status badge ──
        self.status_frame = ctk.CTkFrame(self, corner_radius=12, height=40)
        self.status_frame.pack(pady=(15, 10))

        self.status_dot = ctk.CTkLabel(
            self.status_frame, text="●", font=ctk.CTkFont(size=16),
            text_color="gray",
        )
        self.status_dot.pack(side="left", padx=(15, 5), pady=8)

        self.status_label = ctk.CTkLabel(
            self.status_frame, text="Waiting for input...",
            font=ctk.CTkFont(size=15, weight="bold"),
        )
        self.status_label.pack(side="left", padx=(0, 15), pady=8)

        # ── Video display area ──
        self.video_frame = ctk.CTkFrame(self, corner_radius=12)
        self.video_frame.pack(padx=20, pady=(5, 20), fill="both", expand=True)

        self.video_label = ctk.CTkLabel(self.video_frame, text="")
        self.video_label.pack(fill="both", expand=True, padx=5, pady=5)

        # Placeholder text shown before any video is loaded
        self.placeholder = ctk.CTkLabel(
            self.video_frame,
            text="No video loaded\n\nClick 'Open Video' or 'Use Webcam' to start",
            font=ctk.CTkFont(size=16), text_color="gray",
        )
        self.placeholder.place(relx=0.5, rely=0.5, anchor="center")

    # ── Actions ──

    def open_video(self):
        """Ask the user to pick a video file, then start playing it."""
        path = filedialog.askopenfilename(
            title="Choose a video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv")],
        )
        if path:
            self.start(cv2.VideoCapture(path))

    def use_webcam(self):
        """Start reading from the laptop's camera (device number 0)."""
        self.start(cv2.VideoCapture(0))

    def start(self, capture):
        """Begin showing frames from the given video or webcam."""
        self.stop()
        self.detector = MotionDetector()
        self.capture = capture
        self.placeholder.place_forget()  # hide the placeholder text
        self.update_frame()

    def stop(self):
        """Stop and release the current video or webcam."""
        if self.capture is not None:
            self.capture.release()
            self.capture = None
        self.set_status("Waiting for input...", "gray")
        self.placeholder.place(relx=0.5, rely=0.5, anchor="center")

    # ── Frame loop ──

    def update_frame(self):
        """Read one frame, detect motion in it, and show it. Then repeat."""
        if self.capture is None:
            return

        ok, frame = self.capture.read()
        if not ok:
            self.stop()
            return

        frame, motion, objects, uncertain = self.detector.process(frame)

        if motion:
            if objects:
                names = ", ".join(dict.fromkeys(objects))
                self.set_status(f"Motion Detected: {names}", "#2ecc71")
            elif uncertain:
                self.set_status("Motion Detected: Unidentified", "#f39c12")
            else:
                self.set_status("Motion Detected", "#2ecc71")
        else:
            self.set_status("No motion", "#888888")

        # Convert BGR → RGB, resize to fit the window, and display.
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb)

        # Scale the frame to fit inside the video area while keeping proportions.
        max_w = self.video_frame.winfo_width() - 10
        max_h = self.video_frame.winfo_height() - 10
        if max_w > 50 and max_h > 50:
            pil_image.thumbnail((max_w, max_h), Image.LANCZOS)

        image = ImageTk.PhotoImage(pil_image)
        self.video_label.configure(image=image, text="")
        self.video_label.image = image

        self.after(30, self.update_frame)

    def set_status(self, text, color):
        """Update the status badge text and dot color."""
        self.status_label.configure(text=text)
        self.status_dot.configure(text_color=color)


if __name__ == "__main__":
    app = App()
    app.mainloop()
