"""Record downscaled RGB or motion-only camera frames for model training.

Run this file directly with ``python training_image_recorder.py``.  RGB and
foreground recordings deliberately use different dataset roots so that the
existing training pipeline creates one model per input representation::

    data/rgb/<label>/*.jpg
    data/foreground/<label>/*.png
"""

from __future__ import annotations

import argparse
import re
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from camera import TrackedForegroundExtractor
from config import DATASETS_DIR, TrainingConfig


RGB_MODE = "rgb"
FOREGROUND_MODE = "foreground"
RECORDING_MODES = (RGB_MODE, FOREGROUND_MODE)
_INVALID_LABEL_CHARACTERS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_WINDOWS_RESERVED_NAMES = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}


def normalize_label(label: str) -> str:
    """Return a safe single-folder class name entered by the user."""
    normalized = _INVALID_LABEL_CHARACTERS.sub("_", label.strip()).strip(" .")
    if (
        not normalized
        or normalized in {".", ".."}
        or normalized.split(".", 1)[0].upper() in _WINDOWS_RESERVED_NAMES
    ):
        raise ValueError("Bitte ein gültiges Label eingeben.")
    return normalized


def prepare_training_image(
    frame: np.ndarray,
    mode: str,
    image_size: int,
    foreground_extractor: TrackedForegroundExtractor | None = None,
) -> np.ndarray:
    """Create one RGB image or full-frame binary camera motion mask."""
    if mode not in RECORDING_MODES:
        raise ValueError(f"Unknown recording mode: {mode}")
    if image_size < 4:
        raise ValueError("image_size must be at least 4")

    processed = frame
    if mode == FOREGROUND_MODE:
        extractor = foreground_extractor or TrackedForegroundExtractor()
        _, mask, _, _ = extractor.extract(frame)
        processed = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

    if mode == FOREGROUND_MODE:
        # Nearest-neighbour keeps the full-resolution mask strictly black/white.
        interpolation = cv2.INTER_NEAREST
    else:
        interpolation = (
            cv2.INTER_AREA
            if processed.shape[0] > image_size or processed.shape[1] > image_size
            else cv2.INTER_LINEAR
        )
    training_image = cv2.resize(
        processed, (image_size, image_size), interpolation=interpolation
    )
    return training_image


def save_jpeg(path: Path, image: np.ndarray, quality: int = 95) -> None:
    """Save through imencode so Unicode labels also work on Windows."""
    success, encoded = cv2.imencode(
        ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    if not success:
        raise OSError(f"Bild konnte nicht kodiert werden: {path}")
    path.write_bytes(encoded.tobytes())


def save_png(path: Path, image: np.ndarray) -> None:
    """Save a lossless PNG so binary motion masks stay black and white."""
    success, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    if not success:
        raise OSError(f"Bild konnte nicht kodiert werden: {path}")
    path.write_bytes(encoded.tobytes())


class TrainingImageRecorder:
    """Small Tk UI that records every received camera frame."""

    def __init__(
        self,
        root,
        camera_index: int = 0,
        image_size: int = TrainingConfig.image_size,
        output_root: Path = DATASETS_DIR,
    ):
        import tkinter as tk
        from tkinter import messagebox, ttk

        from PIL import Image, ImageTk

        if image_size < 4:
            raise ValueError("Die Bildgröße muss mindestens 4 Pixel betragen.")

        self.root = root
        self.tk = tk
        self.ttk = ttk
        self.messagebox = messagebox
        self.Image = Image
        self.ImageTk = ImageTk
        self.image_size = image_size
        self.output_root = Path(output_root)

        self.capture = cv2.VideoCapture(camera_index)
        if not self.capture.isOpened():
            self.capture.release()
            raise RuntimeError(f"Kamera {camera_index} konnte nicht geöffnet werden.")

        self.foreground_extractor = TrackedForegroundExtractor()
        self.recording = False
        self.recording_directory = None
        self.session_name = ""
        self.saved_frames = 0
        self.preview_photo = None
        self.closed = False

        self.label_var = tk.StringVar()
        self.mode_var = tk.StringVar(value=RGB_MODE)
        self.status_var = tk.StringVar(value="Bereit")
        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.after(0, self._update_camera)

    def _build_ui(self) -> None:
        self.root.title("Trainingsbilder aufnehmen")
        self.root.minsize(620, 700)

        controls = self.ttk.Frame(self.root, padding=12)
        controls.pack(fill="x")
        controls.columnconfigure(1, weight=1)

        self.ttk.Label(controls, text="Label:").grid(
            row=0, column=0, padx=(0, 8), pady=4, sticky="w"
        )
        self.label_entry = self.ttk.Entry(
            controls, textvariable=self.label_var, width=32
        )
        self.label_entry.grid(row=0, column=1, columnspan=2, pady=4, sticky="ew")
        self.label_entry.focus_set()

        self.ttk.Label(controls, text="Modus:").grid(
            row=1, column=0, padx=(0, 8), pady=4, sticky="w"
        )
        self.rgb_button = self.ttk.Radiobutton(
            controls, text="RGB", value=RGB_MODE, variable=self.mode_var
        )
        self.rgb_button.grid(row=1, column=1, pady=4, sticky="w")
        self.foreground_button = self.ttk.Radiobutton(
            controls,
            text="Motion-Maske (S/W)",
            value=FOREGROUND_MODE,
            variable=self.mode_var,
        )
        self.foreground_button.grid(row=1, column=2, pady=4, sticky="w")

        self.record_button = self.ttk.Button(
            controls, text="Erstellen", command=self.toggle_recording
        )
        self.record_button.grid(
            row=2, column=0, columnspan=3, pady=(10, 4), sticky="ew"
        )

        self.preview_label = self.ttk.Label(self.root, anchor="center")
        self.preview_label.pack(fill="both", expand=True, padx=12, pady=(0, 8))
        self.ttk.Label(
            self.root, textvariable=self.status_var, anchor="center", padding=8
        ).pack(fill="x")

    def toggle_recording(self) -> None:
        if self.recording:
            self.stop_recording()
        else:
            self.start_recording()

    def start_recording(self) -> None:
        try:
            label = normalize_label(self.label_var.get())
        except ValueError as error:
            self.messagebox.showerror("Label fehlt", str(error))
            return

        mode = self.mode_var.get()
        self.recording_directory = self.output_root / mode / label
        try:
            self.recording_directory.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            self.messagebox.showerror(
                "Speicherfehler",
                f"Zielordner konnte nicht erstellt werden:\n{error}",
            )
            return
        self.session_name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self.saved_frames = 0
        self.recording = True
        self._set_inputs_enabled(False)
        self.record_button.configure(text="Stoppen")
        self.status_var.set(f"Aufnahme läuft: {mode}/{label}")

    def stop_recording(self) -> None:
        self.recording = False
        self._set_inputs_enabled(True)
        self.record_button.configure(text="Erstellen")
        self.status_var.set(
            f"Gestoppt: {self.saved_frames} Bilder gespeichert in "
            f"{self.recording_directory}"
        )

    def _set_inputs_enabled(self, enabled: bool) -> None:
        state = "normal" if enabled else "disabled"
        self.label_entry.configure(state=state)
        self.rgb_button.configure(state=state)
        self.foreground_button.configure(state=state)

    def _update_camera(self) -> None:
        if self.closed:
            return

        success, frame = self.capture.read()
        if not success:
            self.status_var.set("Kameraframe konnte nicht gelesen werden.")
            self.root.after(100, self._update_camera)
            return

        mode = self.mode_var.get()
        image = prepare_training_image(
            frame, mode, self.image_size, self.foreground_extractor
        )

        if self.recording:
            extension = ".png" if mode == FOREGROUND_MODE else ".jpg"
            path = self.recording_directory / (
                f"{self.session_name}_{self.saved_frames:06d}{extension}"
            )
            try:
                if mode == FOREGROUND_MODE:
                    save_png(path, image)
                else:
                    save_jpeg(path, image)
            except OSError as error:
                self.stop_recording()
                self.messagebox.showerror("Speicherfehler", str(error))
            else:
                self.saved_frames += 1
                self.status_var.set(
                    f"Aufnahme läuft: {mode} | {self.saved_frames} Bilder | "
                    f"{self.image_size} x {self.image_size} px"
                )

        preview_size = min(600, max(384, self.image_size * 4))
        preview = cv2.resize(
            image, (preview_size, preview_size), interpolation=cv2.INTER_NEAREST
        )
        preview = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)
        pil_image = self.Image.fromarray(preview)
        self.preview_photo = self.ImageTk.PhotoImage(image=pil_image)
        self.preview_label.configure(image=self.preview_photo)
        self.root.after(1, self._update_camera)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.recording = False
        self.capture.release()
        self.root.destroy()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Trainingsbilder aus einer Kamera als RGB oder Foreground aufnehmen."
    )
    parser.add_argument("--camera", type=int, default=0, help="Kameraindex (Standard: 0)")
    parser.add_argument(
        "--image-size",
        type=int,
        default=TrainingConfig.image_size,
        help=f"Kantenlänge der Bilder (Standard: {TrainingConfig.image_size})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATASETS_DIR,
        help=f"Dataset-Ordner (Standard: {DATASETS_DIR})",
    )
    return parser.parse_args()


def main() -> None:
    import tkinter as tk
    from tkinter import messagebox

    args = parse_args()
    root = tk.Tk()
    try:
        TrainingImageRecorder(
            root,
            camera_index=args.camera,
            image_size=args.image_size,
            output_root=args.output_dir,
        )
    except (RuntimeError, ValueError) as error:
        root.withdraw()
        messagebox.showerror("Trainingsbilder", str(error))
        root.destroy()
        return
    root.mainloop()


if __name__ == "__main__":
    main()
