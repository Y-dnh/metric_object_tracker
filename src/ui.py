"""Minimal OpenCV UI helpers."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .measurement import MeasurementResult
from .tracker import TrackerSnapshot


@dataclass
class MouseController:
    """Capture mouse interactions for target selection and reset."""

    _pending_selection: tuple[int, int] | None = None
    _reset_requested: bool = False

    def callback(self, event: int, x: int, y: int, _flags: int, _param: object) -> None:
        """Handle OpenCV mouse events."""

        if event == cv2.EVENT_LBUTTONDOWN:
            self._pending_selection = (int(x), int(y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            self._reset_requested = True

    def consume_selection(self) -> tuple[int, int] | None:
        """Return the latest selection point, if any."""

        selection = self._pending_selection
        self._pending_selection = None
        return selection

    def consume_reset(self) -> bool:
        """Return and clear the pending reset flag."""

        requested = self._reset_requested
        self._reset_requested = False
        return requested


def draw_tracking_overlay(
    frame: np.ndarray,
    snapshot: TrackerSnapshot,
    measurement: MeasurementResult | None,
    precision: int,
    show_distance: bool,
    fps: float | None,
) -> np.ndarray:
    """Render tracker state on the frame."""

    canvas = frame.copy()
    _draw_target(canvas, snapshot)
    _draw_status(canvas, snapshot, fps)
    _draw_measurements(canvas, measurement, precision, show_distance)
    return canvas


def draw_calibration_overlay(
    frame: np.ndarray,
    captured_frames: int,
    min_frames: int,
    board_visible: bool,
) -> np.ndarray:
    """Render calibration instructions."""

    canvas = frame.copy()
    lines = [
        "Calibration",
        f"Samples: {captured_frames}/{min_frames}",
        f"Board: {'Detected' if board_visible else 'Not detected'}",
        "Space capture | Enter solve | Q quit",
    ]
    _draw_block(canvas, lines, (18, 18), accent=(80, 190, 255))
    return canvas


def _draw_target(frame: np.ndarray, snapshot: TrackerSnapshot) -> None:
    if snapshot.contour is not None:
        cv2.polylines(frame, [snapshot.contour.astype(np.int32)], True, (70, 235, 120), 2, cv2.LINE_AA)
    if snapshot.bbox is not None:
        x, y, w, h = snapshot.bbox
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 196, 64), 2, cv2.LINE_AA)


def _draw_status(frame: np.ndarray, snapshot: TrackerSnapshot, fps: float | None) -> None:
    lines = [snapshot.status.value, snapshot.message]
    if fps is not None:
        lines.append(f"{fps:.1f} FPS")
    _draw_block(frame, lines, (18, 18), accent=(100, 220, 120))


def _draw_measurements(
    frame: np.ndarray,
    measurement: MeasurementResult | None,
    precision: int,
    show_distance: bool,
) -> None:
    if measurement is None:
        return

    lines = [
        f"W: {_to_cm(measurement.width_mm, precision)}",
        f"H: {_to_cm(measurement.height_mm, precision)}",
    ]
    if show_distance:
        lines.append(f"D: {_to_cm(measurement.distance_mm, precision)}")

    size = _block_size(lines)
    x = frame.shape[1] - size[0] - 18
    y = frame.shape[0] - size[1] - 18
    _draw_block(frame, lines, (x, y), accent=(86, 194, 255))


def _draw_block(
    frame: np.ndarray,
    lines: list[str],
    top_left: tuple[int, int],
    accent: tuple[int, int, int],
) -> None:
    x, y = top_left
    width, height = _block_size(lines)

    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + width, y + height), (24, 24, 24), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0.0, frame)
    cv2.rectangle(frame, (x, y), (x + width, y + height), (70, 70, 70), 1, cv2.LINE_AA)
    cv2.line(frame, (x, y), (x + width, y), accent, 2, cv2.LINE_AA)

    for index, line in enumerate(lines):
        is_title = index == 0
        font_scale = 0.72 if is_title else 0.56
        color = accent if is_title else (240, 240, 240)
        baseline_y = y + 28 + index * 24
        cv2.putText(
            frame,
            line,
            (x + 12, baseline_y),
            cv2.FONT_HERSHEY_DUPLEX,
            font_scale,
            color,
            1,
            cv2.LINE_AA,
        )


def _block_size(lines: list[str]) -> tuple[int, int]:
    widths = []
    for index, line in enumerate(lines):
        font_scale = 0.72 if index == 0 else 0.56
        width = cv2.getTextSize(line, cv2.FONT_HERSHEY_DUPLEX, font_scale, 1)[0][0]
        widths.append(width)
    return max(widths, default=0) + 24, 16 + len(lines) * 24


def _to_cm(value_mm: float, precision: int) -> str:
    return f"{value_mm / 10.0:.{precision}f} cm"
