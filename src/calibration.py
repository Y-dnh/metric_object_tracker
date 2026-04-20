"""Camera calibration helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml


class CalibrationError(RuntimeError):
    """Raised when calibration data is missing or invalid."""


@dataclass(frozen=True)
class CalibrationData:
    """Intrinsic camera parameters used for undistortion and metric conversion."""

    camera_matrix: np.ndarray
    dist_coeffs: np.ndarray
    image_width: int
    image_height: int
    reprojection_error: float

    def undistort(self, frame: np.ndarray) -> np.ndarray:
        """Return an undistorted version of the input frame."""

        return cv2.undistort(frame, self.camera_matrix, self.dist_coeffs)

    def to_yaml(self, path: Path) -> None:
        """Persist calibration data to YAML."""

        payload = {
            "camera_matrix": self.camera_matrix.astype(float).tolist(),
            "dist_coeffs": self.dist_coeffs.astype(float).reshape(-1).tolist(),
            "image_width": int(self.image_width),
            "image_height": int(self.image_height),
            "reprojection_error": float(self.reprojection_error),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")

    @classmethod
    def from_yaml(cls, path: Path) -> "CalibrationData":
        """Load calibration data from this app format or a simple camera-info YAML."""

        if not path.exists():
            raise CalibrationError(f"Calibration file not found: {path}")

        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise CalibrationError(f"Failed to parse calibration YAML: {path}") from exc

        if not isinstance(payload, dict):
            raise CalibrationError(f"Calibration file must contain a YAML mapping: {path}")

        if "camera_matrix" in payload and "dist_coeffs" in payload:
            camera_matrix = _parse_matrix(payload["camera_matrix"], "camera_matrix")
            dist_coeffs = _parse_vector(payload["dist_coeffs"], "dist_coeffs")
            image_width = payload.get("image_width")
            image_height = payload.get("image_height")
            reprojection_error = float(payload.get("reprojection_error", 0.0))
        elif "K" in payload and "D" in payload:
            camera_matrix = _parse_matrix(payload["K"], "K")
            dist_coeffs = _parse_vector(payload["D"], "D")
            image_width = payload.get("image_width", payload.get("width"))
            image_height = payload.get("image_height", payload.get("height"))
            reprojection_error = 0.0
        elif "camera_matrix" in payload and "distortion_coefficients" in payload:
            camera_matrix = _parse_matrix(payload["camera_matrix"], "camera_matrix")
            dist_coeffs = _parse_vector(payload["distortion_coefficients"], "distortion_coefficients")
            image_width = payload.get("image_width", payload.get("width"))
            image_height = payload.get("image_height", payload.get("height"))
            reprojection_error = 0.0
        else:
            raise CalibrationError(f"Unsupported calibration file format: {path}")

        if image_width is None or image_height is None:
            raise CalibrationError(f"Calibration file has no image size fields: {path}")
        if dist_coeffs.size < 4:
            raise CalibrationError("distortion coefficients must contain at least 4 values")

        return cls(
            camera_matrix=camera_matrix,
            dist_coeffs=dist_coeffs.reshape(-1),
            image_width=int(image_width),
            image_height=int(image_height),
            reprojection_error=float(reprojection_error),
        )

    @classmethod
    def from_camera_info(cls, settings: dict[str, Any], image_size: tuple[int, int]) -> "CalibrationData":
        """Build calibration data from a camera-info file or direct intrinsic values."""

        if settings["file"] is not None:
            return cls.from_yaml(settings["file"])

        frame_width, frame_height = image_size
        fx = settings["fx"]
        fy = settings["fy"]
        if fx is None and settings["horizontal_fov_deg"] is not None:
            fx = _focal_from_fov(frame_width, settings["horizontal_fov_deg"])
        if fy is None and settings["vertical_fov_deg"] is not None:
            fy = _focal_from_fov(frame_height, settings["vertical_fov_deg"])
        if fx is None and fy is not None:
            fx = fy
        if fy is None and fx is not None:
            fy = fx
        if fx is None or fy is None:
            raise CalibrationError(
                "camera_info mode requires either camera_info.file, fx/fy, or horizontal/vertical FOV"
            )

        cx = float(settings["cx"]) if settings["cx"] is not None else (frame_width - 1) / 2.0
        cy = float(settings["cy"]) if settings["cy"] is not None else (frame_height - 1) / 2.0
        camera_matrix = np.array(
            [
                [float(fx), 0.0, cx],
                [0.0, float(fy), cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        return cls(
            camera_matrix=camera_matrix,
            dist_coeffs=np.asarray(settings["dist_coeffs"], dtype=np.float64).reshape(-1),
            image_width=int(frame_width),
            image_height=int(frame_height),
            reprojection_error=0.0,
        )


class CameraCalibrator:
    """Interactive checkerboard-based camera calibrator."""

    def __init__(self, settings: dict[str, Any]) -> None:
        self.board_cols = int(settings["board_cols"])
        self.board_rows = int(settings["board_rows"])
        self.square_size_mm = float(settings["square_size_mm"])
        self.min_frames = int(settings["min_frames"])
        self._object_points_template = self._create_object_points()
        self._object_points: list[np.ndarray] = []
        self._image_points: list[np.ndarray] = []
        self._image_size: tuple[int, int] | None = None

    @property
    def captured_frames(self) -> int:
        """Return the number of accepted calibration samples."""

        return len(self._image_points)

    def detect_board(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        """Detect and draw checkerboard corners on a copy of the frame."""

        display = frame.copy()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCorners(
            gray,
            (self.board_cols, self.board_rows),
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE,
        )
        if not found or corners is None:
            return display, None

        refined = cv2.cornerSubPix(
            gray,
            corners,
            (11, 11),
            (-1, -1),
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001),
        )
        cv2.drawChessboardCorners(display, (self.board_cols, self.board_rows), refined, found)
        return display, refined

    def add_sample(self, corners: np.ndarray, image_size: tuple[int, int]) -> None:
        """Store a validated checkerboard observation."""

        self._object_points.append(self._object_points_template.copy())
        self._image_points.append(corners.astype(np.float32).copy())
        self._image_size = image_size

    def can_calibrate(self) -> bool:
        """Return whether enough samples were collected."""

        return self.captured_frames >= self.min_frames

    def calibrate(self) -> CalibrationData:
        """Compute intrinsic parameters from accumulated checkerboard samples."""

        if not self.can_calibrate():
            raise CalibrationError(f"Need at least {self.min_frames} samples, got {self.captured_frames}")
        if self._image_size is None:
            raise CalibrationError("Calibration image size is unknown")

        reprojection_error, camera_matrix, dist_coeffs, _, _ = cv2.calibrateCamera(
            self._object_points,
            self._image_points,
            self._image_size,
            None,
            None,
        )
        if not np.isfinite(reprojection_error):
            raise CalibrationError("cv2.calibrateCamera returned a non-finite error")

        return CalibrationData(
            camera_matrix=camera_matrix,
            dist_coeffs=dist_coeffs.reshape(-1),
            image_width=int(self._image_size[0]),
            image_height=int(self._image_size[1]),
            reprojection_error=float(reprojection_error),
        )

    def _create_object_points(self) -> np.ndarray:
        """Create the checkerboard points in the board reference frame."""

        grid = np.zeros((self.board_rows * self.board_cols, 3), dtype=np.float32)
        grid[:, :2] = np.mgrid[0 : self.board_cols, 0 : self.board_rows].T.reshape(-1, 2).astype(np.float32)
        grid[:, :2] *= np.float32(self.square_size_mm)
        return grid


def _parse_matrix(value: Any, field_name: str) -> np.ndarray:
    """Parse a 3x3 matrix from either a plain list or OpenCV/ROS mapping."""

    if isinstance(value, dict):
        value = value.get("data")
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.size != 9:
        raise CalibrationError(f"{field_name} must contain 9 values")
    return matrix.reshape(3, 3)


def _parse_vector(value: Any, field_name: str) -> np.ndarray:
    """Parse a distortion vector from either a plain list or OpenCV/ROS mapping."""

    if isinstance(value, dict):
        value = value.get("data")
    vector = np.asarray(value, dtype=np.float64).reshape(-1)
    if vector.size == 0:
        raise CalibrationError(f"{field_name} must not be empty")
    return vector


def _focal_from_fov(axis_pixels: int, fov_degrees: float) -> float:
    """Compute focal length in pixels from field of view."""

    half_angle = math.radians(float(fov_degrees)) / 2.0
    if half_angle <= 0.0 or half_angle >= math.pi / 2.0:
        raise CalibrationError("FOV must be in the range (0, 180) degrees")
    return float(axis_pixels) / (2.0 * math.tan(half_angle))
