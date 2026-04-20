"""Metric estimation utilities."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


BBox = tuple[int, int, int, int]


@dataclass(frozen=True)
class MeasurementResult:
    """Physical size and distance estimates."""

    width_mm: float
    height_mm: float
    distance_mm: float


class MeasurementEstimator:
    """Estimate object metrics from bounding box size and calibrated intrinsics."""

    def __init__(
        self,
        camera_matrix: np.ndarray,
        base_distance_mm: float,
        ema_alpha: float,
        use_z_estimation: bool,
    ) -> None:
        self._fx = float(camera_matrix[0, 0])
        self._fy = float(camera_matrix[1, 1])
        self._base_distance_mm = float(base_distance_mm)
        self._ema_alpha = float(ema_alpha)
        self._use_z_estimation = bool(use_z_estimation)
        self._initial_area_px: float | None = None
        self._smoothed: MeasurementResult | None = None

    def reset(self) -> None:
        """Reset cached state for a new target."""

        self._initial_area_px = None
        self._smoothed = None

    def initialize(self, initial_area_px: float) -> None:
        """Capture the baseline area at the selection distance."""

        if initial_area_px <= 0:
            raise ValueError("initial_area_px must be > 0")
        self._initial_area_px = float(initial_area_px)
        self._smoothed = None

    def update(self, bbox: BBox, current_area_px: float) -> MeasurementResult:
        """Compute a smoothed measurement for the current frame."""

        if self._initial_area_px is None:
            raise RuntimeError("MeasurementEstimator must be initialized before update()")
        if current_area_px <= 0:
            raise ValueError("current_area_px must be > 0")

        _, _, width_px, height_px = bbox
        distance_mm = self._base_distance_mm
        if self._use_z_estimation:
            distance_mm = self._base_distance_mm * math.sqrt(self._initial_area_px / float(current_area_px))

        raw = MeasurementResult(
            width_mm=float(width_px) * distance_mm / self._fx,
            height_mm=float(height_px) * distance_mm / self._fy,
            distance_mm=distance_mm,
        )
        self._smoothed = raw if self._smoothed is None else self._ema(self._smoothed, raw)
        return self._smoothed

    def _ema(self, previous: MeasurementResult, current: MeasurementResult) -> MeasurementResult:
        """Apply exponential moving average to the measurement triplet."""

        alpha = self._ema_alpha
        return MeasurementResult(
            width_mm=alpha * current.width_mm + (1.0 - alpha) * previous.width_mm,
            height_mm=alpha * current.height_mm + (1.0 - alpha) * previous.height_mm,
            distance_mm=alpha * current.distance_mm + (1.0 - alpha) * previous.distance_mm,
        )
