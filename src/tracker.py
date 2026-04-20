"""Prompted segmentation and optical-flow object tracking."""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .config import AppSettings


BBox = tuple[int, int, int, int]


class TrackingStatus(str, Enum):
    """High-level tracker states exposed to the UI."""

    IDLE = "IDLE"
    SELECTING = "SELECTING"
    TRACKING = "TRACKING"
    REFINING = "REFINING"
    LOST = "LOST"


@dataclass
class TrackData:
    """Track representation for the current target."""

    contour: np.ndarray
    bbox: BBox
    area_px: float
    features: np.ndarray
    score: float


@dataclass(frozen=True)
class TrackerSnapshot:
    """Read-only tracker state for rendering and measurements."""

    status: TrackingStatus
    bbox: BBox | None
    contour: np.ndarray | None
    area_px: float | None
    message: str


@dataclass(frozen=True)
class FlowOutcome:
    """Result of one optical-flow prediction step."""

    track: TrackData
    inlier_count: int
    degraded: bool


class ObjectTracker:
    """Interactive SAM-initialized tracker with optical-flow updates."""

    def __init__(self, settings: AppSettings) -> None:
        self.settings = settings
        self._sam_model = self._load_sam_model(str(settings.sam["model"]))
        self._track: TrackData | None = None
        self._prev_gray: np.ndarray | None = None
        self._status = TrackingStatus.IDLE
        self._display_status = TrackingStatus.IDLE
        self._message = "LMB select object | RMB reset | Q quit"
        self._frame_index = 0
        self._lost_frames = 0

    @property
    def has_active_track(self) -> bool:
        """Return whether a target is currently being tracked."""

        return self._track is not None and self._status == TrackingStatus.TRACKING

    @property
    def status(self) -> TrackingStatus:
        """Return the persistent tracker status."""

        return self._status

    def reset(self, status: TrackingStatus = TrackingStatus.IDLE, message: str | None = None) -> None:
        """Clear the active target and reset tracker state."""

        self._track = None
        self._prev_gray = None
        self._frame_index = 0
        self._lost_frames = 0
        self._status = status
        self._display_status = status
        self._message = message or ("LMB select object | RMB reset | Q quit" if status == TrackingStatus.IDLE else "Tracking lost")

    def select(self, frame: np.ndarray, point: tuple[int, int]) -> bool:
        """Initialize tracking from a positive click prompt."""

        self._display_status = TrackingStatus.SELECTING
        self._status = TrackingStatus.SELECTING
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        track = self._segment_from_point(frame, gray, point)
        if track is None:
            self._track = None
            self._prev_gray = None
            self._status = TrackingStatus.IDLE
            self._display_status = TrackingStatus.IDLE
            self._message = "No object found"
            return False

        self._track = track
        self._prev_gray = gray
        self._frame_index = 0
        self._lost_frames = 0
        self._status = TrackingStatus.TRACKING
        self._display_status = TrackingStatus.TRACKING
        self._message = "Tracking active"
        return True

    def update(self, frame: np.ndarray) -> None:
        """Advance tracking state by one frame."""

        self._display_status = self._status
        if self._track is None or self._prev_gray is None:
            return

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._frame_index += 1
        flow_outcome = self._advance_with_optical_flow(gray)
        refine_due = self._frame_index % int(self.settings.app["refine_interval_frames"]) == 0

        if flow_outcome is not None:
            self._track = flow_outcome.track
            self._prev_gray = gray
            self._status = TrackingStatus.TRACKING
            self._message = "Tracking active"
            if flow_outcome.degraded:
                if self._attempt_refine(frame, gray, self._track.bbox):
                    self._lost_frames = 0
                else:
                    self._lost_frames += 1
                    self._message = f"Refine failed ({self._lost_frames}/{self.settings.app['lost_after_frames']})"
            else:
                self._lost_frames = 0
                if refine_due:
                    self._attempt_refine(frame, gray, self._track.bbox)
        else:
            if self._track is not None and self._attempt_refine(frame, gray, self._track.bbox):
                self._prev_gray = gray
                self._lost_frames = 0
            else:
                self._prev_gray = gray
                self._lost_frames += 1
                self._message = f"Tracking degraded ({self._lost_frames}/{self.settings.app['lost_after_frames']})"

        if self._lost_frames >= int(self.settings.app["lost_after_frames"]):
            self.reset(status=TrackingStatus.LOST, message="Tracking lost")

    def snapshot(self) -> TrackerSnapshot:
        """Return a UI-friendly immutable snapshot of the current tracker state."""

        if self._track is None:
            return TrackerSnapshot(
                status=self._display_status,
                bbox=None,
                contour=None,
                area_px=None,
                message=self._message,
            )
        return TrackerSnapshot(
            status=self._display_status,
            bbox=self._track.bbox,
            contour=self._track.contour.copy(),
            area_px=float(self._track.area_px),
            message=self._message,
        )

    def _load_sam_model(self, model_name: str) -> Any:
        """Load the configured SAM checkpoint."""

        config_dir = Path(__file__).resolve().parents[1]
        config_dir.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(config_dir))
        try:
            from ultralytics import SAM
        except ImportError as exc:
            raise RuntimeError("Ultralytics is not installed. Activate yolo_training_env first.") from exc

        try:
            return SAM(model_name)
        except Exception as exc:
            raise RuntimeError(f"Failed to load SAM checkpoint: {model_name}") from exc

    def _advance_with_optical_flow(self, gray: np.ndarray) -> FlowOutcome | None:
        """Track the current contour into the next frame using sparse optical flow."""

        if self._track is None or self._prev_gray is None or len(self._track.features) < 3:
            return None

        new_points, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray,
            gray,
            self._track.features.astype(np.float32),
            None,
            winSize=(int(self.settings.tracking["lk_win_size"]), int(self.settings.tracking["lk_win_size"])),
            maxLevel=int(self.settings.tracking["lk_max_level"]),
            criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )
        if new_points is None or status is None:
            return None

        valid_old = self._track.features[status.ravel() == 1].reshape(-1, 2)
        valid_new = new_points[status.ravel() == 1].reshape(-1, 2)
        if len(valid_old) < 3:
            return None

        matrix, inliers = cv2.estimateAffinePartial2D(
            valid_old,
            valid_new,
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0,
            maxIters=2000,
            confidence=0.99,
        )
        if matrix is None or inliers is None:
            return None

        transformed = cv2.transform(self._track.contour.astype(np.float32), matrix)
        transformed = self._clip_contour(transformed, gray.shape)
        bbox = self._bbox_from_contour(transformed, gray.shape)
        if bbox is None:
            return None

        contour_mask = self._mask_from_contour(gray.shape, transformed)
        area_px = float(max(cv2.contourArea(transformed), 1.0))
        features = self._extract_features(gray, contour_mask, transformed)
        if features is None:
            features = valid_new.reshape(-1, 1, 2).astype(np.float32)

        inlier_count = int(inliers.ravel().sum())
        degraded = inlier_count < int(self.settings.tracking["min_inliers"]) or len(features) < 3
        return FlowOutcome(
            track=TrackData(
                contour=transformed.astype(np.float32),
                bbox=bbox,
                area_px=area_px,
                features=features.astype(np.float32),
                score=self._track.score,
            ),
            inlier_count=inlier_count,
            degraded=degraded,
        )

    def _attempt_refine(self, frame: np.ndarray, gray: np.ndarray, bbox: BBox) -> bool:
        """Run SAM again using the predicted box as prompt."""

        self._display_status = TrackingStatus.REFINING
        refined = self._segment_from_bbox(frame, gray, bbox)
        if refined is None:
            return False

        self._track = refined
        self._prev_gray = gray
        self._status = TrackingStatus.TRACKING
        self._message = "Tracking refined"
        return True

    def _segment_from_point(
        self,
        frame: np.ndarray,
        gray: np.ndarray,
        point: tuple[int, int],
    ) -> TrackData | None:
        """Run SAM with a click prompt and choose the best mask containing the point."""

        result = self._predict(frame, points=[[int(point[0]), int(point[1])]], labels=[1])
        masks, scores = self._extract_masks_and_scores(result)
        if masks.size == 0:
            return None

        x, y = point
        candidates: list[tuple[float, float, np.ndarray]] = []
        for index, mask in enumerate(masks):
            if y >= mask.shape[0] or x >= mask.shape[1]:
                continue
            area = float(np.count_nonzero(mask))
            if area < int(self.settings.tracking["min_mask_area_px"]):
                continue
            if not bool(mask[y, x]):
                continue
            score = float(scores[index]) if index < len(scores) else 1.0
            candidates.append((score, area, mask))

        if not candidates:
            return None

        score, _, mask = max(candidates, key=lambda item: (item[0], item[1]))
        return self._build_track_from_mask(gray, mask, score)

    def _segment_from_bbox(self, frame: np.ndarray, gray: np.ndarray, bbox: BBox) -> TrackData | None:
        """Run SAM with a box prompt and choose the mask that best matches the prediction."""

        prompt_bbox = [list(self._bbox_to_xyxy(bbox))]
        result = self._predict(frame, bboxes=prompt_bbox)
        masks, scores = self._extract_masks_and_scores(result)
        if masks.size == 0:
            return None

        candidates: list[tuple[float, float, float, np.ndarray]] = []
        for index, mask in enumerate(masks):
            area = float(np.count_nonzero(mask))
            if area < int(self.settings.tracking["min_mask_area_px"]):
                continue
            contour = self._largest_contour(mask)
            if contour is None:
                continue
            candidate_bbox = self._bbox_from_contour(contour, mask.shape)
            if candidate_bbox is None:
                continue
            iou = self._bbox_iou(bbox, candidate_bbox)
            score = float(scores[index]) if index < len(scores) else 1.0
            candidates.append((iou, score, area, mask))

        if not candidates:
            return None

        _, score, _, mask = max(candidates, key=lambda item: (item[0], item[1], item[2]))
        return self._build_track_from_mask(gray, mask, score)

    def _predict(self, frame: np.ndarray, **prompts: Any) -> Any:
        """Execute a SAM inference call with common runtime options."""

        kwargs: dict[str, Any] = {
            "imgsz": int(self.settings.sam["imgsz"]),
            "verbose": False,
        }
        if self.settings.sam["device"] != "auto":
            kwargs["device"] = self.settings.sam["device"]
        return self._sam_model.predict(frame, **prompts, **kwargs)

    def _extract_masks_and_scores(self, result: Any) -> tuple[np.ndarray, np.ndarray]:
        """Extract mask tensors and confidence scores from a SAM result list."""

        if not result:
            return np.empty((0, 0, 0), dtype=bool), np.empty((0,), dtype=np.float32)

        item = result[0]
        if getattr(item, "masks", None) is None or item.masks.data is None:
            return np.empty((0, 0, 0), dtype=bool), np.empty((0,), dtype=np.float32)

        masks = item.masks.data.detach().cpu().numpy() > 0.5
        scores = np.ones((masks.shape[0],), dtype=np.float32)
        boxes = getattr(item, "boxes", None)
        if boxes is not None and getattr(boxes, "conf", None) is not None:
            conf = boxes.conf.detach().cpu().numpy().astype(np.float32)
            if len(conf) == masks.shape[0]:
                scores = conf
        return masks, scores

    def _build_track_from_mask(self, gray: np.ndarray, mask: np.ndarray, score: float) -> TrackData | None:
        """Convert a binary mask into a contour/bbox/features track bundle."""

        contour = self._largest_contour(mask)
        if contour is None:
            return None
        bbox = self._bbox_from_contour(contour, gray.shape)
        if bbox is None:
            return None

        area_px = float(np.count_nonzero(mask))
        if area_px < int(self.settings.tracking["min_mask_area_px"]):
            return None

        feature_mask = (mask.astype(np.uint8) * 255).copy()
        features = self._extract_features(gray, feature_mask, contour)
        if features is None or len(features) < 3:
            return None

        return TrackData(
            contour=contour.astype(np.float32),
            bbox=bbox,
            area_px=area_px,
            features=features.astype(np.float32),
            score=float(score),
        )

    def _largest_contour(self, mask: np.ndarray) -> np.ndarray | None:
        """Return the largest contour from a binary mask."""

        mask_uint8 = (mask.astype(np.uint8) * 255).copy()
        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        return max(contours, key=cv2.contourArea).astype(np.float32)

    def _extract_features(
        self,
        gray: np.ndarray,
        mask: np.ndarray,
        contour: np.ndarray,
    ) -> np.ndarray | None:
        """Extract sparse tracking features inside the current target."""

        features = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=int(self.settings.tracking["max_corners"]),
            qualityLevel=float(self.settings.tracking["quality_level"]),
            minDistance=int(self.settings.tracking["min_distance"]),
            mask=mask,
        )
        if features is not None and len(features) >= 3:
            return features.astype(np.float32)

        contour_points = contour.reshape(-1, 2).astype(np.float32)
        if len(contour_points) < 3:
            return None
        if len(contour_points) > int(self.settings.tracking["max_corners"]):
            indices = np.linspace(
                0,
                len(contour_points) - 1,
                num=int(self.settings.tracking["max_corners"]),
                dtype=np.int32,
            )
            contour_points = contour_points[indices]
        return contour_points.reshape(-1, 1, 2)

    def _mask_from_contour(self, shape: tuple[int, ...], contour: np.ndarray) -> np.ndarray:
        """Rasterize a contour into a uint8 mask."""

        mask = np.zeros(shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [contour.astype(np.int32)], 255)
        return mask

    def _clip_contour(self, contour: np.ndarray, shape: tuple[int, ...]) -> np.ndarray:
        """Clamp contour coordinates to image boundaries."""

        clipped = contour.copy().astype(np.float32)
        height, width = shape[:2]
        clipped[:, 0, 0] = np.clip(clipped[:, 0, 0], 0, width - 1)
        clipped[:, 0, 1] = np.clip(clipped[:, 0, 1], 0, height - 1)
        return clipped

    def _bbox_from_contour(self, contour: np.ndarray, shape: tuple[int, ...]) -> BBox | None:
        """Compute a clipped axis-aligned box from a contour."""

        x, y, w, h = cv2.boundingRect(contour.astype(np.float32))
        height, width = shape[:2]
        x = max(0, min(x, width - 1))
        y = max(0, min(y, height - 1))
        w = max(0, min(w, width - x))
        h = max(0, min(h, height - y))
        if w <= 1 or h <= 1:
            return None
        return int(x), int(y), int(w), int(h)

    def _bbox_to_xyxy(self, bbox: BBox) -> tuple[int, int, int, int]:
        """Convert an OpenCV bbox tuple to XYXY coordinates."""

        x, y, w, h = bbox
        return x, y, x + w, y + h

    def _bbox_iou(self, first: BBox, second: BBox) -> float:
        """Compute IoU between two axis-aligned boxes."""

        ax1, ay1, ax2, ay2 = self._bbox_to_xyxy(first)
        bx1, by1, bx2, by2 = self._bbox_to_xyxy(second)
        inter_x1 = max(ax1, bx1)
        inter_y1 = max(ay1, by1)
        inter_x2 = min(ax2, bx2)
        inter_y2 = min(ay2, by2)
        inter_w = max(0, inter_x2 - inter_x1)
        inter_h = max(0, inter_y2 - inter_y1)
        inter_area = float(inter_w * inter_h)
        first_area = float((ax2 - ax1) * (ay2 - ay1))
        second_area = float((bx2 - bx1) * (by2 - by1))
        denom = first_area + second_area - inter_area
        return inter_area / denom if denom > 0 else 0.0
