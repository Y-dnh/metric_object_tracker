"""Configuration loading and validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when the application configuration is invalid."""


DEFAULT_CONFIG: dict[str, dict[str, Any]] = {
    "app": {
        "window_name": "Object Tracker",
        "display_fps": True,
        "refine_interval_frames": 10,
        "lost_after_frames": 5,
    },
    "sam": {
        "model": "sam2.1_s.pt",
        "device": "auto",
        "imgsz": 640,
    },
    "tracking": {
        "max_corners": 120,
        "quality_level": 0.01,
        "min_distance": 7,
        "lk_win_size": 21,
        "lk_max_level": 3,
        "min_inliers": 12,
        "min_mask_area_px": 400,
    },
    "measurement": {
        "ema_alpha": 0.25,
        "overlay_precision": 1,
        "use_z_estimation": True,
    },
    "calibration": {
        "source": "camera_info",
        "file": "calibration.yaml",
        "board_cols": 9,
        "board_rows": 6,
        "square_size_mm": 25.0,
        "min_frames": 15,
    },
    "camera_info": {
        "file": None,
        "fx": None,
        "fy": None,
        "cx": None,
        "cy": None,
        "horizontal_fov_deg": 60.0,
        "vertical_fov_deg": None,
        "dist_coeffs": [0.0, 0.0, 0.0, 0.0, 0.0],
    },
}


@dataclass(frozen=True)
class AppSettings:
    """Application settings grouped by config section."""

    app: dict[str, Any]
    sam: dict[str, Any]
    tracking: dict[str, Any]
    measurement: dict[str, Any]
    calibration: dict[str, Any]
    camera_info: dict[str, Any]
    config_path: Path


def load_config(path: Path) -> AppSettings:
    """Load and validate application settings from YAML."""

    if not path.exists():
        raise ConfigError(f"Configuration file not found: {path}")

    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"Failed to parse YAML config: {path}") from exc

    if not isinstance(payload, dict):
        raise ConfigError("Configuration root must be a YAML mapping")

    config = {name: _load_section(payload, name) for name in DEFAULT_CONFIG}
    _validate_config(config)
    _resolve_paths(config, path.parent)

    return AppSettings(
        app=config["app"],
        sam=config["sam"],
        tracking=config["tracking"],
        measurement=config["measurement"],
        calibration=config["calibration"],
        camera_info=config["camera_info"],
        config_path=path.resolve(),
    )


def _load_section(payload: dict[str, Any], section_name: str) -> dict[str, Any]:
    """Merge one config section with defaults and reject unknown keys."""

    default_section = DEFAULT_CONFIG[section_name]
    section = payload.get(section_name)
    if not isinstance(section, dict):
        raise ConfigError(f"Missing or invalid config section: {section_name}")

    unknown_keys = sorted(set(section) - set(default_section))
    if unknown_keys:
        raise ConfigError(f"Unknown keys in {section_name}: {', '.join(unknown_keys)}")

    merged = default_section.copy()
    merged.update(section)
    return merged


def _validate_config(config: dict[str, dict[str, Any]]) -> None:
    """Validate numeric ranges and supported options."""

    app = config["app"]
    sam = config["sam"]
    tracking = config["tracking"]
    measurement = config["measurement"]
    calibration = config["calibration"]
    camera_info = config["camera_info"]

    _require_positive_int(app["refine_interval_frames"], "app.refine_interval_frames")
    _require_positive_int(app["lost_after_frames"], "app.lost_after_frames")
    _require_positive_int(sam["imgsz"], "sam.imgsz")
    _require_positive_int(tracking["max_corners"], "tracking.max_corners")
    _require_positive_float(tracking["quality_level"], "tracking.quality_level")
    _require_positive_int(tracking["min_distance"], "tracking.min_distance")
    _require_positive_int(tracking["lk_win_size"], "tracking.lk_win_size")
    _require_positive_int(tracking["lk_max_level"], "tracking.lk_max_level")
    _require_positive_int(tracking["min_inliers"], "tracking.min_inliers")
    _require_positive_int(tracking["min_mask_area_px"], "tracking.min_mask_area_px")
    _require_positive_int(measurement["overlay_precision"], "measurement.overlay_precision")
    _require_positive_int(calibration["board_cols"], "calibration.board_cols")
    _require_positive_int(calibration["board_rows"], "calibration.board_rows")
    _require_positive_float(calibration["square_size_mm"], "calibration.square_size_mm")
    _require_positive_int(calibration["min_frames"], "calibration.min_frames")
    _require_optional_positive_float(camera_info["fx"], "camera_info.fx")
    _require_optional_positive_float(camera_info["fy"], "camera_info.fy")
    _require_optional_positive_float(camera_info["horizontal_fov_deg"], "camera_info.horizontal_fov_deg")
    _require_optional_positive_float(camera_info["vertical_fov_deg"], "camera_info.vertical_fov_deg")

    if sam["device"] not in {"auto", "cpu", "cuda"}:
        raise ConfigError("sam.device must be one of: auto, cpu, cuda")
    if calibration["source"] not in {"file", "camera_info"}:
        raise ConfigError("calibration.source must be one of: file, camera_info")
    if not 0.0 < float(measurement["ema_alpha"]) <= 1.0:
        raise ConfigError("measurement.ema_alpha must be in the range (0, 1]")
    if not isinstance(camera_info["dist_coeffs"], list) or len(camera_info["dist_coeffs"]) < 4:
        raise ConfigError("camera_info.dist_coeffs must be a list with at least 4 values")

    measurement["ema_alpha"] = float(measurement["ema_alpha"])
    for section, key in (
        (app, "refine_interval_frames"),
        (app, "lost_after_frames"),
        (sam, "imgsz"),
        (tracking, "max_corners"),
        (tracking, "min_distance"),
        (tracking, "lk_win_size"),
        (tracking, "lk_max_level"),
        (tracking, "min_inliers"),
        (tracking, "min_mask_area_px"),
        (measurement, "overlay_precision"),
        (calibration, "board_cols"),
        (calibration, "board_rows"),
        (calibration, "min_frames"),
    ):
        section[key] = int(section[key])

    for section, key in (
        (tracking, "quality_level"),
        (calibration, "square_size_mm"),
    ):
        section[key] = float(section[key])


def _resolve_paths(config: dict[str, dict[str, Any]], base_dir: Path) -> None:
    """Resolve known relative file paths against the config directory."""

    config["calibration"]["file"] = _resolve_path(config["calibration"]["file"], base_dir)
    if config["camera_info"]["file"] is not None:
        config["camera_info"]["file"] = _resolve_path(config["camera_info"]["file"], base_dir)


def _resolve_path(raw_path: str | Path, base_dir: Path) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (base_dir / path).resolve()


def _require_positive_int(value: Any, field_name: str) -> None:
    if int(value) <= 0:
        raise ConfigError(f"{field_name} must be > 0")


def _require_positive_float(value: Any, field_name: str) -> None:
    if float(value) <= 0:
        raise ConfigError(f"{field_name} must be > 0")


def _require_optional_positive_float(value: Any, field_name: str) -> None:
    if value is not None and float(value) <= 0:
        raise ConfigError(f"{field_name} must be > 0 when provided")
