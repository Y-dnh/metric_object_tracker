"""Interactive monocular object tracker with camera calibration."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from src.calibration import CalibrationData, CalibrationError, CameraCalibrator
from src.config import AppSettings, ConfigError, load_config
from src.measurement import MeasurementEstimator, MeasurementResult
from src.tracker import ObjectTracker, TrackerSnapshot, TrackingStatus
from src.ui import MouseController, draw_calibration_overlay, draw_tracking_overlay

def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""

    parser = argparse.ArgumentParser(description="Interactive monocular object tracker")
    parser.add_argument("--camera", default="0", help="Camera index or device path")
    parser.add_argument("--dist", type=float, help="Distance to the object at selection time in millimeters")
    parser.add_argument("--calibrate", action="store_true", help="Run checkerboard camera calibration")
    return parser.parse_args()


def parse_camera_source(raw_value: str) -> int | str:
    """Convert the CLI camera argument to OpenCV-compatible input."""

    return int(raw_value) if raw_value.isdigit() else raw_value


def open_camera(camera_source: int | str) -> cv2.VideoCapture:
    """Open a video stream or fail with a readable error."""

    capture = cv2.VideoCapture(camera_source)
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open camera source: {camera_source}")
    return capture


def ensure_highgui_support() -> None:
    """Fail fast when the installed OpenCV build has no GUI backend."""

    build_info = cv2.getBuildInformation()
    if "GUI:                           NONE" in build_info:
        raise RuntimeError(
            "OpenCV was built without HighGUI support (GUI: NONE). "
            "This app requires interactive windows. In yolo_training_env, remove "
            "'opencv-python-headless' and keep a GUI-enabled 'opencv-python' build."
        )


def safe_destroy_all_windows() -> None:
    """Close HighGUI windows without masking the original exception."""

    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass


def read_frame(capture: cv2.VideoCapture, error_message: str) -> cv2.typing.MatLike:
    """Read one frame or raise a readable runtime error."""

    ok, frame = capture.read()
    if not ok:
        raise RuntimeError(error_message)
    return frame


def get_runtime_camera_info(capture: cv2.VideoCapture, frame: cv2.typing.MatLike) -> dict[str, int | float | str | None]:
    """Collect runtime camera information that OpenCV can actually expose."""

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) or int(frame.shape[1])
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) or int(frame.shape[0])
    fps_value = float(capture.get(cv2.CAP_PROP_FPS))
    fps = fps_value if fps_value > 0 else None
    backend_name = capture.getBackendName() if hasattr(capture, "getBackendName") else "unknown"
    return {"frame_width": width, "frame_height": height, "fps": fps, "backend_name": backend_name}


def run_calibration_mode(camera_source: int | str, settings: AppSettings) -> int:
    """Collect checkerboard views and estimate intrinsic camera parameters."""

    ensure_highgui_support()
    capture = open_camera(camera_source)
    calibrator = CameraCalibrator(settings.calibration)
    window_name = f"{settings.app['window_name']} - Calibration"

    try:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        while True:
            frame = read_frame(capture, "Failed to read frames from the camera during calibration")
            display, corners = calibrator.detect_board(frame)
            annotated = draw_calibration_overlay(
                display,
                captured_frames=calibrator.captured_frames,
                min_frames=int(settings.calibration["min_frames"]),
                board_visible=corners is not None,
            )
            cv2.imshow(window_name, annotated)

            key = cv2.waitKey(1) & 0xFF
            if key in {27, ord("q")}:
                return 0
            if key == ord(" ") and corners is not None:
                image_size = (frame.shape[1], frame.shape[0])
                calibrator.add_sample(corners, image_size=image_size)
            if key == 13 and calibrator.can_calibrate():
                calibration = calibrator.calibrate()
                calibration.to_yaml(settings.calibration["file"])
                print(f"Saved calibration to {settings.calibration['file']}")
                return 0
    finally:
        capture.release()
        safe_destroy_all_windows()


def run_tracking_mode(camera_source: int | str, settings: AppSettings, dist_mm: float) -> int:
    """Run the interactive selection and tracking loop."""

    ensure_highgui_support()
    capture = open_camera(camera_source)
    controller = MouseController()
    frame_counter = 0
    start_time = time.perf_counter()

    try:
        first_frame = read_frame(capture, "Failed to read the first frame from the camera")
        runtime_info = get_runtime_camera_info(capture, first_frame)
        fps_text = f"{runtime_info['fps']:.2f}" if runtime_info["fps"] is not None else "n/a"
        print(
            "Camera runtime info: "
            f"backend={runtime_info['backend_name']}, "
            f"resolution={runtime_info['frame_width']}x{runtime_info['frame_height']}, "
            f"fps={fps_text}, "
            f"calibration_source={settings.calibration['source']}"
        )
        if settings.calibration["source"] == "file":
            calibration = CalibrationData.from_yaml(settings.calibration["file"])
            if (
                calibration.image_width != int(runtime_info["frame_width"])
                or calibration.image_height != int(runtime_info["frame_height"])
            ):
                print(
                    "Warning: calibration resolution "
                    f"{calibration.image_width}x{calibration.image_height} differs from runtime "
                    f"{runtime_info['frame_width']}x{runtime_info['frame_height']}",
                    file=sys.stderr,
                )
        else:
            calibration = CalibrationData.from_camera_info(
                settings.camera_info,
                image_size=(int(runtime_info["frame_width"]), int(runtime_info["frame_height"])),
            )
        tracker = ObjectTracker(settings)
        estimator = MeasurementEstimator(
            camera_matrix=calibration.camera_matrix,
            base_distance_mm=dist_mm,
            ema_alpha=float(settings.measurement["ema_alpha"]),
            use_z_estimation=bool(settings.measurement["use_z_estimation"]),
        )
        cv2.namedWindow(settings.app["window_name"], cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(settings.app["window_name"], controller.callback)
        frame = first_frame

        while True:
            undistorted = calibration.undistort(frame)

            if controller.consume_reset():
                tracker.reset(status=TrackingStatus.IDLE, message="Tracking reset")
                estimator.reset()

            selection = controller.consume_selection()
            if selection is not None:
                estimator.reset()
                if tracker.select(undistorted, selection):
                    snapshot = tracker.snapshot()
                    if snapshot.area_px is None:
                        raise RuntimeError("Tracker initialized without a valid area")
                    estimator.initialize(snapshot.area_px)
                snapshot = tracker.snapshot()
            else:
                if tracker.has_active_track:
                    tracker.update(undistorted)
                snapshot = tracker.snapshot()

            measurement = build_measurement(snapshot, tracker.status, estimator)

            frame_counter += 1
            elapsed = max(time.perf_counter() - start_time, 1e-6)
            fps = frame_counter / elapsed if settings.app["display_fps"] else None
            display = draw_tracking_overlay(
                undistorted,
                snapshot=snapshot,
                measurement=measurement,
                precision=int(settings.measurement["overlay_precision"]),
                show_distance=bool(settings.measurement["use_z_estimation"]),
                fps=fps,
            )
            cv2.imshow(settings.app["window_name"], display)

            key = cv2.waitKey(1) & 0xFF
            if key in {27, ord("q")}:
                return 0
            frame = read_frame(capture, "Failed to read frames from the camera")
    finally:
        capture.release()
        safe_destroy_all_windows()


def build_measurement(
    snapshot: TrackerSnapshot,
    tracker_status: TrackingStatus,
    estimator: MeasurementEstimator,
) -> MeasurementResult | None:
    """Return the current metric estimate if a track is active."""

    if tracker_status != TrackingStatus.TRACKING:
        return None
    if snapshot.bbox is None or snapshot.area_px is None:
        return None
    return estimator.update(snapshot.bbox, snapshot.area_px)


def main() -> int:
    """Entry point."""

    args = parse_args()
    camera_source = parse_camera_source(str(args.camera))
    config_path = Path(__file__).resolve().parent / "config.yaml"

    try:
        settings = load_config(config_path)
        if args.calibrate:
            return run_calibration_mode(camera_source, settings)
        if args.dist is None:
            raise RuntimeError("--dist is required in tracking mode")
        if args.dist <= 0:
            raise RuntimeError("--dist must be > 0")
        return run_tracking_mode(camera_source, settings, dist_mm=float(args.dist))
    except (ConfigError, CalibrationError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
