#!/usr/bin/env python3
"""
prototype_2.1: laptop webcam gaze tracking + Pi camera stream manual aiming.

Flow:
  - Calibrate gaze with the laptop webcam preview.
  - Hide the webcam preview after calibration.
  - Show only the Pi camera stream.
  - Keep reading the laptop webcam in the background to estimate gaze.
  - Publish gaze error and draw manual camera movement instructions.
"""

from __future__ import annotations

import argparse
import math
import os
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("DISPLAY", ":0")

import cv2
import rclpy
from geometry_msgs.msg import Vector3
from rclpy.node import Node
from rclpy.utilities import remove_ros_args

_VISION_B_ROOT = Path(os.environ.get("VISION_B_ROOT", "/home/gnoes_/vision_b"))
if str(_VISION_B_ROOT) not in sys.path:
    sys.path.insert(0, str(_VISION_B_ROOT))

from mediapipe_test import (
    _LEFT_IRIS,
    _RIGHT_IRIS,
    _VideoClock,
    _annotate_frame,
    _create_landmarker,
    _ensure_model,
    _iris_center,
    _is_blinking,
    _open_capture,
    _process_frame,
    _warmup,
)

_CALIB_TARGETS: tuple[tuple[str, float, float], ...] = (
    ("CENTER", 0.5, 0.5),
    ("LEFT", 0.2, 0.5),
    ("RIGHT", 0.8, 0.5),
    ("UP", 0.5, 0.2),
    ("DOWN", 0.5, 0.8),
)
_CAL_MARGIN = 0.2


@dataclass
class GazeErrorCalibration:
    ix_left: float
    ix_center: float
    ix_right: float
    iy_up: float
    iy_center: float
    iy_down: float

    @classmethod
    def from_samples(
        cls,
        center: tuple[list[float], list[float]],
        left: tuple[list[float], list[float]],
        right: tuple[list[float], list[float]],
        up: tuple[list[float], list[float]],
        down: tuple[list[float], list[float]],
    ) -> GazeErrorCalibration | None:
        if min(len(center[0]), len(left[0]), len(right[0]), len(up[0]), len(down[0])) < 5:
            return None
        if min(len(center[1]), len(left[1]), len(right[1]), len(up[1]), len(down[1])) < 5:
            return None

        ix_c = statistics.median(center[0])
        iy_c = statistics.median(center[1])
        ix_l = statistics.median(left[0])
        ix_r = statistics.median(right[0])
        iy_u = statistics.median(up[1])
        iy_d = statistics.median(down[1])

        if not (ix_l < ix_c < ix_r):
            print(
                f"경고: 좌우 홍채 x 순서 어긋남 "
                f"(left={ix_l:.3f}, center={ix_c:.3f}, right={ix_r:.3f}).",
                file=sys.stderr,
            )
            span = max(ix_c - ix_l, ix_r - ix_c, 0.02)
            ix_l, ix_r = ix_c - span, ix_c + span

        if not (iy_u < iy_c < iy_d):
            print(
                f"경고: 상하 홍채 y 순서 어긋남 "
                f"(up={iy_u:.3f}, center={iy_c:.3f}, down={iy_d:.3f}).",
                file=sys.stderr,
            )
            span = max(iy_c - iy_u, iy_d - iy_c, 0.02)
            iy_u, iy_d = iy_c - span, iy_c + span

        return cls(
            ix_left=ix_l,
            ix_center=ix_c,
            ix_right=ix_r,
            iy_up=iy_u,
            iy_center=iy_c,
            iy_down=iy_d,
        )

    def gaze_pixel(self, ix: float, iy: float, screen_w: int, screen_h: int) -> tuple[float, float]:
        m = _CAL_MARGIN
        cx, cy = screen_w / 2.0, screen_h / 2.0
        gx = _interp_axis(
            ix, self.ix_left, self.ix_center, self.ix_right,
            screen_w * m, cx, screen_w * (1.0 - m),
        )
        gy = _interp_axis(
            iy, self.iy_up, self.iy_center, self.iy_down,
            screen_h * m, cy, screen_h * (1.0 - m),
        )
        return gx, gy


@dataclass
class GazeCoord:
    x: float
    y: float


@dataclass
class GazeError:
    ex: float
    ey: float

    @property
    def magnitude(self) -> float:
        return math.hypot(self.ex, self.ey)


@dataclass
class _ErrorSmoother:
    alpha: float = 0.35
    ex: float | None = None
    ey: float | None = None

    def reset(self) -> None:
        self.ex = None
        self.ey = None

    def update(self, ex: float, ey: float) -> tuple[float, float]:
        if self.ex is None or self.ey is None:
            self.ex, self.ey = ex, ey
        else:
            self.ex = self.alpha * ex + (1.0 - self.alpha) * self.ex
            self.ey = self.alpha * ey + (1.0 - self.alpha) * self.ey
        return self.ex, self.ey


def _interp_axis(
    value: float,
    low_val: float,
    mid_val: float,
    high_val: float,
    low_px: float,
    mid_px: float,
    high_px: float,
) -> float:
    if value <= mid_val:
        denom = mid_val - low_val
        if abs(denom) < 1e-9:
            return mid_px
        t = (value - low_val) / denom
        return low_px + t * (mid_px - low_px)
    denom = high_val - mid_val
    if abs(denom) < 1e-9:
        return mid_px
    t = (value - mid_val) / denom
    return mid_px + t * (high_px - mid_px)


def _iris_xy(landmarks) -> tuple[float, float] | None:
    lx, ly = _iris_center(landmarks, _LEFT_IRIS)
    rx, ry = _iris_center(landmarks, _RIGHT_IRIS)
    return (lx + rx) / 2.0, (ly + ry) / 2.0


def _read_frame(cap: cv2.VideoCapture, *, mirror: bool) -> tuple[bool, object]:
    ok, frame = cap.read()
    if ok and frame is not None and mirror:
        frame = cv2.flip(frame, 1)
    return ok, frame


def _setup_window(window: str, *, fullscreen: bool) -> None:
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(window, cv2.WND_PROP_AUTOSIZE, 0)
    if fullscreen:
        cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    else:
        cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)


def _show_window(window: str, frame, *, fullscreen: bool) -> None:
    cv2.imshow(window, frame)
    if fullscreen:
        cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)


def _draw_text_block(frame, lines: list[str], *, x: int = 12, y: int = 30) -> None:
    for text in lines:
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, 0.62, (0, 0, 0), 4)
        cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, 0.62, (255, 255, 255), 1)
        y += 28


def _collect_cal_phase(
    cap: cv2.VideoCapture,
    landmarker,
    clock: _VideoClock,
    *,
    window: str,
    label: str,
    step: str,
    target_x: float,
    target_y: float,
    seconds: float,
    mirror: bool,
    fullscreen: bool,
) -> tuple[list[float], list[float], tuple[int, int]] | None:
    samples_x: list[float] = []
    samples_y: list[float] = []
    deadline = time.monotonic() + seconds
    last_size = (640, 480)

    while time.monotonic() < deadline:
        ok, frame = _read_frame(cap, mirror=mirror)
        if not ok or frame is None:
            return None

        frame_h, frame_w = frame.shape[:2]
        last_size = (frame_w, frame_h)
        result = _process_frame(landmarker, frame, clock)
        display = frame.copy()
        tx, ty = int(frame_w * target_x), int(frame_h * target_y)
        ix = iy = None
        blinking = False

        if result.face_landmarks:
            landmarks = result.face_landmarks[0]
            _annotate_frame(display, landmarks)
            blinking = _is_blinking(result)
            xy = _iris_xy(landmarks)
            if xy is not None and not blinking:
                ix, iy = xy
                samples_x.append(ix)
                samples_y.append(iy)

        cv2.drawMarker(display, (tx, ty), (0, 220, 255), cv2.MARKER_CROSS, 24, 2, cv2.LINE_AA)
        cv2.circle(display, (tx, ty), 22, (0, 220, 255), 2, cv2.LINE_AA)
        remain = max(0.0, deadline - time.monotonic())
        _draw_text_block(
            display,
            [
                f"{step} {label}: look at yellow target",
                f"{remain:.1f}s  samples={len(samples_x)}"
                + (f"  iris=({ix:.3f},{iy:.3f})" if ix is not None and iy is not None else ""),
                "q/ESC: quit",
            ],
        )
        if blinking:
            cv2.putText(
                display, "blink", (12, frame_h - 20),
                cv2.FONT_HERSHEY_DUPLEX, 0.7, (0, 220, 255), 2,
            )

        _show_window(window, display, fullscreen=fullscreen)
        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
            return None

    return samples_x, samples_y, last_size


def _calibrate_5point(
    cap: cv2.VideoCapture,
    landmarker,
    clock: _VideoClock,
    *,
    seconds: float,
    window: str,
    mirror: bool,
    fullscreen: bool,
) -> tuple[GazeErrorCalibration, tuple[int, int]] | None:
    print(
        "5점 보정 — 노트북 웹캠 미리보기의 노란 동그라미를 바라보세요.\n"
        "  보정 후 웹캠 화면은 닫히고, Pi 영상만 표시됩니다."
    )
    _setup_window(window, fullscreen=fullscreen)

    collected: dict[str, tuple[list[float], list[float]]] = {}
    display_size = (640, 480)
    total = len(_CALIB_TARGETS)
    for i, (name, tx, ty) in enumerate(_CALIB_TARGETS, start=1):
        phase = _collect_cal_phase(
            cap, landmarker, clock,
            window=window, label=name, step=f"{i}/{total}",
            target_x=tx, target_y=ty, seconds=seconds, mirror=mirror, fullscreen=fullscreen,
        )
        if phase is None:
            return None
        samples_x, samples_y, display_size = phase
        collected[name] = (samples_x, samples_y)

    cal = GazeErrorCalibration.from_samples(
        collected["CENTER"], collected["LEFT"], collected["RIGHT"],
        collected["UP"], collected["DOWN"],
    )
    if cal is None:
        print("보정 실패: 샘플 부족.", file=sys.stderr)
        return None

    cv2.destroyWindow(window)
    print(
        "보정 완료. 이제 웹캠은 백그라운드에서만 사용하고 Pi 영상만 표시합니다.\n"
        f"  ix: left={cal.ix_left:.3f} center={cal.ix_center:.3f} right={cal.ix_right:.3f}\n"
        f"  iy: up={cal.iy_up:.3f} center={cal.iy_center:.3f} down={cal.iy_down:.3f}"
    )
    return cal, display_size


def _estimate_gaze(
    cap: cv2.VideoCapture,
    landmarker,
    clock: _VideoClock,
    cal: GazeErrorCalibration,
    *,
    display_size: tuple[int, int],
    mirror: bool,
) -> tuple[GazeCoord | None, bool, tuple[float, float] | None]:
    ok, frame = _read_frame(cap, mirror=mirror)
    if not ok or frame is None:
        return None, False, None

    result = _process_frame(landmarker, frame, clock)
    if not result.face_landmarks:
        return None, False, None

    blinking = _is_blinking(result)
    if blinking:
        return None, True, None

    xy = _iris_xy(result.face_landmarks[0])
    if xy is None:
        return None, False, None

    ix, iy = xy
    display_w, display_h = display_size
    gx, gy = cal.gaze_pixel(ix, iy, display_w, display_h)
    return GazeCoord(gx, gy), False, (ix, iy)


def _movement_lines(err: GazeError, *, threshold: float) -> list[str]:
    if abs(err.ex) <= threshold and abs(err.ey) <= threshold:
        return ["HOLD CAMERA", "inside target zone"]

    horizontal = ""
    vertical = ""
    if abs(err.ex) > threshold:
        horizontal = "RIGHT" if err.ex > 0 else "LEFT"
    if abs(err.ey) > threshold:
        vertical = "DOWN" if err.ey > 0 else "UP"

    lines = []
    if horizontal:
        lines.append(f"MOVE CAMERA {horizontal} {abs(err.ex):.0f}px")
    if vertical:
        lines.append(f"MOVE CAMERA {vertical} {abs(err.ey):.0f}px")
    return lines


def _draw_manual_overlay(
    frame,
    *,
    gaze: GazeCoord | None,
    err: GazeError | None,
    smooth_ex: float | None,
    smooth_ey: float | None,
    complete: bool,
    threshold: float,
    blinking: bool,
    iris_xy: tuple[float, float] | None,
) -> None:
    frame_h, frame_w = frame.shape[:2]
    cx, cy = frame_w // 2, frame_h // 2
    cv2.drawMarker(frame, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 34, 2, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), int(threshold), (0, 180, 0), 1, cv2.LINE_AA)

    lines = ["Pi camera view", "green = target center"]
    color = (255, 255, 255)

    if complete:
        lines = ["COMPLETE", "target centered"]
        color = (80, 255, 80)
    elif blinking:
        lines.append("state: blinking")
    elif gaze is None or err is None:
        lines.append("state: no gaze")
    else:
        gx, gy = int(gaze.x), int(gaze.y)
        cv2.circle(frame, (gx, gy), 10, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.line(frame, (cx, cy), (gx, gy), (255, 120, 0), 2, cv2.LINE_AA)
        lines.extend(_movement_lines(err, threshold=threshold))
        lines.append(f"error: ex={err.ex:+.0f} ey={err.ey:+.0f} |e|={err.magnitude:.0f}")
        if smooth_ex is not None and smooth_ey is not None:
            lines.append(f"smooth: ex={smooth_ex:+.0f} ey={smooth_ey:+.0f}")
        if iris_xy is not None:
            lines.append(f"iris: ({iris_xy[0]:.3f}, {iris_xy[1]:.3f})")

    y = 36
    for text in lines:
        scale = 1.3 if text == "COMPLETE" else 0.68
        thick = 3 if text == "COMPLETE" else 2
        cv2.putText(frame, text, (14, y), cv2.FONT_HERSHEY_DUPLEX, scale, (0, 0, 0), thick + 3)
        cv2.putText(frame, text, (14, y), cv2.FONT_HERSHEY_DUPLEX, scale, color, thick)
        y += 46 if text == "COMPLETE" else 30

    cv2.putText(
        frame,
        "q/ESC quit  r recalibrate  f fullscreen",
        (14, frame_h - 18),
        cv2.FONT_HERSHEY_DUPLEX,
        0.56,
        (0, 0, 0),
        3,
    )
    cv2.putText(
        frame,
        "q/ESC quit  r recalibrate  f fullscreen",
        (14, frame_h - 18),
        cv2.FONT_HERSHEY_DUPLEX,
        0.56,
        (255, 255, 255),
        1,
    )


# gaze_error ex= ey= mag= 
def _publish_error(publisher, ex: float, ey: float) -> None:
    if publisher is None:
        return
    msg = Vector3()
    msg.x = float(ex)
    msg.y = float(ey)
    msg.z = float(math.hypot(ex, ey))
    publisher.publish(msg)


def run(
    *,
    gaze_source: int | str,
    view_source: int | str,
    cal_seconds: float,
    smooth_alpha: float,
    complete_threshold: float,
    complete_hold: float,
    print_error: bool,
    mirror_gaze: bool,
    fullscreen: bool,
    publisher=None,
) -> int:
    model_path = _ensure_model()
    landmarker = _create_landmarker(model_path)
    gaze_cap = _open_capture(gaze_source)
    if not gaze_cap.isOpened():
        print(f"노트북 웹캠/시선 입력을 열 수 없습니다: {gaze_source}", file=sys.stderr)
        landmarker.close()
        return 1

    _warmup(gaze_cap)
    clock = _VideoClock()
    smoother = _ErrorSmoother(alpha=smooth_alpha)
    fullscreen_on = fullscreen

    cal_result = _calibrate_5point(
        gaze_cap,
        landmarker,
        clock,
        seconds=cal_seconds,
        window="Laptop Webcam Calibration",
        mirror=mirror_gaze,
        fullscreen=fullscreen,
    )
    if cal_result is None:
        gaze_cap.release()
        cv2.destroyAllWindows()
        landmarker.close()
        return 1
    cal, display_size = cal_result

    view_cap = _open_capture(view_source)
    if not view_cap.isOpened():
        print(f"Pi 웹 영상 입력을 열 수 없습니다: {view_source}", file=sys.stderr)
        gaze_cap.release()
        cv2.destroyAllWindows()
        landmarker.close()
        return 1

    window = "Pi Camera Manual Aim"
    _setup_window(window, fullscreen=fullscreen_on)
    print(
        "실행 중: Pi 영상만 표시합니다. 웹캠은 백그라운드에서 gaze 추정에 계속 사용됩니다.\n"
        "  화면 안내에 따라 손으로 Pi 카메라를 움직이고 COMPLETE를 확인하세요."
    )

    complete_since: float | None = None
    try:
        while True:
            ok, view_frame = view_cap.read()
            if not ok or view_frame is None:
                print("Pi 영상 프레임을 읽지 못했습니다.", file=sys.stderr)
                break

            display_w, display_h = display_size
            view_frame = cv2.resize(view_frame, (display_w, display_h), interpolation=cv2.INTER_AREA)

            gaze, blinking, iris_xy = _estimate_gaze(
                gaze_cap,
                landmarker,
                clock,
                cal,
                display_size=display_size,
                mirror=mirror_gaze,
            )

            err = None
            smooth_ex = smooth_ey = None
            complete = False
            if gaze is not None:
                err = GazeError(gaze.x - display_w / 2.0, gaze.y - display_h / 2.0)
                smooth_ex, smooth_ey = smoother.update(err.ex, err.ey)
                _publish_error(publisher, smooth_ex, smooth_ey)
                if print_error:
                    print(
                        f"gaze_error ex={smooth_ex:+.1f} ey={smooth_ey:+.1f} "
                        f"mag={math.hypot(smooth_ex, smooth_ey):.1f}",
                        flush=True,
                    )

                inside = abs(smooth_ex) <= complete_threshold and abs(smooth_ey) <= complete_threshold
                now = time.monotonic()
                if inside:
                    if complete_since is None:
                        complete_since = now
                    complete = now - complete_since >= complete_hold
                else:
                    complete_since = None
            else:
                smoother.reset()
                complete_since = None

            _draw_manual_overlay(
                view_frame,
                gaze=gaze,
                err=err,
                smooth_ex=smooth_ex,
                smooth_ey=smooth_ey,
                complete=complete,
                threshold=complete_threshold,
                blinking=blinking,
                iris_xy=iris_xy,
            )

            _show_window(window, view_frame, fullscreen=fullscreen_on)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("f"):
                fullscreen_on = not fullscreen_on
                _setup_window(window, fullscreen=fullscreen_on)
            if key == ord("r"):
                cv2.destroyWindow(window)
                smoother.reset()
                complete_since = None
                cal_result = _calibrate_5point(
                    gaze_cap,
                    landmarker,
                    clock,
                    seconds=cal_seconds,
                    window="Laptop Webcam Calibration",
                    mirror=mirror_gaze,
                    fullscreen=fullscreen_on,
                )
                if cal_result is None:
                    break
                cal, display_size = cal_result
                _setup_window(window, fullscreen=fullscreen_on)
    finally:
        gaze_cap.release()
        view_cap.release()
        cv2.destroyAllWindows()
        landmarker.close()

    return 0


def _parse_source(value: str) -> int | str:
    try:
        return int(value)
    except ValueError:
        return value


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    cli_args = remove_ros_args(args=sys.argv if argv is None else argv)[1:]
    parser = argparse.ArgumentParser(
        description="prototype_2.1 laptop webcam gaze + Pi stream manual aiming"
    )
    parser.add_argument("--gaze-camera", type=int, default=0, help="노트북 웹캠 번호")
    parser.add_argument(
        "--view-video",
        type=str,
        required=True,
        help="Pi 카메라 웹 영상 URL 또는 OpenCV가 열 수 있는 입력",
    )
    parser.add_argument("--cal-seconds", type=float, default=3.0)
    parser.add_argument("--smooth", type=float, default=0.35)
    parser.add_argument("--complete-threshold", type=float, default=60.0)
    parser.add_argument("--complete-hold", type=float, default=0.0)
    parser.add_argument("--print-error", action="store_true")
    parser.add_argument("--no-mirror-gaze", action="store_true")
    parser.add_argument("--windowed", action="store_true", help="전체화면 끔")
    return parser.parse_args(cli_args)


def main(args: list[str] | None = None) -> int:
    parsed = _parse_args(args)

    rclpy.init(args=args)
    node = Node("pub_gaze_error_node")
    publisher = node.create_publisher(Vector3, "gaze_error", 10)
    node.get_logger().info("Publishing gaze error on /gaze_error")

    try:
        return run(
            gaze_source=parsed.gaze_camera,
            view_source=_parse_source(parsed.view_video),
            cal_seconds=parsed.cal_seconds,
            smooth_alpha=max(0.0, min(1.0, parsed.smooth)),
            complete_threshold=max(1.0, parsed.complete_threshold),
            complete_hold=max(0.0, parsed.complete_hold),
            print_error=parsed.print_error,
            mirror_gaze=not parsed.no_mirror_gaze,
            fullscreen=not parsed.windowed,
            publisher=publisher,
        )
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
