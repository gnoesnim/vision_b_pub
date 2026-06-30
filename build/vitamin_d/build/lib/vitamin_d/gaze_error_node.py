#!/usr/bin/env python3
"""
MediaPipe 홍채 → gaze coord → screen center 기준 gaze error ROS2 publisher.

전제 (프로토타입):
  - 웹캠 미리보기 창 위의 동그라미를 실제로 바라보며 5점 보정한다.
  - 보정 시 각 위치에서 '홍채 중심이 이미지 어디였는지'를 기록하고,
    지금 홍채 위치를 같은 방식으로 화면 픽셀에 매핑한다.
  - 고개를 움직이면 시선과 무관하게 값이 흔들린다 → 보정 시 고개 고정.

한계:
  - 물리 모니터 전체의 절대 시선 각도를 정밀히 재는 장치가 아니다.
  - 로봇 제어용으로는 '중앙 대비 편차(ex,ey)' 트렌드 검증용에 가깝다.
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
    """5점: 각 타깃을 볼 때 홍채 중심 (ix, iy) [0~1] → 화면 픽셀 보간."""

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
                f"경고: 좌우 홍채 x 순서 어긋남 (left={ix_l:.3f}, center={ix_c:.3f}, right={ix_r:.3f}).",
                file=sys.stderr,
            )
            span = max(ix_c - ix_l, ix_r - ix_c, 0.02)
            ix_l, ix_r = ix_c - span, ix_c + span

        if not (iy_u < iy_c < iy_d):
            print(
                f"경고: 상하 홍채 y 순서 어긋남 (up={iy_u:.3f}, center={iy_c:.3f}, down={iy_d:.3f}).",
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
    """양쪽 홍채 중심 평균 (정규화 0~1, 거울 반전 후 이미지 기준)."""
    lx, ly = _iris_center(landmarks, _LEFT_IRIS)
    rx, ry = _iris_center(landmarks, _RIGHT_IRIS)
    return (lx + rx) / 2.0, (ly + ry) / 2.0


@dataclass
class ScreenCenter:
    x: float
    y: float

    @classmethod
    def from_frame(cls, frame_w: int, frame_h: int) -> ScreenCenter:
        return cls(frame_w / 2.0, frame_h / 2.0)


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

    @classmethod
    def compute(cls, gaze: GazeCoord, center: ScreenCenter) -> GazeError:
        return cls(gaze.x - center.x, gaze.y - center.y)


def _read_frame(cap: cv2.VideoCapture, *, mirror: bool) -> tuple[bool, object]:
    ok, frame = cap.read()
    if ok and frame is not None and mirror:
        frame = cv2.flip(frame, 1)
    return ok, frame


def _setup_window(window: str, *, fullscreen: bool) -> None:
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    if fullscreen:
        cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    else:
        cv2.setWindowProperty(window, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_NORMAL)


@dataclass
class _ErrorSmoother:
    alpha: float = 0.35
    ex: float | None = None
    ey: float | None = None

    def update(self, ex: float, ey: float) -> tuple[float, float]:
        if self.ex is None:
            self.ex, self.ey = ex, ey
        else:
            self.ex = self.alpha * ex + (1.0 - self.alpha) * self.ex
            self.ey = self.alpha * ey + (1.0 - self.alpha) * self.ey
        return self.ex, self.ey


def _draw_gaze_error_overlay(
    frame,
    *,
    center: ScreenCenter,
    gaze: GazeCoord | None,
    err: GazeError | None,
    ix: float | None,
    iy: float | None,
    cal: GazeErrorCalibration | None,
    blinking: bool,
    smooth_ex: float | None,
    smooth_ey: float | None,
) -> None:
    cx, cy = int(center.x), int(center.y)
    cv2.drawMarker(frame, (cx, cy), (0, 255, 0), cv2.MARKER_CROSS, 28, 2, cv2.LINE_AA)
    cv2.circle(frame, (cx, cy), 6, (0, 255, 0), 1, cv2.LINE_AA)

    lines = [
        "green cross = screen center (error 0,0)",
        "red dot = estimated gaze on THIS window",
    ]
    if blinking:
        lines.append("state: blinking")
    elif gaze is None or err is None:
        lines.append("state: no face")
    else:
        gx, gy = int(gaze.x), int(gaze.y)
        cv2.circle(frame, (gx, gy), 10, (0, 0, 255), 2, cv2.LINE_AA)
        cv2.line(frame, (cx, cy), (gx, gy), (255, 120, 0), 2, cv2.LINE_AA)
        lines.extend(
            [
                f"gaze px: ({gaze.x:.0f}, {gaze.y:.0f})",
                f"error: ex={err.ex:+.0f} ey={err.ey:+.0f} |e|={err.magnitude:.0f}",
            ]
        )
        if smooth_ex is not None and smooth_ey is not None:
            sm = math.hypot(smooth_ex, smooth_ey)
            lines.append(f"smooth: ex={smooth_ex:+.0f} ey={smooth_ey:+.0f} |e|={sm:.0f}")

    if ix is not None and iy is not None:
        lines.append(f"iris norm: ({ix:.3f}, {iy:.3f})")
    lines.append("q/ESC quit  r recalibrate  p print  f fullscreen")

    y = 28
    for text in lines:
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_DUPLEX, 0.55, (255, 255, 255), 2)
        y += 24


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
) -> tuple[list[float], list[float]] | None:
    samples_x: list[float] = []
    samples_y: list[float] = []
    deadline = time.monotonic() + seconds
    frame_h = 0

    while time.monotonic() < deadline:
        ok, frame = _read_frame(cap, mirror=mirror)
        if not ok or frame is None:
            return None

        frame_h, frame_w = frame.shape[:2]
        result = _process_frame(landmarker, frame, clock)
        display = frame.copy()
        center = ScreenCenter.from_frame(frame_w, frame_h)
        tx, ty = int(frame_w * target_x), int(frame_h * target_y)

        ix = iy = None
        if result.face_landmarks:
            landmarks = result.face_landmarks[0]
            xy = _iris_xy(landmarks)
            if xy is not None and not _is_blinking(result):
                ix, iy = xy
                samples_x.append(ix)
                samples_y.append(iy)
            _annotate_frame(display, landmarks)

        cv2.drawMarker(
            display, (tx, ty), (0, 220, 255), cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA
        )
        cv2.circle(display, (tx, ty), 20, (0, 220, 255), 2, cv2.LINE_AA)
        _draw_gaze_error_overlay(
            display,
            center=center,
            gaze=None,
            err=None,
            ix=ix,
            iy=iy,
            cal=None,
            blinking=False,
            smooth_ex=None,
            smooth_ey=None,
        )
        remain = max(0.0, deadline - time.monotonic())
        cv2.putText(
            display,
            f"{step} {label} - look at the YELLOW circle on this window",
            (10, frame_h - 44),
            cv2.FONT_HERSHEY_DUPLEX,
            0.6,
            (0, 220, 255),
            2,
        )
        detail = (
            f"{remain:.1f}s n={len(samples_x)} ix={ix:.3f} iy={iy:.3f}"
            if ix is not None
            else f"{remain:.1f}s n={len(samples_x)}"
        )
        cv2.putText(
            display, detail, (10, frame_h - 16),
            cv2.FONT_HERSHEY_DUPLEX, 0.55, (0, 220, 255), 1,
        )
        cv2.imshow(window, display)
        if cv2.waitKey(1) & 0xFF in (27, ord("q")):
            return None

    return samples_x, samples_y


def _calibrate_5point(
    cap: cv2.VideoCapture,
    landmarker,
    clock: _VideoClock,
    *,
    seconds: float,
    window: str,
    mirror: bool,
) -> GazeErrorCalibration | None:
    print(
        "5점 보정 — 이 미리보기 창에 나온 노란 동그라미만 바라보세요.\n"
        "  순서: 정면 → 왼쪽 → 오른쪽 → 위 → 아래"
    )

    collected: dict[str, tuple[list[float], list[float]]] = {}
    total = len(_CALIB_TARGETS)
    for i, (name, tx, ty) in enumerate(_CALIB_TARGETS, start=1):
        phase = _collect_cal_phase(
            cap, landmarker, clock,
            window=window, label=name, step=f"{i}/{total}",
            target_x=tx, target_y=ty, seconds=seconds, mirror=mirror,
        )
        if phase is None:
            return None
        collected[name] = phase

    cal = GazeErrorCalibration.from_samples(
        collected["CENTER"], collected["LEFT"], collected["RIGHT"],
        collected["UP"], collected["DOWN"],
    )
    if cal is None:
        print("보정 실패: 샘플 부족.", file=sys.stderr)
        return None

    print(
        "보정 완료 (홍채 norm 좌표):\n"
        f"  ix: left={cal.ix_left:.3f} center={cal.ix_center:.3f} right={cal.ix_right:.3f}\n"
        f"  iy: up={cal.iy_up:.3f} center={cal.iy_center:.3f} down={cal.iy_down:.3f}"
    )
    return cal


def run(
    source: int | str,
    *,
    calibrate: bool,
    cal_seconds: float,
    smooth_alpha: float,
    print_error: bool,
    mirror: bool,
    fullscreen: bool,
    publisher=None,
) -> int:
    model_path = _ensure_model()
    landmarker = _create_landmarker(model_path)

    cap = _open_capture(source)
    if not cap.isOpened():
        print(f"영상 소스를 열 수 없습니다: {source}", file=sys.stderr)
        landmarker.close()
        return 1

    _warmup(cap)
    window = "MediaPipe Gaze Error"
    _setup_window(window, fullscreen=fullscreen)
    fullscreen_on = fullscreen
    clock = _VideoClock()
    smoother = _ErrorSmoother(alpha=smooth_alpha)

    cal: GazeErrorCalibration | None = None
    if calibrate:
        cal = _calibrate_5point(
            cap, landmarker, clock,
            seconds=cal_seconds, window=window, mirror=mirror,
        )
        if cal is None:
            cap.release()
            cv2.destroyAllWindows()
            landmarker.close()
            return 1

    print(
        "실행 중: error = (시선 추정 px) - (화면 중앙).\n"
        "  중앙 동그라미를 보면 ex,ey → 0 에 가깝게."
    )

    last_err: GazeError | None = None
    try:
        while True:
            ok, frame = _read_frame(cap, mirror=mirror)
            if not ok or frame is None:
                break

            result = _process_frame(landmarker, frame, clock)
            fh, fw = frame.shape[:2]
            center = ScreenCenter.from_frame(fw, fh)
            display = frame.copy()

            ix = iy = None
            gaze = err = None
            blinking = False
            smooth_ex = smooth_ey = None

            if result.face_landmarks:
                landmarks = result.face_landmarks[0]
                _annotate_frame(display, landmarks)
                blinking = _is_blinking(result)
                xy = _iris_xy(landmarks)
                if xy is not None and not blinking:
                    ix, iy = xy
                    if cal is not None:
                        gx, gy = cal.gaze_pixel(ix, iy, fw, fh)
                    else:
                        gx, gy = ix * fw, iy * fh
                    gaze = GazeCoord(gx, gy)
                    err = GazeError.compute(gaze, center)
                    last_err = err
                    smooth_ex, smooth_ey = smoother.update(err.ex, err.ey)
                    if publisher is not None:
                        msg = Vector3()
                        msg.x = float(smooth_ex)
                        msg.y = float(smooth_ey)
                        msg.z = float(math.hypot(smooth_ex, smooth_ey))
                        publisher.publish(msg)
                    if print_error:
                        print(
                            f"gaze_error ex={err.ex:+.1f} ey={err.ey:+.1f} mag={err.magnitude:.1f}",
                            flush=True,
                        )

            _draw_gaze_error_overlay(
                display, center=center, gaze=gaze, err=err,
                ix=ix, iy=iy, cal=cal, blinking=blinking,
                smooth_ex=smooth_ex, smooth_ey=smooth_ey,
            )

            cv2.imshow(window, display)
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("p") and last_err is not None:
                print(
                    f"[manual] ex={last_err.ex:+.1f} ey={last_err.ey:+.1f} "
                    f"|e|={last_err.magnitude:.1f}",
                    flush=True,
                )
            if key == ord("f"):
                fullscreen_on = not fullscreen_on
                _setup_window(window, fullscreen=fullscreen_on)
            if key == ord("r") and calibrate:
                cal = _calibrate_5point(
                    cap, landmarker, clock,
                    seconds=cal_seconds, window=window, mirror=mirror,
                )
                smoother = _ErrorSmoother(alpha=smooth_alpha)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        landmarker.close()

    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    cli_args = remove_ros_args(args=sys.argv if argv is None else argv)[1:]
    parser = argparse.ArgumentParser(
        description="홍채 5점 보정 → gaze error (screen center 기준)"
    )
    parser.add_argument("-c", "--camera", type=int, default=0)
    parser.add_argument("-v", "--video", type=str)
    parser.add_argument("--no-calibrate", action="store_true")
    parser.add_argument("--cal-seconds", type=float, default=3.0)
    parser.add_argument("--smooth", type=float, default=0.35)
    parser.add_argument("--print-error", action="store_true")
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument(
        "--windowed",
        action="store_true",
        help="전체화면 끔 (기본: 전체화면)",
    )
    return parser.parse_args(cli_args)


def main(args: list[str] | None = None) -> int:
    parsed = _parse_args(args)

    rclpy.init(args=args)
    node = Node("gaze_error_node")
    publisher = node.create_publisher(Vector3, "gaze_error", 10)

    node.get_logger().info("Publishing gaze error on /gaze_error as geometry_msgs/msg/Vector3")

    source: int | str = parsed.video if parsed.video else parsed.camera
    try:
        return run(
            source,
            calibrate=not parsed.no_calibrate,
            cal_seconds=parsed.cal_seconds,
            smooth_alpha=max(0.0, min(1.0, parsed.smooth)),
            print_error=parsed.print_error,
            mirror=not parsed.no_mirror,
            fullscreen=not parsed.windowed,
            publisher=publisher,
        )
    finally:
        node.destroy_node()
        rclpy.shutdown()


def _legacy_main() -> int:
    args = _parse_args()
    source: int | str = args.video if args.video else args.camera
    return run(
        source,
        calibrate=not args.no_calibrate,
        cal_seconds=args.cal_seconds,
        smooth_alpha=max(0.0, min(1.0, args.smooth)),
        print_error=args.print_error,
        mirror=not args.no_mirror,
        fullscreen=not args.windowed,
    )


if __name__ == "__main__":
    raise SystemExit(main())
