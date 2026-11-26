"""Heads-Up Display (HUD) overlay and visual telemetry rendering.

Renders color-coded driver states, biometric telemetry gauges, debounce progress bars,
active camera indicators, phone detection bounding boxes, flashing alert overlays,
and interactive HUD control buttons.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from src.features import (
    LEFT_EYE_INDICES,
    RIGHT_EYE_INDICES,
)
from src.fusion import SystemState

# Color definitions in BGR format
COLOR_GREEN = (40, 200, 40)
COLOR_YELLOW = (0, 215, 255)
COLOR_ORANGE = (0, 140, 255)
COLOR_RED = (40, 40, 230)
COLOR_MAGENTA = (200, 40, 200)
COLOR_WHITE = (255, 255, 255)
COLOR_BLACK = (20, 20, 20)
COLOR_GRAY = (120, 120, 120)

COLOR_FLASH_RED = (0, 0, 255)
COLOR_FLASH_YELLOW = (0, 255, 255)

STATE_COLORS = {
    SystemState.ALERT: COLOR_GREEN,
    SystemState.WARNING: COLOR_YELLOW,
    SystemState.DROWSY: COLOR_RED,
    SystemState.DISTRACTED: COLOR_ORANGE,
    SystemState.NO_FACE: COLOR_MAGENTA,
}

# ==============================================================================
# Configurable Visual Alert Constants
# ==============================================================================
FLASH_WARNING_ENABLED: bool = True
DEFAULT_FLASH_RATE_HZ: float = 2.0  # 2 flashes per second (do not exceed 3.0)
FLASH_OPACITY: float = 0.40  # 40% semi-transparent overlay
FLASH_BORDER_THICKNESS: int = 20  # 20 px perimeter border


def get_logs_button_rect(frame_width: int) -> tuple[int, int, int, int]:
    """Returns the (x1, y1, x2, y2) bounding rectangle for the HUD logs toggle button.

    Positioned in the top bar adjacent to the 'CAM ACTIVE' indicator.
    """
    btn_w = 95
    btn_h = 24
    x2 = frame_width - 125
    x1 = x2 - btn_w
    y1 = 8
    y2 = y1 + btn_h
    return (x1, y1, x2, y2)


def draw_hud(
    frame: np.ndarray,
    state: SystemState,
    ear: float,
    ear_threshold: float,
    mar: float,
    mar_threshold: float,
    perclos: float,
    perclos_threshold: float,
    yaw: float,
    pitch: float,
    fps: float,
    elapsed_sec: float,
    debounce_progress: float,
    hazard_reason: str,
    cnn_closed_prob: float | None = None,
    is_muted: bool = False,
    is_calibrating: bool = False,
    calib_progress: float = 0.0,
    landmarks: np.ndarray | None = None,
    show_logs: bool = False,
    flash_enabled: bool = FLASH_WARNING_ENABLED,
    flash_rate_hz: float = DEFAULT_FLASH_RATE_HZ,
    phone_box: tuple[int, int, int, int] | None = None,
    phone_conf: float = 0.0,
    phone_alert: bool = False,
) -> np.ndarray:
    """Renders comprehensive HUD overlay atop a clean copy of the raw video frame."""
    canvas = frame.copy()
    h, w = canvas.shape[:2]

    is_alert_active = (state != SystemState.ALERT) or phone_alert

    # 1. Flashing Screen Warning Overlay (Red & Yellow Alternation)
    if is_alert_active and flash_enabled:
        now = time.time()
        # Clamp flash rate to [0.5, 3.0] Hz
        rate = max(0.5, min(flash_rate_hz, 3.0))
        cycle = (now * rate) % 1.0
        flash_color = COLOR_FLASH_RED if cycle < 0.5 else COLOR_FLASH_YELLOW

        # Semi-transparent colored overlay (40-50% opacity)
        color_layer = np.full_like(canvas, flash_color)
        canvas = cv2.addWeighted(canvas, 1.0 - FLASH_OPACITY, color_layer, FLASH_OPACITY, 0.0)

        # Thick 20 px perimeter warning border
        cv2.rectangle(canvas, (0, 0), (w, h), flash_color, FLASH_BORDER_THICKNESS)

    # 2. Camera Active Indicator (Top-Right)
    cam_text = "CAM ACTIVE"
    cv2.circle(canvas, (w - 110, 20), 6, COLOR_RED, -1)
    cv2.putText(
        canvas,
        cam_text,
        (w - 95, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        COLOR_WHITE,
        1,
        cv2.LINE_AA,
    )

    # 3. Top Bar: Interactive Logs Toggle Button ("LOGS: ON" / "LOGS: OFF")
    btn_x1, btn_y1, btn_x2, btn_y2 = get_logs_button_rect(w)
    btn_label = "LOGS: ON" if show_logs else "LOGS: OFF"
    btn_bg = (35, 100, 35) if show_logs else (45, 45, 45)
    btn_border = (60, 220, 60) if show_logs else (120, 120, 120)
    btn_text_color = COLOR_WHITE if show_logs else (200, 200, 200)

    cv2.rectangle(canvas, (btn_x1, btn_y1), (btn_x2, btn_y2), btn_bg, -1)
    cv2.rectangle(canvas, (btn_x1, btn_y1), (btn_x2, btn_y2), btn_border, 1)

    text_size, _ = cv2.getTextSize(btn_label, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
    tx = btn_x1 + (btn_x2 - btn_x1 - text_size[0]) // 2
    ty = btn_y1 + (btn_y2 - btn_y1 + text_size[1]) // 2
    cv2.putText(
        canvas,
        btn_label,
        (tx, ty),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.40,
        btn_text_color,
        1,
        cv2.LINE_AA,
    )

    if is_muted:
        cv2.putText(
            canvas,
            "[MUTED]",
            (btn_x1 - 95, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            COLOR_ORANGE,
            2,
            cv2.LINE_AA,
        )

    # 4. Calibration Screen Override
    if is_calibrating:
        cv2.rectangle(canvas, (w // 8, h // 4), (7 * w // 8, 3 * h // 4), COLOR_BLACK, -1)
        cv2.rectangle(canvas, (w // 8, h // 4), (7 * w // 8, 3 * h // 4), COLOR_YELLOW, 2)
        cv2.putText(
            canvas,
            "BASELINE CALIBRATION IN PROGRESS",
            (w // 8 + 20, h // 4 + 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            COLOR_YELLOW,
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Look forward with eyes naturally open...",
            (w // 8 + 20, h // 4 + 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            COLOR_WHITE,
            1,
            cv2.LINE_AA,
        )
        # Calibration Progress Bar
        bar_x = w // 8 + 20
        bar_y = h // 4 + 110
        bar_w = 6 * w // 8 - 40
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + bar_w, bar_y + 20), COLOR_GRAY, 1)
        fill_w = int(bar_w * calib_progress)
        cv2.rectangle(canvas, (bar_x, bar_y), (bar_x + fill_w, bar_y + 20), COLOR_YELLOW, -1)
        return canvas

    # 5. Color-Coded State Badge (Top-Left)
    effective_display_state = state
    if phone_alert and state == SystemState.ALERT:
        effective_display_state = SystemState.DISTRACTED

    state_color = STATE_COLORS.get(effective_display_state, COLOR_WHITE)
    cv2.rectangle(canvas, (10, 10), (220, 50), state_color, -1)
    cv2.putText(
        canvas,
        effective_display_state.value,
        (25, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        COLOR_BLACK if effective_display_state == SystemState.WARNING else COLOR_WHITE,
        2,
        cv2.LINE_AA,
    )

    # Debounce Progress Bar underneath state badge
    if debounce_progress > 0.0 and state == SystemState.ALERT:
        bar_w = int(210 * debounce_progress)
        cv2.rectangle(canvas, (10, 52), (10 + bar_w, 58), COLOR_ORANGE, -1)

    # 6. Phone Bounding Box
    if phone_box is not None:
        px1, py1, px2, py2 = phone_box
        box_color = COLOR_RED if phone_alert else COLOR_ORANGE
        box_thickness = 3 if phone_alert else 2
        cv2.rectangle(canvas, (px1, py1), (px2, py2), box_color, box_thickness)
        box_label = f"PHONE: {phone_conf * 100:.0f}%"
        cv2.putText(
            canvas,
            box_label,
            (px1, max(24, py1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            box_color,
            2,
            cv2.LINE_AA,
        )

    # 7. Telemetry Metrics Panel (Top-Left column) - Rendered only when show_logs is True
    panel_y = 80
    metrics = [
        f"EAR: {ear:.3f} (th={ear_threshold:.2f})",
        f"MAR: {mar:.3f} (th={mar_threshold:.2f})",
        f"PERCLOS: {perclos * 100:.1f}% (th={perclos_threshold * 100:.0f}%)",
        f"Head Pose: Y={yaw:.1f} P={pitch:.1f}",
        f"Phone Conf: {phone_conf:.2f}",
        f"FPS: {fps:.1f} | T: {elapsed_sec:.0f}s",
    ]
    if cnn_closed_prob is not None:
        metrics.insert(3, f"CNN Closed P: {cnn_closed_prob:.2f}")

    if show_logs:
        for idx, line in enumerate(metrics):
            cv2.putText(
                canvas,
                line,
                (12, panel_y + (idx * 20)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                COLOR_WHITE,
                1,
                cv2.LINE_AA,
            )

    # 8. Hazard Explanation Banner (Displays on alert)
    if is_alert_active:
        if phone_alert and state == SystemState.ALERT:
            active_reason = "PHONE DETECTED"
            banner_color = COLOR_ORANGE
        elif phone_alert and state != SystemState.ALERT:
            active_reason = f"PHONE DETECTED | {hazard_reason}"
            banner_color = STATE_COLORS.get(state, COLOR_RED)
        else:
            active_reason = hazard_reason
            banner_color = STATE_COLORS.get(state, COLOR_WHITE)

        hazard_y = panel_y + (len(metrics) * 20 + 5) if show_logs else 66
        cv2.rectangle(
            canvas,
            (10, hazard_y),
            (w - 10, hazard_y + 27),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            canvas,
            f"ALERT: {active_reason}",
            (15, hazard_y + 19),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            banner_color,
            1,
            cv2.LINE_AA,
        )

    # 9. Optional Eye Contour Dots
    if landmarks is not None:
        for idx in LEFT_EYE_INDICES + RIGHT_EYE_INDICES:
            pt = landmarks[idx]
            px = int(pt[0] * w) if pt[0] <= 1.0 else int(pt[0])
            py = int(pt[1] * h) if pt[1] <= 1.0 else int(pt[1])
            cv2.circle(canvas, (px, py), 1, COLOR_YELLOW, -1)

    return canvas
