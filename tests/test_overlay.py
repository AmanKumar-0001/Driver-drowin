"""Unit tests for HUD overlay rendering, interactive logs toggle button, and layout adjustments."""

import numpy as np

from src.fusion import SystemState
from src.overlay import draw_hud, get_logs_button_rect


def test_get_logs_button_rect() -> None:
    """Verifies that the logs button is located in the top bar near the CAM ACTIVE indicator."""
    x1, y1, x2, y2 = get_logs_button_rect(640)
    assert x2 == 640 - 125
    assert x1 == x2 - 95
    assert y1 == 8
    assert y2 == 32
    assert (x2 - x1) == 95
    assert (y2 - y1) == 24


def test_draw_hud_without_logs_hides_telemetry() -> None:
    """Verifies that when show_logs is False, telemetry metrics are not drawn on the canvas."""
    # Create white canvas
    h, w = 480, 640
    frame = np.full((h, w, 3), 200, dtype=np.uint8)

    hud_frame_no_logs = draw_hud(
        frame=frame,
        state=SystemState.ALERT,
        ear=0.28,
        ear_threshold=0.21,
        mar=0.15,
        mar_threshold=0.60,
        perclos=0.05,
        perclos_threshold=0.35,
        yaw=2.0,
        pitch=-1.0,
        fps=30.0,
        elapsed_sec=10.0,
        debounce_progress=0.0,
        hazard_reason="",
        cnn_closed_prob=0.08,
        show_logs=False,
    )

    hud_frame_with_logs = draw_hud(
        frame=frame,
        state=SystemState.ALERT,
        ear=0.28,
        ear_threshold=0.21,
        mar=0.15,
        mar_threshold=0.60,
        perclos=0.05,
        perclos_threshold=0.35,
        yaw=2.0,
        pitch=-1.0,
        fps=30.0,
        elapsed_sec=10.0,
        debounce_progress=0.0,
        hazard_reason="",
        cnn_closed_prob=0.08,
        show_logs=True,
    )

    # In the telemetry panel region (x: 10 to 250, y: 75 to 220), with logs should have text drawn,
    # whereas without logs it should remain the original frame background (all 200).
    telemetry_region_no_logs = hud_frame_no_logs[75:220, 10:250]
    telemetry_region_with_logs = hud_frame_with_logs[75:220, 10:250]

    # Without logs, the background in this region should be untouched
    assert np.all(telemetry_region_no_logs == 200)

    # With logs, text pixels (white 255) must be present
    assert not np.all(telemetry_region_with_logs == 200)
    assert np.any(telemetry_region_with_logs == 255)


def test_draw_hud_bottom_disclaimer_removed() -> None:
    """Verifies that the bottom 26-pixel black disclaimer bar is completely removed."""
    h, w = 480, 640
    # Create blue background frame
    frame = np.full((h, w, 3), [150, 100, 50], dtype=np.uint8)

    hud_frame = draw_hud(
        frame=frame,
        state=SystemState.ALERT,
        ear=0.28,
        ear_threshold=0.21,
        mar=0.15,
        mar_threshold=0.60,
        perclos=0.05,
        perclos_threshold=0.35,
        yaw=0.0,
        pitch=0.0,
        fps=30.0,
        elapsed_sec=5.0,
        debounce_progress=0.0,
        hazard_reason="",
    )

    # The bottom 26 pixels should NOT be covered by a black rectangle
    bottom_strip = hud_frame[h - 26 : h, 0:w]
    assert np.all(bottom_strip == [150, 100, 50])


def test_draw_hud_button_state_toggle() -> None:
    """Verifies that the top bar button renders differently when logs are ON vs OFF."""
    h, w = 480, 640
    frame = np.full((h, w, 3), 0, dtype=np.uint8)

    frame_off = draw_hud(
        frame=frame,
        state=SystemState.ALERT,
        ear=0.28,
        ear_threshold=0.21,
        mar=0.15,
        mar_threshold=0.60,
        perclos=0.05,
        perclos_threshold=0.35,
        yaw=0.0,
        pitch=0.0,
        fps=30.0,
        elapsed_sec=5.0,
        debounce_progress=0.0,
        hazard_reason="",
        show_logs=False,
    )

    frame_on = draw_hud(
        frame=frame,
        state=SystemState.ALERT,
        ear=0.28,
        ear_threshold=0.21,
        mar=0.15,
        mar_threshold=0.60,
        perclos=0.05,
        perclos_threshold=0.35,
        yaw=0.0,
        pitch=0.0,
        fps=30.0,
        elapsed_sec=5.0,
        debounce_progress=0.0,
        hazard_reason="",
        show_logs=True,
    )

    bx1, by1, bx2, by2 = get_logs_button_rect(w)
    btn_area_off = frame_off[by1:by2, bx1:bx2]
    btn_area_on = frame_on[by1:by2, bx1:bx2]

    # Button appearance must differ between ON and OFF
    assert not np.array_equal(btn_area_off, btn_area_on)


def test_draw_hud_flashing_warning_during_alert() -> None:
    """Verifies that when an alert is active, the flashing overlay and 20px perimeter border are drawn."""
    h, w = 480, 640
    frame = np.full((h, w, 3), 100, dtype=np.uint8)

    # With alert active (DROWSY) and flash_enabled=True
    hud_alert = draw_hud(
        frame=frame,
        state=SystemState.DROWSY,
        ear=0.12,
        ear_threshold=0.21,
        mar=0.15,
        mar_threshold=0.60,
        perclos=0.45,
        perclos_threshold=0.35,
        yaw=0.0,
        pitch=0.0,
        fps=30.0,
        elapsed_sec=5.0,
        debounce_progress=1.0,
        hazard_reason="SUSTAINED EYE CLOSURE",
        flash_enabled=True,
    )

    # 1. 20px perimeter border should contain non-100 colors (red or yellow)
    top_border = hud_alert[0:20, 0:w]
    assert not np.all(top_border == 100)
    # 2. Interior should be tinted by semi-transparent overlay (blended with red or yellow)
    interior_sample = hud_alert[100, 100]
    assert not np.all(interior_sample == 100)


def test_draw_hud_flashing_warning_stops_when_alert_clears() -> None:
    """Verifies that when alert clears (state=ALERT and phone_alert=False), flashing overlay ceases."""
    h, w = 480, 640
    frame = np.full((h, w, 3), 100, dtype=np.uint8)

    hud_alert_cleared = draw_hud(
        frame=frame,
        state=SystemState.ALERT,
        ear=0.28,
        ear_threshold=0.21,
        mar=0.15,
        mar_threshold=0.60,
        perclos=0.05,
        perclos_threshold=0.35,
        yaw=0.0,
        pitch=0.0,
        fps=30.0,
        elapsed_sec=5.0,
        debounce_progress=0.0,
        hazard_reason="",
        flash_enabled=True,
        phone_alert=False,
    )

    # Border at bottom edge (which has no HUD elements) should remain original frame color 100
    bottom_edge = hud_alert_cleared[h - 5 : h, 200:400]
    assert np.all(bottom_edge == 100)


def test_draw_hud_phone_box_and_alert_banner() -> None:
    """Verifies that phone box is drawn and 'PHONE DETECTED' alert banner appears on phone alert."""
    h, w = 480, 640
    frame = np.full((h, w, 3), 50, dtype=np.uint8)

    hud_phone = draw_hud(
        frame=frame,
        state=SystemState.ALERT,
        ear=0.28,
        ear_threshold=0.21,
        mar=0.15,
        mar_threshold=0.60,
        perclos=0.05,
        perclos_threshold=0.35,
        yaw=0.0,
        pitch=0.0,
        fps=30.0,
        elapsed_sec=5.0,
        debounce_progress=0.0,
        hazard_reason="",
        phone_box=(150, 150, 250, 300),
        phone_conf=0.88,
        phone_alert=True,
    )

    # Phone box border should be drawn
    box_pixel = hud_phone[150, 200]
    assert not np.all(box_pixel == 50)

    # Banner area (around y=66 to 93) should contain black background and alert text
    banner_area = hud_phone[66:93, 10 : w - 10]
    assert np.any(banner_area == 0)  # Black background of banner
