"""Unit tests for phone detection inference, temporal debouncing, and heuristic boosting."""

import numpy as np

from src.phone_detector import (
    PHONE_CONF_THRESHOLD,
    PHONE_INFERENCE_INTERVAL,
    PHONE_MIN_DURATION_SEC,
    PhoneDetectionResult,
    PhoneDetector,
)


def test_phone_detector_constants() -> None:
    """Verifies that configurable default constants are correctly exposed."""
    assert PHONE_CONF_THRESHOLD == 0.40
    assert PHONE_MIN_DURATION_SEC == 1.0
    assert PHONE_INFERENCE_INTERVAL == 3


def test_phone_detector_disabled_returns_empty() -> None:
    """Verifies that a disabled detector returns no detection and runs no computation."""
    detector = PhoneDetector(enabled=False)
    assert detector.enabled is False
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    res = detector.detect(frame, frame_counter=0, timestamp=10.0)
    assert isinstance(res, PhoneDetectionResult)
    assert res.detected is False
    assert res.confidence == 0.0
    assert res.box is None
    assert res.alert_active is False


def test_phone_detector_temporal_debounce_logic() -> None:
    """Verifies that sustained detection for >= min_duration_sec triggers alert_active."""
    detector = PhoneDetector(enabled=False)
    # Mock internal state as if YOLO detected a phone
    detector.enabled = True
    detector.is_available = True
    detector._model = object()  # Mock model instance
    detector._cached_detected = True
    detector._cached_conf = 0.85
    detector._cached_box = (100, 100, 200, 250)
    # Override inference interval so it reuses cached state on every frame
    detector.inference_interval = 99999

    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    t = 100.0

    # Frame 1 at t=100.0 (duration = 0.0s < 1.0s) -> alert_active is False
    res1 = detector.detect(frame, frame_counter=1, timestamp=t)
    assert res1.detected is True
    assert res1.alert_active is False
    assert res1.sustained_duration_sec == 0.0

    # Frame 2 at t=100.5 (duration = 0.5s < 1.0s) -> alert_active is False
    res2 = detector.detect(frame, frame_counter=2, timestamp=t + 0.5)
    assert res2.detected is True
    assert res2.alert_active is False
    assert res2.sustained_duration_sec == 0.5

    # Frame 3 at t=101.1 (duration = 1.1s >= 1.0s) -> alert_active becomes True!
    res3 = detector.detect(frame, frame_counter=3, timestamp=t + 1.1)
    assert res3.detected is True
    assert res3.alert_active is True
    assert res3.sustained_duration_sec >= 1.0

    # Frame 4: Phone is dropped / no longer detected -> alert clears immediately
    detector._cached_detected = False
    detector._cached_conf = 0.0
    detector._cached_box = None
    res4 = detector.detect(frame, frame_counter=4, timestamp=t + 1.2)
    assert res4.detected is False
    assert res4.alert_active is False
    assert res4.sustained_duration_sec == 0.0


def test_phone_detector_reset() -> None:
    """Verifies that reset clears all cached detections and start timers."""
    detector = PhoneDetector(enabled=False)
    detector._detection_start_time = 50.0
    detector._cached_detected = True
    detector._cached_conf = 0.90
    detector._cached_box = (10, 10, 50, 50)

    detector.reset()
    assert detector._detection_start_time is None
    assert detector._cached_detected is False
    assert detector._cached_conf == 0.0
    assert detector._cached_box is None
