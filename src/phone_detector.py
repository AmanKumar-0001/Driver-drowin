"""Real-time phone usage detector using lightweight YOLO object detection.

Monitors the driver for cell phone usage distractions, enforcing a temporal debounce
threshold to avoid transient false positives while maintaining high inference framerates.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

# ==============================================================================
# Configurable Phone Detection Constants
# ==============================================================================
PHONE_CONF_THRESHOLD: float = 0.40
PHONE_MIN_DURATION_SEC: float = 1.0
PHONE_INFERENCE_INTERVAL: int = 3
COCO_CELL_PHONE_CLASS_ID: int = 67


@dataclass
class PhoneDetectionResult:
    """Result container for phone detection inference and temporal tracking."""

    detected: bool
    confidence: float
    box: tuple[int, int, int, int] | None  # (x1, y1, x2, y2) in pixels
    alert_active: bool
    sustained_duration_sec: float


class PhoneDetector:
    """Detects phone use using YOLO with temporal debounce and spatial heuristic boosts."""

    def __init__(
        self,
        model_path: str = "models/yolov8n.pt",
        confidence_threshold: float = PHONE_CONF_THRESHOLD,
        min_duration_sec: float = PHONE_MIN_DURATION_SEC,
        inference_interval: int = PHONE_INFERENCE_INTERVAL,
        enabled: bool = True,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.min_duration_sec = min_duration_sec
        self.inference_interval = max(1, inference_interval)
        self.enabled = enabled
        self.is_available = False

        self._model = None
        self._detection_start_time: float | None = None
        self._cached_box: tuple[int, int, int, int] | None = None
        self._cached_conf: float = 0.0
        self._cached_detected: bool = False

        if not self.enabled:
            logger.info("Phone detection is disabled via configuration.")
            return

        try:
            from ultralytics import YOLO

            target_path = Path(model_path)
            if not target_path.is_file():
                # Fallback to local default file
                alt_path = Path("yolov8n.pt")
                if alt_path.is_file():
                    target_path = alt_path

            logger.info("Loading YOLO phone detection model from %s...", target_path)
            self._model = YOLO(str(target_path))
            self.is_available = True
            logger.info("Phone detection model loaded successfully.")
        except Exception as e:
            logger.warning(
                "Failed to initialize YOLO phone detector: %s. Phone detection disabled.", e
            )
            self.is_available = False

    def reset(self) -> None:
        """Resets tracking state and cached detections."""
        self._detection_start_time = None
        self._cached_box = None
        self._cached_conf = 0.0
        self._cached_detected = False

    def detect(
        self,
        frame: np.ndarray,
        frame_counter: int,
        timestamp: float,
        head_pitch: float = 0.0,
        face_bbox: tuple[int, int, int, int] | None = None,
    ) -> PhoneDetectionResult:
        """Runs phone detection and evaluates sustained distraction duration.

        Args:
            frame: Video frame in BGR format.
            frame_counter: Sequential frame index.
            timestamp: Epoch or monotonic timestamp in seconds.
            head_pitch: Head pitch in degrees (negative = looking down).
            face_bbox: Optional (x1, y1, x2, y2) pixel bounding box of detected face.

        Returns:
            PhoneDetectionResult with detection coordinates and debounce status.
        """
        if not self.enabled or not self.is_available or self._model is None:
            return PhoneDetectionResult(
                detected=False,
                confidence=0.0,
                box=None,
                alert_active=False,
                sustained_duration_sec=0.0,
            )

        # 1. Run model inference every N frames to conserve CPU budget; reuse cached results between
        if frame_counter % self.inference_interval == 0:
            try:
                # Run YOLO filtered strictly to class 67 (cell phone) at lightweight 320 resolution
                results = self._model.predict(
                    frame,
                    classes=[COCO_CELL_PHONE_CLASS_ID],
                    conf=0.20,  # capture candidate detections for proximity boosting
                    imgsz=320,
                    verbose=False,
                )

                best_conf = 0.0
                best_box: tuple[int, int, int, int] | None = None

                if results and len(results) > 0 and results[0].boxes is not None:
                    boxes = results[0].boxes
                    for box in boxes:
                        raw_conf = float(box.conf[0].item())
                        x1, y1, x2, y2 = [int(v.item()) for v in box.xyxy[0]]

                        # Optional improvement: raise confidence if head looks down or box is near face
                        boost = 0.0
                        if head_pitch < -10.0:
                            # Driver looking downward (typical lap/hand phone usage posture)
                            boost += 0.08

                        if face_bbox is not None:
                            fx1, fy1, fx2, fy2 = face_bbox
                            # Expand face bounding box vertically and horizontally by 60%
                            fw = fx2 - fx1
                            fh = fy2 - fy1
                            expanded_face = (
                                fx1 - int(fw * 0.4),
                                fy1 - int(fh * 0.2),
                                fx2 + int(fw * 0.4),
                                fy2 + int(fh * 0.6),
                            )
                            # Check overlap or proximity with phone bounding box
                            if not (
                                x2 < expanded_face[0]
                                or x1 > expanded_face[2]
                                or y2 < expanded_face[1]
                                or y1 > expanded_face[3]
                            ):
                                boost += 0.10  # Phone held near ear / chin / face area

                        adjusted_conf = min(1.0, raw_conf + boost)
                        if adjusted_conf > best_conf:
                            best_conf = adjusted_conf
                            best_box = (x1, y1, x2, y2)

                if best_conf >= self.confidence_threshold and best_box is not None:
                    self._cached_detected = True
                    self._cached_conf = best_conf
                    self._cached_box = best_box
                else:
                    self._cached_detected = False
                    self._cached_conf = best_conf
                    self._cached_box = None

            except Exception as e:
                logger.debug("YOLO phone inference exception: %s", e)

        # 2. Evaluate minimum duration debounce
        if self._cached_detected:
            if self._detection_start_time is None:
                self._detection_start_time = timestamp
            sustained_sec = max(0.0, timestamp - self._detection_start_time)
            alert_active = sustained_sec >= self.min_duration_sec
        else:
            self._detection_start_time = None
            sustained_sec = 0.0
            alert_active = False

        return PhoneDetectionResult(
            detected=self._cached_detected,
            confidence=self._cached_conf,
            box=self._cached_box,
            alert_active=alert_active,
            sustained_duration_sec=sustained_sec,
        )
