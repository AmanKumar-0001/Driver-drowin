"""Auditory alarm engine with repeated beeps, cooldowns, volume limits, and non-blocking backends.

Provides distinct auditory signals for WARNING, DROWSY, DISTRACTED, and NO_FACE states.
Safeguards hearing through an enforced volume cap and maximum continuous duration limit.
"""

from __future__ import annotations

import io
import logging
import math
import struct
import sys
import threading
import time
import wave
from abc import ABC, abstractmethod

from src.fusion import SystemState

logger = logging.getLogger(__name__)

# ==============================================================================
# Configurable Alarm Pattern Constants
# ==============================================================================
ALARM_BEEP_COUNT: int = 4
ALARM_BEEP_DURATION_SEC: float = 0.30
ALARM_BEEP_GAP_SEC: float = 0.20


def generate_sine_wave_wav(frequency_hz: int, duration_sec: float, volume: float = 0.70) -> bytes:
    """Generates an in-memory 16-bit mono PCM WAV audio buffer for a single tone.

    Args:
        frequency_hz: Audio pitch in Hertz.
        duration_sec: Tone duration in seconds.
        volume: Amplitude scalar in [0.0, 1.0].

    Returns:
        Raw bytes representing a valid RIFF/WAV file.
    """
    sample_rate = 44100
    total_samples = int(sample_rate * duration_sec)
    amplitude = int(32767.0 * max(min(volume, 1.0), 0.0))

    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wf:
        wf.setnchannels(1)  # Mono
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(sample_rate)

        frames = bytearray()
        for i in range(total_samples):
            t = float(i) / sample_rate
            val = int(amplitude * math.sin(2.0 * math.pi * frequency_hz * t))
            frames.extend(struct.pack("<h", val))

        wf.writeframes(frames)

    return wav_buf.getvalue()


def generate_beep_sequence_wav(
    frequency_hz: int,
    beep_count: int = ALARM_BEEP_COUNT,
    beep_duration_sec: float = ALARM_BEEP_DURATION_SEC,
    beep_gap_sec: float = ALARM_BEEP_GAP_SEC,
    volume: float = 0.70,
) -> bytes:
    """Generates an in-memory 16-bit mono PCM WAV audio buffer containing repeated beeps.

    Args:
        frequency_hz: Audio pitch in Hertz.
        beep_count: Number of beeps in the pattern.
        beep_duration_sec: Duration of each individual beep in seconds.
        beep_gap_sec: Duration of silence gap between beeps in seconds.
        volume: Amplitude scalar in [0.0, 1.0].

    Returns:
        Raw bytes representing a valid RIFF/WAV file with the full multi-beep pattern.
    """
    sample_rate = 44100
    amplitude = int(32767.0 * max(min(volume, 1.0), 0.0))
    beep_samples = int(sample_rate * beep_duration_sec)
    gap_samples = int(sample_rate * beep_gap_sec)

    wav_buf = io.BytesIO()
    with wave.open(wav_buf, "wb") as wf:
        wf.setnchannels(1)  # Mono
        wf.setsampwidth(2)  # 16-bit PCM
        wf.setframerate(sample_rate)

        frames = bytearray()
        silence_frame = struct.pack("<h", 0) * gap_samples if gap_samples > 0 else b""

        for b in range(beep_count):
            for i in range(beep_samples):
                t = float(i) / sample_rate
                val = int(amplitude * math.sin(2.0 * math.pi * frequency_hz * t))
                frames.extend(struct.pack("<h", val))

            if b < beep_count - 1 and silence_frame:
                frames.extend(silence_frame)

        wf.writeframes(frames)

    return wav_buf.getvalue()


class AudioBackend(ABC):
    """Abstract interface for audio output engines."""

    @abstractmethod
    def play_pattern(
        self,
        frequency_hz: int,
        beep_count: int,
        duration_sec: float,
        gap_sec: float,
        volume: float,
    ) -> None:
        """Plays a multi-beep pattern non-blockingly."""

    @abstractmethod
    def play_tone(self, frequency_hz: int, duration_sec: float, volume: float) -> None:
        """Plays a single audible tone non-blockingly."""

    @abstractmethod
    def stop(self) -> None:
        """Stops any currently playing audio immediately."""

    @abstractmethod
    def close(self) -> None:
        """Releases underlying audio hardware resources."""

    def is_playing(self) -> bool:
        """Returns True if audio is actively sounding."""
        return False


class MockAudioBackend(AudioBackend):
    """Mock audio backend for deterministic headless testing."""

    def __init__(self) -> None:
        self.play_history: list[tuple[float, int, float, float]] = []
        self.pattern_history: list[dict] = []
        self.stopped_count: int = 0
        self.is_closed: bool = False
        self._is_playing: bool = False

    def play_pattern(
        self,
        frequency_hz: int,
        beep_count: int,
        duration_sec: float,
        gap_sec: float,
        volume: float,
    ) -> None:
        total_duration = beep_count * duration_sec + max(0, beep_count - 1) * gap_sec
        self.play_history.append((time.time(), frequency_hz, total_duration, volume))
        self.pattern_history.append(
            {
                "frequency_hz": frequency_hz,
                "beep_count": beep_count,
                "duration_sec": duration_sec,
                "gap_sec": gap_sec,
                "volume": volume,
            }
        )
        self._is_playing = True

    def play_tone(self, frequency_hz: int, duration_sec: float, volume: float) -> None:
        self.play_history.append((time.time(), frequency_hz, duration_sec, volume))
        self._is_playing = True

    def stop(self) -> None:
        self.stopped_count += 1
        self._is_playing = False

    def is_playing(self) -> bool:
        return self._is_playing

    def close(self) -> None:
        self.is_closed = True


class WinsoundAudioBackend(AudioBackend):
    """Windows native audio backend using winsound in a background thread."""

    def __init__(self) -> None:
        import winsound  # type: ignore

        self._winsound = winsound
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._is_playing: bool = False

    def play_pattern(
        self,
        frequency_hz: int,
        beep_count: int,
        duration_sec: float,
        gap_sec: float,
        volume: float,
    ) -> None:
        self.stop()
        self._stop_event.clear()

        def _worker() -> None:
            self._is_playing = True
            try:
                for b in range(beep_count):
                    if self._stop_event.is_set():
                        break
                    try:
                        self._winsound.Beep(int(frequency_hz), int(duration_sec * 1000))
                    except (RuntimeError, OSError) as e:
                        logger.debug("winsound playback error: %s", e)
                        break
                    if b < beep_count - 1:
                        if self._stop_event.wait(gap_sec):
                            break
            finally:
                self._is_playing = False

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()

    def play_tone(self, frequency_hz: int, duration_sec: float, volume: float) -> None:
        self.play_pattern(frequency_hz, 1, duration_sec, 0.0, volume)

    def stop(self) -> None:
        self._stop_event.set()
        self._is_playing = False

    def is_playing(self) -> bool:
        return self._is_playing and (self._thread is not None and self._thread.is_alive())

    def close(self) -> None:
        self.stop()


class PygameAudioBackend(AudioBackend):
    """Cross-platform audio backend using pygame.mixer and synthesized multi-beep WAV buffers."""

    def __init__(self) -> None:
        import pygame

        self._pygame = pygame
        if not pygame.mixer.get_init():
            pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
        self._current_sound: pygame.mixer.Sound | None = None
        self._sound_cache: dict[tuple[int, int, int, int, int], pygame.mixer.Sound] = {}

    def play_pattern(
        self,
        frequency_hz: int,
        beep_count: int,
        duration_sec: float,
        gap_sec: float,
        volume: float,
    ) -> None:
        try:
            cache_key = (
                int(frequency_hz),
                int(beep_count),
                int(duration_sec * 1000),
                int(gap_sec * 1000),
                int(volume * 100),
            )
            sound = self._sound_cache.get(cache_key)
            if sound is None:
                wav_bytes = generate_beep_sequence_wav(
                    frequency_hz=frequency_hz,
                    beep_count=beep_count,
                    beep_duration_sec=duration_sec,
                    beep_gap_sec=gap_sec,
                    volume=volume,
                )
                sound = self._pygame.mixer.Sound(io.BytesIO(wav_bytes))
                sound.set_volume(max(min(volume, 1.0), 0.0))
                self._sound_cache[cache_key] = sound

            sound.play()
            self._current_sound = sound
        except (RuntimeError, OSError) as e:
            logger.debug("pygame audio play error: %s", e)

    def play_tone(self, frequency_hz: int, duration_sec: float, volume: float) -> None:
        self.play_pattern(frequency_hz, 1, duration_sec, 0.0, volume)

    def stop(self) -> None:
        try:
            if self._pygame.mixer.get_init():
                self._pygame.mixer.stop()
            self._current_sound = None
        except (RuntimeError, OSError) as e:
            logger.debug("pygame stop error: %s", e)

    def is_playing(self) -> bool:
        try:
            return bool(self._pygame.mixer.get_init() and self._pygame.mixer.get_busy())
        except Exception:
            return False

    def close(self) -> None:
        try:
            if self._pygame.mixer.get_init():
                self._pygame.mixer.quit()
        except (RuntimeError, OSError) as e:
            logger.debug("pygame quit error: %s", e)


class AlarmManager:
    """Manages audio alarm dispatching, multi-beep patterns, cooldowns, and acoustic safety bounds."""

    def __init__(
        self,
        backend: AudioBackend | None = None,
        backend_name: str = "auto",
        alarm_cooldown_sec: float = 3.5,
        volume_cap: float = 0.70,
        max_continuous_alarm_sec: float = 10.0,
        warning_frequency_hz: int = 440,
        drowsy_frequency_hz: int = 800,
        distracted_frequency_hz: int = 600,
        fault_frequency_hz: int = 1000,
        beep_count: int = ALARM_BEEP_COUNT,
        beep_duration_sec: float = ALARM_BEEP_DURATION_SEC,
        beep_gap_sec: float = ALARM_BEEP_GAP_SEC,
    ) -> None:
        self.alarm_cooldown_sec = max(alarm_cooldown_sec, 0.0)
        self.volume_cap = max(min(volume_cap, 1.0), 0.0)
        self.max_continuous_alarm_sec = max(max_continuous_alarm_sec, 1.0)
        self.warning_frequency_hz = warning_frequency_hz
        self.drowsy_frequency_hz = drowsy_frequency_hz
        self.distracted_frequency_hz = distracted_frequency_hz
        self.fault_frequency_hz = fault_frequency_hz

        self.beep_count = beep_count
        self.beep_duration_sec = beep_duration_sec
        self.beep_gap_sec = beep_gap_sec

        self.muted: bool = False
        self._last_play_time: float | None = None
        self._pattern_end_time: float | None = None
        self._continuous_start_time: float | None = None
        self._safety_pause_until: float | None = None

        if backend is not None:
            self.backend = backend
        else:
            self.backend = self._init_backend(backend_name)

    @staticmethod
    def _init_backend(backend_name: str) -> AudioBackend:
        """Instantiates the preferred or available audio driver."""
        if backend_name == "mock":
            return MockAudioBackend()

        if backend_name in ("auto", "pygame"):
            try:
                return PygameAudioBackend()
            except Exception:
                if backend_name == "pygame":
                    raise

        if backend_name in ("auto", "winsound") and sys.platform.startswith("win"):
            try:
                return WinsoundAudioBackend()
            except (RuntimeError, OSError) as e:
                logger.debug("winsound initialization failed: %s", e)

        return MockAudioBackend()

    def toggle_mute(self) -> bool:
        """Toggles audio mute state. Returns the new muted boolean."""
        self.muted = not self.muted
        if self.muted:
            self.backend.stop()
            self._pattern_end_time = None
        return self.muted

    def update(self, state: SystemState, timestamp: float | None = None) -> bool:
        """Evaluates system state and triggers repeated multi-beep alarm pattern if permitted.

        Args:
            state: Current SystemState from the FSM.
            timestamp: Monotonic or simulation time in seconds.

        Returns:
            True if an alarm pattern was dispatched, False otherwise.
        """
        curr_t = float(time.time() if timestamp is None else timestamp)

        # In nominal ALERT state, stop alarm immediately and reset continuous counter
        if state == SystemState.ALERT:
            self._continuous_start_time = None
            self._safety_pause_until = None
            self._pattern_end_time = None
            self.backend.stop()
            return False

        if self.muted:
            self._pattern_end_time = None
            return False

        # Check safety pause (continuous alarm limit reached)
        if self._safety_pause_until is not None:
            if curr_t < self._safety_pause_until:
                return False  # Currently in safety silence pause
            self._safety_pause_until = None
            self._continuous_start_time = curr_t

        # Track continuous alarm duration
        if self._continuous_start_time is None:
            self._continuous_start_time = curr_t
        elif (curr_t - self._continuous_start_time) >= self.max_continuous_alarm_sec:
            # Enforce 5.0 second safety silence pause
            self._safety_pause_until = curr_t + 5.0
            self._continuous_start_time = None
            self._pattern_end_time = None
            self.backend.stop()
            return False

        # 1. Do not stack overlapping alarms if pattern is actively playing
        if self._pattern_end_time is not None:
            if curr_t < self._pattern_end_time:
                return False
            self._pattern_end_time = None

        # 2. Verify cooldown between alarm bursts
        if self._last_play_time is not None:
            time_since_last = curr_t - self._last_play_time
            if time_since_last < self.alarm_cooldown_sec:
                return False

        # Dispatch multi-beep pattern corresponding to hazard state
        freq, count, dur, gap = self._get_tone_params(state)
        pattern_duration = count * dur + max(0, count - 1) * gap

        self.backend.play_pattern(
            frequency_hz=freq,
            beep_count=count,
            duration_sec=dur,
            gap_sec=gap,
            volume=self.volume_cap,
        )
        self._last_play_time = curr_t
        self._pattern_end_time = curr_t + pattern_duration
        return True

    def _get_tone_params(self, state: SystemState) -> tuple[int, int, float, float]:
        """Returns (frequency_hz, beep_count, beep_duration_sec, beep_gap_sec) for a state."""
        if state == SystemState.WARNING:
            return (
                self.warning_frequency_hz,
                max(2, self.beep_count - 1),
                self.beep_duration_sec,
                self.beep_gap_sec,
            )
        if state == SystemState.DROWSY:
            return (
                self.drowsy_frequency_hz,
                self.beep_count,
                self.beep_duration_sec,
                self.beep_gap_sec,
            )
        if state == SystemState.DISTRACTED:
            return (
                self.distracted_frequency_hz,
                self.beep_count,
                self.beep_duration_sec,
                self.beep_gap_sec,
            )
        # NO_FACE or FAULT
        return (
            self.fault_frequency_hz,
            self.beep_count,
            self.beep_duration_sec,
            self.beep_gap_sec,
        )

    def close(self) -> None:
        """Shuts down audio subsystem."""
        self.backend.stop()
        self.backend.close()
