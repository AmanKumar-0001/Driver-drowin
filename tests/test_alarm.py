"""Unit tests for alarm manager, repeated multi-beep patterns, audio cooldowns, and acoustic safety caps."""

import pytest

from src.alarm import (
    ALARM_BEEP_COUNT,
    ALARM_BEEP_DURATION_SEC,
    ALARM_BEEP_GAP_SEC,
    AlarmManager,
    MockAudioBackend,
    generate_beep_sequence_wav,
    generate_sine_wave_wav,
)
from src.fusion import SystemState


def test_generate_sine_wave_wav_validity() -> None:
    """Verifies that generated single-tone bytes contain a valid RIFF/WAVE header."""
    wav_bytes = generate_sine_wave_wav(frequency_hz=440, duration_sec=0.1, volume=0.5)
    assert len(wav_bytes) > 44  # Standard WAV header is 44 bytes
    assert wav_bytes[:4] == b"RIFF"
    assert wav_bytes[8:12] == b"WAVE"


def test_generate_beep_sequence_wav_validity() -> None:
    """Verifies that generated multi-beep sequence contains a valid RIFF/WAVE header and expected length."""
    wav_bytes = generate_beep_sequence_wav(
        frequency_hz=800,
        beep_count=4,
        beep_duration_sec=0.30,
        beep_gap_sec=0.20,
        volume=0.70,
    )
    assert len(wav_bytes) > 44
    assert wav_bytes[:4] == b"RIFF"
    assert wav_bytes[8:12] == b"WAVE"
    # 4 beeps * 0.3s + 3 gaps * 0.2s = 1.80s total
    # 1.80s * 44100 samples/s * 2 bytes/sample = 158,760 audio payload bytes (+ 44 header bytes)
    expected_data_len = int(1.80 * 44100) * 2
    assert abs((len(wav_bytes) - 44) - expected_data_len) < 500


def test_alarm_silent_in_alert_state() -> None:
    """Verifies that nominal ALERT state never triggers audio output."""
    backend = MockAudioBackend()
    mgr = AlarmManager(backend=backend)
    dispatched = mgr.update(SystemState.ALERT, timestamp=100.0)
    assert dispatched is False
    assert len(backend.play_history) == 0


def test_alarm_dispatches_with_volume_cap_and_frequency() -> None:
    """Verifies that DROWSY dispatches the configured frequency with volume cap."""
    backend = MockAudioBackend()
    mgr = AlarmManager(
        backend=backend,
        volume_cap=0.65,
        drowsy_frequency_hz=800,
    )
    dispatched = mgr.update(SystemState.DROWSY, timestamp=100.0)
    assert dispatched is True
    assert len(backend.play_history) == 1
    _, freq, _dur, vol = backend.play_history[0]
    assert freq == 800
    assert vol == pytest.approx(0.65, abs=1e-4)


def test_alarm_cooldown_suppression() -> None:
    """Verifies that rapid alarm requests within cooldown period (5.0s) are suppressed."""
    backend = MockAudioBackend()
    mgr = AlarmManager(backend=backend, alarm_cooldown_sec=5.0)

    # First alarm at t=100.0 -> Dispatched
    assert mgr.update(SystemState.DROWSY, timestamp=100.0) is True
    assert len(backend.play_history) == 1

    # Second alarm at t=103.0 (< 5s cooldown) -> Suppressed
    assert mgr.update(SystemState.DROWSY, timestamp=103.0) is False
    assert len(backend.play_history) == 1

    # Third alarm at t=105.5 (> 5s cooldown) -> Dispatched
    assert mgr.update(SystemState.DROWSY, timestamp=105.5) is True
    assert len(backend.play_history) == 2


def test_alarm_no_overlap_during_playback() -> None:
    """Verifies that an alarm does not re-trigger while the current pattern is still sounding."""
    backend = MockAudioBackend()
    # 4 beeps * 0.3s + 3 gaps * 0.2s = 1.8s duration
    mgr = AlarmManager(
        backend=backend,
        alarm_cooldown_sec=1.0,  # Cooldown shorter than pattern duration
        beep_count=4,
        beep_duration_sec=0.30,
        beep_gap_sec=0.20,
    )

    # Trigger pattern at t=100.0 (plays until t=101.8)
    assert mgr.update(SystemState.DROWSY, timestamp=100.0) is True
    assert len(backend.play_history) == 1

    # At t=101.2, cooldown (1.0s) has passed, but pattern is STILL sounding -> Suppressed
    assert mgr.update(SystemState.DROWSY, timestamp=101.2) is False
    assert len(backend.play_history) == 1

    # At t=102.0, pattern finished (at 101.8) and cooldown passed -> Dispatched
    assert mgr.update(SystemState.DROWSY, timestamp=102.0) is True
    assert len(backend.play_history) == 2


def test_alarm_repeats_while_condition_active() -> None:
    """Verifies that the multi-beep alarm repeats as long as the drowsiness condition persists."""
    backend = MockAudioBackend()
    mgr = AlarmManager(
        backend=backend,
        alarm_cooldown_sec=3.0,
        beep_count=3,
        beep_duration_sec=0.30,
        beep_gap_sec=0.20,
    )

    t = 100.0
    # First burst
    assert mgr.update(SystemState.DROWSY, timestamp=t) is True

    # Intermediate ticks while active: suppressed
    assert mgr.update(SystemState.DROWSY, timestamp=t + 1.0) is False
    assert mgr.update(SystemState.DROWSY, timestamp=t + 2.0) is False

    # Second burst after cooldown
    assert mgr.update(SystemState.DROWSY, timestamp=t + 3.1) is True

    # Third burst after another cycle
    assert mgr.update(SystemState.DROWSY, timestamp=t + 6.2) is True
    assert len(backend.play_history) == 3


def test_alarm_stops_immediately_when_alert() -> None:
    """Verifies that transitioning back to ALERT immediately halts active alarm sound."""
    backend = MockAudioBackend()
    mgr = AlarmManager(backend=backend)

    # Trigger alarm
    assert mgr.update(SystemState.DROWSY, timestamp=100.0) is True
    assert backend.is_playing() is True

    # Driver recovers to ALERT mid-pattern
    dispatched = mgr.update(SystemState.ALERT, timestamp=100.5)
    assert dispatched is False
    assert backend.stopped_count >= 1
    assert backend.is_playing() is False


def test_alarm_configurable_constants() -> None:
    """Verifies that module-level constants and parameters configure beep pattern correctly."""
    assert ALARM_BEEP_COUNT >= 3
    assert ALARM_BEEP_DURATION_SEC > 0.0
    assert ALARM_BEEP_GAP_SEC > 0.0

    backend = MockAudioBackend()
    mgr = AlarmManager(
        backend=backend,
        beep_count=5,
        beep_duration_sec=0.25,
        beep_gap_sec=0.15,
    )
    assert mgr.beep_count == 5
    assert mgr.beep_duration_sec == 0.25
    assert mgr.beep_gap_sec == 0.15

    mgr.update(SystemState.DROWSY, timestamp=50.0)
    assert len(backend.pattern_history) == 1
    p = backend.pattern_history[0]
    assert p["beep_count"] == 5
    assert p["duration_sec"] == 0.25
    assert p["gap_sec"] == 0.15


def test_alarm_mute_toggle() -> None:
    """Verifies that muting silences alarms completely."""
    backend = MockAudioBackend()
    mgr = AlarmManager(backend=backend)

    mgr.toggle_mute()
    assert mgr.muted is True
    assert mgr.update(SystemState.DROWSY, timestamp=100.0) is False
    assert len(backend.play_history) == 0

    mgr.toggle_mute()
    assert mgr.muted is False
    assert mgr.update(SystemState.DROWSY, timestamp=100.0) is True
    assert len(backend.play_history) == 1


def test_alarm_max_continuous_safety_pause() -> None:
    """Verifies that continuous sounding past max_continuous_alarm_sec triggers pause."""
    backend = MockAudioBackend()
    mgr = AlarmManager(
        backend=backend,
        alarm_cooldown_sec=2.0,
        max_continuous_alarm_sec=5.0,
        beep_count=3,
        beep_duration_sec=0.20,
        beep_gap_sec=0.10,
    )

    t = 100.0
    # Start alarm
    assert mgr.update(SystemState.DROWSY, timestamp=t) is True

    # Advance time within continuous limit
    t += 2.5
    assert mgr.update(SystemState.DROWSY, timestamp=t) is True

    # Advance time past 5.0s limit (continuous from 100.0 to 105.5 = 5.5s)
    t = 105.5
    # Should trigger safety silence pause
    assert mgr.update(SystemState.DROWSY, timestamp=t) is False

    # During safety pause (5.0s silence)
    t = 108.0
    assert mgr.update(SystemState.DROWSY, timestamp=t) is False

    # After safety pause (105.5 + 5.0 = 110.5)
    t = 111.0
    assert mgr.update(SystemState.DROWSY, timestamp=t) is True
