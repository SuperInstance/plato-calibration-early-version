"""Tests for the plato_calibration package.

Covers the measurement triangle, calibration/snap/recalibrate and the
calibration security monitor.
"""
import time

import pytest

from plato_calibration import (
    CalibrationPoint,
    CalibrationSecurity,
    MeasurementTriangle,
    calibrate,
    recalibrate,
    snap,
)

# (t, w, extra) triples; the third element is ignored by calibrate()
ALIGNED = [(3.0, 6.0, 0.0), (2.0, 4.0, 0.0), (1.0, 2.0, 0.0)]
MISALIGNED = [(1.0, 1.0, 0.0), (5.0, 5.0, 0.0), (2.0, 2.0, 0.0)]


def test_package_exposes_the_public_api():
    import plato_calibration

    for name in ("calibrate", "recalibrate", "snap", "CalibrationPoint",
                 "MeasurementTriangle", "CalibrationSecurity"):
        assert name in plato_calibration.__all__
        assert hasattr(plato_calibration, name)


def test_calibration_point_defaults():
    point = CalibrationPoint()

    assert point.t == 0.0
    assert point.w == 0.0
    assert point.label == ""
    assert point.residual == 0.0


def test_calibration_point_stores_its_values():
    point = CalibrationPoint(t=1.5, w=2.5, label="snap", residual=0.01)

    assert (point.t, point.w, point.label, point.residual) == (1.5, 2.5, "snap", 0.01)


def test_measurement_triangle_residual_is_zero_when_aligned():
    assert MeasurementTriangle(1.0, 2.0, 3.0).residual() == pytest.approx(0.0)


def test_measurement_triangle_residual_of_a_degenerate_triangle_is_zero():
    assert MeasurementTriangle(0.0, 0.0, 0.0).residual() == 0.0


def test_measurement_triangle_residual_grows_with_misalignment():
    assert MeasurementTriangle(1.0, 1.0, 1.0).residual() == pytest.approx(1.0)


def test_calibrate_returns_none_without_enough_measurements():
    assert calibrate([]) is None
    assert calibrate([(1.0, 1.0, 0.0)]) is None
    assert calibrate([(1.0, 1.0, 0.0), (2.0, 2.0, 0.0)]) is None


def test_calibrate_snaps_on_an_aligned_triangle():
    point = calibrate(ALIGNED)

    assert point is not None
    assert point.t == pytest.approx(1.0)
    assert point.w == pytest.approx(4.0)
    assert point.residual == pytest.approx(0.0)


def test_calibrate_returns_none_on_a_misaligned_triangle():
    assert calibrate(MISALIGNED) is None


def test_calibrate_respects_the_snap_threshold():
    # ALIGNED has a combined residual of 0, MISALIGNED of 1.2
    assert calibrate(MISALIGNED, snap_threshold=2.0) is not None


def test_recalibrate_without_a_calibration_returns_none():
    assert recalibrate(None, (1.0, 2.0)) is None


def test_recalibrate_keeps_the_calibration_when_there_is_no_drift():
    calibration = CalibrationPoint(t=1.0, w=4.0, residual=0.0)

    assert recalibrate(calibration, (1.0, 4.0)) is calibration


def test_recalibrate_drops_the_calibration_when_it_drifts():
    calibration = CalibrationPoint(t=1.0, w=4.0, residual=0.0)

    assert recalibrate(calibration, (100.0, 4.0)) is None
    assert recalibrate(calibration, (1.0, 100.0)) is None


def test_snap_without_a_calibration_is_a_no_op():
    result = snap(None, 0.5, 2.0, 10.0)

    assert result == {"calibrated_time": 0.5, "snap_offset": 0, "residual": 0}


def test_snap_offsets_the_target_time_by_the_calibration():
    calibration = CalibrationPoint(t=1.0, w=4.0, residual=0.02)

    result = snap(calibration, 0.5, 2.0, 10.0)

    assert result["calibrated_time"] == pytest.approx(10.5)
    assert result["snap_offset"] == pytest.approx(0.5)
    assert result["residual"] == pytest.approx(0.02)


def test_security_observe_records_history_and_status():
    security = CalibrationSecurity()

    assert security.observe("agent-1", 0.1) == "normal"
    assert security.observe("agent-1", 0.5) == "investigate"
    assert security.observe("agent-1", 0.9) == "alarm"

    record = security.agents["agent-1"]
    assert len(record["history"]) == 3
    assert record["status"] == "alarm"
    assert len(security.alerts) == 1
    assert len(security.alarms) == 1


def test_security_alerts_and_alarms_are_recorded_separately():
    security = CalibrationSecurity()

    security.observe("agent-1", 0.5)
    assert security.alerts[0]["agent"] == "agent-1"
    assert security.alerts[0]["residual"] == pytest.approx(0.5)
    assert security.alarms == []

    security.observe("agent-2", 0.95)
    assert security.alarms[0]["agent"] == "agent-2"


def test_security_check_missing_for_an_unknown_agent():
    security = CalibrationSecurity()

    assert security.check_missing("nobody", 10.0) == "unknown"


def test_security_check_missing_returns_present_for_a_recent_agent():
    security = CalibrationSecurity()
    security.observe("agent-1", 0.1)

    assert security.check_missing("agent-1", 100.0) == "present"
    assert security.alarms == []


def test_security_check_missing_reports_a_glitch_when_the_agent_is_late():
    security = CalibrationSecurity()
    security.observe("agent-1", 0.1)
    security.agents["agent-1"]["last_seen"] = time.time() - 500.0

    assert security.check_missing("agent-1", 10.0) == "glitch"
    assert security.alarms[-1]["type"] == "missing"
    assert security.alarms[-1]["elapsed"] > 400.0


def test_security_detect_glitch_needs_two_recent_alarms():
    security = CalibrationSecurity()

    assert security.detect_glitch() == {"glitch": False}

    security.observe("agent-1", 0.9)
    assert security.detect_glitch() == {"glitch": False}

    security.observe("agent-2", 0.95)
    result = security.detect_glitch()

    assert result["glitch"] is True
    assert set(result["agents"]) == {"agent-1", "agent-2"}
    assert security.glitch_count == 1


def test_security_detect_glitch_ignores_old_alarms():
    security = CalibrationSecurity()
    security.observe("agent-1", 0.9)
    security.observe("agent-2", 0.95)
    for alarm in security.alarms:
        alarm["time"] = time.time() - 120.0

    assert security.detect_glitch() == {"glitch": False}
    assert security.glitch_count == 0