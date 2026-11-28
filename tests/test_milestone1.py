import pytest

from eis.acquisition import MeasurementError, run_measurement
from eis.impedance import calculate_impedance
from eis.models import EISPoint, parse_message
from eis.sources import SimulatedESP32


def test_impedance_matches_hand_calculation():
    # Example from the tutorial: V = 0.25-0.05j, I = 0.10+0.01j
    p = EISPoint(type="eis_point", measurement_id="M001", frequency_hz=1000,
                 v_real=0.25, v_imag=-0.05, i_real=0.10, i_imag=0.01)
    z = calculate_impedance(p)
    assert z.z_real == pytest.approx(2.426, abs=1e-3)
    assert z.z_imag == pytest.approx(-0.743, abs=1e-3)
    assert z.magnitude == pytest.approx(2.537, abs=1e-3)


def test_zero_current_is_rejected():
    p = EISPoint(type="eis_point", measurement_id="M001", frequency_hz=10,
                 v_real=0.1, v_imag=0, i_real=0, i_imag=0)
    with pytest.raises(ValueError):
        calculate_impedance(p)


@pytest.mark.parametrize("line", ["not json", '{"type":"eis_point"}', '{"type":"nope"}', ""])
def test_bad_lines_raise_valueerror(line):
    with pytest.raises(ValueError):
        parse_message(line)


def test_full_simulated_measurement():
    with SimulatedESP32(delay_s=0, noise=0, seed=1) as esp:
        got = []
        result = run_measurement(esp, timeout_s=5, on_point=got.append)
    assert len(result.points) == 5 == len(got)
    assert [p.frequency_hz for p in result.points] == [1000, 500, 100, 10, 1]
    # noise=0 -> 1 Hz point is ~ Rs + Rct = 0.105 ohm, imag small
    assert result.points[-1].z_real == pytest.approx(0.105, abs=2e-3)
    assert all(p.z_imag < 0 for p in result.points)  # capacitive
    assert result.battery_voltage_v == 3.7


def test_garbage_line_is_skipped_not_fatal():
    with SimulatedESP32(delay_s=0, inject_bad_line=True) as esp:
        result = run_measurement(esp, timeout_s=5)
    assert len(result.points) == 5
    assert result.skipped_lines == 1


def test_timeout_when_no_eis_done():
    class Silent:
        def write_line(self, t): pass
        def read_line(self): return None

    with pytest.raises(MeasurementError):
        run_measurement(Silent(), timeout_s=0.2)


def test_real_serial_source_code_path_with_loopback():
    # 'loop://' echoes whatever we write -> exercises RealSerialSource without hardware.
    from eis.sources import RealSerialSource
    with RealSerialSource("loop://", timeout=0.1) as src:
        src.write_line('{"type":"status","message":"hi"}')
        assert src.read_line() == '{"type":"status","message":"hi"}'
        assert src.read_line() is None  # timeout -> None


# ---------- Step 1 additions: Stop / cancel ----------

def test_stop_cancels_measurement_and_keeps_partial_points():
    from eis.acquisition import MeasurementCancelled

    got = []
    with SimulatedESP32(delay_s=0, noise=0) as esp:
        with pytest.raises(MeasurementCancelled) as info:
            run_measurement(esp, timeout_s=5, on_point=got.append,
                            should_stop=lambda: len(got) >= 2)
        assert len(info.value.partial.points) == 2      # points so far are not lost
        assert isinstance(info.value, MeasurementError)  # old handlers still catch it
        # device was told to stop: nothing but the "stopped" status is left
        assert '"stopped"' in esp.read_line()
        assert esp.read_line() is None


def test_new_measurement_after_stop_is_clean():
    from eis.acquisition import MeasurementCancelled

    got = []
    with SimulatedESP32(delay_s=0, noise=0) as esp:
        with pytest.raises(MeasurementCancelled):
            run_measurement(esp, timeout_s=5, on_point=got.append,
                            should_stop=lambda: len(got) >= 2)
        result = run_measurement(esp, timeout_s=5)   # start again on the same connection
    assert result.measurement_id == "M002"
    assert len(result.points) == 5                   # no leftovers from M001
    assert result.skipped_lines == 0


def test_leftover_points_of_old_sweep_are_dropped():
    # A device that ignores STOP_EIS keeps old points in the buffer; they must not
    # be mixed into the next measurement.
    with SimulatedESP32(delay_s=0, noise=0) as esp:
        esp.write_line("START_EIS")                  # sweep M001 nobody reads
        result = run_measurement(esp, timeout_s=5)
    assert result.measurement_id == "M002"
    assert len(result.points) == 5
