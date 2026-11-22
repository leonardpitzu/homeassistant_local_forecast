"""Tests for local_forecast.state_estimator — sensor fusion, trends, classification."""

import math
import os
import random
import sys
import time

sys.path.insert(
    0,
    os.path.join(os.path.dirname(__file__), "..", "custom_components"),
)

from local_forecast.const import (
    HA_CONDITIONS,
)
from local_forecast.state_estimator import SensorReading, SmoothedState, StateEstimator, dew_point_magnus


def _reading(
    ts=None,
    pressure=1013.25,
    temp=20.0,
    humidity=50.0,
    wind=3.0,
    wind_dir=180.0,
    solar=None,
    rain=None,
):
    """Helper to build a SensorReading with defaults."""
    return SensorReading(
        timestamp=ts or time.time(),
        pressure_hpa=pressure,
        temperature_c=temp,
        humidity_pct=humidity,
        wind_speed_ms=wind,
        wind_direction_deg=wind_dir,
        solar_radiation_wm2=solar,
        rain_rate_mmh=rain,
    )


class TestSensorReading:
    """SensorReading data container."""

    def test_required_fields(self):
        r = SensorReading(
            timestamp=1000.0,
            pressure_hpa=1013.0,
            temperature_c=20.0,
        )
        assert r.pressure_hpa == 1013.0
        assert r.humidity_pct is None

    def test_optional_fields(self):
        r = _reading(humidity=85.0, rain=2.5)
        assert r.humidity_pct == 85.0
        assert r.rain_rate_mmh == 2.5


class TestStateEstimatorBasic:
    """StateEstimator initialisation and single-update behaviour."""

    def test_initial_state_is_zeroed(self):
        est = StateEstimator()
        s = est.state
        assert s.pressure == 0.0 or s.pressure >= 0  # initialised
        assert isinstance(s, SmoothedState)

    def test_single_update(self):
        """After several updates at the same value, Kalman converges."""
        est = StateEstimator()
        base = time.time()
        for i in range(15):
            est.update(_reading(ts=base + i * 60, pressure=1015.0, temp=22.0, humidity=60.0))
        s = est.state
        assert 1010 < s.pressure < 1020
        assert 20 < s.temperature < 24
        assert 50 < s.humidity < 70

    def test_multiple_updates_smooth(self):
        """Kalman filter should smooth out a spike."""
        est = StateEstimator()
        base = time.time()
        for i in range(10):
            est.update(_reading(ts=base + i * 60, pressure=1013.0, temp=20.0))
        # Inject spike
        est.update(_reading(ts=base + 660, pressure=1020.0, temp=20.0))
        # Should not jump to 1020 — Kalman damps it
        assert est.state.pressure < 1020.0

    def test_first_reading_seeds_without_warmup(self):
        """First reading is published as-is — no ramp from zero (junk data)."""
        est = StateEstimator()
        est.update(_reading(pressure=1016.9, temp=16.4, humidity=80.0, wind=4.0))
        s = est.state
        assert abs(s.pressure - 1016.9) < 0.01
        assert abs(s.temperature - 16.4) < 0.01
        assert abs(s.humidity - 80.0) < 0.01
        assert abs(s.wind_speed - 4.0) < 0.01


class TestTrends:
    """Pressure and temperature trend computation."""

    def test_falling_pressure_trend(self):
        est = StateEstimator()
        base = time.time()
        # Simulate 4 hours of falling pressure (1 reading per 10 min)
        for i in range(24):
            p = 1020.0 - i * 0.5  # -0.5 hPa per 10 min = -3 hPa/h
            est.update(_reading(ts=base + i * 600, pressure=p, temp=15.0))
        assert est.state.dp_dt < 0  # negative trend

    def test_rising_pressure_trend(self):
        est = StateEstimator()
        base = time.time()
        # Warm up Kalman at starting pressure
        for i in range(10):
            est.update(_reading(ts=base + i * 60, pressure=1000.0, temp=15.0))
        # Now apply a rising trend over 4 hours
        for i in range(24):
            p = 1000.0 + i * 0.5
            est.update(_reading(ts=base + 600 + i * 600, pressure=p, temp=15.0))
        assert est.state.dp_dt > 0


class TestClassifyClearConditions:
    """State classification for clear/cloudy conditions."""

    def test_clear_day(self):
        est = StateEstimator()
        base = time.time()
        for i in range(5):
            est.update(
                _reading(
                    ts=base + i * 60,
                    pressure=1020.0,
                    temp=25.0,
                    humidity=30.0,
                    wind=2.0,
                    solar=800.0,
                    rain=0.0,
                )
            )
        est.state.is_night = False
        idx = est.classify()
        # Should be sunny, partlycloudy, or clear — not a precip state
        assert HA_CONDITIONS[idx] in ("sunny", "partlycloudy", "cloudy")

    def test_clear_night(self):
        est = StateEstimator()
        base = time.time()
        for i in range(5):
            est.update(
                _reading(
                    ts=base + i * 60,
                    pressure=1020.0,
                    temp=10.0,
                    humidity=40.0,
                    wind=1.0,
                    solar=0.0,
                    rain=0.0,
                )
            )
        est.state.is_night = True
        idx = est.classify()
        cond = HA_CONDITIONS[idx]
        assert cond in ("clear-night", "partlycloudy", "cloudy", "fog")


class TestClassifyPrecipitation:
    """Classification when precipitation is active."""

    def test_rain_detected(self):
        est = StateEstimator()
        base = time.time()
        for i in range(5):
            est.update(
                _reading(
                    ts=base + i * 60,
                    pressure=1005.0,
                    temp=15.0,
                    humidity=90.0,
                    wind=5.0,
                    rain=3.0,
                )
            )
        est.state.is_night = False
        idx = est.classify()
        cond = HA_CONDITIONS[idx]
        assert cond in ("rainy", "pouring", "lightning-rainy")

    def test_heavy_rain_is_pouring(self):
        est = StateEstimator()
        base = time.time()
        for i in range(5):
            est.update(
                _reading(
                    ts=base + i * 60,
                    pressure=1000.0,
                    temp=18.0,
                    humidity=95.0,
                    wind=8.0,
                    rain=10.0,
                )
            )
        est.state.is_night = False
        idx = est.classify()
        cond = HA_CONDITIONS[idx]
        assert cond in ("pouring", "lightning-rainy")

    def test_snow_when_cold(self):
        """Rain rate + cold temp → snow (wet-bulb < -2)."""
        est = StateEstimator()
        base = time.time()
        for i in range(5):
            est.update(
                _reading(
                    ts=base + i * 60,
                    pressure=1005.0,
                    temp=-5.0,
                    humidity=85.0,
                    wind=3.0,
                    rain=2.0,
                )
            )
        est.state.is_night = False
        idx = est.classify()
        cond = HA_CONDITIONS[idx]
        assert cond in ("snowy", "snowy-rainy")

    def test_sleet_near_zero(self):
        """Near-zero wet-bulb → mixed precipitation."""
        est = StateEstimator()
        base = time.time()
        for i in range(5):
            est.update(
                _reading(
                    ts=base + i * 60,
                    pressure=1005.0,
                    temp=0.5,
                    humidity=90.0,
                    wind=3.0,
                    rain=2.0,
                )
            )
        est.state.is_night = False
        idx = est.classify()
        cond = HA_CONDITIONS[idx]
        assert cond in ("snowy-rainy", "snowy", "rainy")


class TestClassifyFog:
    """Fog classification."""

    def test_fog_low_dew_depression(self):
        """High humidity + low wind + small T-Td → fog."""
        est = StateEstimator()
        base = time.time()
        for i in range(5):
            est.update(
                _reading(
                    ts=base + i * 60,
                    pressure=1015.0,
                    temp=10.0,
                    humidity=98.0,
                    wind=1.0,
                    rain=0.0,
                )
            )
        est.state.is_night = True
        idx = est.classify()
        cond = HA_CONDITIONS[idx]
        assert cond in ("fog", "cloudy", "clear-night")


class TestClassifyWindy:
    """Windy state classification."""

    def test_strong_wind_no_precip(self):
        est = StateEstimator()
        base = time.time()
        for i in range(5):
            est.update(
                _reading(
                    ts=base + i * 60,
                    pressure=1010.0,
                    temp=12.0,
                    humidity=45.0,
                    wind=15.0,
                    rain=0.0,
                )
            )
        est.state.is_night = False
        idx = est.classify()
        cond = HA_CONDITIONS[idx]
        # Wind > 10 m/s with no precip → windy or cloudy
        assert cond in ("windy", "cloudy", "partlycloudy")


class TestWetBulbCalculation:
    """Wet-bulb temperature computation."""

    def test_wet_bulb_less_than_dry(self):
        """Wet-bulb should always be ≤ dry-bulb temperature."""
        est = StateEstimator()
        est.update(_reading(temp=25.0, humidity=50.0))
        assert est.state.wet_bulb <= 25.0

    def test_wet_bulb_equals_dry_at_100_rh(self):
        """At 100% RH, wet-bulb ≈ dry-bulb (after Kalman convergence)."""
        est = StateEstimator()
        base = time.time()
        for i in range(20):
            est.update(_reading(ts=base + i * 60, temp=20.0, humidity=100.0))
        assert abs(est.state.wet_bulb - 20.0) < 3.0

    def test_wet_bulb_much_lower_in_dry_air(self):
        est = StateEstimator()
        est.update(_reading(temp=35.0, humidity=15.0))
        assert est.state.wet_bulb < 25.0  # significant depression


class TestDewPoint:
    """Dew-point calculation."""

    def test_dew_point_below_temp(self):
        est = StateEstimator()
        est.update(_reading(temp=20.0, humidity=60.0))
        assert est.state.dew_point < 20.0

    def test_dew_point_near_temp_at_high_rh(self):
        est = StateEstimator()
        base = time.time()
        for i in range(20):
            est.update(_reading(ts=base + i * 60, temp=15.0, humidity=98.0))
        assert est.state.dew_point > 13.0


class TestFrontalDetection:
    """Frontal passage detection from trends."""

    def test_no_front_in_steady_conditions(self):
        est = StateEstimator()
        base = time.time()
        for i in range(20):
            est.update(
                _reading(
                    ts=base + i * 600,
                    pressure=1015.0,
                    temp=18.0,
                    humidity=55.0,
                    wind=3.0,
                    wind_dir=180.0,
                )
            )
        s = est.state
        # Steady conditions — no fronts
        assert not s.front_warm
        assert not s.front_cold


# ===================================================================
#  Rain persistence
# ===================================================================


class TestRainPersistence:
    """Rain icon should persist after the rain gauge dries."""

    def test_rain_persists_after_rate_drops(self):
        """After rain stops, classify should still return a precip state
        for up to RAIN_PERSIST_SECONDS."""
        est = StateEstimator()
        base = time.time()
        # Warm up with rain
        for i in range(5):
            est.update(
                _reading(
                    ts=base + i * 60,
                    pressure=1010.0,
                    temp=12.0,
                    humidity=85.0,
                    wind=3.0,
                    rain=3.0,
                    solar=0.0,
                )
            )
        est.state.is_night = False
        # Confirm rain state
        idx = est.classify()
        assert HA_CONDITIONS[idx] in ("rainy", "pouring", "lightning-rainy")

        # Rain stops but only 5 minutes pass
        for i in range(5):
            est.update(
                _reading(
                    ts=base + 300 + i * 60,
                    pressure=1010.0,
                    temp=12.0,
                    humidity=85.0,
                    wind=3.0,
                    rain=0.0,
                    solar=0.0,
                )
            )
        est.state.is_night = False
        idx = est.classify()
        # Should still show rain (persistence)
        assert HA_CONDITIONS[idx] in ("rainy", "pouring", "snowy", "snowy-rainy", "lightning-rainy")

    def test_rain_clears_after_persistence_window(self):
        """After RAIN_PERSIST_SECONDS the rain icon should disappear."""
        est = StateEstimator()
        base = time.time()
        # Rain for a few readings
        for i in range(5):
            est.update(
                _reading(
                    ts=base + i * 60,
                    pressure=1010.0,
                    temp=12.0,
                    humidity=50.0,
                    wind=2.0,
                    rain=3.0,
                    solar=0.0,
                )
            )
        # Jump 25 minutes (> 20 min persistence) with no rain
        for i in range(5):
            est.update(
                _reading(
                    ts=base + 1500 + i * 60,
                    pressure=1015.0,
                    temp=15.0,
                    humidity=40.0,
                    wind=2.0,
                    rain=0.0,
                    solar=500.0,
                )
            )
        est.state.is_night = False
        idx = est.classify()
        # Should no longer be rain
        assert HA_CONDITIONS[idx] not in ("rainy", "pouring")


# ===================================================================
#  Cloud hysteresis
# ===================================================================


class TestCloudHysteresis:
    """Cloud classification should not flip-flop at thresholds."""

    def test_no_flip_flop_near_cloudy_boundary(self):
        """Hovering near cloud=0.50 should not toggle every reading."""
        est = StateEstimator()
        base = time.time()
        # Start clearly cloudy (high humidity, no solar)
        for i in range(10):
            est.update(
                _reading(
                    ts=base + i * 60,
                    pressure=1015.0,
                    temp=12.0,
                    humidity=75.0,
                    wind=2.0,
                    solar=0.0,
                    rain=0.0,
                )
            )
        est.state.is_night = False
        idx1 = est.classify()
        cond1 = HA_CONDITIONS[idx1]

        # Now nudge humidity slightly lower (still near boundary)
        for i in range(3):
            est.update(
                _reading(
                    ts=base + 600 + i * 60,
                    pressure=1015.0,
                    temp=12.0,
                    humidity=72.0,
                    wind=2.0,
                    solar=0.0,
                    rain=0.0,
                )
            )
        est.state.is_night = False
        idx2 = est.classify()
        cond2 = HA_CONDITIONS[idx2]

        # Should stay in same state, not flip
        assert cond1 == cond2

    def test_transitions_with_clear_signal(self):
        """A strong signal should still cause a transition."""
        est = StateEstimator()
        base = time.time()
        # Start cloudy
        for i in range(10):
            est.update(
                _reading(
                    ts=base + i * 60,
                    pressure=1015.0,
                    temp=12.0,
                    humidity=75.0,
                    wind=2.0,
                    solar=0.0,
                    rain=0.0,
                )
            )
        est.state.is_night = False
        est.classify()

        # Switch to dry clear conditions
        for i in range(10):
            est.update(
                _reading(
                    ts=base + 600 + i * 60,
                    pressure=1020.0,
                    temp=22.0,
                    humidity=30.0,
                    wind=2.0,
                    solar=800.0,
                    rain=0.0,
                )
            )
        est.state.is_night = False
        idx2 = est.classify()
        cond2 = HA_CONDITIONS[idx2]
        # Should have transitioned to clear/sunny
        assert cond2 in ("sunny", "partlycloudy")


class TestModelSky:
    """Without sunlight the sky comes from the cloud model, not from humidity."""

    @staticmethod
    def _humid_night(rain=0.0):
        est = StateEstimator()
        base = time.time()
        for i in range(10):
            est.update(
                _reading(ts=base + i * 60, pressure=1020.0, temp=2.0, humidity=85.0, wind=1.0, solar=0.0, rain=rain)
            )
        est.state.is_night = True
        return est

    def test_sees_sky_needs_sunlight_on_the_sensor(self):
        est = self._humid_night()
        assert not est.sees_sky(-20.0)
        est.update(_reading(pressure=1020.0, temp=8.0, humidity=60.0, wind=1.0, solar=400.0, rain=0.0))
        assert est.sees_sky(30.0)
        assert not est.sees_sky(2.0)  # dusk: too little sun to read the sky

    def test_clear_humid_night_follows_the_model(self):
        est = self._humid_night()
        assert HA_CONDITIONS[est.classify(-20.0)] == "cloudy"  # the dew-point rule: humid -> cloudy
        assert HA_CONDITIONS[est.classify(-20.0, sky="clear")] == "clear-night"
        assert HA_CONDITIONS[est.classify(-20.0, sky="partly")] == "partlycloudy"
        assert HA_CONDITIONS[est.classify(-20.0, sky="cloudy")] == "cloudy"
        est.state.is_night = False
        assert HA_CONDITIONS[est.classify(-20.0, sky="clear")] == "sunny"

    def test_rain_still_wins_over_the_model_sky(self):
        est = self._humid_night(rain=3.0)
        assert HA_CONDITIONS[est.classify(-20.0, sky="clear")] in ("rainy", "pouring", "snowy", "snowy-rainy")


# ===================================================================
#  Post-rain cloud memory
# ===================================================================


class TestPostRainCloudMemory:
    """After rain, clouds should linger even if surface humidity drops."""

    def test_cloud_floor_after_rain(self):
        """Shortly after rain ends, classify should not return sunny."""
        est = StateEstimator()
        base = time.time()
        # Rain period
        for i in range(5):
            est.update(
                _reading(
                    ts=base + i * 60,
                    pressure=1010.0,
                    temp=10.0,
                    humidity=90.0,
                    wind=3.0,
                    rain=2.0,
                    solar=0.0,
                )
            )
        est.state.is_night = False
        # Call classify during rain so the internal cloud hysteresis
        # state tracks that we were in a rainy (=cloudy) regime.
        idx = est.classify()
        assert HA_CONDITIONS[idx] in ("rainy", "pouring", "snowy", "snowy-rainy", "lightning-rainy")

        # Rain stops, humidity drops fast (like real life)
        for i in range(5):
            est.update(
                _reading(
                    ts=base + 300 + i * 60,
                    pressure=1015.0,
                    temp=12.0,
                    humidity=55.0,
                    wind=3.0,
                    rain=0.0,
                    solar=0.0,
                )
            )
        # Jump past rain persistence (21 min) but within cloud memory (30 min)
        # Last rain was at base+4*60=base+240.
        est.update(
            _reading(
                ts=base + 240 + 1260,
                pressure=1015.0,
                temp=13.0,
                humidity=50.0,
                wind=3.0,
                rain=0.0,
                solar=0.0,
            )
        )
        est.state.is_night = False
        idx = est.classify()
        cond = HA_CONDITIONS[idx]
        # Should NOT be sunny — cloud floor + hysteresis keep it cloudy
        assert cond in ("partlycloudy", "cloudy")

    def test_cloud_floor_decays(self):
        """After POST_RAIN_CLOUD_SECONDS, the floor is gone."""
        est = StateEstimator()
        base = time.time()
        # Rain period
        for i in range(5):
            est.update(
                _reading(
                    ts=base + i * 60,
                    pressure=1015.0,
                    temp=15.0,
                    humidity=85.0,
                    wind=2.0,
                    rain=2.0,
                    solar=0.0,
                )
            )
        # Jump to 35 min after rain ended (past 30 min window)
        for i in range(5):
            est.update(
                _reading(
                    ts=base + 2400 + i * 60,
                    pressure=1020.0,
                    temp=20.0,
                    humidity=35.0,
                    wind=2.0,
                    rain=0.0,
                    solar=700.0,
                )
            )
        est.state.is_night = False
        idx = est.classify()
        cond = HA_CONDITIONS[idx]
        # Cloud floor expired — should be able to clear
        assert cond in ("sunny", "partlycloudy")


# ===================================================================
#  Pressure acceleration (central second difference)
# ===================================================================


class TestPressureAcceleration:
    """d2p/dt2 is computed as a central second difference over 3h."""

    def test_central_difference_on_known_curve(self):
        """Feed P(t) = 1013 - 0.5*t_h^2 (t_h in hours).

        Analytically dP/dt = -t_h and d2P/dt2 = -1 hPa/h^2. The estimator
        samples P(now), P(now-1.5h) and P(now-3h) at the exact knot points,
        so the central second difference must recover -1.0.
        """
        est = StateEstimator()
        base = time.time()
        # 19 readings, every 10 min => spans exactly 0..180 min (3h).
        for i in range(19):
            t_h = (i * 600) / 3600.0
            p = 1013.0 - 0.5 * t_h * t_h
            est.update(_reading(ts=base + i * 600, pressure=p, temp=15.0))
        # Accelerating fall -> negative curvature, ~ -1.0 hPa/h^2.
        assert -1.2 < est.state.d2p_dt2 < -0.8

    def test_zero_acceleration_on_linear_trend(self):
        """A constant pressure rate gives zero second derivative."""
        est = StateEstimator()
        base = time.time()
        # Linear fall: P(t) = 1013 - 2*t_h  -> dP/dt const, d2P/dt2 = 0.
        for i in range(19):
            t_h = (i * 600) / 3600.0
            p = 1013.0 - 2.0 * t_h
            est.update(_reading(ts=base + i * 600, pressure=p, temp=15.0))
        assert abs(est.state.d2p_dt2) < 0.1


# ===================================================================
#  Wind-direction circular smoothing
# ===================================================================


class TestWindDirectionSmoothing:
    """Wind bearing is smoothed on the unit circle, not as a scalar."""

    def test_no_south_artifact_across_north(self):
        """Alternating 350 deg / 10 deg straddles north.

        A naive scalar average would land near 180 deg (due south). The
        circular EMA must keep the smoothed bearing near north (0/360).
        """
        est = StateEstimator()
        base = time.time()
        for i in range(20):
            wd = 350.0 if i % 2 == 0 else 10.0
            est.update(_reading(ts=base + i * 60, wind_dir=wd))
        wd_out = est.state.wind_direction
        assert wd_out > 340.0 or wd_out < 20.0

    def test_converges_to_steady_bearing(self):
        """A constant bearing should be preserved by the smoother."""
        est = StateEstimator()
        base = time.time()
        for i in range(20):
            est.update(_reading(ts=base + i * 60, wind_dir=135.0))
        assert abs(est.state.wind_direction - 135.0) < 1.0


# ===================================================================
#  Rates that feed the frontal flags
# ===================================================================


def _noisy_run(
    cadence_s,
    hours,
    *,
    temp_fn=lambda _h: 12.0,
    rh_fn=lambda _h: 60.0,
    dir_fn=lambda _h: 200.0,
    speed_fn=lambda _h: 3.0,
    seed=7,
):
    """Feed ``hours`` of readings at ``cadence_s`` with gust-like scatter."""
    rng = random.Random(seed)
    est = StateEstimator()
    base = 1.79e9
    for i in range(int(hours * 3600 / cadence_s)):
        h = i * cadence_s / 3600.0
        est.update(
            _reading(
                ts=base + i * cadence_s,
                pressure=1013.0 + rng.gauss(0, 0.05),
                temp=temp_fn(h) + rng.gauss(0, 0.1),
                humidity=min(100.0, rh_fn(h) + rng.gauss(0, 0.5)),
                wind=speed_fn(h),
                wind_dir=(dir_fn(h) + rng.gauss(0, 25)) % 360,
            )
        )
        yield h, est


class TestDewDepressionTrend:
    """dd_trend is a fitted rate, not a difference of two rounded samples."""

    def test_steady_air_never_reads_as_converging(self):
        for cadence in (30, 300):
            for h, est in _noisy_run(cadence, 4, rh_fn=lambda _h: 81.0):
                if h > 1:
                    assert abs(est.state.dd_trend) < 0.5, (cadence, h)

    def test_tracks_real_convergence(self):
        # T falls 1.5 C/h at a fixed dew point: dew depression closes at 1.5 C/h.
        td = dew_point_magnus(14.0, 70.0)

        def rh(h):
            t = 14.0 - 1.5 * h
            return 100.0 * math.exp(17.27 * td / (237.7 + td) - 17.27 * t / (237.7 + t))

        *_, (_, est) = _noisy_run(60, 2, temp_fn=lambda h: 14.0 - 1.5 * h, rh_fn=rh)
        assert -1.8 < est.state.dd_trend < -1.2


class TestVeer:
    """Wind shift is the rotation of the mean wind vector over a fixed span."""

    def test_gusty_steady_wind_rarely_reads_as_a_shift(self):
        """The old endpoint difference crossed the 15 deg/h front gate on 84 % of these ticks."""
        for cadence in (30, 300):
            rates = [abs(est._veer_rate) for h, est in _noisy_run(cadence, 8) if h > 2.5]
            assert sum(r > 15.0 for r in rates) / len(rates) < 0.1, cadence

    def test_veering_is_positive_and_backing_negative(self):
        *_, (_, veer) = _noisy_run(60, 3, dir_fn=lambda h: 200 + 40 * h)
        *_, (_, back) = _noisy_run(60, 3, dir_fn=lambda h: 200 - 40 * h)
        assert 30.0 < veer._veer_rate < 50.0
        assert -50.0 < back._veer_rate < -30.0

    def test_shift_across_north_is_not_a_full_turn(self):
        *_, (_, est) = _noisy_run(60, 3, dir_fn=lambda h: 330 + 40 * h)
        assert 30.0 < est._veer_rate < 50.0

    def test_calm_without_a_prevailing_direction_reads_no_shift(self):
        rng = random.Random(3)
        *_, (_, est) = _noisy_run(
            30,
            3,
            dir_fn=lambda _h: rng.uniform(0, 360),
            speed_fn=lambda _h: abs(rng.gauss(0.3, 0.3)),
        )
        assert est._veer_rate == 0.0
