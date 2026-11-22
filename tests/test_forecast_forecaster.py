"""The trained forecaster: shipped models, evaluation, icons, missing sensors."""

from datetime import date
import json
import math
import struct

import pytest

from local_forecast.features import DAILY, HOURLY
from local_forecast.forecast import HOURLY_ICONS, Forecaster, Observed, Sensors, condition
from local_forecast.history import HourlyHistory
from local_forecast.model import DAILY_TARGETS, HOURLY_TARGETS, Model, ModelSet

H = 3600
NOW = 1_790_000_000 - 1_790_000_000 % H  # a whole hour
LAT, LON, ELEV = 45.67, 25.60, 544.0
FLAT_TIDE = lambda ts: 0.0  # noqa: E731


@pytest.fixture(scope="module")
def models() -> ModelSet:
    return ModelSet.load()


def test_every_shipped_model_reads_exactly_these_inputs(models):
    """Training and Home Assistant must agree on every input, in order."""
    assert set(models.hourly) == set(HOURLY_TARGETS)
    assert set(models.daily) == set(DAILY_TARGETS)
    for m in models.hourly.values():
        assert m.features == HOURLY
    for m in models.daily.values():
        assert m.features == DAILY


def test_tree_walk():
    tree = [[0, -1, -1], [1.5, 0, 0], [1, 0, 0], [2, 0, 0], [0, 0, 0], [0.0, -1.0, 2.0]]
    m = Model({"features": ["x"], "link": "identity", "base": 10.0, "trees": [tree]})
    assert m.predict([1.0]) == 9.0
    assert m.predict([1.5]) == 9.0  # <= goes left
    assert m.predict([2.0]) == 12.0
    assert m.predict([math.nan]) == 12.0  # missing goes right here
    logit = Model({"features": ["x"], "link": "logit", "base": 0.0, "trees": []})
    assert logit.predict([0.0]) == 0.5


def _pack(model: dict) -> bytes:
    """The shipped binary format, written independently of the harness."""
    head = json.dumps({"features": model["features"], "link": model["link"], "base": model["base"],
                       "trees": len(model["trees"])}).encode()  # fmt: skip
    out = b"LFM1" + struct.pack("<I", len(head)) + head
    for feat, thr, left, right, miss, val in model["trees"]:
        n = len(feat)
        out += struct.pack(f"<H{n}h{n}h{n}h{n}b{n}d{n}d", n, *feat, *left, *right, *miss, *thr, *val)
    return out


def test_binary_model_reads_back_exactly():
    tree = [[0, -1, -1], [1.5, 0, 0], [1, 0, 0], [2, 0, 0], [0, 0, 0], [0.0, -1.0, 2.0]]
    data = {"features": ["x"], "link": "logit", "base": 0.25, "trees": [tree, tree]}
    a, b = Model(data), Model.from_bytes(_pack(data))
    assert b.features == ("x",) and b.link == "logit"
    for x in (0.0, 1.5, 3.0, math.nan):
        assert a.predict([x]) == b.predict([x])
    with pytest.raises(ValueError):
        Model.from_bytes(b"JSON{}")


def _history(days: int = 4, humidity: bool = True, wind: bool = True, rain: bool = True) -> HourlyHistory:
    h = HourlyHistory()
    for k in range(days * 24, -1, -1):
        ts = NOW - k * H
        hour = (ts / H) % 24
        h.add(
            ts,
            temperature=12.0 + 6.0 * math.sin(2 * math.pi * (hour - 9) / 24),
            humidity=70.0 if humidity else None,
            wind_speed=3.0 if wind else None,
            wind_direction=200.0 if wind else None,
            pressure=1015.0 - 0.05 * (days * 24 - k) / 24,
            rain_rate=0.0 if rain else None,
        )
    return h


TODAY = date(2026, 9, 21).toordinal()


def _forecaster(models: ModelSet, sensors: Sensors, history: HourlyHistory) -> Forecaster:
    f = Forecaster(models, LAT, LON, ELEV)
    assert f.run_issue(history, NOW, FLAT_TIDE, 10.0, TODAY, sensors) is not None
    return f


def _days(f: Forecaster, sensors: Sensors, today: int = TODAY, seen: Observed | None = None):
    """Days as the coordinator asks for them: it is 14:00 local, midnight 10 h ahead."""
    hours = f.hours(NOW + 600, FLAT_TIDE, sensors, 200)
    local = [(today + (14 + h.hours_ahead) // 24, (14 + h.hours_ahead) % 24) for h in hours]
    return f.days(sensors, 70.0, today, hours, local, seen), hours, local


def test_full_station_forecast(models):
    sensors = Sensors(humidity=True, wind=True, wind_direction=True, rain=True)
    f = _forecaster(models, sensors, _history())
    hours = f.hours(NOW + 1200, FLAT_TIDE, sensors, 200)
    assert [h.hours_ahead for h in hours] == list(range(1, 25))
    for h in hours:
        assert -30 < h.temperature < 45
        assert 1 <= h.humidity <= 100
        assert 950 < h.pressure < 1080
        assert 0 <= h.precipitation_probability <= 100
        assert h.wind_speed >= 0 and h.wind_bearing == 200
    days, *_ = _days(f, sensors)
    assert [d.date for d in days] == [TODAY, TODAY + 1, TODAY + 2]
    for d in days:
        assert d.templow <= d.temperature
        assert 0 <= d.precipitation_probability <= 100


def test_days_never_contradict_the_hours_on_the_same_card(models):
    sensors = Sensors(humidity=True, wind=True, wind_direction=True, rain=True)
    f = _forecaster(models, sensors, _history())
    days, hours, local = _days(f, sensors)
    for d in days:
        temps = [h.temperature for h, (hd, _hr) in zip(hours, local, strict=True) if hd == d.date]
        if temps:
            assert d.temperature >= max(temps) and d.templow <= min(temps)


def test_tomorrows_low_meets_the_hours_that_cover_dawn(models):
    """The hours reach 14:00 tomorrow, so they cover its dawn: the low is the mean of both."""
    sensors = Sensors(humidity=True, wind=True, wind_direction=True, rain=True)
    f = _forecaster(models, sensors, _history())
    days, hours, local = _days(f, sensors)
    tomorrow = days[1]
    issue = f.issue
    model_low = issue.t0 + issue.days[1]["tmin"]
    hourly_low = min(h.temperature for h, (hd, _) in zip(hours, local, strict=True) if hd == TODAY + 1)
    expected = min((model_low + hourly_low) / 2, hourly_low)
    assert tomorrow.templow == pytest.approx(round(expected, 1), abs=0.051)


def test_today_includes_what_was_measured(models):
    """This morning's cold and rain stay in today's entry after the day warms up."""
    sensors = Sensors(humidity=True, wind=True, wind_direction=True, rain=True)
    f = _forecaster(models, sensors, _history())
    seen = Observed(high=35.0, low=-12.0, rain_mm=7.5)
    today = _days(f, sensors, seen=seen)[0][0]
    assert (today.temperature, today.templow) == (35.0, -12.0)
    assert today.precipitation_amount >= 7.5


def test_minimal_station_publishes_no_invented_channels(models):
    sensors = Sensors()
    f = _forecaster(models, sensors, _history(humidity=False, wind=False, rain=False))
    for h in f.hours(NOW + 600, FLAT_TIDE, sensors, None):
        assert h.humidity is None and h.wind_speed is None and h.wind_bearing is None
        assert not math.isnan(h.temperature)
    for d in _days(f, sensors)[0]:
        assert d.wind_speed is None


def test_brand_new_install_still_forecasts(models):
    """One hour of history: the models fall back on season and place, and still answer."""
    sensors = Sensors(humidity=True, wind=True, wind_direction=True, rain=True)
    f = _forecaster(models, sensors, _history(days=0))
    assert len(f.hours(NOW + 900, FLAT_TIDE, sensors, 90)) == 24
    assert len(_days(f, sensors)[0]) == 3


def test_just_after_midnight_still_has_three_days(models):
    """Issued at 23:00 yesterday, it must still cover today + 2."""
    sensors = Sensors(humidity=True)
    f = _forecaster(models, sensors, _history())
    days = _days(f, sensors, today=TODAY + 1)[0]
    assert [d.date for d in days] == [TODAY + 1, TODAY + 2, TODAY + 3]


def test_self_correction_learns_from_observed_hours(models):
    sensors = Sensors(humidity=True, wind=True, wind_direction=True, rain=True)
    history = _history()
    f = _forecaster(models, sensors, history)
    for k in range(1, 7):
        history.add(NOW + k * H, temperature=40.0, humidity=70.0, wind_speed=3.0, pressure=1015.0, rain_rate=0.0)
    f.verify(history, NOW + 6 * H, sensors)
    assert f.recal.verified >= 6 * 4
    assert max(f.recal.shift["t"][0]) > 0  # far warmer than forecast: the bias moved up


def test_self_correction_is_dropped_when_the_models_change(models):
    """A correction learned on other models (or a 2.0.0 save) does not apply."""
    assert len(models.version) == 12
    f = Forecaster(models, LAT, LON, ELEV)
    f.recal.scale[0], f.recal.verified = 0.4, 50
    saved = f.dump()
    assert saved["models"] == models.version

    g = Forecaster(models, LAT, LON, ELEV)
    g.load(saved)
    assert g.recal.scale[0] == 0.4 and g.recal.verified == 50
    for stale in ({**saved, "models": "0123456789ab"}, {k: v for k, v in saved.items() if k != "models"}):
        g = Forecaster(models, LAT, LON, ELEV)
        g.load(stale)
        assert g.recal.scale[0] == 1.0 and g.recal.verified == 0


def _restarted(models: ModelSet, f: Forecaster) -> Forecaster:
    """A new forecaster restored from what f saved, through JSON like the store."""
    g = Forecaster(models, LAT, LON, ELEV)
    g.load(json.loads(json.dumps(f.dump())))
    g.load_pending(json.loads(json.dumps(f.dump_pending())))
    return g


def test_forecasts_awaiting_verification_survive_a_restart(models):
    """A restart between issue and verification teaches exactly what no restart would."""
    sensors = Sensors(humidity=True, wind=True, wind_direction=True, rain=True)
    history = _history()
    f = _forecaster(models, sensors, history)
    for k in range(1, 4):
        history.add(NOW + k * H, temperature=30.0, humidity=70.0, wind_speed=6.0, pressure=1015.0, rain_rate=1.0)
    f.verify(history, NOW + H, sensors)  # one lead learned before the restart
    g = _restarted(models, f)
    f.verify(history, NOW + 3 * H, sensors)
    g.verify(history, NOW + 3 * H, sensors)
    assert g.recal.verified == f.recal.verified > 0
    for a, b in ((g.recal.shift["t"], f.recal.shift["t"]), (g.recal.shift["td"], f.recal.shift["td"])):
        assert a == [pytest.approx(row, abs=1e-3) for row in b]
    assert g.recal.scale == pytest.approx(f.recal.scale, abs=1e-3)
    assert g.recal.logit == pytest.approx(f.recal.logit, abs=1e-3)
    assert max(g.recal.shift["t"][0]) > 0


def test_only_what_is_left_to_verify_is_saved(models):
    """Verified leads and the solar hours (they follow from the time) stay out of the save."""
    sensors = Sensors(humidity=True, wind=True, wind_direction=True, rain=True)
    history = _history()
    f = _forecaster(models, sensors, history)
    history.add(NOW + H, temperature=20.0, humidity=70.0, wind_speed=3.0, pressure=1015.0, rain_rate=0.0)
    f.verify(history, NOW + H, sensors)
    (hour,) = f.dump_pending()["hours"]
    assert "solar_hours" not in hour and hour["verified_to"] == 1
    assert {k: v.count(",") + 1 for k, v in hour["raw"].items()} == {"t": 23, "td": 23, "ws": 23, "wet": 23}
    g = _restarted(models, f)
    assert g._pending[0].solar_hours == pytest.approx(f._pending[0].solar_hours)
    f._pending[0].verified_to = 24  # fully verified: nothing left to save
    assert f.dump_pending()["hours"] == []


def test_a_2_1_3_save_of_full_lists_still_loads(models):
    sensors = Sensors(humidity=True, wind=True, wind_direction=True, rain=True)
    history = _history()
    f = _forecaster(models, sensors, history)
    i = f._pending[0]
    num = lambda x: None if x != x else round(x, 4)  # noqa: E731
    old = {
        "models": models.version,
        "hours": [
            {
                "ts": i.ts,
                "t0": num(i.t0),
                "td0": num(i.td0),
                "verified_to": i.verified_to,
                "solar_hours": [num(v) for v in i.solar_hours],
                "raw": {k: [num(v) for v in i.raw[k]] for k in ("t", "td", "ws", "wet")},
            }
        ],
        "days": f.dump_pending()["days"],
    }
    g = Forecaster(models, LAT, LON, ELEV)
    g.load(json.loads(json.dumps(f.dump())))
    g.load_pending(json.loads(json.dumps(old)))
    for k in range(1, 4):
        history.add(NOW + k * H, temperature=30.0, humidity=70.0, wind_speed=6.0, pressure=1015.0, rain_rate=1.0)
    for x in (f, g):
        x.verify(history, NOW + 3 * H, sensors)
    assert g.recal.verified == f.recal.verified > 0
    assert g.recal.shift["t"] == [pytest.approx(row, abs=1e-3) for row in f.recal.shift["t"]]


def test_finished_days_are_verified_after_a_restart(models):
    sensors = Sensors(humidity=True, rain=True)
    f = _forecaster(models, sensors, _history())
    g = _restarted(models, f)
    for x in (f, g):
        x.verify_day(TODAY + 1, 35.0, -10.0, 1.0)
    assert g.recal.day_shift["tmax"][0] == pytest.approx(f.recal.day_shift["tmax"][0], abs=1e-3)
    assert g.recal.day_shift["tmax"][0] > 0 and g.recal.day_shift["tmin"][0] < 0
    assert g.recal.day_logit[0] == pytest.approx(f.recal.day_logit[0], abs=1e-3)
    assert g.recal.day_logit[0] > 0


def test_saved_forecasts_from_other_models_are_dropped(models):
    sensors = Sensors(humidity=True, rain=True)
    f = _forecaster(models, sensors, _history())
    saved = json.loads(json.dumps(f.dump_pending()))
    assert len(saved["hours"]) == 1 and len(saved["days"]) == 2
    for junk in ({**saved, "models": "0123456789ab"}, None, {"models": models.version, "hours": [{"ts": "x"}, 5]}):
        g = Forecaster(models, LAT, LON, ELEV)
        g.load_pending(junk)
        assert g.dump_pending()["hours"] == [] and g.dump_pending()["days"] == []


def test_issuing_the_same_hour_again_replaces_it(models):
    """A restart within the hour issues it again; it must not be verified twice."""
    sensors = Sensors(humidity=True, rain=True)
    history = _history()
    g = _restarted(models, _forecaster(models, sensors, history))
    g.run_issue(history, NOW, FLAT_TIDE, 10.0, TODAY, sensors)
    assert [i["ts"] for i in g.dump_pending()["hours"]] == [NOW]


def test_current_fog_needs_the_next_hour_fog_icon(models):
    """Fog now only when the next hour would show fog too, never fog then cloudy."""
    f = _forecaster(models, Sensors(humidity=True, wind=True, wind_direction=True), _history())
    fog = f.issue.leads["fog"]
    fog[1] = HOURLY_ICONS.fog - 0.01
    assert f.fog_unlikely()
    fog[1] = HOURLY_ICONS.fog
    assert not f.fog_unlikely()
    assert condition(rain=0.0, thunder=0.0, fog=fog[1], cloud=0.9, heavy=False, temperature=8.0,
                     humidity=97.0, wind=0.5, daytime=False) == "fog"  # fmt: skip
    f.issue = None  # no models yet: the estimator's call stands
    assert not f.fog_unlikely()


def test_current_sky_without_sunlight_is_the_next_hour_cloud_icon(models):
    """Without sunlight "now" takes the cloud model's next hour, cut exactly like the hourly icon."""
    f = _forecaster(models, Sensors(humidity=True, wind=True, wind_direction=True), _history())
    cloud = f.issue.leads["cloud"]
    for value, sky, icon in (
        (HOURLY_ICONS.cloudy, "cloudy", "cloudy"),
        (HOURLY_ICONS.partly, "partly", "partlycloudy"),
        (HOURLY_ICONS.partly - 0.01, "clear", "clear-night"),
    ):
        cloud[1] = value
        assert f.sky_now() == sky
        assert condition(rain=0.0, thunder=0.0, fog=0.0, cloud=value, heavy=False, temperature=5.0,
                         humidity=85.0, wind=0.5, daytime=False) == icon  # fmt: skip
    cloud[1] = float("nan")
    assert f.sky_now() is None
    f.issue = None  # no models yet: the estimator's own sky stands
    assert f.sky_now() is None


@pytest.mark.parametrize(
    ("kw", "icon"),
    [
        ({"rain": 0.9, "temperature": 15.0}, "rainy"),
        ({"rain": 0.9, "temperature": -5.0}, "snowy"),
        ({"rain": 0.9, "thunder": 0.8, "temperature": 25.0}, "lightning-rainy"),
        ({"rain": 0.9, "heavy": True, "temperature": 20.0}, "pouring"),
        ({"fog": 0.9}, "fog"),
        ({"cloud": 0.95}, "cloudy"),
        ({"cloud": 0.5}, "partlycloudy"),
        ({}, "sunny"),
        ({"daytime": False}, "clear-night"),
        ({"wind": 15.0}, "windy"),
    ],
)
def test_icons(kw, icon):
    args = {
        "rain": 0.05,
        "thunder": 0.0,
        "fog": 0.0,
        "cloud": 0.1,
        "heavy": False,
        "temperature": 15.0,
        "humidity": 60.0,
        "wind": 2.0,
        "daytime": True,
    }
    args.update(kw)
    assert condition(**args) == icon
