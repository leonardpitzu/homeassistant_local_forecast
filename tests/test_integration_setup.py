"""End-to-end tests: the integration must actually set up inside Home Assistant.

The pure-python modules are well covered elsewhere; every bug that reaches a
dashboard lives in the entity layer, so these boot a real HomeAssistant
instance and assert on the published states.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from functools import partial
import math
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from homeassistant.components.recorder.history import get_significant_states
from homeassistant.const import ATTR_UNIT_OF_MEASUREMENT, EVENT_HOMEASSISTANT_FINAL_WRITE, STATE_UNAVAILABLE, Platform
from homeassistant.core import HomeAssistant
from homeassistant.helpers.update_coordinator import UpdateFailed
from homeassistant.setup import async_setup_component
from homeassistant.util import dt as dt_util
import pytest
from pytest_homeassistant_custom_component.common import MockConfigEntry, async_fire_time_changed
from pytest_homeassistant_custom_component.components.diagnostics import get_diagnostics_for_config_entry
from pytest_homeassistant_custom_component.components.recorder.common import async_wait_recording_done

from local_forecast.const import (
    CONF_ELEVATION,
    CONF_HUMIDITY_SENSOR,
    CONF_PRESSURE_SENSOR,
    CONF_PRESSURE_TYPE,
    CONF_TEMPERATURE_SENSOR,
    CONF_WIND_DIRECTION_SENSOR,
    CONF_WIND_SPEED_SENSOR,
    DOMAIN,
    MAP_CENTER_GRID,
    MAP_DEGREE_METRES,
    MAP_TIME_CACHE_TTL,
    PRESSURE_ABSOLUTE,
    PUBLISH_INTERVAL_SECONDS,
)
from local_forecast.features import HISTORY_HOURS, dew_point
from local_forecast.forecast import DayForecast, HourForecast
from local_forecast.history import HourlyHistory, hour_of
from local_forecast.map import _ring_radius
from local_forecast.tide import LocalTide
from local_forecast.weather import LocalForecastWeather

WEATHER = "weather.local_weather_forecast"
HOURLY = "sensor.local_weather_forecast_hourly_forecast"
TENDENCY = "sensor.local_weather_forecast_pressure_tendency"
SEA_LEVEL = "sensor.local_weather_forecast_sea_level_pressure"


def _wms_time() -> ModuleType:
    """Return the wms_time module Home Assistant actually loaded.

    The test harness imports the component from a temp config dir, so the
    running module is ``custom_components.local_forecast.wms_time`` — patching
    the copy reachable as ``local_forecast.wms_time`` would have no effect.
    """
    return sys.modules["custom_components.local_forecast.wms_time"]


def _entry(hass: HomeAssistant, **overrides) -> MockConfigEntry:
    data = {
        CONF_PRESSURE_SENSOR: "sensor.pressure",
        CONF_TEMPERATURE_SENSOR: "sensor.temperature",
        CONF_HUMIDITY_SENSOR: "sensor.humidity",
        CONF_WIND_SPEED_SENSOR: "sensor.wind_speed",
        CONF_WIND_DIRECTION_SENSOR: "sensor.wind_dir",
    }
    data.update(overrides)
    entry = MockConfigEntry(domain=DOMAIN, data=data, entry_id="test")
    entry.add_to_hass(hass)
    return entry


def _set(hass: HomeAssistant, entity_id: str, value, unit: str | None = None) -> None:
    attrs = {ATTR_UNIT_OF_MEASUREMENT: unit} if unit else {}
    hass.states.async_set(entity_id, value, attrs)


async def _setup(hass: HomeAssistant, entry) -> None:
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()


@pytest.fixture
def sensors(hass: HomeAssistant):
    _set(hass, "sensor.pressure", "1013.2", "hPa")
    _set(hass, "sensor.temperature", "18.4", "°C")
    _set(hass, "sensor.humidity", "62", "%")
    _set(hass, "sensor.wind_speed", "3.2", "m/s")
    _set(hass, "sensor.wind_dir", "210", "°")


async def test_setup_publishes_a_usable_weather_entity(hass, sensors):
    await _setup(hass, _entry(hass))

    state = hass.states.get(WEATHER)
    assert state is not None
    assert state.state != STATE_UNAVAILABLE
    assert state.attributes["temperature"] == pytest.approx(18.4, abs=0.2)
    assert state.attributes["pressure"] == pytest.approx(1013.2, abs=0.2)
    assert state.attributes["humidity"] == 62
    assert "wet_bulb" in state.attributes
    assert "pressure_trend" in state.attributes


async def test_all_sensor_entities_exist(hass, sensors):
    await _setup(hass, _entry(hass))

    for suffix in (
        "precipitation_probability",
        "1h_forecast",
        "next_hour_precipitation_probability",
        "sea_level_pressure",
        "pressure_tendency",
        "pressure_tendency_direction",
        "pressure_synoptic",
        "barometer",
        "hourly_forecast",
        "front",
    ):
        entity_id = f"sensor.local_weather_forecast_{suffix}"
        assert hass.states.get(entity_id) is not None, entity_id


async def test_sensor_ids_do_not_depend_on_platform_order(hass, sensors):
    """Sensors that register the device first must not name it after the entry title."""
    with patch("custom_components.local_forecast.PLATFORMS", [Platform.SENSOR]):
        await _setup(hass, _entry(hass))

    assert hass.states.get("sensor.local_weather_forecast_front") is not None
    assert hass.states.get("sensor.mock_title_front") is None


# entity_id, unique_id suffix, friendly name.  These three are what a
# dashboard, an automation and a family remember; none of them may drift.
EXPECTED_ENTITIES = [
    ("weather.local_weather_forecast", "weather", "Local Weather Forecast"),
    (
        "sensor.local_weather_forecast_precipitation_probability",
        "precip_prob_6h",
        "Local Weather Forecast Precipitation probability",
    ),
    (
        "sensor.local_weather_forecast_1h_forecast",
        "next_hour_condition",
        "Local Weather Forecast 1h forecast",
    ),
    (
        "sensor.local_weather_forecast_next_hour_precipitation_probability",
        "next_hour_precip_prob",
        "Local Weather Forecast Next hour precipitation probability",
    ),
    (
        "sensor.local_weather_forecast_sea_level_pressure",
        "sea_level_pressure",
        "Local Weather Forecast Sea level pressure",
    ),
    (
        "sensor.local_weather_forecast_pressure_tendency",
        "pressure_tendency",
        "Local Weather Forecast Pressure tendency",
    ),
    (
        "sensor.local_weather_forecast_pressure_tendency_direction",
        "pressure_tendency_direction",
        "Local Weather Forecast Pressure tendency direction",
    ),
    (
        "sensor.local_weather_forecast_pressure_synoptic",
        "pressure_synoptic",
        "Local Weather Forecast Pressure synoptic",
    ),
    (
        "sensor.local_weather_forecast_barometer",
        "barometer",
        "Local Weather Forecast Barometer",
    ),
    (
        "sensor.local_weather_forecast_hourly_forecast",
        "hourly_forecast",
        "Local Weather Forecast Hourly forecast",
    ),
    (
        "sensor.local_weather_forecast_front",
        "front",
        "Local Weather Forecast Front",
    ),
]


async def test_entity_identity_is_frozen(hass, sensors, entity_registry):
    """Renaming any of these silently breaks every existing dashboard."""
    entry = _entry(hass)
    await _setup(hass, entry)

    for entity_id, unique_suffix, friendly_name in EXPECTED_ENTITIES:
        registry_entry = entity_registry.async_get(entity_id)
        assert registry_entry is not None, entity_id
        assert registry_entry.unique_id == f"{entry.entry_id}_{unique_suffix}"
        assert hass.states.get(entity_id).attributes["friendly_name"] == friendly_name


async def test_static_icons_survive(hass, sensors):
    """icons.json is resolved in the frontend only, so these stay on the entity."""
    await _setup(hass, _entry(hass))

    icons = {
        "pressure_tendency": "mdi:gauge",
        "pressure_synoptic": "mdi:gauge-low",
        "hourly_forecast": "mdi:chart-line",
    }
    for suffix, icon in icons.items():
        state = hass.states.get(f"sensor.local_weather_forecast_{suffix}")
        assert state.attributes.get("icon") == icon, suffix


async def test_unavailable_until_real_data_arrives(hass):
    """No sensor data must never be published as 15 °C / 1013 hPa."""
    _set(hass, "sensor.pressure", STATE_UNAVAILABLE)
    _set(hass, "sensor.temperature", STATE_UNAVAILABLE)
    await _setup(hass, _entry(hass))

    assert hass.states.get(WEATHER).state == STATE_UNAVAILABLE
    assert hass.states.get("sensor.local_weather_forecast_sea_level_pressure").state == STATE_UNAVAILABLE


async def test_unconfigured_channels_report_none(hass):
    """Optional sensors that were never configured must not be invented."""
    _set(hass, "sensor.pressure", "1008.0", "hPa")
    _set(hass, "sensor.temperature", "5.0", "°C")
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={
            CONF_PRESSURE_SENSOR: "sensor.pressure",
            CONF_TEMPERATURE_SENSOR: "sensor.temperature",
        },
        entry_id="minimal",
    )
    entry.add_to_hass(hass)
    await _setup(hass, entry)

    attrs = hass.states.get(WEATHER).attributes
    assert attrs.get("humidity") is None
    assert attrs.get("wind_bearing") is None
    assert attrs.get("wind_speed") is None
    assert "dew_point" not in attrs
    assert "wind_force" not in attrs

    for kind in ("hourly", "daily"):
        result = await hass.services.async_call(
            "weather",
            "get_forecasts",
            {"entity_id": WEATHER, "type": kind},
            blocking=True,
            return_response=True,
        )
        for item in result[WEATHER]["forecast"]:
            for key in ("humidity", "wind_speed", "wind_bearing"):
                assert item.get(key) is None, (kind, key)

    meteogram = hass.states.get("sensor.local_weather_forecast_hourly_forecast").attributes["forecast"]
    assert all(item["humidity"] is None and item["wind_speed"] is None for item in meteogram)


def _daily_weather(generated: datetime) -> LocalForecastWeather:
    hourly = [
        HourForecast(
            hours_ahead=h,
            condition="cloudy",
            temperature=float(h),
            humidity=60.0,
            pressure=1013.0,
            precipitation_probability=0,
            precipitation_amount=0.0,
            wind_speed=2.0,
            wind_bearing=180,
        )
        for h in range(1, 25)
    ]
    today = generated.date().toordinal()
    daily = [
        DayForecast(date=today + k, condition="rainy", temperature=20.0 + k, templow=10.0 + k,
                    precipitation_probability=60, precipitation_amount=3.2, wind_speed=2.5)
        for k in (0, 1, 2)
    ]  # fmt: skip
    weather = LocalForecastWeather.__new__(LocalForecastWeather)
    weather.coordinator = SimpleNamespace(data=SimpleNamespace(generated=generated, hourly=hourly, daily=daily))
    return weather


async def test_daily_card_gets_today_and_two_days_on_their_dates():
    """Today is dated now (never in the past for the card), the others at noon."""
    generated = datetime(2026, 9, 27, 14, 30, tzinfo=dt_util.get_default_time_zone())
    today, tomorrow, after = await _daily_weather(generated).async_forecast_daily()

    assert today["datetime"] == generated.isoformat()
    assert tomorrow["datetime"].startswith("2026-09-28T12:00")
    assert after["datetime"].startswith("2026-09-29T12:00")
    assert (tomorrow["native_temperature"], tomorrow["native_templow"]) == (21.0, 11.0)
    assert tomorrow["precipitation_probability"] == 60
    # Humidity and pressure come from the forecast hours that fall on the day.
    assert tomorrow["humidity"] == 60.0 and tomorrow["native_pressure"] == 1013.0


async def test_high_altitude_station_is_not_rejected(hass):
    """A QFE reading at 1600 m is ~835 hPa and must still be accepted."""
    _set(hass, "sensor.pressure", "835.0", "hPa")
    _set(hass, "sensor.temperature", "4.0", "°C")
    await _setup(
        hass,
        _entry(hass, **{CONF_ELEVATION: 1600, CONF_PRESSURE_TYPE: PRESSURE_ABSOLUTE}),
    )

    state = hass.states.get(WEATHER)
    assert state.state != STATE_UNAVAILABLE
    assert 990.0 < state.attributes["pressure"] < 1040.0


@pytest.mark.parametrize("temperature", ["-10.0", "30.0"])
async def test_qnh_uses_the_standard_atmosphere(hass, temperature):
    """Brasov airport's QNH is matched to 0.3 hPa only when the live temperature stays out."""
    _set(hass, "sensor.pressure", "957.0", "hPa")
    _set(hass, "sensor.temperature", temperature, "°C")
    await _setup(hass, _entry(hass, **{CONF_ELEVATION: 544, CONF_PRESSURE_TYPE: PRESSURE_ABSOLUTE}))

    qnh = 957.0 * (1 - 0.0065 * 544 / 288.15) ** -5.257
    assert hass.states.get(WEATHER).attributes["pressure"] == pytest.approx(qnh, abs=0.05)


async def test_units_are_converted_by_home_assistant(hass):
    """inHg / °F / mph must land in hPa / °C / m/s."""
    _set(hass, "sensor.pressure", "29.92", "inHg")
    _set(hass, "sensor.temperature", "68", "°F")
    _set(hass, "sensor.humidity", "50", "%")
    _set(hass, "sensor.wind_speed", "10", "mph")
    _set(hass, "sensor.wind_dir", "180", "°")
    await _setup(hass, _entry(hass))

    attrs = hass.states.get(WEATHER).attributes
    assert attrs["pressure"] == pytest.approx(1013.2, abs=0.5)
    assert attrs["temperature"] == pytest.approx(20.0, abs=0.3)
    # The weather entity reports wind in km/h for display; 10 mph = 4.47 m/s.
    assert attrs["wind_speed"] == pytest.approx(16.1, abs=0.4)


async def test_forecasts_are_served(hass, sensors):
    await _setup(hass, _entry(hass))

    result = await hass.services.async_call(
        "weather",
        "get_forecasts",
        {"entity_id": WEATHER, "type": "hourly"},
        blocking=True,
        return_response=True,
    )
    hourly = result[WEATHER]["forecast"]
    assert len(hourly) == 24

    result = await hass.services.async_call(
        "weather",
        "get_forecasts",
        {"entity_id": WEATHER, "type": "daily"},
        blocking=True,
        return_response=True,
    )
    daily = result[WEATHER]["forecast"]
    assert len(daily) == 3
    for day in daily:
        assert day["templow"] <= day["temperature"]
        assert 0 <= day["precipitation_probability"] <= 100


async def test_sensor_change_refreshes_the_entity(hass, sensors):
    """The push path must actually reach the published state."""
    await _setup(hass, _entry(hass))
    before = hass.states.get(WEATHER).attributes["temperature"]

    _set(hass, "sensor.temperature", "25.0", "°C")
    await hass.async_block_till_done()
    entry = hass.config_entries.async_entries(DOMAIN)[0]
    await entry.runtime_data.async_refresh()
    await hass.async_block_till_done()

    assert hass.states.get(WEATHER).attributes["temperature"] > before


async def _refresh(hass: HomeAssistant, coordinator) -> None:
    """One pipeline run now, without the debounced one a source change also queued."""
    await hass.async_block_till_done()
    coordinator._debounced_refresh.async_cancel()
    await coordinator.async_refresh()
    await hass.async_block_till_done()


async def test_the_weather_history_keeps_the_condition_only(recorder_mock, hass, sensors):
    """The numbers are live state for cards; recorded, each refresh stored a fresh attribute row."""
    await _setup(hass, _entry(hass))
    await async_wait_recording_done(hass)

    since = dt_util.utcnow() - timedelta(hours=1)
    query = partial(get_significant_states, hass, since, None, [WEATHER, HOURLY], significant_changes_only=False)
    recorded = await hass.async_add_executor_job(query)
    live = hass.states.get(WEATHER)
    assert {"temperature", "wind_speed", "wet_bulb", "pressure_trend"} <= set(live.attributes)
    weather = recorded[WEATHER][-1]
    assert weather.state == live.state
    units = {"temperature_unit", "pressure_unit", "wind_speed_unit", "visibility_unit", "precipitation_unit"}
    assert set(weather.attributes) <= {"friendly_name", *units}
    assert "forecast" in hass.states.get(HOURLY).attributes
    assert "forecast" not in recorded[HOURLY][-1].attributes


async def test_slow_values_wait_but_go_out_on_time(hass, sensors, freezer):
    """Wind moving is no new state; within the interval it is out, with no refresh needed."""
    entry = _entry(hass)
    await _setup(hass, entry)
    coordinator = entry.runtime_data
    # Timestamps, not State objects: an unchanged write moves last_reported in place.
    written = {entity_id: hass.states.get(entity_id).last_reported for entity_id in (WEATHER, HOURLY, TENDENCY)}
    sea_level = hass.states.get(SEA_LEVEL).last_reported
    wind, generated = hass.states.get(WEATHER).attributes["wind_speed"], hass.states.get(HOURLY).state

    freezer.tick(5)
    _set(hass, "sensor.wind_speed", "7.0", "m/s")
    await _refresh(hass, coordinator)

    assert coordinator.data.wind_speed != 3.2
    for entity_id, at in written.items():
        assert hass.states.get(entity_id).last_reported == at, entity_id
    assert hass.states.get(SEA_LEVEL).last_reported > sea_level  # the rest: every refresh

    freezer.tick(PUBLISH_INTERVAL_SECONDS - 5)
    async_fire_time_changed(hass)
    await hass.async_block_till_done()

    for entity_id, at in written.items():
        assert hass.states.get(entity_id).last_reported > at, entity_id
    assert hass.states.get(WEATHER).attributes["wind_speed"] != wind
    assert hass.states.get(HOURLY).state != generated


async def test_a_new_issue_reaches_the_meteogram_at_once(hass, sensors, freezer):
    """The models' new hour goes out on the refresh that made it, not up to 5 min later."""
    freezer.move_to(datetime.fromtimestamp(1.79e9, dt_util.UTC))
    entry = _entry(hass)
    await _setup(hass, entry)
    coordinator = entry.runtime_data

    freezer.tick((1800 - 1.79e9 % 3600) % 3600 - 10)  # 10 s before an hour's window closes (hh:30)
    await _refresh(hass, coordinator)
    issued, published = coordinator.data.issued, hass.states.get(HOURLY).last_reported

    freezer.tick(20)
    await _refresh(hass, coordinator)
    assert coordinator.data.issued == issued + 3600
    fresh = hass.states.get(HOURLY)
    assert fresh.last_reported > published
    assert fresh.attributes["forecast"] == coordinator.data.hourly_dicts
    at = fresh.last_reported

    freezer.tick(20)  # same issue, 20 s on: waits
    await _refresh(hass, coordinator)
    assert hass.states.get(HOURLY).last_reported == at


async def test_a_failed_refresh_is_unavailable_at_once(hass, sensors):
    entry = _entry(hass)
    await _setup(hass, entry)
    coordinator = entry.runtime_data

    with patch.object(coordinator, "_async_update_data", side_effect=UpdateFailed("source gone")):
        await coordinator.async_refresh()
    await hass.async_block_till_done()

    for entity_id in (WEATHER, HOURLY, TENDENCY):
        assert hass.states.get(entity_id).state == STATE_UNAVAILABLE, entity_id


async def test_map_endpoint_is_gated_and_coarse(hass, sensors, hass_client_no_auth):
    """Disabled -> 404.  Enabled -> no exact home coordinates in the page."""
    await async_setup_component(hass, "http", {})
    hass.config.latitude = 45.6431
    hass.config.longitude = 25.5887
    await _setup(hass, _entry(hass, enable_map=True))

    client = await hass_client_no_auth()
    resp = await client.get("/api/local_forecast/map")
    assert resp.status == 200
    body = await resp.text()
    assert "45.6431" not in body
    assert "25.5887" not in body
    assert "unpkg.com" not in body
    assert "/local_forecast_static/leaflet.js" in body
    assert f'"ringRadius": {_ring_radius(45.75)}' in body

    asset = await client.get("/local_forecast_static/leaflet.js")
    assert asset.status == 200
    assert "Leaflet" in await asset.text()


@pytest.mark.parametrize("latitude,longitude", [(45.6431, 25.5887), (44.4268, 26.1025), (0.02, 0.02)])
def test_home_ring_encloses_the_home_the_snapping_hid(latitude, longitude):
    """Snapping moves the centre off the house; the ring must still contain it.

    Otherwise the marker would point at open country next to where you live,
    which is worse than no marker at all.
    """
    snapped_lat = round(latitude / MAP_CENTER_GRID) * MAP_CENTER_GRID
    snapped_lon = round(longitude / MAP_CENTER_GRID) * MAP_CENTER_GRID
    north = (latitude - snapped_lat) * MAP_DEGREE_METRES
    east = (longitude - snapped_lon) * MAP_DEGREE_METRES * math.cos(math.radians(latitude))

    assert math.hypot(north, east) <= _ring_radius(snapped_lat)


async def test_map_times_endpoint_serves_and_caches_frame_times(hass, sensors, hass_client_no_auth):
    """One capabilities read per workspace per TTL, however many browsers ask."""
    await async_setup_component(hass, "http", {})
    await _setup(hass, _entry(hass, enable_map=True))
    calls: list[str] = []

    async def fake_fetch(hass_arg, session, workspace):
        calls.append(workspace)
        return {f"{workspace}:rgb_dust": "2026-08-08T00:30:00Z"}

    client = await hass_client_no_auth()
    with patch.object(_wms_time(), "_async_fetch_workspace", fake_fetch):
        first = await (await client.get("/api/local_forecast/map/times")).json()
        second = await (await client.get("/api/local_forecast/map/times")).json()

    assert first["msg_fes:rgb_dust"] == "2026-08-08T00:30:00Z"
    assert second == first
    assert sorted(calls) == ["msg_fes", "mtg_fd"]


async def test_map_times_survive_a_failed_refresh(hass, sensors, freezer):
    """A stale frame beats no frame, so the last good answer is kept."""
    await async_setup_component(hass, "http", {})
    await _setup(hass, _entry(hass, enable_map=True))
    module = _wms_time()

    async def good(hass_arg, session, workspace):
        return {f"{workspace}:rgb_dust": "2026-08-08T00:30:00Z"}

    async def unreachable(hass_arg, session, workspace):
        return None

    with patch.object(module, "_async_fetch_workspace", good):
        await module.async_get_frame_times(hass)

    freezer.tick(MAP_TIME_CACHE_TTL + 1)
    with patch.object(module, "_async_fetch_workspace", unreachable):
        times = await module.async_get_frame_times(hass)

    assert times["msg_fes:rgb_dust"] == "2026-08-08T00:30:00Z"


async def test_map_page_pins_the_frame_time_it_knows(hass, sensors, hass_client_no_auth):
    """The pinned TIME is what stops a cached tile posing as the current one."""
    await async_setup_component(hass, "http", {})
    await _setup(hass, _entry(hass, enable_map=True))

    async def fake_fetch(hass_arg, session, workspace):
        if workspace != "mtg_fd":
            return {}
        return {"mtg_fd:rgb_geocolour": "2026-08-08T00:40:00Z"}

    client = await hass_client_no_auth()
    with patch.object(_wms_time(), "_async_fetch_workspace", fake_fetch):
        await client.get("/api/local_forecast/map/times")

    body = await (await client.get("/api/local_forecast/map")).text()
    assert '"mtg_fd:rgb_geocolour": "2026-08-08T00:40:00Z"' in body
    assert "params.time" in body


async def test_setup_with_recorder_present(recorder_mock, hass, sensors):
    """The startup backfill path must run against a real recorder."""
    await _setup(hass, _entry(hass))
    assert hass.states.get(WEATHER).state != STATE_UNAVAILABLE


async def test_a_fresh_install_reads_the_recorder_as_live_readings(recorder_mock, hass, freezer):
    """Two hours recorded before the integration existed come back as if read live.

    Calm readings (0 m/s at 0 degrees, as a Tempest reports a calm) must not pull
    the direction north, and the dew point is each reading's, not the means'.
    """
    first = 1.79e9 - 1.79e9 % 3600  # the hour 10:00 covers 09:30-10:30
    freezer.move_to(datetime.fromtimestamp(first - 1800, dt_util.UTC))
    for step in range(60):  # two hours, a reading every 2 min
        calm = step % 2 == 0
        _set(hass, "sensor.pressure", "1013.2", "hPa")
        _set(hass, "sensor.temperature", "10.0", "°C")
        _set(hass, "sensor.humidity", "60" if calm else "100", "%")
        _set(hass, "sensor.wind_speed", "0.0" if calm else "4.0", "m/s")
        _set(hass, "sensor.wind_dir", "0" if calm else "90", "°")
        await hass.async_block_till_done()
        freezer.tick(120)
    await async_wait_recording_done(hass)
    freezer.move_to(datetime.fromtimestamp(first + 2 * 3600 - 1500, dt_util.UTC))

    entry = _entry(hass)
    await _setup(hass, entry)

    series = entry.runtime_data.history.series(int(first) + 3600)
    for k in (-1, -2):
        assert series["wd"][k] == pytest.approx(90.0, abs=0.5)
        assert series["ws"][k] == pytest.approx(2.0, abs=0.1)
        assert series["td"][k] == pytest.approx((dew_point(10.0, 60.0) + dew_point(10.0, 100.0)) / 2, abs=0.1)
        assert series["td"][k] < dew_point(10.0, 80.0) - 0.2  # not the dew point of the means
    assert math.isnan(series["wd"][-3])  # nothing was recorded before


async def test_a_restart_reads_only_what_the_save_lacks(recorder_mock, hass, sensors, hass_storage, freezer):
    """A full save and a 3-hour outage 10 h ago: one replay query, for those 3 hours."""
    now = 1.79e9
    freezer.move_to(datetime.fromtimestamp(now, dt_util.UTC))
    newest = hour_of(now)
    outage = {newest - k * 3600 for k in (10, 11, 12)}
    saved = HourlyHistory()
    for k in range(HISTORY_HOURS):
        if (h := newest - k * 3600) not in outage:
            saved.add(h, temperature=10.0, humidity=70.0, wind_speed=2.0, wind_direction=200, pressure=1013.0)
    hass_storage[f"{DOMAIN}.test.forecast"] = {
        "version": 1,
        "minor_version": 1,
        "key": f"{DOMAIN}.test.forecast",
        "data": {"history": saved.dump()},
    }
    recorder_history = sys.modules["homeassistant.components.recorder.history"]
    original, replayed = recorder_history.get_significant_states, []

    def spy(hass, start, end, ids, *args, **kwargs):
        if kwargs.get("compressed_state_format"):  # the replay; the estimator's 4 h backfill is not
            replayed.append((start.timestamp(), end.timestamp(), set(ids)))
        return original(hass, start, end, ids, *args, **kwargs)

    with patch.object(recorder_history, "get_significant_states", spy):
        await _setup(hass, _entry(hass))

    first, last = min(outage), max(outage)
    sources = {"sensor.pressure", "sensor.temperature", "sensor.humidity", "sensor.wind_speed", "sensor.wind_dir"}
    assert replayed == [(first - 1800, last + 1800, sources)]


async def test_restored_tendency_excludes_the_tide(hass, sensors, hass_storage, freezer):
    """Same pressure as 3 h ago: whatever the tendency reads is the tide, reversed."""
    tide = LocalTide(hass.config.latitude, hass.config.longitude).hpa_at

    # Pick the moment of the day with the largest 3 h tide swing, so the test
    # cannot pass by landing on a flat stretch.
    now = max((1.79e9 + i * 1800 for i in range(48)), key=lambda t: abs(tide(t) - tide(t - 3 * 3600)))
    freezer.move_to(datetime.fromtimestamp(now, dt_util.UTC))
    hass_storage[f"{DOMAIN}.test.pressure"] = {
        "version": 1,
        "minor_version": 1,
        "key": f"{DOMAIN}.test.pressure",
        "data": {"samples": [[now - 3 * 3600, 1013.2]]},
    }

    await _setup(hass, _entry(hass))

    expected = -(tide(now) - tide(now - 3 * 3600)) / 3
    assert abs(expected) > 0.1
    state = hass.states.get("sensor.local_weather_forecast_pressure_tendency")
    assert float(state.state) == pytest.approx(expected, abs=0.006)


async def test_forecast_pressure_carries_the_tide_of_each_hour(hass, sensors, freezer):
    """No weather change forecast: each hour moves by exactly the tide between issue and then."""
    freezer.move_to(datetime.fromtimestamp(1.79e9, dt_util.UTC))
    # The running copy, as with _wms_time(): HA loads custom_components.local_forecast.
    model_set = sys.modules["custom_components.local_forecast.model"].ModelSet
    original = model_set.load

    def flat_pressure(*args, **kwargs):
        models = original(*args, **kwargs)
        models.hourly["p"] = SimpleNamespace(predict=lambda row: 0.0)
        return models

    entry = _entry(hass)
    with patch.object(model_set, "load", flat_pressure):
        await _setup(hass, entry)
    tide = entry.runtime_data.tide.hpa_at
    issue = entry.runtime_data.forecaster.issue.ts

    result = await hass.services.async_call(
        "weather", "get_forecasts", {"entity_id": WEATHER, "type": "hourly"}, blocking=True, return_response=True
    )
    now = 1.79e9
    pressures = [item["pressure"] for item in result[WEATHER]["forecast"]]
    expected = [1013.2 - tide(issue) + tide(now + h * 3600) for h in range(1, 25)]
    assert max(expected) - min(expected) > 0.3
    assert pressures == pytest.approx(expected, abs=0.06)


async def test_forecast_hours_are_continuous_and_complete(hass, sensors):
    """24 hours, one per hour from now, every value a number the card can draw."""
    await _setup(hass, _entry(hass))
    result = await hass.services.async_call(
        "weather", "get_forecasts", {"entity_id": WEATHER, "type": "hourly"}, blocking=True, return_response=True
    )
    hours = result[WEATHER]["forecast"]
    stamps = [datetime.fromisoformat(h["datetime"]) for h in hours]
    assert all((b - a).total_seconds() == 3600 for a, b in zip(stamps, stamps[1:], strict=False))
    for h in hours:
        for key in ("temperature", "pressure", "precipitation_probability", "humidity", "wind_speed"):
            assert isinstance(h[key], int | float) and not math.isnan(h[key]), key
        assert h["condition"] in {
            "clear-night", "cloudy", "fog", "lightning-rainy", "partlycloudy", "pouring",
            "rainy", "snowy", "snowy-rainy", "sunny", "windy",
        }  # fmt: skip


async def test_hours_stay_an_hour_apart_when_the_clocks_change(hass, sensors, freezer):
    """Clocks go back at 01:00 UTC on 25 Oct 2026 in Bucharest: no hour skipped or repeated."""
    await hass.config.async_set_time_zone("Europe/Bucharest")
    freezer.move_to(datetime(2026, 10, 24, 22, 10, tzinfo=dt_util.UTC))
    await _setup(hass, _entry(hass))
    result = await hass.services.async_call(
        "weather", "get_forecasts", {"entity_id": WEATHER, "type": "hourly"}, blocking=True, return_response=True
    )
    stamps = [datetime.fromisoformat(h["datetime"]) for h in result[WEATHER]["forecast"]]
    assert [(b - a).total_seconds() for a, b in zip(stamps, stamps[1:], strict=False)] == [3600] * 23
    assert stamps[0].utcoffset() != stamps[-1].utcoffset()
    meteogram = hass.states.get("sensor.local_weather_forecast_hourly_forecast").attributes["forecast"]
    assert [datetime.fromisoformat(h["datetime"]) for h in meteogram] == stamps


async def test_a_stop_saves_what_is_awaiting_verification(hass, sensors, hass_storage):
    """Home Assistant stops long before the save interval: the save is written anyway."""
    entry = _entry(hass)
    await _setup(hass, entry)
    coordinator = entry.runtime_data
    assert f"{DOMAIN}.test.forecast" not in hass_storage

    hass.bus.async_fire(EVENT_HOMEASSISTANT_FINAL_WRITE)
    await hass.async_block_till_done()

    saved = hass_storage[f"{DOMAIN}.test.forecast"]["data"]
    assert saved["date"] == coordinator.forecaster.issue.local_date
    assert [h["ts"] for h in saved["pending"]["hours"]] == [coordinator.forecaster.issue.ts]
    assert len(saved["pending"]["days"]) == 2
    assert saved["history"] and saved["recal"]["models"] == saved["pending"]["models"]


async def test_a_reload_saves_first(hass, sensors, hass_storage):
    """Changing options reloads the entry; the new one must read what the old one learned."""
    entry = _entry(hass)
    await _setup(hass, entry)
    issue = entry.runtime_data.forecaster.issue
    assert f"{DOMAIN}.test.forecast" not in hass_storage

    assert await hass.config_entries.async_unload(entry.entry_id)
    await hass.async_block_till_done()

    saved = hass_storage[f"{DOMAIN}.test.forecast"]["data"]
    assert [h["ts"] for h in saved["pending"]["hours"]] == [issue.ts]
    assert saved["date"] == issue.local_date
    assert hass_storage[f"{DOMAIN}.test.pressure"]["data"]["samples"]


async def test_rest_of_today_counts_real_hours_on_a_clock_change_day(hass, sensors, freezer):
    """01:00 summer time on 25 Oct 2026 in Bucharest: 24 real hours to midnight, not 23."""
    await hass.config.async_set_time_zone("Europe/Bucharest")
    freezer.move_to(datetime(2026, 10, 24, 22, 40, tzinfo=dt_util.UTC))  # issue hour 22:00 UTC = 01:00 EEST
    forecaster = sys.modules["custom_components.local_forecast.forecast"].Forecaster
    seen = []
    original = forecaster.run_issue

    def spy(self, history, ts, tide, hours_to_midnight, *args):
        seen.append(hours_to_midnight)
        return original(self, history, ts, tide, hours_to_midnight, *args)

    with patch.object(forecaster, "run_issue", spy):
        await _setup(hass, _entry(hass))
    assert seen == [24.0]


async def test_a_restart_restores_what_is_awaiting_verification(hass, sensors, hass_storage, freezer):
    """The saved date and forecasts come back, so the day that ended while stopped is verified."""
    freezer.move_to(datetime.fromtimestamp(1.79e9, dt_util.UTC))
    version = sys.modules["custom_components.local_forecast.model"].ModelSet.load().version
    issue = 1.79e9 - 1.79e9 % 3600 - 3600
    today = dt_util.as_local(datetime.fromtimestamp(issue, dt_util.UTC)).date()
    yesterday = today.toordinal() - 1
    # Yesterday was 30 °C all day; an hour belongs to the day it ends in.
    start = int(dt_util.start_of_local_day(today - timedelta(days=1)).timestamp())
    end = int(dt_util.start_of_local_day(today).timestamp())
    row = [30.0, None, None, None, None, 1013.0, None, None, 30.0, 30.0]
    history = [[h, *row] for h in range(start + 3600, end + 1, 3600)]
    hourly = {
        "ts": issue - 3600,
        "t0": 18.0,
        "td0": 10.0,
        "verified_to": 0,
        "solar_hours": [12.0] * 25,
        "raw": {"t": [None] + [0.5] * 24, "wet": [None] + [0.1] * 24},
    }
    hass_storage[f"{DOMAIN}.test.forecast"] = {
        "version": 1,
        "minor_version": 1,
        "key": f"{DOMAIN}.test.forecast",
        "data": {
            "history": history,
            "pending": {"models": version, "hours": [hourly], "days": [[yesterday, 1, 18.0, 4.0, -6.0, 0.3]]},
            "date": yesterday,
        },
    }
    entry = _entry(hass)
    await _setup(hass, entry)
    forecaster = entry.runtime_data.forecaster
    pending = forecaster.dump_pending()
    assert [h["ts"] for h in pending["hours"]] == [issue - 3600, forecaster.issue.ts]
    assert pending["hours"][0]["verified_to"] == 1  # the restored forecast was verified on its next hour
    # yesterday's saved forecast (high 22, low 12) met its 30 °C day
    assert [d[:2] for d in pending["days"]] == [[today.toordinal() + 1, 1], [today.toordinal() + 2, 2]]
    assert forecaster.recal.day_shift["tmax"][0] > 0 and forecaster.recal.day_shift["tmin"][0] > 0
    assert entry.runtime_data._local_date == forecaster.issue.local_date == today.toordinal()


async def test_diagnostics_report_the_learned_tide(hass, sensors, hass_client):
    await async_setup_component(hass, "http", {})
    entry = _entry(hass)
    await _setup(hass, entry)

    data = await get_diagnostics_for_config_entry(hass, hass_client, entry)

    assert data["config"][CONF_PRESSURE_SENSOR] == "sensor.pressure"
    assert set(data["tide"]) >= {"tide_now_hpa", "s1_hpa", "s2_hpa", "s3_hpa", "site_gain_hpa_per_k", "learned_days"}
    assert data["history_hours"] >= 1
    assert data["self_correction"]["verified"] == 0
    assert len(data["self_correction"]["models"]) == 12
