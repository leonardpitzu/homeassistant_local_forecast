"""Weather entity for Local Weather Forecast.

The dashboard face of the integration: condition, current values, and the
hourly / daily forecasts weather cards ask for.  All numbers come from the
coordinator; this module only shapes them for Home Assistant.
"""

from __future__ import annotations

from collections.abc import Hashable
from datetime import datetime
import logging

from homeassistant.components.weather import (
    ATTR_WEATHER_APPARENT_TEMPERATURE,
    ATTR_WEATHER_DEW_POINT,
    ATTR_WEATHER_HUMIDITY,
    ATTR_WEATHER_PRESSURE,
    ATTR_WEATHER_TEMPERATURE,
    ATTR_WEATHER_WIND_BEARING,
    ATTR_WEATHER_WIND_SPEED,
    Forecast,
    WeatherEntity,
    WeatherEntityFeature,
)
from homeassistant.const import UnitOfPressure, UnitOfSpeed, UnitOfTemperature
from homeassistant.core import HomeAssistant, callback
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback

from .const import PUBLISH_INTERVAL_SECONDS
from .coordinator import (
    ForecastResult,
    LocalForecastConfigEntry,
    LocalForecastCoordinator,
    hours_after,
)
from .entity import LocalForecastEntity

_LOGGER = logging.getLogger(__name__)


async def async_setup_entry(
    hass: HomeAssistant,
    entry: LocalForecastConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up the Local Weather Forecast weather entity."""
    async_add_entities([LocalForecastWeather(entry.runtime_data)])


class LocalForecastWeather(LocalForecastEntity, WeatherEntity):
    """Local weather forecast entity."""

    # Cards show the condition and the temperature; those publish at once,
    # the rest (wind, humidity, pressure, attributes) at most every 5 min.
    _publish_every = PUBLISH_INTERVAL_SECONDS
    # The condition is the history worth keeping.  The numbers are the source
    # sensors' (recorded there) or derived from them, and recording them stored
    # a fresh ~700 B attribute row with nearly every state.
    _unrecorded_attributes = frozenset(
        {
            ATTR_WEATHER_TEMPERATURE,
            ATTR_WEATHER_APPARENT_TEMPERATURE,
            ATTR_WEATHER_DEW_POINT,
            ATTR_WEATHER_HUMIDITY,
            ATTR_WEATHER_PRESSURE,
            ATTR_WEATHER_WIND_BEARING,
            ATTR_WEATHER_WIND_SPEED,
            "pressure_trend",
            "pressure_acceleration",
            "front_warm",
            "front_cold",
            "front_occluded",
            "dew_depression",
            "wet_bulb",
            "wind_force",
            "wind_force_description",
            "next_hour_condition",
            "next_hour_precip_probability",
            "precip_probability_6h",
        }
    )
    _attr_has_entity_name = True
    _attr_name = None
    _attr_native_temperature_unit = UnitOfTemperature.CELSIUS
    _attr_native_pressure_unit = UnitOfPressure.HPA
    _attr_native_wind_speed_unit = UnitOfSpeed.METERS_PER_SECOND
    _attr_supported_features = WeatherEntityFeature.FORECAST_HOURLY | WeatherEntityFeature.FORECAST_DAILY

    def __init__(self, coordinator: LocalForecastCoordinator) -> None:
        """Bind the entity to its coordinator and device."""
        super().__init__(coordinator)
        self._attr_unique_id = f"{coordinator.config_entry.entry_id}_weather"
        self._attr_device_info = coordinator.device_info

    @property
    def _data(self) -> ForecastResult | None:
        return self.coordinator.data

    @callback
    def _handle_coordinator_update(self) -> None:
        """Push every refresh to forecast subscriptions; the state as it is due."""
        self.coordinator.config_entry.async_create_task(self.hass, self.async_update_listeners(None), eager_start=False)
        super()._handle_coordinator_update()

    def _publish_key(self) -> Hashable:
        return (self.condition, self.native_temperature)

    # ------------------------------------------------------------------
    #  Current conditions
    # ------------------------------------------------------------------

    @property
    def available(self) -> bool:
        """Only claim a state once real sensor data has been ingested."""
        return super().available and self._data is not None

    @property
    def condition(self) -> str | None:
        return self._data.condition if self._data else None

    @property
    def native_temperature(self) -> float | None:
        return self._data.temperature if self._data else None

    @property
    def native_apparent_temperature(self) -> float | None:
        return self._data.apparent_temperature if self._data else None

    @property
    def native_pressure(self) -> float | None:
        return self._data.pressure if self._data else None

    @property
    def humidity(self) -> float | None:
        return self._data.humidity if self._data else None

    @property
    def native_wind_speed(self) -> float | None:
        return self._data.wind_speed if self._data else None

    @property
    def wind_bearing(self) -> float | None:
        return self._data.wind_bearing if self._data else None

    @property
    def native_dew_point(self) -> float | None:
        return self._data.dew_point if self._data else None

    @property
    def extra_state_attributes(self) -> dict:
        """Attributes built once per pipeline run (Developer Tools, templates)."""
        return self._data.attributes if self._data else {}

    # ------------------------------------------------------------------
    #  Forecast services (what weather cards call)
    # ------------------------------------------------------------------

    async def async_forecast_hourly(self) -> list[Forecast] | None:
        """Return the 24-hour forecast."""
        if not (data := self._data) or not data.hourly:
            return None

        # Anchor on when the forecast was computed, not when a card happens to
        # ask, or every entry drifts by up to one refresh interval.
        return [
            Forecast(  # type: ignore[typeddict-unknown-key]
                datetime=hours_after(data.generated, hf.hours_ahead).isoformat(),
                condition=hf.condition,
                native_temperature=hf.temperature,
                humidity=hf.humidity,
                native_pressure=hf.pressure,
                precipitation_probability=hf.precipitation_probability,
                native_precipitation=hf.precipitation_amount,
                native_wind_speed=hf.wind_speed,
                wind_bearing=hf.wind_bearing,
                is_daytime=hf.is_daytime,
            )
            for hf in data.hourly
        ]

    async def async_forecast_daily(self) -> list[Forecast] | None:
        """Today, tomorrow and the day after.

        Today joins what was measured since midnight with the forecast for the
        rest of the day; every day comes from the daily models, reconciled with
        the hourly forecast where the two meet (see forecast.py).
        """
        if not (data := self._data) or not data.hourly or not data.daily:
            return None

        now = data.generated
        days: list[Forecast] = []
        for day in data.daily:
            date = datetime.fromordinal(day.date).date()
            # Humidity and pressure have no daily model: the forecast hours that
            # fall on the day stand for it.
            near = [h for h in data.hourly if hours_after(now, h.hours_ahead).date() == date]
            near = near or data.hourly[-1:]
            # Today is dated now, so the card never treats it as past; the
            # other days at noon.
            when = (
                now.replace(microsecond=0)
                if date == now.date()
                else datetime(date.year, date.month, date.day, 12, tzinfo=now.tzinfo)
            )
            days.append(
                Forecast(  # type: ignore[typeddict-unknown-key]
                    datetime=when.isoformat(),
                    condition=day.condition,
                    native_temperature=day.temperature,
                    native_templow=day.templow,
                    precipitation_probability=day.precipitation_probability,
                    native_precipitation=day.precipitation_amount,
                    humidity=_mean([h.humidity for h in near]),
                    native_pressure=_mean([h.pressure for h in near], 1),
                    native_wind_speed=day.wind_speed,
                    wind_bearing=data.hourly[0].wind_bearing,
                    is_daytime=True,
                )
            )

        _LOGGER.debug("Daily forecast: %d day(s)", len(days))
        return days


def _mean(values: list[float | None], ndigits: int | None = None) -> float | None:
    """Rounded mean of one channel, or None when that channel is not measured."""
    if not values or None in values:
        return None
    return round(sum(values) / len(values), ndigits)
