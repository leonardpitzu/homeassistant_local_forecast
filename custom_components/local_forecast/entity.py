"""Shared entity base: when a refresh is worth a new state.

The pipeline runs about every 30 s on a chatty station, and every state an
entity writes is a row in the recorder's database, even when only an
attribute moved.  An entity publishes at once when something people see
changes (its key, or its availability); anything else waits until it is
``_publish_every`` seconds old, and then goes out even if no refresh comes.
"""

from __future__ import annotations

from collections.abc import Hashable
import math
import time
from typing import Any

from homeassistant.core import CALLBACK_TYPE, callback
from homeassistant.helpers.event import async_call_later
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from .coordinator import LocalForecastCoordinator


class LocalForecastEntity(CoordinatorEntity[LocalForecastCoordinator]):
    """A coordinator entity that writes its state at most every ``_publish_every`` s."""

    # 0 = every refresh, as a plain CoordinatorEntity does.
    _publish_every: float = 0.0
    _published_at: float = -math.inf
    _published: Any = None
    _publish_timer: CALLBACK_TYPE | None = None

    def _publish_key(self) -> Hashable:
        """What must reach the state the moment it changes; the rest can wait."""
        return None

    def _current_key(self) -> Hashable:
        return (self.available, self._publish_key())

    async def async_added_to_hass(self) -> None:
        """Count the first state, which Home Assistant writes right after this."""
        await super().async_added_to_hass()
        self.async_on_remove(self._cancel_publish_timer)
        self._published_at = time.monotonic()
        self._published = self._current_key()

    @callback
    def _cancel_publish_timer(self) -> None:
        if self._publish_timer is not None:
            self._publish_timer()
            self._publish_timer = None

    @callback
    def _publish(self) -> None:
        self._cancel_publish_timer()
        self._published_at = time.monotonic()
        self._published = self._current_key()
        self.async_write_ha_state()

    @callback
    def _publish_due(self, _now: Any) -> None:
        self._publish_timer = None
        self._publish()

    @callback
    def _handle_coordinator_update(self) -> None:
        """Write now, or once the last state is ``_publish_every`` old."""
        wait = self._published_at + self._publish_every - time.monotonic()
        if wait <= 0 or self._current_key() != self._published:
            self._publish()
        elif self._publish_timer is None:
            self._publish_timer = async_call_later(self.hass, wait, self._publish_due)
