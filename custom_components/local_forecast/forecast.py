"""The forecast: trained models over the station's own hourly history.

Once per hour (an "issue") every model is evaluated on the features of the
last closed hour: 24 hourly leads, the rest of today and the next two calendar
days.  Between issues the published hours are re-anchored on the current time
by linear interpolation between leads, so entries stay at "now + k hours" as
the cards have always shown them.

What each model says, and how it reaches the card:
  temperature, dew point, pressure   a change from now (pressure with the
                                      station's tide removed, added back for
                                      the hour it is shown at)
  wind speed                          the value itself
  rain                                chance of a wet hour, and mm if wet
  cloud, fog, thunder                 cover 0..1 and chances, for the icon
  daily high / low, rain day          from their own daily models, not from
                                      aggregated hours; today joins what was
                                      measured since midnight with the rest-of-
                                      today model, and every day is reconciled
                                      with the hourly forecast where they meet

Every hourly and daily number the station can verify is corrected by the
bounded self-correction in recal.py.

No Home Assistant dependencies — pure Python + math.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import math

from .const import RAIN_HEAVY, WET_BULB_MIX_UPPER, WET_BULB_SNOW, WIND_STRONG
from .features import base, daily_row, hourly_row, rh_from, solar
from .history import HourlyHistory
from .model import ModelSet
from .recal import Recalibrator
from .state_estimator import wet_bulb_stull

LEADS = 24
_HOUR = 3600


# Icon thresholds, set on out-of-fold forecasts for 280 stations the models
# never saw (tools/forecaster/score.py).  Rain and cloud are frequency-
# matched: the rainy / cloudy icon shows as often as rain (>= 0.2 mm measured)
# or cloud happens, so the icons are neither too wet nor too dry.  Fog and
# thunder cannot be placed in the right hour (about 1 in 4 fog icons and 1 in
# 8 thunder icons would be right), so they show less often than they happen:
# fog from 20 % (0.9 % of hours against 1.5 % fog), thunder from 30 % (almost
# never).  A thunder DAY is predictable (AUC 0.84) and shows from 30 % (36 %
# right).
@dataclass(frozen=True)
class Thresholds:
    rain: float
    thunder: float
    fog: float
    cloudy: float
    partly: float


HOURLY_ICONS = Thresholds(rain=0.20, thunder=0.30, fog=0.20, cloudy=0.54, partly=0.46)
DAILY_ICONS = Thresholds(rain=0.42, thunder=0.30, fog=1.01, cloudy=0.63, partly=0.45)
HEAVY_DAY_MM = 25.0  # a wet day this heavy shows as pouring

# Where the daily forecast meets the hourly one.  When the hours cover the part
# of a day where its high (13-17 h local) or low (04-08 h) usually falls, the
# daily value is averaged with the hours' extreme; then it is clamped so a
# high is never below one of its own hours (nor a low above).  On 24 held-out
# stations this was the best or equal choice for both (low: -1.6 % error,
# better at 16 of 24), and it halves the visible disagreement.
WARM_HOURS = range(13, 18)
COLD_HOURS = range(4, 9)

# The estimator calls fog on saturated, calm air, which alone shows fog 8x as
# often as it happens (wet overcast is saturated and calm too).  So the current
# fog also needs the fog model's next-hour chance at the hourly fog icon's
# threshold, and "now" never says fog while the next hour says cloudy.  Out of
# fold at 230 airports: fog shown 0.9 % of hours against 1.5 % seen (a 5 % veto
# showed 5.0 %), right when called 27 % (15 %), real fog caught 15 % (50 %).


@dataclass
class HourForecast:
    """One hour of forecast output."""

    hours_ahead: int
    condition: str  # HA condition string (drives the icon)
    temperature: float  # °C
    humidity: float | None  # %, None without a humidity sensor
    pressure: float  # hPa
    precipitation_probability: int  # 0-100
    precipitation_amount: float  # mm expected in this hour
    wind_speed: float | None  # m/s, None without a wind-speed sensor
    wind_bearing: float | None  # degrees, None without a wind-direction sensor
    is_daytime: bool = True  # day/night flag for icon variants


@dataclass
class DayForecast:
    """A whole local calendar day (today: measured so far + the rest)."""

    date: int  # proleptic ordinal of the local date
    condition: str
    temperature: float
    templow: float
    precipitation_probability: int
    precipitation_amount: float
    wind_speed: float | None


@dataclass
class Sensors:
    """Which optional channels the station really has."""

    humidity: bool = False
    wind: bool = False
    wind_direction: bool = False
    rain: bool = False


@dataclass
class Observed:
    """What the station measured today, since local midnight."""

    high: float
    low: float
    rain_mm: float | None  # None without a rain sensor


@dataclass
class Issue:
    """Everything the models said at one issue hour."""

    ts: int
    local_date: int  # ordinal of the local date the issue hour falls on
    t0: float
    td0: float
    p0: float  # tide removed
    leads: dict[str, list[float]] = field(default_factory=dict)  # index = lead (0 unused)
    raw: dict[str, list[float]] = field(default_factory=dict)  # before self-correction
    days: dict[int, dict[str, float]] = field(default_factory=dict)
    raw_days: dict[int, dict[str, float]] = field(default_factory=dict)
    verified_to: int = 0  # last lead already learned from
    solar_hours: list[float] = field(default_factory=list)  # local solar time of each lead


def condition(
    *,
    rain: float,
    thunder: float,
    fog: float,
    cloud: float,
    heavy: bool,
    temperature: float,
    humidity: float | None,
    wind: float | None,
    daytime: bool,
    icons: Thresholds = HOURLY_ICONS,
) -> str:
    """The icon for one hour (or one day) from the models' outputs."""
    if rain >= icons.rain:
        if thunder >= icons.thunder:
            return "lightning-rainy"
        wb = wet_bulb_stull(temperature, humidity if humidity is not None else 90.0)
        if wb <= WET_BULB_SNOW:
            return "snowy"
        if wb <= WET_BULB_MIX_UPPER:
            return "snowy-rainy"
        return "pouring" if heavy else "rainy"
    if fog >= icons.fog:
        return "fog"
    if wind is not None and wind >= WIND_STRONG:
        return "windy"
    if cloud >= icons.cloudy:
        return "cloudy"
    if cloud >= icons.partly:
        return "partlycloudy"
    return "sunny" if daytime else "clear-night"


class Forecaster:
    """Trained-model forecaster for one station."""

    def __init__(self, models: ModelSet, lat: float, lon: float, elev_m: float) -> None:
        self.models = models
        self.lat, self.lon, self.elev = lat, lon, elev_m
        self.recal = Recalibrator()
        self.issue: Issue | None = None
        self._pending: list[Issue] = []  # issues waiting to be verified
        # Latest forecast made for each (local date, days ahead): verified once
        # that date is over.  Both are persisted (dump_pending).
        self._day_snaps: dict[tuple[int, int], tuple[float, dict[str, float]]] = {}

    # ------------------------------------------------------------------
    #  Issue: evaluate every model once per hour
    # ------------------------------------------------------------------

    def run_issue(
        self,
        history: HourlyHistory,
        ts: int,
        tide: Callable[[float], float],
        hours_to_midnight: float,
        local_date: int,
        sensors: Sensors,
    ) -> Issue | None:
        """Evaluate the models at issue hour ``ts`` (blocking; a few hundred ms)."""
        series = history.series(ts)
        f = base(series, ts, self.lat, self.lon, self.elev, tide)
        if f["t0"] != f["t0"] or f["p0"] != f["p0"]:
            return None
        hourly = self.models.hourly
        wanted = ["t", "p", "wet", "rain", "cloud", "fog", "ts"]
        if sensors.humidity:
            wanted.append("td")
        if sensors.wind:
            wanted.append("ws")
        issue = Issue(ts=ts, local_date=local_date, t0=f["t0"], td0=f["td0"], p0=f["p0"])
        issue.solar_hours = self._solar_hours(ts)
        for k in wanted:
            issue.raw[k] = [math.nan] * (LEADS + 1)
        for lead in range(1, LEADS + 1):
            row = hourly_row(f, ts, lead, self.lat, self.lon)
            for k in wanted:
                issue.raw[k][lead] = hourly[k].predict(row)
        sh = issue.solar_hours
        issue.leads = {
            k: [self.recal.hourly(k, lead, v, sh[lead]) for lead, v in enumerate(vals)] for k, vals in issue.raw.items()
        }
        daily = self.models.daily
        # 0 is the rest of today.  Day 3 covers the half hour after midnight,
        # when the newest closed hour still belongs to yesterday and "the day
        # after tomorrow" is 3 days out.
        for offset in (0, 1, 2, 3):
            row = daily_row(f, ts, offset, hours_to_midnight, self.lat, self.lon)
            raw = {k: m.predict(row) for k, m in daily.items() if k != "wsday" or sensors.wind}
            issue.raw_days[offset] = raw
            issue.days[offset] = {k: self.recal.daily(k, offset, v) for k, v in raw.items()}
            if 1 <= offset <= 2:
                self._day_snaps[(local_date + offset, offset)] = (issue.t0, raw)
        self._day_snaps = {k: v for k, v in self._day_snaps.items() if k[0] >= local_date - 1}
        self.issue = issue
        # A restart within the hour issues it again: the new one replaces the saved one.
        self._pending = [i for i in self._pending if i.ts != ts and ts - i.ts <= LEADS * _HOUR]
        self._pending.append(issue)
        return issue

    def fog_unlikely(self) -> bool:
        """Whether the fog model's next-hour chance is below the hourly fog icon's threshold."""
        issue = self.issue
        return issue is not None and "fog" in issue.leads and issue.leads["fog"][1] < HOURLY_ICONS.fog

    def sky_now(self) -> str | None:
        """The cloud model's next-hour sky, cut like the hourly icons: "clear", "partly" or "cloudy".

        For the current condition when the station cannot see the sky (night,
        dusk, no solar sensor).  Out of fold at 217 airports, sun below the
        horizon, it is right 64 % of the time (3 classes) against 50 % for the
        dew-point rule, better at 195 of them (tools/forecaster/sky_current.py).
        None before the first issue.
        """
        issue = self.issue
        if issue is None or "cloud" not in issue.leads:
            return None
        cloud = issue.leads["cloud"][1]
        if cloud != cloud:  # NaN
            return None
        if cloud >= HOURLY_ICONS.cloudy:
            return "cloudy"
        return "partly" if cloud >= HOURLY_ICONS.partly else "clear"

    # ------------------------------------------------------------------
    #  Self-correction: verify what has been observed since
    # ------------------------------------------------------------------

    def verify(self, history: HourlyHistory, now_issue: int, sensors: Sensors) -> None:
        """Learn from every pending forecast whose hour has now been observed."""
        series = history.series(now_issue)
        n = len(series["t"])

        def obs(ch: str, hour: int) -> float:
            k = (now_issue - hour) // _HOUR
            return series[ch][n - 1 - k] if 0 <= k < n else math.nan

        for issue in self._pending:
            last = min(LEADS, (now_issue - issue.ts) // _HOUR)
            for lead in range(issue.verified_to + 1, last + 1):
                hour = issue.ts + lead * _HOUR
                sh = issue.solar_hours[lead]
                learn = self.recal.learn_hourly
                learn("t", lead, issue.t0 + issue.raw["t"][lead], obs("t", hour), sh)
                if "td" in issue.raw and issue.td0 == issue.td0:
                    learn("td", lead, issue.td0 + issue.raw["td"][lead], obs("td", hour), sh)
                if "ws" in issue.raw:
                    learn("ws", lead, issue.raw["ws"][lead], obs("ws", hour), sh)
                if sensors.rain:
                    learn("wet", lead, issue.raw["wet"][lead], obs("wet", hour), sh)
            issue.verified_to = max(issue.verified_to, last)

    def verify_day(self, local_date: int, high: float, low: float, wet: float | None) -> None:
        """Learn from a finished calendar day, once per forecast range."""
        for offset in (1, 2):
            snap = self._day_snaps.pop((local_date, offset), None)
            if snap is None:
                continue
            t0, raw = snap
            self.recal.learn_daily("tmax", offset, t0 + raw["tmax"], high)
            self.recal.learn_daily("tmin", offset, t0 + raw["tmin"], low)
            if wet is not None:
                self.recal.learn_daily("wetday", offset, raw["wetday"], wet)

    # ------------------------------------------------------------------
    #  Publish: hours re-anchored on "now", days as forecast
    # ------------------------------------------------------------------

    def hours(
        self,
        now: float,
        tide: Callable[[float], float],
        sensors: Sensors,
        wind_bearing: float | None,
        hours: int = LEADS,
    ) -> list[HourForecast]:
        issue = self.issue
        if issue is None:
            return []
        out: list[HourForecast] = []
        for k in range(1, hours + 1):
            target = now + k * _HOUR
            x = max(1.0, min(float(LEADS), (target - issue.ts) / _HOUR))
            lo = int(x)
            hi = min(LEADS, lo + 1)
            w = x - lo

            def at(key: str, _lo: int = lo, _hi: int = hi, _w: float = w) -> float:
                vals = issue.leads[key]
                return vals[_lo] + _w * (vals[_hi] - vals[_lo])

            temp = issue.t0 + at("t")
            humidity = None
            if "td" in issue.leads and issue.td0 == issue.td0:
                td = min(temp, issue.td0 + at("td"))
                humidity = max(1.0, min(100.0, rh_from(temp, td)))
            wind = max(0.0, at("ws")) if "ws" in issue.leads else None
            rain = min(1.0, max(0.0, at("wet")))
            mm_if_wet = max(0.0, at("rain"))
            _h, sun, *_ = solar(target, self.lat, self.lon)
            daytime = sun > -0.833
            out.append(
                HourForecast(
                    hours_ahead=k,
                    condition=condition(
                        rain=rain,
                        thunder=at("ts"),
                        fog=at("fog"),
                        cloud=at("cloud"),
                        heavy=mm_if_wet >= RAIN_HEAVY,
                        temperature=temp,
                        humidity=humidity,
                        wind=wind,
                        daytime=daytime,
                    ),
                    temperature=round(temp, 1),
                    humidity=None if humidity is None else round(humidity),
                    pressure=round(issue.p0 + at("p") + tide(target), 1),
                    precipitation_probability=round(100 * rain),
                    precipitation_amount=round(rain * mm_if_wet, 1),
                    wind_speed=None if wind is None else round(wind, 1),
                    wind_bearing=wind_bearing if sensors.wind_direction else None,
                    is_daytime=daytime,
                )
            )
        return out

    def days(
        self,
        sensors: Sensors,
        humidity_now: float | None,
        today: int,
        hourly: list[HourForecast],
        hour_local: list[tuple[int, int]],
        seen: Observed | None,
    ) -> list[DayForecast]:
        """Today, tomorrow and the day after (``today`` is a local date ordinal).

        ``hourly`` are the published hours and ``hour_local`` the local (date
        ordinal, clock hour) of each; ``seen`` is what was measured today so far.
        """
        issue = self.issue
        if issue is None:
            return []
        out = []
        for date in (today, today + 1, today + 2):
            d = issue.days.get(date - issue.local_date)
            if d is None:
                continue
            high, low = issue.t0 + d["tmax"], issue.t0 + d["tmin"]
            on_day = [(h.temperature, hr) for h, (hd, hr) in zip(hourly, hour_local, strict=True) if hd == date]
            if on_day:
                temps = [t for t, _ in on_day]
                if sum(hr in WARM_HOURS for _, hr in on_day) == len(WARM_HOURS):
                    high = (high + max(temps)) / 2
                if sum(hr in COLD_HOURS for _, hr in on_day) == len(COLD_HOURS):
                    low = (low + min(temps)) / 2
                # never contradict the hourly forecast on the same card
                high, low = max(high, max(temps)), min(low, min(temps))
            if date == today and seen is not None:
                high, low = max(high, seen.high), min(low, seen.low)
            if low > high:
                high = low = (high + low) / 2
            rain = min(1.0, max(0.0, d["wetday"]))
            mm = rain * max(0.0, d["rainday"])
            if date == today and seen is not None and seen.rain_mm is not None:
                mm += seen.rain_mm
            wind = max(0.0, d["wsday"]) if "wsday" in d else None
            out.append(
                DayForecast(
                    date=date,
                    condition=condition(
                        rain=rain,
                        thunder=d["tsday"],
                        fog=0.0,
                        cloud=d["cloudday"],
                        heavy=d["rainday"] >= HEAVY_DAY_MM,
                        temperature=(high + low) / 2,
                        humidity=humidity_now if sensors.humidity else None,
                        wind=wind,
                        daytime=True,
                        icons=DAILY_ICONS,
                    ),
                    temperature=round(high, 1),
                    templow=round(low, 1),
                    precipitation_probability=round(100 * rain),
                    precipitation_amount=round(mm, 1),
                    wind_speed=None if wind is None else round(wind, 1),
                )
            )
        return out

    # ------------------------------------------------------------------
    #  Persistence: the self-correction, and the forecasts still waiting
    #  to be verified (a restart must not cost their lesson)
    # ------------------------------------------------------------------

    def _solar_hours(self, ts: int) -> list[float]:
        """Local solar time of each lead of the issue at ``ts``."""
        return [solar(ts + lead * _HOUR, self.lat, self.lon)[0] for lead in range(LEADS + 1)]

    def dump(self) -> dict:
        return {**self.recal.dump(), "models": self.models.version}

    def load(self, data: object) -> None:
        """Restore the self-correction, unless it was learned on other models."""
        if isinstance(data, dict) and data.get("models") == self.models.version:
            self.recal.load(data)

    def dump_pending(self) -> dict:
        """What verify() and verify_day() still need: the raw forecasts not yet verified.

        Only the leads still to verify, each channel as one "v,v,..." line
        (Home Assistant writes its store one value per line); the solar hours
        follow from the issue time.  Called from the event loop while an issue
        may be running in the executor, so it reads copies.
        """
        pending, day_snaps = list(self._pending), list(self._day_snaps.items())
        return {
            "models": self.models.version,
            "hours": [
                {
                    "ts": i.ts,
                    "t0": _num(i.t0),
                    "td0": _num(i.td0),
                    "verified_to": i.verified_to,
                    "raw": {
                        k: ",".join(_text(v) for v in i.raw[k][i.verified_to + 1 :])
                        for k in _VERIFIED_HOURLY
                        if k in i.raw
                    },
                }
                for i in pending
                if i.verified_to < LEADS
            ],
            "days": [
                [date, offset, _num(t0), *(_num(raw.get(k, math.nan)) for k in _VERIFIED_DAILY)]
                for (date, offset), (t0, raw) in day_snaps
            ],
        }

    def load_pending(self, data: object) -> None:
        """Restore dump_pending(), unless it was forecast by other models."""
        if not isinstance(data, dict) or data.get("models") != self.models.version:
            return
        for item in data.get("hours") or []:
            try:
                ts, verified_to, saved = int(item["ts"]), int(item["verified_to"]), item["raw"]
                if "solar_hours" in item:  # 2.1.3 and before: every lead, and the solar hours
                    raw = {k: [_float(v) for v in saved[k]] for k in _VERIFIED_HOURLY if k in saved}
                    solar_hours = [_float(v) for v in item["solar_hours"]]
                else:
                    done = [math.nan] * (verified_to + 1)
                    raw = {k: done + _values(saved[k]) for k in _VERIFIED_HOURLY if k in saved}
                    solar_hours = self._solar_hours(ts)
                issue = Issue(
                    ts=ts,
                    local_date=0,  # not needed to verify
                    t0=_float(item["t0"]),
                    td0=_float(item["td0"]),
                    p0=math.nan,
                    raw=raw,
                    verified_to=verified_to,
                    solar_hours=solar_hours,
                )
            except (KeyError, TypeError, ValueError, AttributeError):
                continue
            n = LEADS + 1
            if (
                issue.t0 == issue.t0
                and {"t", "wet"} <= raw.keys()
                and all(len(v) == n for v in raw.values())
                and len(issue.solar_hours) == n
                and 0 <= issue.verified_to <= LEADS
            ):
                self._pending.append(issue)
        for row in data.get("days") or []:
            try:
                date, offset, t0, *vals = row
                key = (int(date), int(offset))
                snap = (_float(t0), dict(zip(_VERIFIED_DAILY, map(_float, vals), strict=True)))
            except (TypeError, ValueError):
                continue
            if key[1] in (1, 2) and snap[0] == snap[0]:
                self._day_snaps[key] = snap


# What verification reads back from a saved forecast.
_VERIFIED_HOURLY = ("t", "td", "ws", "wet")
_VERIFIED_DAILY = ("tmax", "tmin", "wetday")


def _num(x: float) -> float | None:
    return None if x != x else round(x, 4)


def _float(x: object) -> float:
    return math.nan if x is None else float(x)  # type: ignore[arg-type]


def _text(x: float) -> str:
    """One saved value: four decimals, empty when not forecast."""
    return "" if x != x else repr(round(x, 4))


def _values(line: str) -> list[float]:
    return [float(v) if v else math.nan for v in line.split(",")] if line else []
