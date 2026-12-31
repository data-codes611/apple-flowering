import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from ..observations import ENDS, seasons
from ..context import center
from ..thermal import thermal
from ..neural.inference import forecast
from ..neural.sampling import pool
from ..neural.training import CORE, CENSORED
from ..controls.regression import (
    fit_regressions,
    fit_weather,
    weather_inputs,
    weather_forecast,
    regression_forecast,
)

from .common import cases, result, write
from .spatial import stress


def scheduled(rows, bags, weights, path):
    main = pool(rows, bags)
    weather = weather_inputs(rows, main[1])
    weekly = []
    annual = []
    for end in ENDS:
        fits = fit_regressions(main, end)
        climate = fit_weather(rows, weather, end)
        for external in (False, True):
            d, x, b = cases(seasons(end), thin=not external, external=external)
            assert d.year.min() > end
            encoded = center(thermal(d, b))
            out = result(d)
            out["number"] = encoded[2][..., 7].sum(1).astype(int)
            weather_forecast(out, x, climate)
            regression_forecast(out, x, encoded, fits, classification=not external)
            for mode in ("full", "sub", "css", "ccss") if external else CORE + CENSORED:
                forecast(
                    out,
                    x,
                    encoded,
                    weights,
                    "heat",
                    end,
                    mode,
                    individual=not external and mode in ("sub", "css"),
                )
            if external:
                forecast(out, x, center(b), weights, "raw", end, "css", "stamp")
                annual.append(out)
            else:
                weekly.append(out)
        print("Scheduled", end, flush=True)
    write(pd.concat(weekly, ignore_index=True), path / "weekly.csv.gz")
    write(pd.concat(annual, ignore_index=True), path / "annual.csv.gz")
    del main, weekly, annual
    stress(weights, fits, climate[0], path)


def calendar(rows, bags, weights, path):
    data = pool(rows, bags, "raw")
    series = []
    for end in ENDS:
        # The raw-date comparison used the same precomputed station histories as training.
        with threadpool_limits(limits=2, user_api="blas"):
            d, x, b = cases(seasons(end))
        out = result(d)
        encoded = center(b)
        tr = rows.year <= end
        out["prior_sd"] = np.sqrt(np.mean((rows.doy[tr] - rows.prior[tr]) ** 2))
        fits = fit_regressions(data, end, classification=False)
        regression_forecast(out, x, encoded, fits, raw=True)
        for mode in CORE:
            forecast(out, x, encoded, weights, "raw", end, mode)
        series.append(out)
        print("Calendar", end, flush=True)
    write(pd.concat(series, ignore_index=True), path / "calendar.csv.gz")


def daily(weights, path):
    d, x, b = cases(range(2023, 2027), days=range(86, 115))
    out = result(d)
    for branch, enc in [("heat", center(thermal(d, b))), ("raw", center(b))]:
        for mode in CORE if branch == "heat" else ("css",):
            forecast(
                out, x, enc, weights, branch, 2022, mode, mode if branch == "heat" else "stamp"
            )
    assert len(out) == 30856
    write(out, path / "daily.csv.gz")
