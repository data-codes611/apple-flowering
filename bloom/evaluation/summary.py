import pandas as pd
import numpy as np
from .comparisons import changes, exclusions, local, retention, temperature
from .robustness import alternatives, calibration, paired, selection, transfer
from .metrics import select


def evaluate(output):
    from .diagnostics import diagnostics

    def load(name):
        return pd.read_csv(output / (name + ".csv.gz"))

    weekly = load("weekly")
    annual = load("annual")
    complete = select(weekly, 100).reset_index(drop=True)
    recent = weekly[weekly.year > 2022]
    inputs = load("inputs")
    raw = load("calendar")
    for d, expected in [(complete, 20240), (annual, 63635), (weekly, 323840), (recent, 85120)]:
        assert (
            len(d) == expected
            and not d.duplicated(["year", "day", "sid", "kind", "scenario"]).any()
        )
        assert d.groupby(["sid", "year", "kind", "scenario"]).size().eq(5).all()
        assert set(d.day) == {86, 93, 100, 107, 114}
    assert not set(complete.sid) & set(annual.sid)
    assert (complete.doy - complete.day).between(7, 13).sum() == 3763
    for d in (raw, inputs):
        cols = ["year", "day", "sid", "doy"]
        assert d[cols].equals(complete[cols])
    assert np.allclose(complete.css, inputs.css, atol=1.0e-4, rtol=0)
    assert np.allclose(raw.css, inputs.stamp, atol=1.0e-4, rtol=0)
    path = output / "metrics"
    path.mkdir(exist_ok=True)
    temperature(path, complete, raw)
    local(path, inputs)
    changes(path, inputs)
    retention(path, recent)
    exclusions(path, load("exclusions"))
    calibration(path, complete)
    paired(path, weekly)
    alternatives(path, inputs, recent)
    transfer(path, load("draws"), load("holdout"), annual)
    selection(path, complete)
    diagnostics(path, load("daily"), recent, annual)
