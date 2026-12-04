# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Garry Boyer
"""Smoke test for the research code that reaches into signewton.codec's private modules (_format,
_reference_decoder) and signewton.prune's (_api): run each such path on a tiny input, so a rename or
layout change in the package fails CI here instead of when the report is next regenerated.

    uv run --project experimental python experimental/smoke.py
"""

import numpy as np
import signewton.codec
import signewton.prune

import make_series_report
import make_time_report
from tslab.flux.adapters import FluxCodec, ideal_quantum
from tslab.prune import baselines


def main():
    rng = np.random.default_rng(0)
    X = np.cumsum(rng.normal(size=(4, 1000)), axis=1)
    X[1] = np.round(X[1], 2)  # one decimal block
    group, infos = FluxCodec(16).encode_group(X)
    assert len(infos) == 4 and all(0 <= i["order"] <= 3 for i in infos), infos
    assert infos[1]["decimal"] and infos[1]["param"] == -2, infos[1]
    assert all(-1074 <= i["param"] <= 1023 for i in infos), infos
    assert np.abs(signewton.codec.decode_group(group).values.reshape(4, 1000) - X).max() < 1e-3

    qt = 0.01
    Xq = np.round(X / qt) * qt
    bits = ideal_quantum([(None, Xq, Xq.min(axis=1), Xq.max(axis=1), qt)])
    assert 0 < bits < 16, bits

    values = X.ravel()
    ticks = np.arange(values.size, dtype=np.int64) * 1_000_000
    ticks[2500:] += 7_000_000  # one gap: one irregular block
    plain = signewton.codec.encode_group(values, block_len=1000).payload
    row = make_time_report.measure(values, ticks, plain, 0, (0.0, 0.0))
    assert row["irregular"].tolist() == [False, False, True, False], row

    t1000 = np.arange(1000, dtype=np.int64).view("datetime64[s]")
    tagged = signewton.codec.encode_tagged(
        {
            "S0": signewton.codec.SeriesInput(X[0], t1000, block_sizes=[1000]),
            "S1": signewton.codec.SeriesInput(X[1], t1000, block_sizes=[1000]),
        },
    )
    assert set(signewton.codec.decode_group(tagged.payload).series()) == {"S0", "S1"}
    assert "0.0%" in make_series_report.fmt_pct(0.0)
    x = np.cumsum(rng.normal(size=200))
    t = np.arange(200) * 1_000_000_000
    from signewton.prune._api import rank  # noqa: E402
    r = rank(t, x)
    td = baselines.top_down(t, x, 20, r.required)
    assert len(td) == 20 and baselines.exact_rmse(t, x, td) > 0
    p = signewton.prune.prune(t, x, max_error=1.0, max_points=50)
    assert len(p) <= 50 and len(baselines.visvalingam_whyatt(t, x, 20, r.required)) == 20
    from tslab.prune import rules  # noqa: E402
    assert all(r.min_points <= k <= r.n for k in (rules.rmse(r, 0.05), rules.geomean_noisy(r, 30, 0.01), rules.knee(r, 0.25)))
    print("experimental smoke test passed")


if __name__ == "__main__":
    main()
