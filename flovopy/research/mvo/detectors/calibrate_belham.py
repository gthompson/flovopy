#!/usr/bin/env python
"""Calibrate the rain and wind detector defaults on the Belham valley array (MTB1-4, Montserrat), 2018-2019.

Reads (read only):
  BELHAM_BANDRMS  band-RMS archive written by BelhamLahars bandrms.py (default /raid/data/Montserrat/BelhamLahars/bandrms)
  BELHAM_DATA     disdrometer/lpm_sgh_1min.csv (SGH laser disdrometer, 1 min, 2018-04-01..2019-03-29) and
                  wind/trpg_metar.csv (TRPG airport METAR from IEM, ~10-22 UTC)
Writes the numbers to stdout and, with an argument, a JSON file.

Differences from BelhamLahars: no station clock corrections (MTB2's clock was off by up to 318 s; offsets
elsewhere are a few seconds) and no channel-day QC exclusions, so the scores can differ slightly from
the paper's (AUC 0.87 rain, 0.97 wind).

Usage: python -m flovopy.research.mvo.detectors.calibrate_belham [out.json]
"""
import json
import os
import sys

import numpy as np
import pandas as pd

from flovopy.features.store import FeatureStore
from flovopy.detectors import rain, wind

BANDRMS = os.environ.get("BELHAM_BANDRMS", "/raid/data/Montserrat/BelhamLahars/bandrms")
DATA = os.environ.get("BELHAM_DATA", "/raid/data/Montserrat/BelhamLahars")
MICS = [f"MV.MTB{i}.10.HDF" for i in range(1, 5)]


def gauge():
    r = pd.read_csv(os.path.join(DATA, "disdrometer", "lpm_sgh_1min.csv"), parse_dates=["time_pc"],
                    usecols=["time_pc", "rate_mmh"]).set_index("time_pc").rate_mmh
    return r[~r.index.duplicated()]


def main():
    store = FeatureStore(BANDRMS)
    out = {}
    # ---- rain: SGH period
    t0, t1 = pd.Timestamp("2018-04-01"), pd.Timestamp("2019-03-29")
    Z = rain.zscores(store, t0, t1, seed_ids=MICS)
    r = gauge().reindex(Z.index)
    for c in list(Z.columns) + ["network_median"]:
        z = Z.median(axis=1) if c == "network_median" else Z[c]
        out[f"rain:{c}"] = rain.calibrate(z, r)
        print("rain", c, {k: round(v, 3) for k, v in out[f"rain:{c}"].items()}, flush=True)
    # ---- wind: METAR hours without rain (gauge where it has data, else the network rain z)
    w0, w1 = pd.Timestamp("2018-03-29"), pd.Timestamp("2020-01-01")
    D = wind.index(store, w0, w1, seed_ids=MICS, history_days=0, threshold=0)
    W = D["index"]
    m = wind.read_iem_metar(os.path.join(DATA, "wind", "trpg_metar.csv"))
    kt = m.sknt.reindex(W.index)
    g = gauge()
    gw = (g >= 0.1).resample("h").sum().reindex(W.index)
    have = g.resample("h").count().reindex(W.index) >= 50
    Zw = rain.zscores(store, w0, w1, seed_ids=MICS).median(axis=1)
    zwet = (Zw > out["rain:network_median"]["z_on"]).resample("h").max().reindex(W.index)
    dry = pd.Series(np.where(have, gw == 0, zwet == 0), index=W.index) & (have | zwet.notna())
    out["wind"] = wind.calibrate(W, kt, dry=dry)
    print("wind", {k: round(v, 3) for k, v in out["wind"].items()})
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
