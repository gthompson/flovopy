#!/usr/bin/env python
"""Summarise a flovopy-flags run on SDS_MVO and check it against the Belham reference records.

Usage: python -m flovopy.research.mvo.detectors.demo_report FLAGS.csv OUTDIR [START END]

Writes OUTDIR/demo_report.md and OUTDIR/demo_flags.png:
  * minutes flagged per channel and flag;
  * rain: network rain minutes against the SGH disdrometer (if it covers the period);
  * wind: hourly flags against TRPG METAR;
  * machinery: MTB4 machine minutes per day against BelhamLahars out/rain/machinery_daily.csv (if present).
"""
import os
import sys

import numpy as np
import pandas as pd

from flovopy.detectors.base import to_grid

DATA = os.environ.get("BELHAM_DATA", "/raid/data/Montserrat/BelhamLahars")
BELHAM_REPO = os.environ.get("BELHAM_REPO", os.path.expanduser("~/Developer/BelhamLahars"))


def md(df: pd.DataFrame, index: bool = True) -> str:
    """A markdown table without the optional `tabulate` dependency."""
    d = df.reset_index() if index else df
    rows = [[str(c) for c in d.columns]] + [["" if pd.isna(v) else str(v) for v in r] for r in d.itertuples(index=False)]
    out = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0])]
    return "\n".join(out + ["| " + " | ".join(r) + " |" for r in rows[1:]])


def main():
    fpath, out = sys.argv[1], sys.argv[2]
    F = pd.read_csv(fpath, parse_dates=["start", "end"])
    t0 = pd.Timestamp(sys.argv[3]) if len(sys.argv) > 3 else F.start.min().normalize()
    t1 = pd.Timestamp(sys.argv[4]) if len(sys.argv) > 4 else F.end.max().ceil("D")
    os.makedirs(out, exist_ok=True)
    L = [f"# flovopy detectors demo: SDS_MVO {t0:%Y-%m-%d} to {t1:%Y-%m-%d} (exclusive)", "",
         f"Flags file: `{fpath}` ({len(F)} intervals).", ""]
    F["minutes"] = (F.end - F.start).dt.total_seconds() / 60
    P = F.pivot_table(index="seed_id", columns="flag", values="minutes", aggfunc="sum").fillna(0).round(0)
    L += ["## Minutes flagged per channel", "", md(P.astype(int)), ""]

    # rain against the disdrometer
    g = os.path.join(DATA, "disdrometer", "lpm_sgh_1min.csv")
    rn = F[(F.flag == "rain") & F.seed_id.str.endswith("*.*.*")]
    if os.path.exists(g):
        r = pd.read_csv(g, parse_dates=["time_pc"], usecols=["time_pc", "rate_mmh"]).set_index("time_pc").rate_mmh
        r = r[~r.index.duplicated()].reindex(pd.date_range(t0, t1, freq="1min", inclusive="left"))
        if r.notna().mean() > 0.5:
            G = to_grid(rn, t0, t1, "1min", by="flag")
            flag = G["rain"] if "rain" in G else pd.Series(False, index=r.index)
            rr = r.rolling(11, center=True, min_periods=1).max()
            heavy, light, dry = rr >= 2, (rr > 0) & (rr < 2), r.rolling(241, center=True, min_periods=1).max() == 0
            L += ["## Rain (network flag) against the SGH disdrometer", "",
                  f"- minutes with >= 2 mm/h (+-5 min): {int(heavy.sum())}, flagged {flag[heavy].mean():.0%}",
                  f"- minutes with light rain (< 2 mm/h): {int(light.sum())}, flagged {flag[light].mean():.0%}",
                  f"- dry minutes (no rain within 2 h): {int(dry.sum())}, flagged {flag[dry].mean():.1%}",
                  f"- gauge total {r.sum() / 60:.1f} mm in the period", ""]
    # wind against METAR
    m = os.path.join(DATA, "wind", "trpg_metar.csv")
    if os.path.exists(m):
        from flovopy.detectors.wind import read_iem_metar
        met = read_iem_metar(m).sknt.reindex(pd.date_range(t0, t1, freq="1h", inclusive="left"))
        wf = F[F.flag == "wind"]
        G = to_grid(wf, t0, t1, "1h", by="flag")
        w = G["wind"] if "wind" in G else pd.Series(False, index=met.index)
        k = met.notna()
        L += ["## Wind (network flag) against TRPG METAR", "",
              f"- METAR hours: {int(k.sum())}; >= 18 kt: {int((met >= 18).sum())} (flagged {w[met >= 18].mean():.0%}); "
              f"<= 12 kt: {int((met <= 12).sum())} (flagged {w[met <= 12].mean():.0%})",
              f"- flagged hours: {int(w.sum())}, median METAR wind in them {met[w].median():.0f} kt, "
              f"outside them {met[~w].median():.0f} kt", ""]
    # machinery against BelhamLahars
    b = os.path.join(BELHAM_REPO, "out", "rain", "machinery_daily.csv")
    mf = F[F.flag == "machinery"]
    if len(mf):
        from flovopy.detectors.machinery import daily_summary
        S = daily_summary(mf)
        L += ["## Machinery: per local day (UTC-4)", "", md(S, index=False), ""]
        if os.path.exists(b):
            B = pd.read_csv(b, parse_dates=["day"])
            B = B[(B.day >= t0) & (B.day < t1) & (B.sta == "MTB4")]
            mine = S[S.seed_id == "MV.MTB4.00.HHZ"].set_index("day").minutes
            cmp_ = B.set_index("day")[["machine_min", "first_on", "last_off"]].join(mine.rename("flovopy_min"))
            L += ["BelhamLahars `machinery_detector.py` (MTB4, with clock corrections and rain flags) vs flovopy:", "",
                  md(cmp_.fillna({"flovopy_min": 0})), ""]
    # figure
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        rows = F.groupby(["seed_id", "flag"]).minutes.sum().index.tolist()
        fig, ax = plt.subplots(figsize=(13, 0.22 * len(rows) + 1.5))
        flags = sorted(F.flag.unique())
        cmap = plt.get_cmap("tab20")
        col = {f: cmap(i % 20) for i, f in enumerate(flags)}
        for y, (sid, fl) in enumerate(rows):
            g_ = F[(F.seed_id == sid) & (F.flag == fl)]
            a = matplotlib.dates.date2num(g_.start)
            b_ = matplotlib.dates.date2num(g_.end)
            ax.broken_barh(list(zip(a, b_ - a)), (y - 0.4, 0.8), color=col[fl])
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([f"{s} {f}" for s, f in rows], fontsize=6)
        ax.xaxis_date()
        ax.set_xlim(t0, t1)
        ax.grid(axis="x", alpha=.3)
        ax.set_title("flovopy flags, SDS_MVO", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out, "demo_flags.png"), dpi=130)
        L += ["![flags](demo_flags.png)", ""]
    except Exception as e:                                       # a figure failure should not lose the report
        L += [f"(figure failed: {e})", ""]
    with open(os.path.join(out, "demo_report.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
