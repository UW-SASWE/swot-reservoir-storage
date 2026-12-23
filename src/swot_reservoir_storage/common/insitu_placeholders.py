"""Placeholder zeros in agency gauge records (adopted 2026-12-22).

Some agency services return a row for every day of the requested range and write missing days as 0. Brazil's ANA
does this for days before a gauge's first reading, for recurring single days and for every day after the last
reading up to the end of the requested year (including future dates); CDEC, RISE, MITECO, NWIS and CEDEX show the
same signature far less often. A placeholder 0 is not a measurement.

Rule, per reservoir record: a run of consecutive exact zeros in ``storage_mcm`` is a placeholder if
  (L) it starts the record, or (T) it runs to the end of the record, or
  (J) it starts abruptly: the last non-zero value before it is within ``gap_days`` days and
      >= max(cap_frac x capacity, min_mcm).
Runs reached by a gradual decline are kept: a reservoir can genuinely drain to empty. The rule reads only the gauge
record, never an estimate.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["flag_placeholders", "clean_record"]


def flag_placeholders(dates, storage, capacity_mcm=np.nan, gap_days=3, cap_frac=0.02, min_mcm=0.5):
    """Boolean array (same order as the inputs, which must be sorted by date and non-null) and the rule per row."""
    s = np.asarray(storage, float)
    dt = pd.to_datetime(pd.Series(dates)).values
    thr = max(cap_frac * capacity_mcm if np.isfinite(capacity_mcm) and capacity_mcm > 0 else 0.0, min_mcm)
    bad = np.zeros(len(s), bool)
    rule = np.array([""] * len(s), dtype=object)
    isz = s == 0
    i = 0
    while i < len(s):
        if not isz[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(s) and isz[j + 1]:
            j += 1
        prev = np.flatnonzero(~isz[:i])
        if len(prev) == 0:
            bad[i:j + 1], rule[i:j + 1] = True, "leading"
        elif j == len(s) - 1:
            bad[i:j + 1], rule[i:j + 1] = True, "trailing"
        elif s[prev[-1]] >= thr and (dt[i] - dt[prev[-1]]) / np.timedelta64(1, "D") <= gap_days:
            bad[i:j + 1], rule[i:j + 1] = True, "abrupt"
        i = j + 1
    return bad, rule


def clean_record(df, capacity_mcm=np.nan, **kw):
    """Return (cleaned df in its original row order, removed rows with a ``rule`` column)."""
    v = df.dropna(subset=["storage_mcm"]).copy()
    v["_d"] = pd.to_datetime(v["date"])
    v = v.sort_values("_d", kind="mergesort")
    if not (v.storage_mcm == 0).any():
        return df, df.iloc[0:0].assign(rule=[])
    bad, rule = flag_placeholders(v._d.values, v.storage_mcm.values, capacity_mcm, **kw)
    removed = v.loc[bad].drop(columns="_d").assign(rule=rule[bad])
    return df.drop(index=removed.index), removed
