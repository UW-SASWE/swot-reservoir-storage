"""Remove placeholder zeros from every gauge record in a directory (rule: swot_reservoir_storage.common.insitu_placeholders).

    python scripts/common/clean_insitu_placeholders.py --raw DIR_IN --out DIR_OUT [--capacity CSV] [--log FILE]

DIR_IN holds one ``{lake_id}.csv`` per reservoir with ``date`` and ``storage_mcm``; it is never modified. Files with
nothing removed are copied unchanged. ``--capacity``: CSV with ``lake_id`` and ``CAP_MCM`` (sets the jump threshold;
without it the 0.5 million m3 floor applies). All evaluations in the paper use the cleaned records.
"""
import argparse, shutil
from pathlib import Path
import numpy as np, pandas as pd
from swot_reservoir_storage.common.insitu_placeholders import clean_record

ap = argparse.ArgumentParser()
ap.add_argument("--raw", type=Path, required=True); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--capacity", type=Path); ap.add_argument("--log", type=Path)
a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
cap = {}
if a.capacity:
    c = pd.read_csv(a.capacity, dtype={"lake_id": str}, usecols=["lake_id", "CAP_MCM"], low_memory=False).drop_duplicates("lake_id")
    cap = dict(zip(c.lake_id, c.CAP_MCM))
logs = []
for f in sorted(a.raw.glob("*.csv")):
    d = pd.read_csv(f)
    if "storage_mcm" in d and (d.storage_mcm == 0).any():
        cl, rm = clean_record(d, cap.get(f.stem, np.nan))
        if len(rm):
            cl.to_csv(a.out / f.name, index=False); logs.append(rm[["date", "storage_mcm", "rule"]].assign(lake_id=f.stem)); continue
    shutil.copy2(f, a.out / f.name)
L = pd.concat(logs, ignore_index=True) if logs else pd.DataFrame(columns=["date", "storage_mcm", "rule", "lake_id"])
if a.log: L.to_csv(a.log, index=False)
print(f"removed {len(L):,} placeholder rows from {L.lake_id.nunique()} records:", L.rule.value_counts().to_dict())
