"""Broadcast alignment of the measured features (unsupervised domain adaptation).

Every broadcast films the platform from its own camera positions, so the same lift
measures a little differently in each one (e.g. elbow angles of the EPF bench press
read lower than at the IPF Worlds). Most attempts are good lifts (80-90 %), so the median
of a session is a typical good lift of that broadcast. Shifting every feature of a
session so that its median matches the training median removes the broadcast's offset
and keeps the units. Only the session's own measurements are used, never its decisions:
at a meet the judge could calibrate on the session's attempts as they come in.
"""

from __future__ import annotations

import numpy as np

LIFTS = ("squat", "bench", "deadlift")


def numeric_columns(df, cols) -> list[str]:
    """The continuous ones among cols, each once (flags and counts are not shifted)."""
    return [c for c in dict.fromkeys(cols) if c in df.columns and df[c].dtype.kind == "f" and df[c].nunique() > 10]


def align(df, cols_by_lift: dict, train_mask, group: str = "stream_id"):
    """Copy of df where, per lift and per session, each column in cols_by_lift[lift] is shifted
    so the session median equals the median of the training rows (train_mask) of that lift.
    Rows whose lift was not located (found == False) are left as they are."""
    out = df.copy()
    found = out["found"].fillna(False).astype(bool) if "found" in out else np.ones(len(out), bool)
    train_mask = np.asarray(train_mask, bool)
    for lift in LIFTS:
        cols = numeric_columns(out, cols_by_lift.get(lift, []))
        if not cols:
            continue
        m = (out["lift"] == lift).values & np.asarray(found)
        ref = out.loc[m & train_mask, cols].median()
        for g in out.loc[m, group].unique():
            sel = m & (out[group] == g).values
            if sel.sum() < 5:
                continue
            shift = ref - out.loc[sel, cols].median()
            shift = shift.where(np.isfinite(shift), 0.0)          # no data on one side: leave it
            out.loc[sel, cols] = out.loc[sel, cols] + shift
    return out
