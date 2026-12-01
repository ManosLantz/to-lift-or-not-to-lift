import csv

from plj import tune


def _legacy_file(path):
    """tuning.csv as written before 29 Nov evening: every row in its own key order under the
    first row's header (reference trial in DEFAULT_CFG order, later trials in SPACE order)."""
    ref = tune.reference()
    first = {"phase": "search", "trial": 0, **ref, **{k: 0.6 for k in tune.SCORE_KEYS}, "seconds": 10}
    later = {k: (tune.SPACE[k][0] if isinstance(tune.SPACE[k], list) else 1e-3) for k in tune.SPACE}
    later.update(d=96, layers=4, heads=2, inputs="pose+img", window="decision", card_aux=1.0, align_feat=True)
    second = {"phase": "search", "trial": 1, **later, **{k: 0.7 for k in tune.SCORE_KEYS}, "seconds": 20}
    refine = {"phase": "refine", "trial": 1, **later, **{k: 0.71 for k in tune.SCORE_KEYS}}
    final = {"phase": "final", "trial": 1, **later, **{f"dev_{k}": 0.7 for k in tune.SCORE_KEYS},
             **{f"test_{k}": 0.6 for k in tune.SCORE_KEYS}}
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(list(first))
        for row in (first, second, refine, final):
            w.writerow(list(row.values()))


def test_read_trials_rebuilds_the_columns_of_old_files(tmp_path):
    p = tmp_path / "tuning.csv"
    _legacy_file(p)
    rows = tune.read_trials(p)
    assert [r["phase"] for r in rows] == ["search", "search", "refine", "final"]
    s = rows[1]
    assert (s["d"], s["layers"], s["heads"], s["inputs"], s["window"], s["card_aux"], s["align_feat"]) == \
        (96, 4, 2, "pose+img", "decision", 1.0, True)
    assert rows[0]["layers"] == tune.reference()["layers"] and rows[0]["inputs"] == "pose+feat"
    assert abs(rows[2]["auc"] - 0.71) < 1e-9 and abs(rows[3]["test_auc"] - 0.6) < 1e-9


def test_append_keeps_every_row_aligned(tmp_path):
    p = tmp_path / "tuning.csv"
    _legacy_file(p)
    tune._append(p, {"phase": "search", "trial": 2, **tune.reference(), "auc": 0.65, "seconds": 5})
    rows = tune.read_trials(p)
    assert len(rows) == 5 and rows[1]["layers"] == 4 and rows[1]["inputs"] == "pose+img"
    assert rows[4]["trial"] == 2 and rows[4]["inputs"] == "pose+feat"
    import pandas as pd

    assert len(pd.read_csv(p)) == 5                         # now a plain, consistent table
