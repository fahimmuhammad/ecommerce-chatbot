"""Tune the router on data/route_eval.csv, then report once on the untouched data/route_test.csv.

Labels: faq, product_search, small_talk, or empty (out of scope: the bot should not route it).
route_eval.csv was used while designing the routes (the off-topic guard route was added after
looking at its errors), so only route_test.csv, written afterwards, gives an unbiased number.
Usage: python scripts/eval_router.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from shopbot.router import CALIBRATION_PATH, build_router  # noqa: E402


def predict(router, queries, threshold):
    out = []
    for q in queries:
        c = router(q, threshold=threshold)
        out.append(c.name or "none")
    return out


def main():
    tune = pd.read_csv(ROOT / "data" / "route_eval.csv").fillna({"route": "none"})
    test = pd.read_csv(ROOT / "data" / "route_test.csv").fillna({"route": "none"})
    df = pd.concat([tune, test], ignore_index=True)

    # choose the aggregation on the tuning half only
    candidates = {}
    for agg in ["max", "mean"]:
        router = build_router(threshold=0.0, aggregation=agg)
        raw = {q: router(q, threshold=0.0) for q in df["query"]}
        # the off-topic guard route means "do not answer", same as no route
        candidates[agg] = {q: ("none" if c.name == "off_topic" else c.name, c.confidence) for q, c in raw.items()}

    def acc(part, t, scores):
        pred = [n if s >= t else "none" for n, s in (scores[q] for q in part["query"])]
        return float(np.mean(np.array(pred) == part["route"].to_numpy())), pred

    grid = np.round(np.arange(0.0, 0.61, 0.01), 2)
    search = {agg: [acc(tune, t, sc)[0] for t in grid] for agg, sc in candidates.items()}
    agg = max(search, key=lambda a: max(search[a]))
    tune_acc, scores = search[agg], candidates[agg]
    best = float(grid[int(np.argmax(tune_acc))])
    test_acc, test_pred = acc(test, best, scores)
    no_threshold_acc, _ = acc(test, 0.0, scores)

    labels = ["faq", "product_search", "small_talk", "none"]
    cm = pd.crosstab(pd.Categorical(test["route"], labels), pd.Categorical(test_pred, labels),
                     rownames=["actual"], colnames=["predicted"], dropna=False)  # fmt: skip
    per_route = {}
    for lab in labels:
        tp = cm.loc[lab, lab]
        per_route[lab] = {
            "precision": round(float(tp / max(cm[lab].sum(), 1)), 3),
            "recall": round(float(tp / max(cm.loc[lab].sum(), 1)), 3),
            "n": int(cm.loc[lab].sum()),
        }
    wrong = [
        {"query": q, "actual": a, "predicted": p}
        for q, a, p in zip(test["query"], test["route"], test_pred, strict=True)
        if a != p
    ]
    report = {
        "tune_queries": int(len(tune)),
        "test_queries": int(len(test)),
        "aggregation": agg,
        "tune_accuracy_by_aggregation": {a: round(max(v), 3) for a, v in search.items()},
        "threshold": best,
        "tune_accuracy": round(max(tune_acc), 3),
        "test_accuracy": round(test_acc, 3),
        "test_accuracy_without_threshold": round(no_threshold_acc, 3),
        "per_route_test": per_route,
        "confusion_matrix_test": cm.to_dict(),
        "test_errors": wrong,
    }
    CALIBRATION_PATH.write_text(json.dumps({"threshold": best, "aggregation": agg}, indent=1))
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "router_eval.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k not in ("confusion_matrix_test",)}, indent=2))


if __name__ == "__main__":
    main()
