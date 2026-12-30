"""Equal category weights within seed. Report percentage points across seeds."""

from collections.abc import Mapping

import numpy as np

from subinspect.config import SEEDS, SHOTS

from .metrics import METRICS


def aggregate(
    categories: tuple[str, ...], rows: Mapping[tuple[str, int, int], dict]
) -> dict:
    report = {}
    for k in SHOTS:
        means, missing = {}, []
        for seed in SEEDS:
            absent = [c for c in categories if (c, k, seed) not in rows]
            if absent:
                missing.extend({"category": c, "seed": seed} for c in absent)
                continue
            means[str(seed)] = {
                m: float(100 * np.mean([rows[c, k, seed][m] for c in categories]))
                for m in METRICS
            }
        item = {"complete": not missing, "missing": missing, "seed_percent": means}
        if not missing:
            item["summary_percent"] = {}
            for metric in METRICS:
                values = [row[metric] for row in means.values()]
                item["summary_percent"][metric] = {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)),
                }
        report[str(k)] = item
    return report
