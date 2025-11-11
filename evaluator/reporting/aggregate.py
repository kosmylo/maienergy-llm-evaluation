from __future__ import annotations
import pandas as pd


def ci_mean(series: pd.Series, alpha: float = 0.05) -> tuple[float, float]:
    s = series.dropna().astype(float)
    if len(s) == 0:
        return (float("nan"), float("nan"))
    m = s.mean()
    # Normal approx; for small n switch to bootstrap later if you want
    se = s.std(ddof=1) / (len(s) ** 0.5) if len(s) > 1 else 0.0
    # ~1.96 for 95%
    return (m, 1.96 * se)


def aggregate_per_model(per_sample: pd.DataFrame) -> pd.DataFrame:
    cols = ["f1", "exact_match", "rouge_l_f", "adherence_ok"]
    agg_rows = []
    for model, g in per_sample.groupby("model"):
        row = {"model": model, "n": len(g)}
        for c in cols:
            m, halfwidth = ci_mean(g[c])
            row[f"{c}_mean"] = m
            row[f"{c}_ci95"] = halfwidth
        # latency summary
        if "latency_ms" in g.columns:
            row["latency_ms_mean"] = g["latency_ms"].dropna().astype(float).mean()
            row["latency_ms_p95"] = g["latency_ms"].dropna().astype(float).quantile(0.95)
        agg_rows.append(row)
    return pd.DataFrame(agg_rows).sort_values("model").reset_index(drop=True)