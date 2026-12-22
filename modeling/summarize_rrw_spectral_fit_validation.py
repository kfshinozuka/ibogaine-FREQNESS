#!/usr/bin/env python3
# Preserve the frequency interval and visit when reporting fit quality. Correlation
# and chi-squared summarize different aspects of the spectral fit.

"""Summarize RRW spectral fit quality at each visit."""

# Written with the assistance of ChatGPT Astra 6.3.

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Results" / "Modeling" / "ReviewerFrequencyValidation"
VISITS = ["Baseline", "Immediate post", "1 month"]
V4_TO_BASELINE = [1, 4, 5] + list(range(7, 31))


def mean_ci(x: np.ndarray) -> tuple[float, float, float]:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    mean = x.mean()
    lo, hi = stats.t.interval(0.95, len(x) - 1, loc=mean, scale=stats.sem(x))
    return float(mean), float(lo), float(hi)


def paired_result(data: pd.DataFrame, visit: str, metric: str) -> dict:
    wide = data[data.visit.isin(["Baseline", visit])].pivot(
        index="pid", columns="visit", values=metric
    ).dropna()
    diff = wide[visit] - wide["Baseline"]
    t, p = stats.ttest_rel(wide[visit], wide["Baseline"])
    mean, lo, hi = mean_ci(diff.to_numpy())
    return {
        "n": int(len(wide)), "baseline_mean": float(wide["Baseline"].mean()),
        "followup_mean": float(wide[visit].mean()), "mean_difference": mean,
        "difference_95ci": [lo, hi], "t": float(t), "df": int(len(wide) - 1),
        "p_two_sided": float(p),
    }


def main() -> None:
    metrics = pd.read_csv(OUT / "rrw_spectral_fit_metrics_by_participant.csv")
    metrics = metrics[metrics.frequency_range == "2-45 Hz"].copy()
    metrics["pid"] = metrics.subject_index
    one_month = metrics.visit == "1 month"
    metrics.loc[one_month, "pid"] = [V4_TO_BASELINE[int(i) - 1] for i in metrics.loc[one_month, "subject_index"]]

    summary = {"frequency_range": "2-45 Hz", "descriptive": {}, "paired_vs_baseline": {}}
    for visit in VISITS:
        x = metrics[metrics.visit == visit]
        summary["descriptive"][visit] = {
            "n": int(len(x)),
            "mean_log_spectrum_r_95ci": mean_ci(x.mean_log_spectrum_r.to_numpy()),
            "mean_log10_rmse_95ci": mean_ci(x.mean_log10_rmse.to_numpy()),
        }
    for visit in VISITS[1:]:
        summary["paired_vs_baseline"][visit] = {
            "log_spectrum_r": paired_result(metrics, visit, "mean_log_spectrum_r"),
            "log10_rmse": paired_result(metrics, visit, "mean_log10_rmse"),
        }

    spectra = pd.read_csv(OUT / "rrw_group_spectra_by_participant.csv")
    spectra = spectra[(spectra.frequency_hz >= 2) & (spectra.frequency_hz <= 45)]
    summary["high_beta_24_25_log10_bias"] = {}
    for visit in VISITS:
        band = spectra[(spectra.visit == visit) & spectra.frequency_hz.between(24, 25)].copy()
        band["bias"] = band.mean_log10_fitted - band.mean_log10_empirical
        by_subject = band.groupby("subject_index").bias.mean().to_numpy()
        mean, lo, hi = mean_ci(by_subject)
        summary["high_beta_24_25_log10_bias"][visit] = {
            "n": int(len(by_subject)), "mean_bias_95ci": [mean, lo, hi],
            "geometric_fitted_to_empirical_ratio": float(10 ** mean),
        }
    (OUT / "rrw_spectral_fit_validation_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
