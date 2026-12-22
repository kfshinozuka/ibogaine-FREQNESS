"""Figure S5a. Test whether the change in raw frontotemporal power predicts posterior shift."""

# Written with the assistance of ChatGPT 6.3 Astra.

from pathlib import Path

import pandas as pd
import statsmodels.api as sm
from scipy.stats import false_discovery_control

RESULTS = Path(__file__).resolve().parents[1] / "Results"
OUT = RESULTS / "Raw_EMG_Proxy_20261209/documented_bad_channel_QC"


def main():
    # Use pre-ICA power from the raw recordings, before the original 50 Hz low-pass.
    raw = pd.read_csv(OUT / "raw_visit_EMG_proxies.csv")
    front = raw.query("band == '40_80' and ROI == 'frontotemporal' and aggregation == 'mean'")
    if not front.n_runs.eq(2).all():
        raise ValueError("Expected two runs per visit")
    power = front.pivot(index=["subject", "reference"], columns="timepoint", values="log10_power_uv2")
    changes = power[["V3", "V4"]].sub(power.V2, axis=0)
    changes.columns = ["V3-V2", "V4-V2"]
    changes = changes.melt(ignore_index=False, var_name="comparison", value_name="change").reset_index()

    # Each change in power pairs with posterior shifts at both 24 and 25 Hz.
    shifts = pd.read_csv(RESULTS / "Landscape/SensorSpace/Controls_AC/controls_ac_subject_metrics_l2.csv")
    keys = ["reference", "comparison", "frequency_hz"]
    data = shifts.merge(changes, on=["subject", "reference", "comparison"], how="left", validate="many_to_one")
    if data.duplicated(keys + ["subject"]).any() or len(data) != 228:
        raise ValueError("Check participant, visit and reference matching")

    # Linked-reference power is unavailable for five participants. Use complete pairs per fit.
    data = data.dropna(subset=["change", "posterior_shift"])
    rows = []
    for group, sample in data.groupby(keys):
        x = sample.change - sample.change.mean()
        fit = sm.OLS(sample.posterior_shift, sm.add_constant(x)).fit()
        low, high = fit.conf_int().loc["change"]
        rows.append(dict(zip(keys, group), n=len(sample), b=fit.params["change"],
                         SE=fit.bse["change"], t=fit.tvalues["change"], df=fit.df_resid,
                         p=fit.pvalues["change"], CI95_low=low, CI95_high=high))
    results = pd.DataFrame(rows)
    results["p_FDR_8_strata"] = false_discovery_control(results.p)
    results.to_csv(OUT / "primary_40_80_frontotemporal_regressions.csv", index=False)


if __name__ == "__main__":
    main()
