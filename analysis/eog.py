#!/usr/bin/env python3
# Compare shift estimates with and without flagged epochs for the same person. A test
# of their difference does not test the remaining shift against zero.

"""Figure S5b. Recompute saved EOG-control posterior shifts on the correct AP axis."""

# Written with the assistance of ChatGPT 6.3 Astra.

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "Results/Landscape/SensorSpace/Controls_B_EOG"


def calculate(net, ap_by_label):
    rows = []
    for subject, subject_data in net.groupby("subject"):
        visits = {visit: g.set_index("channel") for visit, g in
                  subject_data.groupby("timepoint")}
        if "V2" not in visits:
            continue
        for comparison, followup in [("V3-V2", "V3"), ("V4-V2", "V4")]:
            if followup not in visits:
                continue
            for mode in ["full", "clean"]:
                for hz in [24, 25]:
                    col = f"p{hz}_{mode}"
                    common = visits["V2"].index.intersection(visits[followup].index)
                    v2 = visits["V2"].loc[common, col].to_numpy(float)
                    vf = visits[followup].loc[common, col].to_numpy(float)
                    if np.corrcoef(v2, vf)[0, 1] < 0:
                        vf = -vf
                    v2 = v2 / np.linalg.norm(v2)
                    vf = vf / np.linalg.norm(vf)
                    delta = vf - v2
                    ap = np.array([ap_by_label[ch] for ch in common])
                    shift = delta[ap < 0].mean() - delta[ap > 0].mean()
                    rows.append({"subject": subject, "comparison": comparison,
                                 "frequency_hz": hz, "mode": mode,
                                 "posterior_shift": shift})
    values = pd.DataFrame(rows)

    result_rows = []
    for (comparison, hz), group in values.groupby(["comparison", "frequency_hz"]):
        wide = group.pivot(index="subject", columns="mode", values="posterior_shift")
        paired_p = stats.wilcoxon(wide.full, wide.clean).pvalue
        for mode in ["clean", "full"]:
            x = wide[mode].to_numpy(float)
            t, p_two = stats.ttest_1samp(x, 0)
            p_right = p_two / 2 if t >= 0 else 1 - p_two / 2
            try:
                p_w_right = stats.wilcoxon(x, alternative="greater").pvalue
            except ValueError:
                p_w_right = np.nan
            result_rows.append({
                "comparison": comparison, "frequency_hz": hz, "mode": mode,
                "n": len(x), "mean_shift": x.mean(), "sd_shift": x.std(ddof=1),
                "tstat": t, "p_t_right": p_right,
                "p_signrank_right": p_w_right,
                "p_paired_full_vs_clean": paired_p if mode == "clean" else np.nan,
            })
    return values, pd.DataFrame(result_rows)


def main():
    net = pd.read_csv(OUT / "eog_control_subject_networks.csv")
    elec = sio.loadmat(ROOT / "Data/elec.mat", squeeze_me=True,
                       struct_as_record=False)["elec"]
    labels = [str(x) for x in np.atleast_1d(elec.label)]
    ap_by_label = dict(zip(labels, np.asarray(elec.chanpos)[:, 0]))
    if not set(net.channel).issubset(ap_by_label):
        raise ValueError("Saved EOG-control channels do not match Data/elec.mat")

    values_l2, results_l2 = calculate(net, ap_by_label)
    values_l2.to_csv(OUT / "eog_control_shift_values_l2.csv", index=False)
    results_l2.to_csv(OUT / "eog_control_shift_stats_l2.csv", index=False)


if __name__ == "__main__":
    main()
