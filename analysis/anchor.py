"""Figure S4. Orient each participant's maps using their strongest baseline electrode."""

# Written with the assistance of ChatGPT Astra 6.3.

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.stats import false_discovery_control, t

from .maps import clusters
from .networks import unit

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "Results/Landscape/SensorSpace"
OUT = BASE / "FixedBaselineElectrodeSignAlignment_20261211"


def load_data():
    """Match the 27 complete cases before selecting the 24 and 25 Hz maps."""
    roster = pd.read_csv(BASE / "PosteriorShift_CAPS/Ibogaine_Eigenvalue_Subscale_LME_20261201/eigenvalue_subject_mapping_audit.csv")
    ordered = roster.sort_values("array_row_1based")
    baseline = ordered[ordered.visit == "Baseline"]
    month = ordered[ordered.visit == "OneMonth"]
    keep = month.analysis_index.to_numpy() - 1
    if (len(keep) != 27 or month.participant.duplicated().any()
            or not np.array_equal(baseline.iloc[keep].participant, month.participant)):
        raise ValueError("Check the one-month participant mapping")

    visits = []
    for visit, n in [(2, 30), (3, 30), (4, 27)]:
        name = f"pats_V{visit}_all"
        data = loadmat(BASE / f"{name}.mat")[name]
        if data.shape != (64, n, 29):
            raise ValueError(f"Unexpected dimensions for {name}")
        # Frequencies start at 2 Hz. Baseline and immediate post share row order.
        maps = data[:, :, 22:24] if visit == 4 else data[:, keep, 22:24]
        visits.append(unit(maps.T))  # frequency × participant × electrode

    electrodes = loadmat(ROOT / "Data/elec.mat", simplify_cells=True)["elec"]
    labels = np.asarray(electrodes["label"], dtype=str)
    ap = electrodes["chanpos"][:, 0]
    contrast = (ap < 0) / sum(ap < 0) - (ap > 0) / sum(ap > 0)
    name = "stat_V2_vs_V3_all_freq"
    graph = loadmat(BASE / f"{name}.mat", squeeze_me=True, struct_as_record=False)[name][23]
    adjacency = np.array(graph.cfg.connectivity, dtype=bool)
    np.fill_diagonal(adjacency, False)
    if not np.array_equal(labels, graph.label) or not np.array_equal(adjacency, adjacency.T):
        raise ValueError("Check electrode labels and neighbor graph")
    return np.stack(visits, axis=1), labels, contrast, adjacency


def align(maps):
    """Input axes are visit, participant, electrode. The first visit sets the anchor."""
    anchor = np.abs(maps[0]).argmax(axis=1)
    values = maps[:, np.arange(len(anchor)), anchor]
    if np.any(values == 0):
        raise ValueError("A zero anchor loading has no sign")
    return maps * np.sign(values)[:, :, None]


def t_score(changes):
    """Paired t statistic across participants (axis 1)."""
    return changes.mean(axis=1) / (changes.std(axis=1, ddof=1) / np.sqrt(changes.shape[1]))


def permutation_test(pair, contrast, adjacency, swaps):
    # A swapped pair selects its anchor at follow-up. Compute both orders once.
    baseline, followup = align(pair)
    change = followup - baseline
    reverse_base, reverse_followup = align(pair[::-1])
    reverse = reverse_followup - reverse_base
    threshold = t.ppf(.975, len(change) - 1)

    def spatial_clusters(scores):
        for sign in (1, -1):
            yield from clusters(sign * scores > threshold, adjacency)

    observed = list(spatial_clusters(t_score(change[None])[0]))
    shift = change @ contrast
    observed_t = t_score(shift[None])[0]
    extreme = 0
    maxima = []
    for start in range(0, len(swaps), 250):
        # Swap whole maps together, preserving the spatial dependence of electrodes.
        sample = np.where(swaps[start:start + 250, :, None], reverse, change)
        extreme += np.count_nonzero(abs(t_score(sample @ contrast)) >= abs(observed_t) - 1e-12)
        for scores in t_score(sample):
            maxima.append(max(map(len, spatial_clusters(scores)), default=0))

    def spatial_p(size):
        return (1 + np.count_nonzero(np.asarray(maxima) >= size)) / (1 + len(swaps))

    summary = dict(mean_change=shift.mean(), SE=shift.std(ddof=1) / np.sqrt(len(shift)),
                   p_permutation=(1 + extreme) / (1 + len(swaps)),
                   p_spatial_map=spatial_p(max(map(len, observed), default=0)))
    return summary, [(members, spatial_p(len(members))) for members in observed]


def main():
    maps, labels, contrast, adjacency = load_data()
    rng = np.random.default_rng(20261211)
    # Advance to the original study's permutation draws to reproduce its exact p-values.
    rng.integers(2, size=(30 + 30 + 27) * 29)
    swaps = rng.integers(2, size=(10000, 27)) == 0
    tests, regions = [], []
    outputs = dict(labels=labels, contrast=contrast)
    for hz, visits in zip((24, 25), maps):
        outputs[f"aligned_{hz}"] = align(visits)
        for index, visit in enumerate(("IP", "1M"), start=1):
            key = dict(visit=visit, frequency_hz=hz)
            summary, groups = permutation_test(visits[[0, index]], contrast, adjacency, swaps)
            tests.append(dict(**key, **summary))
            for members, p in groups:
                regions.append(dict(**key, electrodes=";".join(labels[members]), p_cluster=p))

    # Separate four-test BH families for regional shifts and whole maps.
    results = pd.DataFrame(tests)
    results["p_FDR_4_permutation"] = false_discovery_control(results.p_permutation)
    results["p_FDR_4_spatial"] = false_discovery_control(results.p_spatial_map)
    OUT.mkdir(exist_ok=True)
    results.to_csv(OUT / "fixed_baseline_anchor_tests.csv", index=False)
    columns = ["visit", "frequency_hz", "electrodes", "p_cluster"]
    pd.DataFrame(regions, columns=columns).to_csv(OUT / "spatial_clusters.csv", index=False)
    np.savez_compressed(OUT / "aligned_maps.npz", **outputs)


if __name__ == "__main__":
    main()
