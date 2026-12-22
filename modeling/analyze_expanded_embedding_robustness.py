"""Rank cortical embeddings by absolute baseline fit, then assess the top 5%."""

# Written with the assistance of ChatGPT Astra 6.3.

from itertools import product
import json
import os

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.linalg import eigh

from .forward import make_forward_geometry, bandwidth, filter_fgx, MODEL_DIR, ROOT

SENSOR_DIR = ROOT / "Results" / "Landscape" / "SensorSpace"
OUT_DIR = MODEL_DIR / "ExpandedEmbeddingRobustness"
FREQUENCY_INDEX = 22
N_SIDE = 30
N_VERTICES = N_SIDE**2
CAP_THRESHOLDS_DEG = (70, 80, 90)
SAMPLING_SCHEMES = ("uniform_equal_count", "equal_angle", "equal_area")
SAMPLING_SEEDS = tuple(range(10))
AZIMUTH_PHASES = tuple(range(N_SIDE))
R_FOR_INTERPOLATION = (0.8, 0.9)


def sample_rings(
    theta: np.ndarray,
    phi: np.ndarray,
    cap_deg: int,
    scheme: str,
    seed: int,
) -> np.ndarray:
    """Return 30 physical rings of 30 unique vertices, each sorted by phi."""
    rng = np.random.default_rng(seed)
    cap = np.deg2rad(cap_deg)
    eligible = np.flatnonzero(theta < cap)

    if scheme == "uniform_equal_count":
        picked = rng.choice(eligible, size=N_VERTICES, replace=False)
        picked = picked[np.argsort(theta[picked])]
        rings = picked.reshape(N_SIDE, N_SIDE)
    else:
        if scheme == "equal_angle":
            edges = np.linspace(0.0, cap, N_SIDE + 1)
        elif scheme == "equal_area":
            # Equal increments in 1-cos(theta) give equal spherical-cap area.
            edges = np.arccos(
                1.0 - np.linspace(0.0, 1.0, N_SIDE + 1) * (1.0 - np.cos(cap))
            )
        else:
            raise ValueError(f"Unknown sampling scheme: {scheme}")
        rings_list = []
        for ring_index in range(N_SIDE):
            if ring_index == N_SIDE - 1:
                candidates = eligible[
                    (theta[eligible] >= edges[ring_index])
                    & (theta[eligible] <= edges[ring_index + 1])
                ]
            else:
                candidates = eligible[
                    (theta[eligible] >= edges[ring_index])
                    & (theta[eligible] < edges[ring_index + 1])
                ]
            if candidates.size < N_SIDE:
                raise RuntimeError(
                    f"Only {candidates.size} vertices in {scheme}, cap={cap_deg}, "
                    f"ring={ring_index}"
                )
            rings_list.append(rng.choice(candidates, size=N_SIDE, replace=False))
        rings = np.vstack(rings_list)

    for ring_index in range(N_SIDE):
        rings[ring_index] = rings[ring_index, np.argsort(phi[rings[ring_index]])]
    if np.unique(rings).size != N_VERTICES:
        raise RuntimeError("Embedding contains duplicated cortical vertices")
    return rings


def embedding_order(
    physical_rings: np.ndarray,
    radial_reflected: bool,
    azimuth_phase: int,
    azimuth_reflected: bool,
) -> np.ndarray:
    """Map 30x30 field nodes onto rings while retaining snake adjacency."""
    rings = physical_rings[::-1] if radial_reflected else physical_rings
    grid_rows = []
    for grid_row, physical_ring in enumerate(rings):
        row = physical_ring[::-1] if azimuth_reflected else physical_ring.copy()
        row = np.roll(row, azimuth_phase)
        if grid_row % 2:
            row = row[::-1]
        grid_rows.append(row)
    return np.concatenate(grid_rows)


def source_covariances(multiplier: float, reference_gain: np.ndarray):
    field = loadmat(
        MODEL_DIR / "ee_simulations" / f"nft_r{multiplier:.1f}.mat",
        variable_names=["V_e_3d"],
    )["V_e_3d"]
    time_points, nx, ny = field.shape
    grid = field.reshape(time_points, nx * ny).T
    grid -= grid.mean(axis=0, keepdims=True)
    reference_eeg = reference_gain @ grid
    median_absolute = float(np.median(np.abs(reference_eeg)))
    order_magnitude = np.floor(np.log10(median_absolute))
    scale = 10 ** abs(order_magnitude - 1) if order_magnitude < -2 else 1.0
    grid *= scale
    narrow = filter_fgx(grid, 24, bandwidth(24))
    return np.cov(grid), np.cov(narrow)


# For a linear forward matrix L, projecting a covariance C gives L C Lᵀ. Reusing the
# source covariances avoids projecting every time sample for every candidate
# embedding.
def pattern_from_covariances(gain, broad_source_covariance, narrow_source_covariance):
    covariance_s = gain @ narrow_source_covariance @ gain.T
    covariance_s += 1e-6 * np.eye(gain.shape[0])
    covariance_r = gain @ broad_source_covariance @ gain.T
    eigenvalues_r = np.linalg.eigvalsh(covariance_r)
    covariance_r = (
        0.99 * covariance_r
        + 0.01 * eigenvalues_r.mean() * np.eye(gain.shape[0])
    )
    eigenvalues, eigenvectors = eigh(covariance_s, covariance_r)
    vector = eigenvectors[:, np.argsort(eigenvalues)[::-1][0]]
    pattern = vector.T @ covariance_s
    pattern *= np.sign(pattern[np.argmax(np.abs(pattern))])
    return np.asarray(pattern)


def correlation(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(x, y)[0, 1])


def summarize(table):
    # Absolute r removes the arbitrary polarity of the baseline component.
    original = table.loc[table.original_balanced_embedding, "baseline_abs_r"].item()
    top = table.nlargest(round(len(table) * .05), "baseline_abs_r")
    return dict(embeddings=len(table), original_r=original, best_r=table.baseline_abs_r.max(),
                stronger_than_original=int((table.baseline_abs_r > original).sum()),
                top_five_percent_n=len(top),
                positive_raw=int((top.predicted_posterior_shift > 0).sum()),
                positive_l2=int((top.predicted_l2_posterior_shift > 0).sum()))


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    lead, labels, theta, phi = make_forward_geometry()
    empirical = loadmat(SENSOR_DIR / "pats_V2_all.mat")["pats_V2_all"][:, :, FREQUENCY_INDEX].mean(1)
    electrodes = loadmat(ROOT / "Data/elec.mat", simplify_cells=True)["elec"]
    shared = [i for i, label in enumerate(electrodes["label"]) if label in labels]
    sensors = np.array([labels.index(electrodes["label"][i]) for i in shared])
    ap = electrodes["chanpos"][shared, 0]
    posterior, anterior = sensors[ap < 0], sensors[ap > 0]

    def shift(change):
        return change[posterior].mean() - change[anterior].mean()

    # Reuse the baseline gain matrix only to set the scale of each source field.
    rings = sample_rings(theta, phi, 80, "uniform_equal_count", 0)
    reference = lead[:, embedding_order(rings, False, 0, False)]
    covariances = [source_covariances(m, reference) for m in (1., *R_FOR_INTERPOLATION)]
    # This sensitivity analysis interpolates between simulated gains. S11 uses direct runs.
    gee = pd.read_csv(MODEL_DIR / "wmedian_chans_Gee_fixed.csv")
    gee_wide = gee.pivot(index="subject", columns="time", values="wmedian_chans_Gee")
    gee_pairs = gee_wide[["V2", "V4"]].dropna()
    fitted_multiplier = float(gee_pairs["V4"].mean() / gee_pairs["V2"].mean())
    low, high = R_FOR_INTERPOLATION
    interpolation_weight = (fitted_multiplier - low) / (high - low)

    rows = []
    for cap, scheme, seed in product(CAP_THRESHOLDS_DEG, SAMPLING_SCHEMES, SAMPLING_SEEDS):
        rings = sample_rings(theta, phi, cap, scheme, seed)
        for radial, reflected, phase in product((False, True), (False, True), AZIMUTH_PHASES):
            order = embedding_order(rings, radial, phase, reflected)
            gain = lead[:, order]
            base, low_map, high_map = [pattern_from_covariances(gain, *cov) for cov in covariances]
            r = correlation(base[sensors], empirical[shared])
            # Orient only by baseline. No empirical follow-up data enter this analysis.
            if r < 0:
                base *= -1
            for reduced in (low_map, high_map):
                if correlation(reduced[sensors], base[sensors]) < 0:
                    reduced *= -1
            post = (1 - interpolation_weight) * low_map + interpolation_weight * high_map
            normalized_change = post / np.linalg.norm(post) - base / np.linalg.norm(base)
            original = (cap, scheme, seed, radial, reflected, phase) == (
                80, "uniform_equal_count", 0, False, False, 0)
            rows.append(dict(cap_deg=cap, sampling_scheme=scheme, sampling_seed=seed,
                             radial_reflected=radial, azimuth_reflected=reflected,
                             azimuth_phase_steps=phase, original_balanced_embedding=original,
                             baseline_abs_r=abs(r), predicted_posterior_shift=shift(post - base),
                             predicted_l2_posterior_shift=shift(normalized_change)))

    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / "expanded_embedding_candidate_results.csv", index=False)
    with open(OUT_DIR / "expanded_embedding_robustness_results.json", "w") as handle:
        json.dump(summarize(table), handle, indent=2)


if __name__ == "__main__":
    main()
