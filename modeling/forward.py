"""Embed the simulated field and estimate 24 Hz patterns in sensor space."""

# Written with the assistance of ChatGPT Astra 6.3.

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.fft import fft, ifft
from scipy.io import loadmat
from scipy.linalg import eigh


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "Results" / "Modeling"
FSAVERAGE = Path("Data/fsaverage")

SRATE = 1.0 / (2**-13 * 32)  # 256 Hz, as in the original simulation pipeline
FREQUENCY = 24.0
R_VALUES = np.round(np.arange(0.1, 1.01, 0.1), 1)

def make_forward_geometry():
    """Build the average-referenced lead field and spherical vertex coordinates."""
    import mne

    montage = mne.channels.make_standard_montage("biosemi64")
    info = mne.create_info(montage.ch_names, sfreq=SRATE, ch_types="eeg")
    info.set_montage(montage)

    bem = FSAVERAGE / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif"
    src = FSAVERAGE / "bem" / "fsaverage-ico-5-src.fif"
    fwd = mne.make_forward_solution(
        info=info,
        trans="fsaverage",
        src=str(src),
        bem=str(bem),
        meg=False,
        eeg=True,
        mindist=5.0,
        verbose=False,
    )
    n_cols = fwd["sol"]["data"].shape[1]
    n_verts = sum(space["nuse"] for space in fwd["src"])
    if n_cols == 3 * n_verts:
        fwd = mne.convert_forward_solution(
            fwd, surf_ori=True, force_fixed=True, use_cps=True, verbose=False
        )

    gain = fwd["sol"]["data"]
    avg_ref = np.eye(gain.shape[0]) - np.ones((gain.shape[0], gain.shape[0])) / gain.shape[0]
    gain_ar = avg_ref @ gain

    rr_used = np.vstack(
        [space["rr"][space["inuse"].astype(bool)] for space in fwd["src"]]
    )
    xyz = rr_used / np.linalg.norm(rr_used, axis=1, keepdims=True)
    theta = np.arccos(np.clip(xyz[:, 2], -1, 1))
    phi = np.arctan2(xyz[:, 1], xyz[:, 0])
    return gain_ar, montage.ch_names, theta, phi


def make_gain():
    """Reproduce the original sweep's quantile bins and alternating ring order."""
    gain_ar, labels, theta, phi = make_forward_geometry()
    cap = theta < np.deg2rad(80)
    cap_indices = np.flatnonzero(cap)

    rng = np.random.default_rng(0)
    picked = rng.choice(cap_indices, size=900, replace=False)
    quantiles = np.quantile(theta[picked], np.linspace(0, 1, 31))
    ordered: list[int] = []
    for ring_id in range(30):
        ring = picked[(theta[picked] >= quantiles[ring_id]) & (theta[picked] < quantiles[ring_id + 1])]
        ring = ring[np.argsort(phi[ring])]
        if ring_id % 2:
            ring = ring[::-1]
        if ring.size >= 30:
            ring = ring[:30]
        else:
            ring = np.pad(ring, (0, 30 - ring.size), mode="wrap")
        ordered.extend(ring.tolist())
    grid_order = np.asarray(ordered)
    return gain_ar[:, grid_order], labels


def filter_fgx(data: np.ndarray, frequency: float, fwhm: float) -> np.ndarray:
    n_points = data.shape[1]
    hz = np.linspace(0, SRATE, n_points)
    width = fwhm * (2 * np.pi - 1) / (4 * np.pi)
    kernel = np.exp(-0.5 * ((hz - frequency) / width) ** 2)
    kernel /= kernel.max()
    return 2 * np.real(ifft(fft(data, axis=1) * kernel, axis=1))


def bandwidth(frequency):
    """Select the nearest width in the original FREQ-NESS bandwidth schedule."""
    ref_frex, ref_fwhm = 2.439, 0.35
    above = np.linspace(ref_frex, ref_frex * 40, 80)
    below = np.linspace(ref_frex / 2, ref_frex / 12, 6)
    freqs = np.concatenate([below[::-1], above])
    fwhm_above = np.logspace(np.log10(ref_fwhm), np.log10(ref_fwhm * 80), 80)
    fwhm_below = np.logspace(np.log10(ref_fwhm), np.log10(ref_fwhm / 6), 7)
    widths = np.concatenate([fwhm_below[::-1][1:], fwhm_above])
    return widths[np.argmin(np.abs(freqs - frequency))]


def freqness_pattern(eeg):
    """Return the signed leading 24 Hz pattern in its original units."""
    fwhm = bandwidth(FREQUENCY)

    scale_ref = np.median(np.abs(eeg))
    order_mag = np.floor(np.log10(scale_ref))
    if order_mag < -2:
        eeg = eeg * 10 ** abs(order_mag - 1)

    narrow = filter_fgx(eeg, FREQUENCY, fwhm)
    cov_s = np.cov(narrow) + 1e-6 * np.eye(eeg.shape[0])
    cov_r = np.cov(eeg)
    evals_r = np.linalg.eigvalsh(cov_r)
    cov_r = 0.99 * cov_r + 0.01 * np.mean(evals_r) * np.eye(eeg.shape[0])
    evals, evecs = eigh(cov_s, cov_r)
    vector = evecs[:, np.argsort(evals)[::-1][0]]
    pattern = vector.T @ cov_s
    pattern *= np.sign(pattern[np.argmax(np.abs(pattern))])
    return pattern


def compute_simulated_patterns(gain: np.ndarray) -> np.ndarray:
    patterns = []
    for r_value in R_VALUES:
        path = MODEL_DIR / "ee_simulations" / f"nft_r{r_value:.1f}.mat"
        print(f"Processing {path.name}", flush=True)
        field = loadmat(path)["V_e_3d"]
        time_points, nx, ny = field.shape
        grid = field.reshape(time_points, nx * ny).T
        grid -= grid.mean(axis=0, keepdims=True)
        eeg = gain @ grid
        patterns.append(freqness_pattern(eeg))
    return np.vstack(patterns)
