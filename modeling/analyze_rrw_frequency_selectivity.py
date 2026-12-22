"""Figure S11. Direct fitted-gain simulations using single-center bandwidths."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.fft import fft, ifft
from scipy.io import loadmat
from scipy.linalg import eigh

from modeling.forward import bandwidth, make_gain, SRATE


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "Results" / "Modeling"
SENSOR = ROOT / "Results" / "Landscape" / "SensorSpace"
OUT = MODEL / "ReviewerFrequencyValidation"
FIG = ROOT / "output" / "figures"
FREQS = np.arange(2.0, 31.0)
IP_MULTIPLIER = 0.8926058321258473
M1_MULTIPLIER = 0.8456525147108462


def project_field(gain: np.ndarray, multiplier: float) -> np.ndarray:
    tag = f"{multiplier:.6f}"
    field = loadmat(
        MODEL / "ee_simulations" / f"nft_r{tag}.mat",
        variable_names=["V_e_3d"],
    )["V_e_3d"]
    # Flatten the two spatial axes into a node axis. Its order must match the columns
    # of the forward matrix.
    grid = field.reshape(field.shape[0], -1).T
    grid -= grid.mean(axis=0, keepdims=True)
    return gain @ grid


def leading_patterns(eeg: np.ndarray, widths: np.ndarray) -> np.ndarray:
    """Leading FREQ-NESS patterns at 2--30 Hz."""
    scale_ref = np.median(np.abs(eeg))
    order_mag = np.floor(np.log10(scale_ref))
    if order_mag < -2:
        eeg = eeg * 10 ** abs(order_mag - 1)

    # The broadband reference is common across frequencies for this simulation.
    # Shrink its eigenvalues toward their average to stabilize the generalized
    # eigenproblem.
    cov_r = np.cov(eeg)
    evals_r = np.linalg.eigvalsh(cov_r)
    cov_r = 0.99 * cov_r + 0.01 * evals_r.mean() * np.eye(eeg.shape[0])
    fft_eeg = fft(eeg, axis=1)
    hz = np.linspace(0, SRATE, eeg.shape[1])
    patterns = np.zeros((eeg.shape[0], len(FREQS)))

    for j, (frequency, fwhm) in enumerate(zip(FREQS, widths)):
        width = fwhm * (2 * np.pi - 1) / (4 * np.pi)
        kernel = np.exp(-0.5 * ((hz - frequency) / width) ** 2)
        kernel /= kernel.max()
        narrow = 2 * np.real(ifft(fft_eeg * kernel, axis=1))
        cov_s = np.cov(narrow) + 1e-6 * np.eye(eeg.shape[0])
        _, vectors = eigh(cov_s, cov_r)
        # scipy returns eigenvalues in ascending order.
        pat = vectors[:, -1].T @ cov_s
        patterns[:, j] = pat * np.sign(pat[np.argmax(np.abs(pat))])
    return patterns


def align_to_reference(patterns: np.ndarray, reference: np.ndarray) -> np.ndarray:
    out = patterns.copy()
    for j in range(out.shape[1]):
        if np.dot(out[:, j], reference[:, j]) < 0:
            out[:, j] *= -1
    return out


def l2_columns(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=0, keepdims=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "Arial",
        "font.size": 12,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })
    gain, labels = make_gain()
    widths = np.array([bandwidth(f) for f in FREQS])
    simulation_multipliers = [IP_MULTIPLIER, M1_MULTIPLIER, 1.0]
    stack = np.stack([leading_patterns(project_field(gain, m), widths)
                      for m in simulation_multipliers])

    # Resolve the arbitrary GED sign against the x1.0 solution at each frequency.
    for k in range(len(simulation_multipliers) - 1):
        stack[k] = align_to_reference(stack[k], stack[-1])

    # Align polarity first, then normalize each condition separately.
    ip, month, baseline = [l2_columns(m) for m in stack]
    # Use the shared sensors in empirical montage order for both regional means.
    electrodes = loadmat(ROOT / "Data/elec.mat", simplify_cells=True)["elec"]
    shared = [i for i, name in enumerate(electrodes["label"]) if name in labels]
    sensors = np.array([labels.index(electrodes["label"][i]) for i in shared])
    ap = electrodes["chanpos"][shared, 0]
    posterior, anterior = sensors[ap < 0], sensors[ap > 0]
    table = pd.DataFrame(dict(hz=FREQS, width=widths))
    fig, ax = plt.subplots(figsize=(6.2, 4.5))
    for label, pattern, color in [("Immediate post", ip, "#4C78A8"), ("1 month", month, "#E07B54")]:
        delta = pattern - baseline
        table[label] = delta[posterior].mean(0) - delta[anterior].mean(0)
        ax.plot(FREQS, table[label], marker="o", ms=3, color=color, label=label)
    table.to_csv(OUT / "s11.csv", index=False)
    ax.set(xlabel="Frequency (Hz)", ylabel="Posterior shift", title="Posterior shift across frequencies")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    peak = table.loc[table.hz == 24, ["Immediate post", "1 month"]].to_numpy().max()
    ax.annotate("24 Hz", xy=(24, peak), xytext=(.87, .94), textcoords="axes fraction",
                ha="center", color="#C62828", arrowprops=dict(arrowstyle="-|>", color="#C62828"))
    fig.tight_layout()
    fig.savefig(FIG / "Fig_S11_resub.png", dpi=300)


if __name__ == "__main__":
    main()
