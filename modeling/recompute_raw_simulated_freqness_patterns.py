#!/usr/bin/env python3
# Apply the network estimator to simulated sensor signals. Keep the raw spatial
# patterns available so the plotting code can apply its requested scaling
# consistently.

"""Recompute the simulated 24-Hz FREQ-NESS maps without spatial z-scoring."""

# Written with the assistance of ChatGPT Astra 6.3.

from __future__ import annotations

import os

os.environ.setdefault("MNE_DONTWRITE_HOME", "true")

import numpy as np

from modeling.forward import (
    MODEL_DIR,
    R_VALUES,
    compute_simulated_patterns,
    make_gain,
)


def main() -> None:
    gain, labels = make_gain()
    raw = compute_simulated_patterns(gain)
    output = MODEL_DIR / "figure6_raw_simulated_freqness_patterns.npz"
    np.savez_compressed(
        output,
        r_values=R_VALUES,
        raw_patterns=raw,
        channel_labels=np.asarray(labels),
        raw_spatial_means=raw.mean(axis=1),
        raw_spatial_sds=raw.std(axis=1),
        raw_l2_norms=np.linalg.norm(raw, axis=1),
    )
    print(f"Saved {output}")

    print("Raw spatial SDs:", raw.std(axis=1))


if __name__ == "__main__":
    main()
