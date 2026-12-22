#!/usr/bin/env python3
# This branch runs the simulator at the fitted gain ratios directly. Preserve the
# unrounded ratios when reproducing the immediate and one-month conditions.

"""Run NFTsim directly at the fitted immediate-post and one-month Gcc ratios."""

# Written with the assistance of ChatGPT 6.3 Astra.

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "Results" / "Modeling"
SIM_DIR = MODEL / "ee_simulations"
BASE_CONF = MODEL / "ct_pooled_high_accept_allsubs_V2.conf"
NFTSIM = ROOT / "Scripts" / "nftsim-master" / "bin" / "nftsim"

VISITS = {
    "baseline": 1.0,
    "immediate_post": 0.8926058321258473,
    "one_month": 0.8456525147108462,
}


def scale_coupling_1(text: str, multiplier: float) -> str:
    """Scale only Coupling 1 (the excitatory-to-excitatory cortical gain)."""
    pattern = re.compile(r"^(Coupling 1:\s+Map\s+-\s+nu:\s+)([-+0-9.eE]+)\s*$", re.MULTILINE)
    match = pattern.search(text)
    if match is None:
        raise RuntimeError("Could not locate Coupling 1 in the baseline configuration")
    original = float(match.group(2))
    replacement = f"{match.group(1)}{original * multiplier:.15g}"
    scaled = pattern.sub(replacement, text, count=1)
    # Only Population 1.V is converted below; suppress the duplicate 900-node
    # propagator output to reduce the temporary text file by approximately half.
    return scaled.replace("Propagator: 1.phi", "Propagator:")


def convert_output(output_file: Path, mat_file: Path) -> None:
    """Stream Population 1.V from NFTsim text output into a compressed MAT."""
    expected_rows = 15360  # 60 s / 0.00390625-s output interval
    phi = np.empty((expected_rows, 900), dtype=np.float64)
    with output_file.open("r") as handle:
        for line in handle:
            if line.startswith("===="):
                break
        next(handle)  # blank line
        next(handle)  # field names
        next(handle)  # node numbers
        row = 0
        for line in handle:
            values = np.fromstring(line, sep=" ", count=901)
            if values.size != 901:
                raise RuntimeError(f"Malformed NFTsim data row {row}: {values.size} values")
            if row >= phi.shape[0]:
                phi = np.vstack((phi, np.empty_like(phi)))
            phi[row] = values[1:]
            row += 1
    phi = phi[:row]
    if phi.shape != (expected_rows, 900):
        raise RuntimeError(f"Unexpected Population 1.V shape: {phi.shape}")
    field = np.reshape(phi, (expected_rows, 30, 30), order="F")
    savemat(mat_file, {"V_e_3d": field}, do_compression=True)


def main() -> None:
    SIM_DIR.mkdir(parents=True, exist_ok=True)
    baseline = BASE_CONF.read_text()
    metadata = {
        "baseline_configuration": str(BASE_CONF),
        "scaled_parameter": "Coupling 1 (Gcc,ee)",
        "interpolation_used": False,
        "visits": {},
    }

    for visit, multiplier in VISITS.items():
        tag = f"{multiplier:.6f}"
        conf_file = SIM_DIR / f"nft_r{tag}.conf"
        mat_file = SIM_DIR / f"nft_r{tag}.mat"
        conf_file.write_text(scale_coupling_1(baseline, multiplier))

        if mat_file.exists():
            field = loadmat(mat_file, variable_names=["V_e_3d"])["V_e_3d"]
            if field.shape == (15360, 30, 30):
                print(f"Reusing validated {mat_file}", flush=True)
                metadata["visits"][visit] = {
                    "Gcc_ee_multiplier": multiplier,
                    "configuration": str(conf_file),
                    "field_file": str(mat_file),
                    "field_shape": list(field.shape),
                }
                continue

        print(f"Running {visit}: Gcc,ee x {multiplier:.9f}", flush=True)
        with tempfile.TemporaryDirectory(prefix=f"nftsim_{visit}_") as tmp:
            output_file = Path(tmp) / f"nft_r{tag}.output"
            subprocess.run(
                [str(NFTSIM), "-i", str(conf_file), "-o", str(output_file)],
                check=True,
            )
            print(f"Converting {visit} output to MAT", flush=True)
            convert_output(output_file, mat_file)

        field = loadmat(mat_file, variable_names=["V_e_3d"])["V_e_3d"]
        if field.shape != (15360, 30, 30):
            raise RuntimeError(f"Unexpected field shape for {visit}: {field.shape}")
        metadata["visits"][visit] = {
            "Gcc_ee_multiplier": multiplier,
            "configuration": str(conf_file),
            "field_file": str(mat_file),
            "field_shape": list(field.shape),
        }
        print(f"Saved {mat_file}", flush=True)

    metadata_file = SIM_DIR / "exact_visit_gcc_simulations.json"
    metadata_file.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Saved {metadata_file}")


if __name__ == "__main__":
    main()
