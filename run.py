"""Run one analysis at a time on prepared, coded inputs."""

# Written with the assistance of ChatGPT Astra 6.3. 

import argparse
from pathlib import Path
import subprocess

import numpy as np
import pandas as pd

from analysis import cohorts, maps, networks



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["ged", "shifts", "clusters", "oud", "cohorts", "clinical", "gains"])
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path, help="Dedicated output directory")
    parser.add_argument("--symptoms", type=Path, help="Join improvement scores to shifts by id and visit")
    parser.add_argument("--permutations", type=int, default=5000)
    args = parser.parse_args()
    task, src, out = args.task, args.source, args.out
    if args.symptoms and task != "shifts":
        parser.error("--symptoms requires shifts")
    if not src.is_file():
        parser.error(f"Missing input {src}")
    # Keep each run separate so a failed analysis cannot leave a mixture of new
    # tables and old results.
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        parser.error("Choose an empty output directory")
    if task in ("clinical", "gains"):
        # Resolve R code relative to the launcher. Input and output paths remain
        # relative to the caller’s working directory. A failed model should also fail
        # the command.
        model = Path(__file__).resolve().parent / "analysis" / "models.R"
        subprocess.run(["Rscript", model, task, src, out], check=True)
    elif task == "cohorts":
        cohorts.analyze(pd.read_csv(src, dtype={"id": str}), out)
    elif task == "ged":
        # Process one prepared recording. Save the frequency axis with the maps so
        # the caller can select centers by Hz instead of guessing indices.
        m, p = networks.estimate(np.load(src, allow_pickle=False), networks.FREQUENCIES)
        np.savez(out / "network.npz", hz=networks.FREQUENCIES, maps=m, prominence=p)
    else:
        with np.load(src, allow_pickle=False) as data:
            if task == "clusters":
                maps.spatial(data, out, args.permutations)
            elif task == "oud":
                maps.whole_map(data).to_csv(out / "whole_map.csv", index=False)
            else:
                # Each row represents one observed follow-up paired with that
                # person’s baseline. Preserve both visits when available.
                d = maps.shifts(data)
                if args.symptoms:
                    symptoms = pd.read_csv(args.symptoms, dtype={"id": str})
                    # The outer join exposes missing matches on either side. A
                    # duplicate key would inflate the sample size, while an inner
                    # join could silently discard observations.
                    d = d.merge(symptoms, how="outer", on=["id", "visit"],
                                validate="one_to_one", indicator=True)
                    if not d.pop("_merge").eq("both").all():
                        raise ValueError("Unmatched EEG and clinical keys")
                d.to_csv(out / "shifts.csv", index=False)


if __name__ == "__main__":
    main()
