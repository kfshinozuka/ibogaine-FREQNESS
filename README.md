# Ibogaine, high-beta EEG networks and PTSD symptoms

Analysis code for "Reorganization of high-beta brain networks after ibogaine treatment" by Shinozuka et al., written largely with the assistance of ChatGPT Astra 6.3. The study follows frequency-specific EEG network topographies in veterans after ibogaine and examines their associations with PTSD symptoms. Independent BEST and Dortmund recordings provide cross-sectional comparisons. An additional OUD analysis and neural-field simulations address separate questions.

This repository starts from **prepared EEG, saved spatial patterns or derived tables**. It contains no participant records. Signal cleaning, artifact rejection, montage harmonization, participant linkage files and external toolboxes are outside this release.

## Software setup

Use Python 3.11 from the repository root. The mixed models also require R with the packages below.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
Rscript -e 'install.packages(c("nlme","lme4","lmerTest","emmeans"), repos="https://cloud.r-project.org")'
```

The command-line analyses require prepared NumPy arrays or CSV files. This release does not include study data or scripts that convert the original study files into these inputs. Run `python run.py --help` to see the available options.

## Find an analysis

| Question | Command in run.py | Manuscript |
|---|---|---|
| How are the leading map and relative eigenvalue estimated? | `ged` | Harmonized baseline analysis |
| Which spatial clusters change after ibogaine? | `clusters` | Figure 2 |
| How does posterior bias change within a participant? | `shifts` | Figures 2–3 |
| Do changes track CAPS-5 improvements? | `clinical` | Figure 3, S8 |
| How does baseline bias differ across cohorts? | `cohorts` | Figure 4, S9–S10 |
| Which fitted gains change? | `gains` | Figure 5 |
| Does the whole OUD map change? | `oud` | S7 |

The `clusters` command defaults to 5,000 permutations. Use `--permutations 100000` for the higher-precision analysis. The historical directional and inclusive two-sided analyses each use FDR correction across 58 maps.

The additional scripts in `analysis/` and `modeling/` use study-specific inputs under `Data/` and `Results/`. Their dependencies vary by script and include MATLAB, FieldTrip, BrainTrak, NFTsim, fsaverage, MNE, Matplotlib, openpyxl and the R packages dplyr and readr. These inputs and external tools are not bundled.

## Interpretation

Posterior bias is mean signed network activation over posterior sensors minus the corresponding anterior mean. Posterior shift is the follow-up bias minus baseline bias. Each map is L2-normalized separately before subtraction. The contrast itself is in its original units. Component orientation and component identity are distinct issues. The largest-absolute-loading convention fixes polarity for a given map but does not establish that the leading component represents the same network across visits.

Prominence is 100 times the largest generalized eigenvalue divided by the sum of the generalized eigenvalues. It is a relative share of the generalized eigenspectrum. Clinical improvement is baseline minus follow-up, so a positive score indicates fewer symptoms.

Cross-cohort comparisons are observational. Acquisition, recruitment and clinical characteristics differ by study. Adjusting for demographics cannot separate study effects from group effects. The BEST analysis uses baseline EEG only.
