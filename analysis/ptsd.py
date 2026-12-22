"""Figure S3. Paired PTSD subgroup maps with BH correction across 29 frequencies per visit."""

# Written with the assistance of ChatGPT 6.3 Astra.

import numpy as np, pandas as pd
from scipy.io import loadmat, savemat
from scipy.stats import t
from pathlib import Path
from scipy.stats import false_discovery_control as bh_adjust
from analysis.maps import clusters as connected

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Results/Landscape/SensorSpace"

out = DATA / 'Figure2_PTSD_20261217'
out.mkdir(exist_ok=True)
d = pd.read_excel(ROOT / 'Data/Subjective/Ibogaine MASTER.xlsx', sheet_name='Clinical').dropna(subset=['SubName']).set_index('SubName')
assert d.index.is_unique and len(d) == 30
ids = []
maps = []
for v, n in zip([2, 3, 4], [30, 30, 27]):
    ids.append([p.name.split('_V')[0] for p in sorted((ROOT / 'Data/EEG').glob(f'*_V{v}_*.set'))])
    a = loadmat(DATA / f'pats_V{v}_all.mat')[f'pats_V{v}_all']
    assert len(set(ids[-1])) == len(ids[-1]) == n and a.shape == (64, n, 29) and np.all(np.linalg.norm(a, axis=0) > 0)
    maps.append(a / np.linalg.norm(a, axis=0, keepdims=True))
assert set(ids[0]) == set(d.index) and ids[0] == ids[1] and ids[2] == [s for i, s in enumerate(ids[0]) if i not in [1, 2, 5]]
stat = loadmat(DATA / 'stat_V2_vs_V3_all_freq.mat', squeeze_me=True, struct_as_record=False)['stat_V2_vs_V3_all_freq'][23]
adj = np.array(stat.cfg.connectivity, bool)
np.fill_diagonal(adj, False)
labels = np.array(stat.label)
assert (adj == adj.T).all()
rng = np.random.default_rng(24025)
rows = []
clusters = []
z = np.zeros((64, 2, 3))
for j, visit in enumerate(['IP', '1M'], 1):
    keep = [s for s in ids[j] if d.loc[s, 'IsPTSDatBL'] == 1]
    n = len(keep)
    assert n == [23, 20][j - 1]
    bl = maps[0][:, [ids[0].index(s) for s in keep]]
    delta = maps[j][:, [ids[j].index(s) for s in keep]] - bl
    T_CRIT = t.ppf(.975, n - 1)
    for hz in range(2, 31):
        x = delta[:, :, hz - 2]
        if hz in [24, 25]:
            if j == 1:
                z[:, hz - 24, 0] = bl[:, :, hz - 2].mean(1)
            z[:, hz - 24, j] = x.mean(1) / x.std(1, ddof=1)
        obs = x.mean(1) * np.sqrt(n) / x.std(1, ddof=1)
        # Use one sign per participant across the whole scalp, so channel correlations
        # survive each baseline–follow-up swap.
        signs = rng.choice([-1., 1.], size=(5000, n))
        sums = signs @ x.T
        ts = sums * np.sqrt((n - 1) / (n * (x * x).sum(1) - sums**2))
        # Compare each cluster to the largest cluster of either sign in each draw.
        null = np.array([max((len(c) for sign in (1, -1)
                              for c in connected(sign * values > T_CRIT, adj)), default=0)
                         for values in ts])
        key = dict(visit=visit, n=n, Hz=hz)
        ps = [1.]
        for k, sgn in enumerate([1, -1]):
            for c in connected(sgn * obs > T_CRIT, adj):
                ps.append((1 + (null >= len(c)).sum()) / 5001)
                clusters.append(dict(**key, direction=['increase', 'decrease'][k], size=len(c), p=ps[-1], electrodes=' '.join(labels[c])))
        rows.append(dict(**key, p=min(ps)))
df = pd.DataFrame(rows)
df['p_BH29'] = df.groupby('visit').p.transform(bh_adjust)
df.to_csv(out / 'tests.csv', index=False)
cs = pd.DataFrame(clusters)
cs.to_csv(out / 'clusters.csv', index=False)
mask = np.zeros_like(z)
for c in cs.itertuples():
    if c.Hz not in [24, 25]:
        continue
    fam = df[df.visit == c.visit]
    if c.p <= fam.loc[fam.p_BH29 < .05, 'p'].max():
        mask[np.isin(labels, c.electrodes.split()), c.Hz - 24, 1 if c.visit == 'IP' else 2] = 1
savemat(out / 'maps.mat', dict(z=z, mask=mask, labels=labels))

# Paired regional scores and visit-level trajectories.
el = loadmat(ROOT / 'Data/elec.mat', simplify_cells=True)['elec']
assert np.array_equal(el['label'], labels)
ap = el['chanpos'][:, 0]
assert (ap < 0).sum() == 29 and (ap > 0).sum() == 35

# Each row retains the same participant across visits. Missing visits stay missing.
eligible = [key for key in ids[0] if d.loc[key, 'IsPTSDatBL'] == 1]
levels = np.full((len(eligible), 3, 2), np.nan)
for j, roster in enumerate(ids):
    for i, key in enumerate(eligible):
        if key in roster:
            x = maps[j][:, roster.index(key), 22:24]
            levels[i, j] = x[ap < 0].mean(0) - x[ap > 0].mean(0)
shifts = levels[:, 1:] - levels[:, 0:1]
savemat(out / 'visit_levels.mat', dict(levels=levels))
# Exact two-sided paired label swaps. Each map was oriented independently
# of visit, so swapping a pair simply negates its difference. For fixed
# sum of squares, |paired t| is monotone in |sum|. Global reversal pairs
# the two tails, so fix the first sign and enumerate the rest.
tests = []
for j in range(2):
    for k in range(2):
        x = shifts[:, j, k]
        x = x[np.isfinite(x)]
        sums = np.array([x[0]])
        for xi in x[1:]:
            sums = np.concatenate([sums + xi, sums - xi])
        p = np.mean(abs(sums) >= abs(x.sum()) - 1e-12)
        tests.append(dict(visit=['IP', '1M'][j], Hz=24 + k, n=len(x), b=x.mean(), p=p))
tests = pd.DataFrame(tests)
tests['p_FDR'] = bh_adjust(tests.p)
tests.to_csv(out / 'regional_tests_BH4.csv', index=False)
savemat(out / 'regional_tests.mat', dict(q4=tests.p_FDR.to_numpy().reshape(2, 2)))
