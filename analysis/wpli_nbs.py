# Each input matrix represents one participant and visit. Connected components are
# sets of suprathreshold edges sharing nodes. Extent counts edges and is distinct
# from the count of scalp sensors in Figure 2.

# Written with the assistance of ChatGPT Astra 6.3.

from pathlib import Path
import json
import numpy as np
from scipy.io import loadmat
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path.cwd()
BASE = ROOT / 'Results/wPLI'
# Keep only one triangle of each symmetric connectivity matrix. Each undirected edge
# should contribute once to component extent.
pairs = np.array([(i, j) for j in range(64) for i in range(j)])
rows, cols = pairs.T
labels = np.atleast_1d(loadmat(ROOT / 'Data/elec.mat', simplify_cells=True)['elec']['label'])
n_subjects = 27
n_permutations = 5000
threshold = 3.1
rng = np.random.default_rng(20261123)
# Randomize the three visits independently within each participant. The same visit
# order applies to all edges from that participant.
permutations = np.argsort(rng.random((n_permutations, n_subjects, 3)), axis=-1)


def component_extents(stat):
    selected = np.flatnonzero(stat > threshold)
    a = coo_matrix((np.ones(2 * len(selected)),
                    (np.r_[rows[selected], cols[selected]], np.r_[cols[selected], rows[selected]])),
                   shape=(64, 64)).tocsr()
    _, membership = connected_components(a, directed=False)
    # Both endpoints of a retained edge belong to one connected component. Counting
    # by the first endpoint therefore counts each edge once.
    sizes = np.bincount(membership[rows[selected]], minlength=64)
    groups = np.flatnonzero(sizes > 0)
    return sorted([(int(sizes[g]), np.flatnonzero(membership == g)) for g in groups],
                  key=lambda x: x[0], reverse=True)


output = []
for band in ['24Hz', '25Hz', 'alpha', 'beta']:
    matrices = [np.loadtxt(BASE / f'ForNBS/nbs_matrices_{band}/{i:03d}.txt')
                for i in range(1, 82)]
    assert all(m.shape == (64, 64) and np.allclose(m, m.T) for m in matrices)
    y = np.stack([m[rows, cols] for m in matrices]).reshape(3, n_subjects, -1).transpose(1, 0, 2)
    grand_mean = y.mean((0, 1))
    total_ss = ((y - grand_mean)**2).sum((0, 1))

    def statistic(mean):
        ssr = n_subjects * ((mean - grand_mean)**2).sum(axis=-2)
        return (ssr / 2) / ((total_ss - ssr) / 78)
    observed = statistic(y.mean(axis=0))
    components = component_extents(observed)
    null = np.empty(n_permutations, dtype=int)
    for start in range(0, n_permutations, 100):
        stop = min(start + 100, n_permutations)
        reordered = y[np.arange(n_subjects)[None, :, None], permutations[start:stop], :]
        stats = statistic(reordered.mean(axis=1))
        for j, s in enumerate(stats, start):
            groups = component_extents(s)
            null[j] = groups[0][0] if groups else 0
    result = dict(band=band, n=n_subjects, permutations=n_permutations, threshold=threshold,
                  design='Three visit one-hot GLM with within-participant permutation blocks',
                  df_numerator=2, df_denominator=78, seed=20261123,
                  source='Existing exported wPLI matrices',
                  components=[dict(edges=size, nodes=[str(v) for v in labels[nodes]],
                                   p_FWER_original_NBS=float(np.mean(null >= size)),
                                   p_FWER_plus_one=float((1 + np.count_nonzero(null >= size)) / (n_permutations + 1)))
                              for size, nodes in components],
                  max_edge_F=float(observed.max()))
    if band == '24Hz':
        saved = loadmat(BASE / 'NBS_results_FDR_24Hz.mat', simplify_cells=True)['nbs']
        assert np.max(abs(observed - saved['STATS']['test_stat'][0])) < 1e-11
    print(json.dumps(result), flush=True)
    output.append(result)
Path('Results/wPLI/wpli_blocked_nbs_recovered.json').write_text(json.dumps(output, indent=2))
