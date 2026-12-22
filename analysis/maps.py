"""Figure 2, participant shifts for Figure 3, and S7 whole-map statistics."""

# Written with the assistance of ChatGPT Astra 6.3.

import numpy as np
import pandas as pd
from scipy.stats import false_discovery_control, t, ttest_1samp
from .networks import FREQUENCIES, posterior_bias, unit


def paired_maps(data):
    """Match by key, never by follow-up row number. Preserve baseline order."""
    frames = {}
    for name in ("baseline", "immediate", "month"):
        ids = list(data[name + "_ids"].astype(str))
        # The stored maps already carry the chosen polarity. Scale each participant x
        # frequency map before computing paired differences. Normalizing afterward
        # would erase the size of each change.
        maps = unit(data[name])
        if (len(ids) != len(set(ids)) or not all(i.strip() for i in ids)
                or maps.shape != (len(ids), 29, len(data["ap"]))):
            raise ValueError("Invalid visit keys or dimensions for " + name)
        # Rows can move when a participant misses a visit. Keep an explicit ID lookup
        # for each visit, after checking for duplicate keys.
        frames[name] = dict(zip(ids, maps))
    base = frames.pop("baseline")
    for visit, follow in frames.items():
        if not follow or not follow.keys() <= base.keys():
            raise ValueError("Missing baseline match for " + visit)
        # Baseline order makes the seeded permutation sequence reproducible even when
        # follow-up rows have been reordered.
        keys = [i for i in base if i in follow]
        yield visit, keys, np.stack([follow[i] - base[i] for i in keys])


def shifts(data):
    rows = []
    for visit, ids, delta in paired_maps(data):
        # Inputs to posterior_bias must be levels, never re-normalized difference maps.
        ap = data["ap"]
        # Use one baseline record to validate the shared electrode axis. Only the
        # coordinate checks are needed here.
        posterior_bias(data["baseline"][0], ap)
        scores = delta[..., ap < 0].mean(-1) - delta[..., ap > 0].mean(-1)
        # The array starts at 2 Hz. Python slice 22:24 includes 24 and 25 Hz. Average
        # these two contrasts within this participant and visit only.
        for key, values in zip(ids, scores):
            rows.append(dict(id=key, visit=visit, shift=values[22:24].mean()))
    return pd.DataFrame(rows)


def clusters(mask, adjacency):
    remaining = set(np.flatnonzero(mask))
    while remaining:
        stack = [remaining.pop()]
        comp = []
        while stack:
            node = stack.pop()
            comp.append(node)
            for j in np.flatnonzero(adjacency[node] & mask):
                if j in remaining:
                    # Mark a sensor as visited when queued. Two paths to the same
                    # sensor must count it only once toward cluster size.
                    remaining.remove(j)
                    stack.append(j)
        yield comp


def spatial(data, out, permutations=5000):
    """Reproduce the historical directional analysis and an inclusive two-tail check."""
    adj = data["adjacency"].astype(bool)
    labels = data["labels"].astype(str)
    if (adj.shape != (len(labels), len(labels)) or not np.array_equal(adj, adj.T)
            or len(set(labels)) != len(data["ap"]) or len(labels) != len(data["ap"])):
        raise ValueError("Channels and symmetric adjacency must match")
    rng = np.random.default_rng(24025)
    # Use the same complete-case participants in both Figure 2 contrasts. The
    # clinical analysis above instead keeps all available visit pairs.
    common = set(data["immediate_ids"].astype(str)) & set(data["month_ids"].astype(str))
    n = len(common)
    if n < 3 or permutations < 1:
        raise ValueError("Insufficient complete cases or permutations")
    # The two-sided .05 cutoff forms candidate clusters at each sensor. The
    # permutation distribution below supplies inference on cluster extent.
    threshold = t.ppf(.975, n - 1)
    rows, members = [], []
    for visit, ids, delta in paired_maps(data):
        for j, hz in enumerate(FREQUENCIES):
            # Use baseline minus follow-up to reproduce the saved directional tests.
            # Reverse the sign again when exporting the peak t statistic.
            x = -delta[[i in common for i in ids], j, :]
            obs = ttest_1samp(x, 0, axis=0).statistic
            if not np.isfinite(obs).all():
                raise ValueError("Degenerate paired differences")
            # Under a symmetric null, swapping the two observations in a pair
            # reverses its difference. One random sign per participant applies to all
            # electrodes, preserving their spatial dependence.
            signs = rng.choice([-1., 1.], size=(permutations, n))
            # Each row is one permutation. Sign reversal changes the column sums S
            # but preserves the sums of squares Q. Evaluate t = S sqrt(n-1) / sqrt(n
            # Q - S²) without allocating a permutation × person × electrode array.
            sums = signs @ x
            den = np.sqrt(np.maximum(0, n * (x * x).sum(0) - sums**2))
            ts = np.divide(sums * np.sqrt(n - 1), den, out=np.zeros_like(sums), where=den > 0)
            # Keep the largest electrode count separately for each direction and
            # draw. If no sensors pass the threshold, that maximum is zero.
            null = np.zeros((2, permutations), int)
            found = []
            for k, sign in enumerate([1, -1]):
                for ix, m in enumerate(sign * ts > threshold):
                    null[k, ix] = max(map(len, clusters(m, adj)), default=0)
                for comp in clusters(sign * obs > threshold, adj):
                    found.append((k, comp))
            # Retain a p-value of one for maps with no clusters so they still
            # contribute to the multiplicity correction.
            p, check = 1., 1.
            for k, comp in found:
                # Preserve the original strict tie rule for numerical replication only.
                directional = (1 + (null[k] > len(comp)).sum()) / (1 + permutations)
                # Cluster size is discrete and ties are common. This sensitivity test
                # counts ties and takes the larger null cluster across both signs in
                # each draw. The added one includes the observed arrangement.
                inclusive = (1 + (null.max(0) >= len(comp)).sum()) / (1 + permutations)
                p, check = min(p, directional), min(check, inclusive)
                # The peak helps locate the cluster. The cluster p-value is shared by
                # its members and provides no separate electrode-level test.
                peak = comp[np.argmax(abs(obs[comp]))]
                members.append(dict(visit=visit, hz=hz, size=len(comp), peak=labels[peak],
                                    t_followup_minus_baseline=-obs[peak], p_directional=directional,
                                    p_inclusive=inclusive, electrodes=" ".join(labels[sorted(comp)])))
            rows.append(dict(visit=visit, hz=hz, n=n, p_directional=p, p_inclusive=check))
    table = pd.DataFrame(rows)
    # Each rule contributes one minimum p per visit and frequency. Apply BH
    # separately to the two sets of 58 map tests.
    for method in ("directional", "inclusive"):
        table["q_" + method] = false_discovery_control(table["p_" + method])
    table.to_csv(out / "clusters.csv", index=False)
    members = pd.DataFrame(members, columns=[
        "visit", "hz", "size", "peak", "t_followup_minus_baseline",
        "p_directional", "p_inclusive", "electrodes"])
    members.to_csv(out / "members.csv", index=False)

    # Table 2 reports the largest positive cluster at each high-beta center.
    # The adjusted probability belongs to the map, not to the peak electrode.
    increases = members[(members.t_followup_minus_baseline > 0) & members.hz.isin([24, 25])]
    peaks = increases.sort_values("size", ascending=False).drop_duplicates(["visit", "hz"])
    peaks = peaks.merge(table[["visit", "hz", "n", "q_directional"]], on=["visit", "hz"])
    peaks["df"] = peaks.n - 1
    peaks.sort_values(["hz", "visit"]).to_csv(out / "table2.csv", index=False)


def whole_map(data):
    """OUD: paired visits on the same participant axis, exact sign flips."""
    a, b = data["before"], data["after"]
    if a.shape != b.shape or a.ndim != 3 or a.shape[1] != 29 or not 2 <= len(a) <= 15:
        raise ValueError("Use matched participant × 29 × electrode arrays (2–15 participants)")
    delta = unit(b) - unit(a)
    n = len(delta)
    # Treat the bits of each integer as one complete visit-swap assignment. There are
    # 2^n assignments including the observed ordering.
    signs = 2 * ((np.arange(2**n)[:, None] >> np.arange(n)) & 1) - 1
    # For each frequency, G[i,j] is the dot product of two participants’ change maps.
    # The squared norm of a signed group mean equals sᵀ G s / n². This avoids
    # rebuilding every sensor map for every assignment.
    gram = np.einsum("ifc,jfc->fij", delta, delta)
    null = np.einsum("pi,fij,pj->pf", signs, gram, signs, optimize=True) / (n * n)
    # Average across participants first. Opposing changes then cancel. This statistic
    # detects consistent change anywhere on the scalp, regardless of its
    # anterior–posterior direction.
    stat = (delta.mean(0)**2).sum(-1)
    # Include numerical ties. The exhaustive null already contains the observed
    # configuration, so no Monte Carlo adjustment is needed.
    p = (null >= stat - 1e-12).mean(0)
    return pd.DataFrame(dict(hz=FREQUENCIES, statistic=stat, p=p, p_FDR=false_discovery_control(p)))
