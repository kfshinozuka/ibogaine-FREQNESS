"""Network estimation on already prepared EEG. All map operations use channels last."""

# Written with the assistance of ChatGPT Astra 6.3.

import numpy as np
from scipy.linalg import eigh

FREQUENCIES = np.arange(2, 31)
# The 29 center frequencies are equally spaced. Bandwidths increase geometrically, so
# the 1 Hz center spacing is not the filter width.
WIDTHS = np.geomspace(.35, .35 * 29, 29)


def unit(x):
    x = np.asarray(x, dtype=float)
    # Keep a singleton channel axis so division broadcasts across sensors within a
    # single map. Pooling norms over visits would let one recording rescale another.
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm == 0):
        raise ValueError("Cannot normalize missing or zero maps")
    return x / norm


def orient(x):
    """Orient each map independently by its largest absolute loading."""
    z = unit(x)
    # A generalized eigenvector and its negative solve the same problem. Flip the
    # whole map together to preserve the relative signs of its sensors. In a tie,
    # argmax chooses the first sensor in the supplied order.
    anchor = np.argmax(abs(z), axis=-1, keepdims=True)
    return z * np.sign(np.take_along_axis(z, anchor, axis=-1))


def posterior_bias(maps, ap):
    """Signed posterior minus anterior means, separately for every L2 map."""
    z = unit(maps)
    # The supplied MISTIC axis is negative toward the back of the head. A rotated
    # layout or a reordered channel list would change the anatomical interpretation.
    ap = np.asarray(ap, dtype=float)
    if (ap.shape != (z.shape[-1],) or not np.isfinite(ap).all()
            or not (ap < 0).any() or not (ap > 0).any() or (ap == 0).any()):
        raise ValueError("Supply one nonzero MISTIC AP coordinate per channel and both regions")
    # Average each region separately so a region with more electrodes does not
    # automatically receive greater weight. Every electrode in each region
    # contributes.
    return z[..., ap < 0].mean(-1) - z[..., ap > 0].mean(-1)


def estimate(eeg, frequencies=(24, 25)):
    """Leading GED maps and prominence for channels x samples in microvolts at 200 Hz.

    Preserves the study's filter grid even when evaluating only a subset of centers.
    """
    x = np.asarray(eeg, dtype=float)
    if x.ndim != 2 or x.shape[0] < 2 or x.shape[1] < 200 or not np.isfinite(x).all():
        raise ValueError("Expected finite channel × sample EEG at 200 Hz")
    n = x.shape[1]
    identity = np.eye(len(x))
    # Rows are electrodes. The broadband covariance R is shared by all frequency
    # centers in this recording. Average referencing can reduce its rank, so shrink
    # it 1% toward an identity scaled to the mean sensor variance.
    ref = np.cov(x)
    ref = .99 * ref + .01 * identity * np.trace(ref) / len(x)
    spectrum = np.fft.fft(x)
    # Retain the endpoint-inclusive grid used in the harmonized study code.
    # Substituting the usual FFT bin centers would slightly change the estimated
    # maps.
    grid = np.linspace(0, 200, n)
    maps, prominence = [], []
    for hz in frequencies:
        if hz not in FREQUENCIES:
            raise ValueError("Only the 2–30 Hz integer grid is defined")
        # Index by the original center frequency even when estimating only 24 and 25
        # Hz. Recomputing the bandwidth schedule on two centers would change both
        # filters.
        sigma = WIDTHS[int(hz) - 2] * (2 * np.pi - 1) / (4 * np.pi)
        kernel = np.exp(-.5 * ((grid - hz) / sigma)**2)
        # The Gaussian weights the positive-frequency peak. Doubling the real part
        # restores the amplitude convention for a one-sided reconstruction.
        narrow = 2 * np.fft.ifft(spectrum * (kernel / kernel.max())).real
        # S is the narrowband sensor covariance. Its small additive diagonal depends
        # on the input units, which is why the input contract specifies microvolts.
        signal = np.cov(narrow) + 1e-6 * identity
        # Solve S w = lambda R w. SciPy orders eigenvalues from smallest to largest.
        # The last column is the spatial filter. Multiplying it by S yields the
        # sensor activation pattern that we orient and plot.
        values, vectors = eigh(signal, ref)
        maps.append(orient(signal @ vectors[:, -1]))
        # Report the leading share of this generalized eigenspectrum as a percentage.
        # It cannot be read as the percentage of raw EEG variance explained.
        prominence.append(100 * values[-1] / values.sum())
    return np.stack(maps), np.asarray(prominence)
