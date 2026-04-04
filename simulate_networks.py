#!/usr/bin/env python3
import os, re, sys, shutil, subprocess, tempfile, time
from pathlib import Path
import numpy as np
import mne
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.linalg import eigh
from typing import Union, List, Optional
from scipy.fft import fft, ifft
from scipy.signal import hilbert
import re, subprocess, shutil, sys, warnings, json


# %% ========= USER SETTINGS =========
NFTSIM_CMD = "/home/shinozuka/Downloads/nftsim-master/bin/nftsim"   
OCTAVE_BIN = "octave"         # system octave command
# Path where nftsim_pkg (that provides nf.read) lives; we add its parent to Octave path
NFTSIM_PKG_PARENT = "/home/shinozuka/Downloads/nftsim-master"  # contains folder "nftsim_pkg" (or wherever nf.read resides)

BASE_CONF = Path("/home/shinozuka/Downloads/ct_pooled_high_accept_v2_allsubs.conf") # baseline conf to modify per run
WORK_DIR = Path("/home/shinozuka/Downloads/sweep_output_nu1_allsubs")  # where we put per-r results
WORK_DIR.mkdir(exist_ok=True, parents=True)

SRATE = 1.0 / (2**-13 * 32)                            

# Boost range
r_values = np.arange(0.1, 2.1, 0.1)  # 1.0 to 5.0, step 0.1

#%% Forward solution

N_SIDE = 30                        # 30×30 = 900 sources
CAP_MAX_DEG = 80                   # keep superior cap
RNG = np.random.default_rng(0)     # single deterministic RNG

# 1) Montage / info
montage = mne.channels.make_standard_montage("biosemi64")  
info = mne.create_info(montage.ch_names, sfreq=SRATE, ch_types="eeg")
info.set_montage(montage)

# 2) fsaverage assets
fs_dir = mne.datasets.fetch_fsaverage(verbose=True)
subjects_dir = str(fs_dir)
bem_fname = str(fs_dir / "bem" / "fsaverage-5120-5120-5120-bem-sol.fif")
src_fname = str(fs_dir / "bem" / "fsaverage-ico-5-src.fif")
trans = "fsaverage"

# 3) Forward
fwd = mne.make_forward_solution(info=info, trans=trans, src=src_fname, bem=bem_fname,
                                meg=False, eeg=True, mindist=5.0)
# fixed, surface-normal orientation
n_cols = fwd["sol"]["data"].shape[1]
n_verts_total = sum(sp["nuse"] for sp in fwd["src"])
if n_cols == 3 * n_verts_total:
    fwd = mne.convert_forward_solution(fwd, surf_ori=True, force_fixed=True, use_cps=True)

G = fwd["sol"]["data"]                    # [n_ch × n_src]
n_ch, n_src = G.shape

# 4) Average-reference the **gain** (so everything downstream is AR by construction)
R = np.eye(n_ch) - np.ones((n_ch, n_ch)) / n_ch
G_ar = R @ G

# 5) Source coordinates actually used by the forward
src_spaces = fwd["src"]
rr_used = np.vstack([s["rr"][s["inuse"].astype(bool)] for s in src_spaces])  # (n_src, 3)

r = np.linalg.norm(rr_used, axis=1, keepdims=True)
xyz = rr_used / r
theta0 = np.arccos(np.clip(xyz[:,2], -1, 1))
phi0   = np.arctan2(xyz[:,1], xyz[:,0])

cap0 = theta0 < np.deg2rad(CAP_MAX_DEG)   # 2° safety margin to avoid edge flips
idx_cap0 = np.flatnonzero(cap0)
N_SIDE = 30; N_KEEP = N_SIDE**2
rng = np.random.default_rng(0)
pick = rng.choice(idx_cap0, size=N_KEEP, replace=False)   # fixed membership

theta = np.arccos(np.clip(xyz[:,2], -1, 1))
phi   = np.arctan2(xyz[:,1], xyz[:,0])

# equal-count rings by *rotated* theta, on the fixed 'pick'
q = np.quantile(theta[pick], np.linspace(0,1,N_SIDE+1))
ordered = []
for r_id in range(N_SIDE):
    ring = pick[(theta[pick]>=q[r_id]) & (theta[pick]<q[r_id+1])]
    ring = ring[np.argsort(phi[ring])]         # order around ring
    if r_id % 2: ring = ring[::-1]             # snake
    # ensure exactly N_SIDE per ring (clip/pad deterministically)
    ring = ring[:N_SIDE] if ring.size>=N_SIDE else np.pad(ring, (0,N_SIDE-ring.size), mode='wrap')
    ordered.extend(ring.tolist())

idx_src_ordered = np.array(ordered)            # length 900, same set every α
grid_order = idx_src_ordered.reshape(N_SIDE, N_SIDE, order='F').ravel(order='F')

# forward (average-referenced)
G = fwd["sol"]["data"]
R = np.eye(G.shape[0]) - np.ones((G.shape[0],)*2)/G.shape[0]
G_sel = (R @ G)[:, grid_order]

#%% Helper function for FREQ-NESS

def filterFGx(data, srate, f, fwhm):
    """
    Narrow-band filter via frequency-domain Gaussian, adapted from MATLAB implementation.

    Parameters:
    - data     : np.ndarray, shape (channels x time)
    - srate    : float, sampling rate in Hz
    - f        : float, center frequency of the Gaussian filter
    - fwhm     : float, full-width at half maximum in Hz

    Returns:
    - filtdat : filtered data (same shape as input)
    - empVals : tuple, (empirical center frequency, empirical FWHM, temporal FWHM in ms)
    - fx      : Gaussian filter in frequency domain
    """
    n_points = data.shape[1]
    hz = np.linspace(0, srate, n_points)

    # Construct Gaussian filter
    s = fwhm * (2 * np.pi - 1) / (4 * np.pi)
    x = hz - f
    fx = np.exp(-0.5 * (x / s) ** 2)
    fx = fx / np.max(fx)  # gain-normalized

    # Apply filter in frequency domain
    fft_data = fft(data, axis=1)
    filtered = 2 * np.real(ifft(fft_data * fx, axis=1))

    # Compute empirical center frequency
    idx = np.argmin(np.abs(hz - f))
    emp_freq = hz[idx]

    # Empirical FWHM (frequency domain)
    try:
        left_half = fx[:idx]
        right_half = fx[idx:]
        fwhm_left = hz[np.argmax(left_half >= 0.5)]
        fwhm_right = hz[idx + np.argmax(right_half < 0.5)]
        emp_fwhm = fwhm_right - fwhm_left
    except:
        emp_fwhm = np.nan  # fallback

    # Temporal FWHM
    time_kernel = np.real(np.fft.fftshift(ifft(fx)))
    time_kernel /= np.max(np.abs(time_kernel))
    amp_env = np.abs(hilbert(time_kernel))
    amp_env /= np.max(amp_env)
    tx = np.arange(n_points) / srate
    center_idx = np.argmax(amp_env)
    try:
        left_t = tx[np.argmax(amp_env[:center_idx] >= 0.5)]
        right_t = tx[center_idx + np.argmax(amp_env[center_idx:] < 0.5)]
        temp_fwhm_ms = (right_t - left_t) * 1000
    except:
        temp_fwhm_ms = np.nan

    empVals = (emp_freq, emp_fwhm, temp_fwhm_ms)

    return filtered, empVals, fx

#%% FREQ-NESS adapted from MATLAB to Python

def FREQNESS_NetworkEstimation(
    data: np.ndarray,
    frex: Union[np.ndarray, List[float]],
    srate: float,
    duration: Optional[float] = None,
    fwidth: Optional[float] = None,
    filter_type: str = 'logarithmic',
    regularisation: float = 0.01,
    ncomps: int = 30,
) -> dict:

    frex = np.sort(np.array(frex))
    nfrex = len(frex)

    if duration is None:
        print("Duration not provided. Using full data duration.")
        duration = data.shape[1] / srate
    pnts2keep = int(duration * srate)

    if fwidth is None:
        print("Filter width not provided. Using default reference values.")
        ref_frex = 2.439
        ref_fwhm = 0.35
        nfrex_above, nfrex_below = 80, 6
        frex_above = np.linspace(ref_frex, ref_frex * (nfrex_above / 2), nfrex_above)
        frex_below = np.linspace(ref_frex / 2, ref_frex / (2 * nfrex_below), nfrex_below)
        frex_all = np.concatenate([frex_below[::-1], frex_above])
        fwhm_above = np.logspace(np.log10(ref_fwhm), np.log10(ref_fwhm * nfrex_above), nfrex_above)
        fwhm_below = np.logspace(np.log10(ref_fwhm), np.log10(ref_fwhm / nfrex_below), nfrex_below + 1)
        fwidth_all = np.concatenate([fwhm_below[::-1][1:], fwhm_above])
        idx = np.argmin(np.abs(frex_all - frex[0]))
        fwidth = fwidth_all[idx]

    if filter_type.lower() == 'logarithmic':
        fwidth_all = np.logspace(np.log10(fwidth), np.log10(fwidth * nfrex), nfrex)
    elif filter_type.lower() == 'linear':
        fwidth_all = np.linspace(fwidth, fwidth * nfrex, nfrex)
    else:
        print("Invalid filter type. Defaulting to 'logarithmic'.")
        fwidth_all = np.logspace(np.log10(fwidth), np.log10(fwidth * nfrex), nfrex)

    # Check scale of data
    scale_ref = np.median(np.abs(data))
    order_mag = np.floor(np.log10(scale_ref))
    if order_mag < -2:
        warnings.warn(f"The scale of your data is very low (order of magnitude: 10^{order_mag:.0f}).")
        scale = 10 ** abs(order_mag - 1)
        data = data * scale

    # Init outputs
    GED = {}
    broadData = data[:, :pnts2keep]
    n_chans = data.shape[0]
    GEDevals = np.zeros((ncomps, nfrex))
    GEDevecs = np.zeros((n_chans, ncomps, nfrex))
    GEDpats = np.zeros((n_chans, ncomps, nfrex))
    GEDts = np.zeros((ncomps, broadData.shape[1], nfrex))

    for frexi in range(nfrex):
        print(f"Processing frequency #{frexi+1}")
        narrowData, _, _ = filterFGx(broadData, srate, frex[frexi], fwidth_all[frexi])

        covS = np.cov(narrowData)
        covR = np.cov(broadData)

        covS += 1e-6 * np.eye(n_chans)
        evalsR = np.linalg.eigvalsh(covR)
        covR = (1 - regularisation) * covR + regularisation * np.mean(evalsR) * np.eye(n_chans)

        evals, evecs = eigh(covS, covR)
        sidx = np.argsort(evals)[::-1]
        evals = evals[sidx]
        evecs = evecs[:, sidx]

        evals = evals * 100 / np.sum(evals)
        GEDevecs[:, :, frexi] = evecs[:, :ncomps]
        GEDevals[:, frexi] = evals[:ncomps]

        for compi in range(ncomps):
            pat = GEDevecs[:, compi, frexi].T @ covS
            maxidx = np.argmax(np.abs(pat))
            GEDpats[:, compi, frexi] = pat * np.sign(pat[maxidx])
            GEDts[compi, :, frexi] = GEDevecs[:, compi, frexi].T @ broadData

    GED['evals'] = GEDevals
    GED['evecs'] = GEDevecs
    GED['pats'] = GEDpats
    GED['ts'] = GEDts
    GED['frex'] = frex

    return GED


#%% Simulate networks

def compute_cov_topography_from_mat(mat_path: Path) -> np.ndarray:
    """
    Compute covariance topography from configuration file
    """
    md = loadmat(mat_path)
    if "V_e_3d" not in md:
        raise RuntimeError(f"{mat_path} missing 'V_e_3d'")
    grid_field = md["V_e_3d"]  # shape: [T, ny, nx] with ny*nx = 900
    # --- REPLACE THIS with your actual computation ---
    
    T, NX, NY = grid_field.shape
    grid = grid_field.reshape(T, NX*NY).T               # (900, T)
    grid_mean = np.mean(grid, axis=0, keepdims=True)   # mean across channels
    grid_AR  = grid - grid_mean
    
    eeg = G_sel @ grid_AR                                    # (n_channels, T)
    
    # --- FREQ-NESS / GED at 24 Hz (assumed correct) ---
    GED = FREQNESS_NetworkEstimation(data=eeg, frex=np.atleast_1d(24.0),
                                     srate=SRATE, ncomps=1, regularisation=0.01)
    pat = GED['pats'][:, 0, :].mean(axis=1)
    topo = (pat - pat.mean()) / (pat.std() + 1e-12)
    topo = np.asarray(topo).reshape(-1)
    return topo


import re
import math

# Match any standalone numeric literal (int/float, optional sci part)
_NUMBER_RE = re.compile(r"""
(?<![A-Za-z_])                       # don't start in the middle of an identifier
[+-]?(?:\d+(?:\.\d+)?|\.\d+)         # mantissa (int or float)
(?:[eE][+-]?\d+)?                    # optional exponent
""", re.VERBOSE)

def _scale_literal_preserving_format(lit: str, scale: float) -> str:
    """Scale a numeric literal string by `scale`, preserving its exact formatting style."""
    val = float(lit) * scale

    m = re.fullmatch(r'([+-]?)(\d+(?:\.\d+)?|\.\d+)([eE])([+-]?)(\d+)', lit)
    if m:
        sign, mant, marker, esign, edigs = m.groups()
        # how many decimals 
        mant_dec = mant.split('.', 1)[1] if '.' in mant else ''
        d = len(mant_dec)
        # format using lowercase 'e' then fix case, sign, and exponent width
        s = f"{val:.{d}e}"  # e.g., -1.234567e-04
        sm = re.fullmatch(r'([+-]?)(\d+(?:\.\d+)?)(e)([+-])(\d+)', s)
        s_sign, s_mant, _, s_esign, s_edigs = sm.groups()
        # keep explicit '+' only if original had it
        if val >= 0 and sign != '+':
            out_sign = ''    # drop plus
        else:
            out_sign = '+' if val >= 0 else '-'
        # pad exponent to original width, keep original sign and marker case
        exp = s_edigs.zfill(len(edigs))
        return f"{out_sign}{s_mant}{marker}{esign or '+'}{exp}"

    # Plain decimal (or integer)
    m = re.fullmatch(r'([+-]?)(\d+)(?:\.(\d+))?', lit)
    if m:
        sign, intpart, frac = m.groups()
        if frac is None:
            # integer style: no decimal point; keep explicit '+' only if present
            rounded = int(round(val))
            s = f"{rounded:d}"
            if rounded >= 0 and sign != '+':
                return s
            return ('+' if rounded >= 0 else '') + s
        else:
            d = len(frac)  # preserve number of decimal places
            s = f"{val:.{d}f}"
            # Matplotlib/float formatting can emit '-0.000' near zero; normalize sign like input
            if s[0] != '-' and sign != '+':
                return s
            if s[0] != '-' and sign == '+':
                return '+' + s
            return s  # negative already has '-'

    # Fallback: if something odd, just return original
    return lit

def scale_coupling_nu(conf_text: str, coupling_idx: int, scale: float) -> str:
    """Multiply the 'nu:' list for a given Coupling N by `scale`, preserving formatting."""
    lines = conf_text.splitlines(True)
    out, i, inside = [], 0, False
    section_start = f"Coupling {coupling_idx}:"

    def is_header(line: str) -> bool:
        return bool(re.match(r"^(Coupling|Propagator|Population|Output|Time|Nodes|Connection matrix:)", line))

    while i < len(lines):
        line = lines[i]
        if not inside:
            out.append(line)
            if line.strip().startswith(section_start):
                # first line already contains "nu:" and some numbers
                if " nu:" in line:
                    prefix, rest = line.split(" nu:", 1)
                    scaled = _NUMBER_RE.sub(lambda m: _scale_literal_preserving_format(m.group(0), scale), rest)
                    out[-1] = prefix + " nu:" + scaled
                    inside = True
                i += 1
            else:
                i += 1
        else:
            # keep scaling subsequent lines until the next section header
            if is_header(line):
                inside = False
                continue
            scaled = _NUMBER_RE.sub(lambda m: _scale_literal_preserving_format(m.group(0), scale), line)
            out.append(scaled)
            i += 1

    return "".join(out)


def run_cmd(cmd, cwd=None, env=None):
    p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr

def run_nftsim(conf_path: Path, out_path: Path):
    # nftsim needs output filename (no extension assumptions here)
    code, out, err = run_cmd([NFTSIM_CMD, "-i", str(conf_path), "-o", str(out_path)])
    if code != 0:
        print(out)
        print(err, file=sys.stderr)
        raise RuntimeError("NFTsim failed")

def convert_to_mat_with_octave(nft_output: Path, mat_out: Path):
    octave_script = (
        "try; "
        f"addpath('{NFTSIM_PKG_PARENT}'); "
        "disp('Using nf.read from:'); which nf.read; "
        f"obj = nf.read('{nft_output}'); "
        "if ~isfield(obj,'data'), error('obj.data not found — check your NFTsim output format.'); end; "
        "phi = obj.data{1}; "
        "[num_time, num_nodes] = size(phi); "
        "nx = 30; ny = 30; "
        "if num_nodes ~= nx*ny, error('Expected nx*ny nodes, got %d', num_nodes); end; "
        "V_e_3d = reshape(phi, num_time, ny, nx); "
        f"save('-v7', '{mat_out}','V_e_3d'); "
        "catch ME; "
        "disp(ME.message); "
        "if isfield(ME,'stack'), "
        "  for k=1:numel(ME.stack), fprintf('at %s:%d\\n', ME.stack(k).file, ME.stack(k).line); end; "
        "end; "
        "exit(1); "
        "end; "
        "exit(0);"
    )
    code, out, err = run_cmd([OCTAVE_BIN, "--quiet", "--eval", octave_script])
    if code != 0 or not mat_out.exists():
        print("Octave stdout:\n", out)
        print("Octave stderr:\n", err, file=sys.stderr)
        raise RuntimeError("Octave conversion failed")

def make_topomap(cov_vec: np.ndarray, title: str, out_file: Path):
    if cov_vec.shape[0] != len(info["ch_names"]):
        raise ValueError(f"cov_vec length {cov_vec.shape[0]} != {len(info['ch_names'])} channels in montage")
    fig, ax = plt.subplots(figsize=(5, 4))
    # robust, symmetric color limits
    # mx = np.nanpercentile(np.abs(cov_vec), 98)  # avoid outliers
    vlim = (-2.1, 2.1)
    
    im = mne.viz.plot_topomap(
        cov_vec, info, axes=ax, show=False,
        cmap="RdBu_r", vlim=vlim, contours=6
        )
    ax.set_title(title)
    fig.colorbar(im[0], ax=ax)
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)
    

#%% ========= MAIN SWEEP =========
base_text = BASE_CONF.read_text()

for r in r_values:
    tag = f"r{r:.1f}"
    run_dir = WORK_DIR / tag
    run_dir.mkdir(exist_ok=True)

    # 1) make conf with scaled couplings 1 (excitatory to excitatory)
    conf_text = base_text
    conf_text = scale_coupling_nu(conf_text, coupling_idx=1, scale=r)

    conf_path = run_dir / f"conf_{tag}.conf"
    conf_path.write_text(conf_text)

    # 2) run NFTsim
    out_prefix = run_dir / f"nft_{tag}"
    run_nftsim(conf_path, out_prefix)

    # 3) convert to .mat via Octave nf.read
    mat_path = run_dir / f"nft_{tag}.mat"
    convert_to_mat_with_octave(out_prefix, mat_path)

    # 4) compute covariance topography 
    cov_vec = compute_cov_topography_from_mat(mat_path)

    # 5) plot & save
    fig_path = run_dir / f"topomap_{tag}.png"
    make_topomap(cov_vec, title=f"v_eex{r:.1f}", out_file=fig_path)

print("Done. Figures in:", WORK_DIR.resolve())

