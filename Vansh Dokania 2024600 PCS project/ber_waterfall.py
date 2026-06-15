"""
ber_waterfall.py  --  BONUS: BER vs SNR (waterfall curve)
=========================================================

Runs the full transmitter -> AWGN -> matched-filter -> detector chain at every
SNR in [0, 12] dB (step 2 dB) using a fresh stream of >= 100 000 bits per
SNR point, then plots BER vs SNR on a semilog axis.

Two systems are simulated for comparison:
    (a) Polar NRZ + rectangular pulse + matched filter (the "textbook" case
        with a clean closed-form BER curve  Q(sqrt(sps * SNR_lin)) )
    (b) Polar NRZ symbols + raised-cosine pulse + matched RC filter

Run:
    python ber_waterfall.py
"""

import os
import time
import numpy as np
import matplotlib.pyplot as plt

import dcs_blocks as d


# -------------------- parameters --------------------
# The prof suggests 0..12 dB; we extend a bit lower so the full waterfall
# shape is visible (at high SNR, 100k bits aren't enough to observe any
# errors).  Change the list freely.
SNR_DB_LIST   = np.arange(-4, 13, 2)       # -4, -2, 0, 2, ..., 12 dB
N_BITS        = 100_000                    # >= 100k as required
SPS           = 10
A             = 1.0
PULSE_BETA    = 0.5
PULSE_SPAN    = 6
RNG_SEED      = 42
SAVE_DIR      = 'figures'
# ----------------------------------------------------

os.makedirs(SAVE_DIR, exist_ok=True)
rng = np.random.default_rng(RNG_SEED)

# ---------------------------------------------------------------------------
# THEME
# ---------------------------------------------------------------------------
BG      = '#0d1117'
PANEL   = '#161b22'
GRID_C  = '#30363d'
TEXT_C  = '#e6edf3'
ACCENT1 = '#00e5ff'
ACCENT2 = '#ff4f7b'
ACCENT3 = '#ffa657'

plt.rcParams.update({
    'figure.facecolor':  BG,
    'axes.facecolor':    PANEL,
    'axes.edgecolor':    GRID_C,
    'axes.labelcolor':   TEXT_C,
    'axes.titlecolor':   TEXT_C,
    'xtick.color':       TEXT_C,
    'ytick.color':       TEXT_C,
    'text.color':        TEXT_C,
    'grid.color':        GRID_C,
    'legend.facecolor':  PANEL,
    'legend.edgecolor':  GRID_C,
    'legend.labelcolor': TEXT_C,
    'savefig.facecolor': BG,
})


# ---------- helpers --------------------------------------------------------
def simulate_rectangular(snr_db, n_bits, sps, A, rng):
    """Polar NRZ + rectangular pulse + matched filter (rectangular)."""
    bits = rng.integers(0, 2, size=n_bits)
    tx = d.line_encode(bits, 'polar_nrz', sps=sps, A=A)
    rx, _ = d.awgn_channel(tx, snr_db, rng=rng)

    # matched filter for a rectangular pulse of length sps is a rectangle of
    # length sps (just an integrate-and-dump).
    h = np.ones(sps)
    mf = np.convolve(rx, h, mode='full')

    # peak of bit i lies at index i*sps + sps - 1 in the 'full' output
    offset = sps - 1
    samples = d.sample_symbols(mf, sps=sps, n_symbols=n_bits, offset=offset)
    rx_bits = d.threshold_detect(samples, threshold=0.0)
    ber, errs, n = d.compute_ber(bits, rx_bits)
    return ber, errs, n


def simulate_rc(snr_db, n_bits, sps, A, beta, span, rng):
    """Polar NRZ symbols + RC pulse shaping + matched RC filter."""
    bits = rng.integers(0, 2, size=n_bits)
    symbols = np.where(bits == 1, A, -A).astype(float)
    _, p = d.raised_cosine_pulse(T=1.0, beta=beta, sps=sps, span=span)
    tx = d.pulse_shape(symbols, p, sps)
    rx, _ = d.awgn_channel(tx, snr_db, rng=rng)
    mf = d.matched_filter(rx, p)

    # the symbol peak in the cascaded tx-pulse + matched-filter response sits
    # at index (len(p) - 1) for symbol 0, then steps by sps.
    offset = len(p) - 1
    samples = d.sample_symbols(mf, sps=sps, n_symbols=n_bits, offset=offset)
    rx_bits = d.threshold_detect(samples, threshold=0.0)
    ber, errs, n = d.compute_ber(bits, rx_bits)
    return ber, errs, n


# ---------- run sweep ------------------------------------------------------
print(f'BER waterfall sweep,  N = {N_BITS:,} bits,  sps = {SPS}\n')
print(f'{"SNR(dB)":>8} | {"BER (rect)":>14} {"errs":>8} | '
      f'{"BER (RC)":>14} {"errs":>8} | {"theory":>14}')
print('-' * 80)

ber_rect = []
ber_rc   = []
ber_theo = d.theoretical_ber_polar(SNR_DB_LIST, sps=SPS)

t0 = time.time()
for snr_db, theo in zip(SNR_DB_LIST, ber_theo):
    b1, e1, _ = simulate_rectangular(snr_db, N_BITS, SPS, A, rng)
    b2, e2, _ = simulate_rc(snr_db, N_BITS, SPS, A, PULSE_BETA, PULSE_SPAN, rng)
    ber_rect.append(b1)
    ber_rc.append(b2)
    print(f'{snr_db:>8.1f} | {b1:>14.3e} {e1:>8d} | '
          f'{b2:>14.3e} {e2:>8d} | {theo:>14.3e}')
print(f'\nelapsed: {time.time() - t0:.1f} s')


# ---------- plot -----------------------------------------------------------
ber_rect = np.asarray(ber_rect)
ber_rc   = np.asarray(ber_rc)
floor    = 0.5 / N_BITS                   # measurement floor

fig, ax = plt.subplots(figsize=(9, 5.8))

# theoretical curve always drawn
for _lw in (6, 4, 2):
    ax.semilogy(SNR_DB_LIST, ber_theo, color=TEXT_C, ls=':', lw=_lw,
                alpha=0.06 if _lw > 2 else 1.0)
ax.semilogy(SNR_DB_LIST, ber_theo, color=TEXT_C, ls=':', lw=2,
            label=r'theory: $Q(\sqrt{sps \cdot \mathrm{SNR}_{lin}})$')

# split measured from "no errors observed"
mask_rect_meas = ber_rect > 0
mask_rect_zero = ~mask_rect_meas
for _lw in (6, 3, 2):
    if mask_rect_meas.any():
        ax.semilogy(SNR_DB_LIST[mask_rect_meas], ber_rect[mask_rect_meas],
                    'o-', color=ACCENT1, lw=_lw, ms=8 if _lw == 2 else 0,
                    alpha=0.08 if _lw > 2 else 1.0)
ax.semilogy(SNR_DB_LIST[mask_rect_meas], ber_rect[mask_rect_meas],
            'o-', color=ACCENT1, lw=2, ms=8,
            markeredgecolor=PANEL, markeredgewidth=0.8,
            label=f'simulated: NRZ + rectangular  (sps={SPS})')
if mask_rect_zero.any():
    ax.semilogy(SNR_DB_LIST[mask_rect_zero],
                np.full(mask_rect_zero.sum(), floor),
                'v', color=ACCENT1, ms=10, mfc='none', mew=2,
                label=f'rect:  no errors in {N_BITS:,} bits  (BER < {floor:.0e})')

mask_rc_meas = ber_rc > 0
mask_rc_zero = ~mask_rc_meas
for _lw in (6, 3, 2):
    if mask_rc_meas.any():
        ax.semilogy(SNR_DB_LIST[mask_rc_meas], ber_rc[mask_rc_meas],
                    's--', color=ACCENT2, lw=_lw, ms=8 if _lw == 2 else 0,
                    alpha=0.08 if _lw > 2 else 1.0)
ax.semilogy(SNR_DB_LIST[mask_rc_meas], ber_rc[mask_rc_meas],
            's--', color=ACCENT2, lw=2, ms=8,
            markeredgecolor=PANEL, markeredgewidth=0.8,
            label=f'simulated: NRZ + RC pulse (β={PULSE_BETA})')
if mask_rc_zero.any():
    ax.semilogy(SNR_DB_LIST[mask_rc_zero],
                np.full(mask_rc_zero.sum(), floor),
                'v', color=ACCENT2, ms=10, mfc='none', mew=2,
                label=f'RC: no errors in {N_BITS:,} bits  (BER < {floor:.0e})')

# subtle shaded region between the two simulated curves where both have data
_both = mask_rect_meas & mask_rc_meas
if _both.sum() > 1:
    ax.fill_between(SNR_DB_LIST[_both],
                    ber_rect[_both], ber_rc[_both],
                    alpha=0.07, color=ACCENT3, linewidth=0)

ax.set_xlabel('SNR  (dB)')
ax.set_ylabel('Bit error rate')
ax.set_title(f'BER vs. SNR waterfall curve  (N = {N_BITS:,} bits / point, sps = {SPS})')
ax.grid(True, which='both', alpha=0.4)
ax.minorticks_on()
ax.grid(True, which='minor', color=GRID_C, alpha=0.15, linewidth=0.35)
for spine in ax.spines.values():
    spine.set_linewidth(0.7)
    spine.set_color(GRID_C)
ax.legend(loc='lower left', fontsize=9)
ax.set_xlim(SNR_DB_LIST[0] - 0.5, SNR_DB_LIST[-1] + 0.5)
ax.set_ylim(floor / 5, 1)

fig.tight_layout()
fig.savefig(os.path.join(SAVE_DIR, '07_ber_waterfall.png'), dpi=140)
print(f'\nfigure saved to {SAVE_DIR}/07_ber_waterfall.png')
plt.show()
