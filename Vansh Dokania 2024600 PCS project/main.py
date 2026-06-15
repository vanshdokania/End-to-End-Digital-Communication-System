"""
Runs the entire transmitter -> channel -> receiver chain end-to-end and
produces every figure the demo asks for.

How to run
----------
    python demo_main.py

All figures pop up on screen AND get saved as PNG inside ./figures/.

Change at the top of this file (the prof's "range of parameters"):
    SOURCE_FREQ, SAMPLE_RATE, N_BITS_QUANT,
    SPS, BIT_AMPLITUDE, LINE_CODE,
    PULSE_BETA, PULSE_SPAN,
    SNR_DB

Everything below the parameter block reuses the building blocks from
dcs_blocks.py and is the same code that will be exercised in the BER
waterfall script.
"""

import os
import numpy as np
import matplotlib.pyplot as plt

import dcs_blocks as d

# ---------------------------------------------------------------------------
# PARAMETERS - tweak freely, code must work for any reasonable choice
# ---------------------------------------------------------------------------
# 1) Source / sampling / quantisation
SOURCE_FREQ   = 50            # Hz, message tone
SOURCE_DUR    = 0.06          # seconds (3 message cycles, plenty of bits)
HIRATE        = 50_000        # Hz, "continuous-time" representation rate
SAMPLE_RATE   = 1_000         # Hz, Nyquist sampling rate
N_BITS_QUANT  = 4             # bits per sample (PCM resolution)

# 2) Line coding / pulse shaping
SPS           = 10            # samples per symbol/bit
BIT_AMPLITUDE = 1.0
LINE_CODE     = 'polar_nrz'   # try also: unipolar_nrz, bipolar_ami,
                              #          polar_rz, unipolar_rz, manchester
PULSE_BETA    = 0.5           # RC roll-off
PULSE_SPAN    = 6             # truncate RC pulse to +/- span symbols

# 3) Channel
SNR_DB        = 0             # dB, channel SNR for the single-shot demo
                              # (deliberately low so a handful of errors show
                              #  up in the detection plot. Try 8 dB for a
                              #  clean run, -2 dB for a stressed eye.)
N_DEMO_BITS   = 5000          # bits for the single-shot run
N_BITS_SHORT  = 18            # how many bits to show in the line-code waveform

# 4) Misc
RNG_SEED      = 0
SAVE_DIR      = 'figures'
# ---------------------------------------------------------------------------

os.makedirs(SAVE_DIR, exist_ok=True)
np.random.seed(RNG_SEED)

# ---------------------------------------------------------------------------
# THEME
# ---------------------------------------------------------------------------
BG      = '#0d1117'
PANEL   = '#161b22'
GRID_C  = '#30363d'
TEXT_C  = '#e6edf3'
ACCENT1 = '#00e5ff'   # cyan
ACCENT2 = '#ff4f7b'   # rose
ACCENT3 = '#7ee787'   # green
ACCENT4 = '#ffa657'   # amber
ACCENT5 = '#d2a8ff'   # lavender

LINE_PALETTE = [ACCENT1, ACCENT2, ACCENT3, ACCENT4, ACCENT5,
                '#58a6ff']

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


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(SAVE_DIR, name), dpi=130)


def _glow(ax, x, y, color, lw=1.4, alpha_base=0.18, layers=3):
    """Draw a soft glow halo behind a line by overlaying progressively wider,
    more transparent copies of the same trace."""
    for i in range(layers, 0, -1):
        ax.plot(x, y, color=color, lw=lw + i * 2.2,
                alpha=alpha_base / i, solid_capstyle='round')


def _style_ax(ax):
    """Apply minor grid and spine tweaks for a polished dark-theme look."""
    ax.minorticks_on()
    ax.grid(True, which='minor', color=GRID_C, alpha=0.15, linewidth=0.4)
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)
        spine.set_color(GRID_C)


# ===========================================================================
# DEMO 1 - Sampling and quantization (PCM)
# ===========================================================================
print('\n[1] Sampling + Quantization (PCM)')

t_ct, x_ct = d.generate_source_signal(SOURCE_DUR, HIRATE,
                                      freqs=(SOURCE_FREQ,), amps=(1.0,))
t_s, x_s   = d.sample_signal(t_ct, x_ct, HIRATE, SAMPLE_RATE)
x_q, idx, vmax = d.quantize(x_s, n_bits=N_BITS_QUANT)
bits_pcm = d.indices_to_bits(idx, N_BITS_QUANT)
print(f'  samples = {len(x_s)},  bits per sample = {N_BITS_QUANT}, '
      f'total bits = {len(bits_pcm)}')

fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
_glow(ax[0], t_ct * 1e3, x_ct, TEXT_C, lw=1.0)
ax[0].plot(t_ct * 1e3, x_ct, color=TEXT_C, lw=1.0, label='analog source m(t)')
ax[0].plot(t_s * 1e3, x_s, 'o', color=ACCENT3, ms=4, label='sampled',
           markeredgecolor=BG, markeredgewidth=0.5)
ax[0].step(t_s * 1e3, x_q, where='post', color=ACCENT2,
           label=f'quantized ({N_BITS_QUANT} bits)')
ax[0].fill_between(t_ct * 1e3, x_ct, alpha=0.06, color=TEXT_C)
ax[0].set_ylabel('Amplitude'); ax[0].grid(True, alpha=0.4); ax[0].legend()
ax[0].set_title(f'PCM:  {SOURCE_FREQ} Hz tone, fs = {SAMPLE_RATE} Hz, '
                f'{N_BITS_QUANT}-bit quantizer  ({2**N_BITS_QUANT} levels)')
_style_ax(ax[0])

_bits_x = np.arange(min(80, len(bits_pcm)))
_bits_y = bits_pcm[:80]
ax[1].step(_bits_x, _bits_y, where='post', color=ACCENT1, lw=1.3)
ax[1].fill_between(_bits_x, _bits_y, step='post', alpha=0.12, color=ACCENT1)
ax[1].set_ylim(-0.2, 1.2); ax[1].set_yticks([0, 1])
ax[1].set_xlabel('bit index'); ax[1].set_ylabel('bit')
ax[1].set_title('First 80 bits of the PCM stream (MSB first per sample)')
ax[1].grid(True, alpha=0.4)
_style_ax(ax[1])
save(fig, '01_pcm.png')


# ===========================================================================
# DEMO 2 - Line code outputs + eye diagram of the line code
# ===========================================================================
print('\n[2] Line codes + eye diagram (rectangular pulse)')

demo_bits = np.random.randint(0, 2, size=N_DEMO_BITS)

codes = ['polar_nrz', 'unipolar_nrz', 'bipolar_ami',
         'polar_rz',  'unipolar_rz',  'manchester']
fig, axes = plt.subplots(len(codes), 1, figsize=(11, 9), sharex=True)
short = demo_bits[:N_BITS_SHORT]
for ax, c, col in zip(axes, codes, LINE_PALETTE):
    s = d.line_encode(short, code_type=c, sps=SPS, A=BIT_AMPLITUDE)
    tt = np.arange(len(s)) / SPS
    _glow(ax, tt, s, col, lw=1.4)
    ax.plot(tt, s, color=col, lw=1.4)
    ax.fill_between(tt, s, alpha=0.07, color=col)
    ax.set_ylim(-1.6 * BIT_AMPLITUDE, 1.6 * BIT_AMPLITUDE)
    ax.set_ylabel(c, rotation=0, ha='right', va='center')
    ax.grid(True, alpha=0.4)
    _style_ax(ax)
# annotate the bits at the top of the FIRST panel only, inside the panel
for i, b in enumerate(short):
    axes[0].text(i + 0.5, 1.35 * BIT_AMPLITUDE, str(b),
                 ha='center', fontsize=9, color=ACCENT4, fontweight='bold')
fig.suptitle(f'Line-code waveforms for the same {N_BITS_SHORT}-bit pattern '
             f'(rectangular pulse, sps = {SPS})', y=0.995)
axes[-1].set_xlabel('Time (bit periods)')
save(fig, '02a_line_codes.png')

# Eye diagram of the chosen line code (rectangular pulse)
sig_line = d.line_encode(demo_bits, code_type=LINE_CODE,
                         sps=SPS, A=BIT_AMPLITUDE)
fig, ax = plt.subplots(figsize=(8, 4.5))
d.plot_eye_diagram(sig_line, SPS, symbols_per_trace=2, max_traces=150,
                   ax=ax, color=ACCENT1,
                   title=f'Eye diagram - {LINE_CODE}, '
                                f'rectangular pulse, noise-free')
save(fig, '02b_eye_linecode.png')

# ---- bonus: eye comparison for all four pulse types -----------------------
sig_nrz = d.line_encode(demo_bits, 'polar_nrz', sps=SPS, A=BIT_AMPLITUDE)
sig_rz  = d.line_encode(demo_bits, 'polar_rz',  sps=SPS, A=BIT_AMPLITUDE)
symbols_dem = np.where(demo_bits == 1, BIT_AMPLITUDE, -BIT_AMPLITUDE).astype(float)
_, p_rc_dem  = d.raised_cosine_pulse(T=1.0, beta=PULSE_BETA, sps=SPS,
                                     span=PULSE_SPAN)
_, p_snc_dem = d.sinc_pulse(T=1.0, sps=SPS, span=PULSE_SPAN)
sig_rc  = d.pulse_shape(symbols_dem, p_rc_dem,  SPS)
sig_sin = d.pulse_shape(symbols_dem, p_snc_dem, SPS)
skip_rc  = (len(p_rc_dem)  - 1) // 2
skip_sin = (len(p_snc_dem) - 1) // 2

eye_colors = [ACCENT1, ACCENT2, ACCENT3, ACCENT5]
fig, axes = plt.subplots(2, 2, figsize=(11, 7))
d.plot_eye_diagram(sig_nrz, SPS, ax=axes[0, 0], color=eye_colors[0],
                   title='NRZ (rectangular pulse)')
d.plot_eye_diagram(sig_rz,  SPS, ax=axes[0, 1], color=eye_colors[1],
                   title='RZ (rectangular, half-bit return-to-zero)')
d.plot_eye_diagram(sig_rc,  SPS, ax=axes[1, 0], skip_start=skip_rc,
                   color=eye_colors[2],
                   title=f'Raised-cosine pulse (β={PULSE_BETA})')
d.plot_eye_diagram(sig_sin, SPS, ax=axes[1, 1], skip_start=skip_sin,
                   color=eye_colors[3],
                   title='Sinc pulse')
fig.suptitle('Binary eye diagrams for the four pulse shapes', y=0.998)
save(fig, '02c_eye_all_pulses.png')


# ===========================================================================
# DEMO 3 - Pulse shaping and eye after RC
# ===========================================================================
print('\n[3] Raised-cosine pulse shaping (Haykin Eq. 7.36)')

T = 1.0   # work in normalized symbol time
t_rc, p_rc   = d.raised_cosine_pulse(T, beta=PULSE_BETA, sps=SPS,
                                     span=PULSE_SPAN)
t_sc, p_sinc = d.sinc_pulse(T, sps=SPS, span=PULSE_SPAN)

# (a) time-domain comparison RC vs sinc, plus a couple of beta values
beta_colors = [TEXT_C, ACCENT1, ACCENT4, ACCENT2]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
for beta, col in zip((0.0, 0.25, 0.5, 1.0), beta_colors):
    _, p = d.raised_cosine_pulse(T, beta, SPS, PULSE_SPAN)
    label = 'sinc (β=0)' if beta == 0 else f'RC β={beta}'
    _glow(ax[0], t_rc, p, col, lw=1.6)
    ax[0].plot(t_rc, p, lw=1.6, color=col, label=label)
ax[0].set_title('Raised-cosine pulse, time domain')
ax[0].set_xlabel('t / T'); ax[0].set_ylabel('p(t)')
ax[0].grid(True, alpha=0.4); ax[0].legend()
_style_ax(ax[0])

# (b) frequency domain - take FFT of each pulse, normalised
N_fft = 4096
freqs = np.fft.fftshift(np.fft.fftfreq(N_fft, d=T / SPS))
for beta, col in zip((0.0, 0.25, 0.5, 1.0), beta_colors):
    _, p = d.raised_cosine_pulse(T, beta, SPS, PULSE_SPAN)
    P = np.fft.fftshift(np.fft.fft(p, N_fft))
    P_dB = 20 * np.log10(np.abs(P) / np.max(np.abs(P)) + 1e-12)
    label = 'sinc (β=0)' if beta == 0 else f'RC β={beta}'
    _glow(ax[1], freqs, P_dB, col, lw=1.4)
    ax[1].plot(freqs, P_dB, color=col, lw=1.4, label=label)
ax[1].set_xlim(-1.5 / T, 1.5 / T); ax[1].set_ylim(-80, 5)
ax[1].set_xlabel('Frequency  (× 1/T)'); ax[1].set_ylabel('|P(f)|  (dB)')
ax[1].set_title('Raised-cosine vs sinc, frequency domain')
ax[1].grid(True, alpha=0.4); ax[1].legend()
_style_ax(ax[1])
save(fig, '03a_rc_pulse.png')

# (c) Build a pulse-shaped tx signal:  bits -> ±A symbols -> conv with RC pulse
symbols = np.where(demo_bits == 1, BIT_AMPLITUDE, -BIT_AMPLITUDE).astype(float)
tx_rc = d.pulse_shape(symbols, p_rc, SPS)

# eye diagram after RC.  The pulse adds (len(p_rc)-1)/2 samples of leading
# transient before the first symbol's peak, so we skip that for the eye.
skip_tx = (len(p_rc) - 1) // 2
fig, ax = plt.subplots(figsize=(8, 4.5))
d.plot_eye_diagram(tx_rc, SPS, symbols_per_trace=2, max_traces=150,
                   ax=ax, color=ACCENT3, skip_start=skip_tx,
                   title=f'Eye diagram after RC pulse shaping '
                         f'(β={PULSE_BETA}), noise-free')
save(fig, '03b_eye_rc.png')


# ===========================================================================
# DEMO 4 - AWGN channel and the eye seen at the receiver INPUT
# ===========================================================================
print(f'\n[4] AWGN channel, SNR = {SNR_DB} dB')
rx_noisy, Pn = d.awgn_channel(tx_rc, SNR_DB)
print(f'  signal power = {np.mean(tx_rc**2):.4f},  noise power = {Pn:.4f}')

fig, ax = plt.subplots(figsize=(8, 4.5))
d.plot_eye_diagram(rx_noisy, SPS, symbols_per_trace=2, max_traces=200,
                   ax=ax, color=ACCENT2, skip_start=skip_tx,
                   title=f'Eye diagram at receiver input (after AWGN, '
                         f'SNR = {SNR_DB} dB)')
save(fig, '04_eye_noisy.png')


# ===========================================================================
# DEMO 5 - Matched filter at the receiver and its eye diagram
# ===========================================================================
print('\n[5] Matched filter')
rx_mf = d.matched_filter(rx_noisy, p_rc)

# After matched filtering: tx_pulse_shape ⨯ matched_filter adds another
# (len(p_rc)-1)/2 samples before the first symbol peak.
skip_mf = (len(p_rc) - 1)        # tx pulse + rx pulse delays
fig, ax = plt.subplots(figsize=(8, 4.5))
d.plot_eye_diagram(rx_mf, SPS, symbols_per_trace=2, max_traces=200,
                   ax=ax, color=ACCENT5, skip_start=skip_mf,
                   title=f'Eye diagram at matched-filter output '
                         f'(SNR = {SNR_DB} dB)')
save(fig, '05_eye_mf.png')


# ===========================================================================
# DEMO 6 - Detected bits and bit error rate
# ===========================================================================
print('\n[6] Detection + BER')
n_sym = len(symbols)
samples = d.sample_symbols(rx_mf, sps=SPS, n_symbols=n_sym, offset=skip_mf)
detected = d.threshold_detect(samples, threshold=0.0)
ber, errs, n = d.compute_ber(demo_bits, detected)
print(f'  transmitted bits = {n},  errors = {errs},  BER = {ber:.3e}')

fig, ax = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
ix = np.arange(min(60, n_sym))
sc0 = ax[0].stem(ix, demo_bits[:len(ix)], basefmt=' ', label='transmitted')
sc0.stemlines.set_color(ACCENT1)
sc0.stemlines.set_linewidth(1.1)
sc0.markerline.set_color(ACCENT1)
sc0.markerline.set_markersize(5)
sc0.markerline.set_markeredgecolor(BG)
sc0.markerline.set_markeredgewidth(0.5)
ax[0].set_ylim(-0.2, 1.2); ax[0].set_yticks([0, 1])
ax[0].set_title(f'Transmitted vs. detected bits   '
                f'(BER = {ber:.3e}, errors = {errs}/{n})')
ax[0].grid(True, alpha=0.4); ax[0].legend(loc='upper right')
_style_ax(ax[0])

sc1 = ax[1].stem(ix, detected[:len(ix)], basefmt=' ', label='detected')
sc1.stemlines.set_color(ACCENT2)
sc1.stemlines.set_linewidth(1.1)
sc1.markerline.set_color(ACCENT2)
sc1.markerline.set_markersize(5)
sc1.markerline.set_markeredgecolor(BG)
sc1.markerline.set_markeredgewidth(0.5)
err_idx = np.where(demo_bits[:len(ix)] != detected[:len(ix)])[0]
if len(err_idx) > 0:
    ax[1].plot(err_idx, detected[err_idx], 'x', color=ACCENT4,
               ms=14, mew=2.5, label='error')
ax[1].set_ylim(-0.2, 1.2); ax[1].set_yticks([0, 1])
ax[1].set_xlabel('bit index'); ax[1].grid(True, alpha=0.4)
ax[1].legend(loc='upper right')
_style_ax(ax[1])
save(fig, '06_detected_bits.png')


print('\nAll figures written to ./%s/' % SAVE_DIR)
plt.show()
