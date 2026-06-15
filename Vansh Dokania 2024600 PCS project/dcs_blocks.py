"""
End-to-End Digital Communication System - Core Building Blocks
================================================================
ECE Project | Course: Analog & Digital Communication
Reference: Haykin, "Communication Systems"

This module implements every block of a digital communication system as
independent, parametrised functions so they can be combined freely.

Blocks implemented
------------------
1. Source signal generation                     -> generate_source_signal
2. Sampling                                     -> sample_signal
3. Uniform quantization (PCM, mid-rise)         -> quantize, indices_to_bits, ...
4. Line codes                                   -> line_encode  (polar/onoff/bipolar/RZ/Manchester)
5. Pulse shaping (Haykin Eq. 7.36)              -> raised_cosine_pulse, sinc_pulse, pulse_shape
6. AWGN channel                                 -> awgn_channel
7. Matched filter                               -> matched_filter
8. Symbol sampling + threshold detection        -> sample_symbols, threshold_detect
9. Bit-error-rate                               -> compute_ber
10. Eye-diagram diagnostic (Haykin Sec. 7.10)   -> plot_eye_diagram
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erfc


# =============================================================================
# 1. SOURCE SIGNAL
# =============================================================================
def generate_source_signal(duration, fs, freqs=(50,), amps=(1.0,), phases=None):
    """Generate a (quasi) continuous-time message signal sampled at a high rate.

    Parameters
    ----------
    duration : float    -- length in seconds
    fs       : float    -- sampling rate used to *represent* the CT signal (Hz)
    freqs    : tuple    -- list of sinusoid frequencies (Hz)
    amps     : tuple    -- list of amplitudes
    phases   : tuple    -- list of phases (rad), default 0
    """
    if phases is None:
        phases = [0.0] * len(freqs)
    t = np.arange(0, duration, 1.0 / fs)
    x = np.zeros_like(t)
    for f, a, ph in zip(freqs, amps, phases):
        x += a * np.sin(2 * np.pi * f * t + ph)
    return t, x


# =============================================================================
# 2 & 3. SAMPLING + UNIFORM QUANTIZATION (PCM)
# =============================================================================
def sample_signal(t, x, fs_orig, fs_new):
    """Decimate the high-rate representation down to the actual sampling rate."""
    if fs_new > fs_orig:
        raise ValueError("fs_new must be <= fs_orig")
    factor = max(1, int(round(fs_orig / fs_new)))
    return t[::factor], x[::factor]


def quantize(x, n_bits, v_max=None):
    """Uniform mid-rise quantizer.

    Returns
    -------
    quantized_values : np.ndarray  -- reconstructed levels
    indices          : np.ndarray  -- integer codeword 0 .. L-1
    v_max            : float       -- saturation level used
    """
    if v_max is None:
        v_max = np.max(np.abs(x)) * 1.0001  # tiny margin to avoid edge clipping
    L = 2 ** n_bits
    delta = 2.0 * v_max / L

    # Mid-rise: level k corresponds to value (k + 0.5) * delta - v_max
    indices = np.floor((x + v_max) / delta).astype(int)
    indices = np.clip(indices, 0, L - 1)
    quantized_values = (indices + 0.5) * delta - v_max
    return quantized_values, indices, v_max


def indices_to_bits(indices, n_bits):
    """Serialise integer codewords to bits, MSB first."""
    indices = np.asarray(indices, dtype=int)
    bits = ((indices[:, None] >> np.arange(n_bits - 1, -1, -1)) & 1).astype(int)
    return bits.flatten()


def bits_to_indices(bits, n_bits):
    """Inverse of indices_to_bits."""
    bits = np.asarray(bits, dtype=int)
    n = len(bits) // n_bits
    bits = bits[: n * n_bits].reshape(n, n_bits)
    weights = 1 << np.arange(n_bits - 1, -1, -1)
    return bits @ weights


def dequantize(indices, n_bits, v_max):
    """Reconstruct levels from indices."""
    L = 2 ** n_bits
    delta = 2.0 * v_max / L
    return (indices + 0.5) * delta - v_max


# =============================================================================
# 4. LINE CODES
# =============================================================================
def line_encode(bits, code_type='polar_nrz', sps=10, A=1.0):
    """Map a bit stream to a baseband waveform using the chosen line code.

    Supported codes: 'polar_nrz', 'unipolar_nrz' (on-off),
                     'bipolar_ami', 'polar_rz', 'unipolar_rz', 'manchester'

    Returns waveform of length len(bits) * sps using a *rectangular* pulse.
    """
    bits = np.asarray(bits, dtype=int)
    n = len(bits)
    out = np.zeros(n * sps)

    if code_type == 'polar_nrz':
        levels = np.where(bits == 1, A, -A)
        out = np.repeat(levels, sps)

    elif code_type == 'unipolar_nrz':            # On-Off
        levels = np.where(bits == 1, A, 0.0)
        out = np.repeat(levels, sps)

    elif code_type == 'bipolar_ami':             # alternate mark inversion
        sign = 1
        for i, b in enumerate(bits):
            if b == 1:
                out[i * sps:(i + 1) * sps] = sign * A
                sign = -sign
            # else: leaves zeros

    elif code_type == 'polar_rz':                # +A (or -A) for half a bit, then 0
        half = sps // 2
        for i, b in enumerate(bits):
            v = A if b == 1 else -A
            out[i * sps:i * sps + half] = v

    elif code_type == 'unipolar_rz':
        half = sps // 2
        for i, b in enumerate(bits):
            if b == 1:
                out[i * sps:i * sps + half] = A

    elif code_type == 'manchester':              # IEEE 802.3:  1 -> +A,-A   0 -> -A,+A
        half = sps // 2
        for i, b in enumerate(bits):
            if b == 1:
                out[i * sps:i * sps + half] = A
                out[i * sps + half:(i + 1) * sps] = -A
            else:
                out[i * sps:i * sps + half] = -A
                out[i * sps + half:(i + 1) * sps] = A
    else:
        raise ValueError(f"Unknown line code: {code_type}")
    return out


# =============================================================================
# 5. PULSE SHAPING  (Haykin Eq. 7.36, raised cosine)
# =============================================================================
def raised_cosine_pulse(T, beta, sps, span=6):
    """Raised-cosine pulse, time domain.

        p(t) = sinc(t/T) * cos(pi*beta*t/T) / (1 - (2*beta*t/T)^2)

    Parameters
    ----------
    T     : symbol period (seconds)
    beta  : roll-off factor in [0,1]
    sps   : samples per symbol
    span  : truncate pulse to +/- span symbol periods
    """
    Ts = T / sps
    t = np.arange(-span * T, span * T + Ts / 2, Ts)
    p = np.empty_like(t)

    for i, ti in enumerate(t):
        if beta != 0 and np.isclose(abs(ti), T / (2 * beta), atol=1e-12):
            # singular point of the closed form: use the analytic limit
            p[i] = (np.pi / 4) * np.sinc(1.0 / (2.0 * beta))
        else:
            num = np.sinc(ti / T) * np.cos(np.pi * beta * ti / T)
            den = 1.0 - (2.0 * beta * ti / T) ** 2
            p[i] = num / den
    return t, p


def sinc_pulse(T, sps, span=6):
    """Pure sinc pulse (RC with beta = 0)."""
    Ts = T / sps
    t = np.arange(-span * T, span * T + Ts / 2, Ts)
    p = np.sinc(t / T)
    return t, p


def pulse_shape(symbols, pulse, sps):
    """Convolve a symbol stream (rate 1/sps) with the chosen pulse.

    The symbols are placed on an impulse train and convolved with `pulse`,
    producing a fully shaped baseband signal.
    """
    impulse_train = np.zeros(len(symbols) * sps)
    impulse_train[::sps] = symbols
    return np.convolve(impulse_train, pulse, mode='full')


# =============================================================================
# 6. AWGN CHANNEL
# =============================================================================
def awgn_channel(signal, snr_db, rng=None):
    """Add white Gaussian noise so that  P_signal / P_noise = 10^(SNR/10).

    Returns noisy signal *and* the noise power for diagnostics.
    """
    if rng is None:
        rng = np.random
    Ps = float(np.mean(signal ** 2))
    snr_lin = 10.0 ** (snr_db / 10.0)
    Pn = Ps / snr_lin if snr_lin > 0 else 0.0
    noise = np.sqrt(Pn) * rng.standard_normal(len(signal))
    return signal + noise, Pn


# =============================================================================
# 7. MATCHED FILTER
# =============================================================================
def matched_filter(signal, pulse):
    """Optimum receive filter:  h(t) = p(T - t)  -> for a real pulse this is p reversed."""
    h = pulse[::-1]
    return np.convolve(signal, h, mode='full')


# =============================================================================
# 8. SYMBOL SAMPLING + THRESHOLD DETECTION
# =============================================================================
def sample_symbols(filtered, sps, n_symbols, offset):
    """Pick the matched-filter output at the optimum instant of every symbol.

    Parameters
    ----------
    filtered  : full convolution output of the matched filter
    sps       : samples per symbol
    n_symbols : number of bits/symbols transmitted
    offset    : sample index of the FIRST symbol's optimum sampling instant
    """
    idx = offset + np.arange(n_symbols) * sps
    idx = idx[idx < len(filtered)]
    return filtered[idx]


def threshold_detect(samples, threshold=0.0):
    """Binary decision: > threshold -> 1 else 0."""
    return (samples > threshold).astype(int)


# =============================================================================
# 9. BIT ERROR RATE
# =============================================================================
def compute_ber(tx_bits, rx_bits):
    n = min(len(tx_bits), len(rx_bits))
    errors = int(np.sum(tx_bits[:n] != rx_bits[:n]))
    return errors / n, errors, n


def theoretical_ber_polar(snr_db, sps):
    """Theoretical BER of polar NRZ + matched filter in AWGN.

    With the convention used in this project (channel SNR = signal power / noise
    variance per sample), the SNR at the matched-filter output is sps * SNR_in,
    so BER = Q(sqrt(sps * SNR_lin)) = 0.5 * erfc(sqrt(sps*SNR_lin/2)).
    """
    snr_lin = 10.0 ** (np.asarray(snr_db) / 10.0)
    return 0.5 * erfc(np.sqrt(sps * snr_lin / 2.0))


# =============================================================================
# 10. EYE DIAGRAM
# =============================================================================
def plot_eye_diagram(signal, sps, symbols_per_trace=2, max_traces=200,
                     ax=None, title='Eye Diagram', skip_start=0,
                     color='#00e5ff', linewidth=0.6):
    """Overlay successive 2-symbol-period segments of the signal.

    skip_start : drop the leading transient of any pulse-shaped or filtered
                 waveform so peaks line up with the eye centre.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))

    trace_len = symbols_per_trace * sps
    usable = len(signal) - skip_start - trace_len
    if usable <= 0:
        ax.text(0.5, 0.5, 'signal too short', ha='center', va='center',
                transform=ax.transAxes)
        return ax
    n_traces = min(max_traces, usable // sps)
    t_axis = np.arange(trace_len) / sps

    for i in range(n_traces):
        s = skip_start + i * sps
        ax.plot(t_axis, signal[s:s + trace_len], color=color,
                alpha=0.35, linewidth=linewidth)

    # vertical lines at every symbol boundary (crossings at t = 0, 1, 2, ...)
    for k in range(symbols_per_trace + 1):
        ax.axvline(k, color='#ffffff', linewidth=0.6, linestyle='--', alpha=0.4)
    # horizontal zero line
    ax.axhline(0, color='#ffffff', linewidth=0.5, linestyle=':', alpha=0.3)

    # optimal sampling instants: small tick marks at the centre of each symbol
    for k in range(symbols_per_trace):
        ax.axvline(k + 0.5, color=color, linewidth=0.8, linestyle=':', alpha=0.55)

    # subtle eye-opening indicator: horizontal band around zero at sampling instants
    _eye_vals = []
    for i in range(n_traces):
        s = skip_start + i * sps
        seg = signal[s:s + trace_len]
        mid = int(0.5 * sps)
        if mid < len(seg):
            _eye_vals.append(seg[mid])
    if _eye_vals:
        _ev = np.array(_eye_vals)
        _lo, _hi = np.percentile(np.abs(_ev), [5, 95])
        ax.axhspan(-_lo * 0.25, _lo * 0.25, alpha=0.06, color=color, linewidth=0)

    ax.minorticks_on()
    ax.grid(True, which='minor', color='#30363d', alpha=0.12, linewidth=0.35)
    for spine in ax.spines.values():
        spine.set_linewidth(0.7)
        spine.set_color('#30363d')

    ax.set_xlabel('Time (symbol periods)')
    ax.set_ylabel('Amplitude')
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    return ax
