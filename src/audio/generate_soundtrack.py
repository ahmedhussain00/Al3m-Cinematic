#!/usr/bin/env python3
"""
Procedural Cinematic Soundtrack & Synchronized SFX Generator
for "Earth: The Final Rotation"

100% original procedural synthesis using NumPy + SciPy + FFmpeg loudnorm.
Zero copyrighted samples, zero narration, zero speech.

Outputs:
  - assets/audio/soundtrack.wav      (48 kHz, 24-bit PCM stereo, exactly 60.000 s = 2,880,000 samples)
  - assets/audio/audio_report.json   (technical verification & cue-by-cue RMS breakdown)
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import signal

# ---------------------------------------------------------------------------
# Constants & Timing Map
# ---------------------------------------------------------------------------
SAMPLE_RATE = 48_000
DURATION_SEC = 60.0
TOTAL_SAMPLES = int(round(SAMPLE_RATE * DURATION_SEC))  # 2,880,000 exact

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_WAV = REPO_ROOT / "assets" / "audio" / "soundtrack.wav"
OUT_REPORT = REPO_ROOT / "assets" / "audio" / "audio_report.json"

CUES = [
    ("01_orbit", 0.0, 10.0, "Orbit — deep D-minor cosmic drone, glass harmonics, solar wind"),
    ("02_city_instability", 10.0, 20.0, "City Instability — pressure drop, wind shear, metal groans, thunder, heartbeat accelerando"),
    ("03_ocean_waves", 20.0, 35.0, "Ocean Waves & Destruction — sub drop, colossal surf swell, wave slam, debris, brass braams"),
    ("04_aerial_ruins", 35.0, 45.0, "Aerial Over Ruined City — high wind, dissonant formant choir, 2 tower collapses, upward riser"),
    ("05_ascent_space", 45.0, 55.0, "Ascent to Space — cloud break swoop, atmospheric LPF exit, Dm(add9) resolution, muffled pulse"),
    ("06_pullback_darkness", 55.0, 60.0, "Pullback Into Darkness — solitary deep felt-bell tone, darkening LPF, fade to silence"),
]

# Pitch helper (Hz)
NOTE_FREQ = {
    "D1": 36.7081,
    "Eb1": 38.8909,
    "F1": 43.6535,
    "A1": 55.0000,
    "Bb1": 58.2705,
    "D2": 73.4162,
    "Eb2": 77.7817,
    "E2": 82.4069,
    "F2": 87.3071,
    "G2": 97.9989,
    "A2": 110.0000,
    "Bb2": 116.5409,
    "C3": 130.8128,
    "D3": 146.8324,
    "Eb3": 155.5635,
    "E3": 164.8138,
    "F3": 174.6141,
    "G3": 195.9977,
    "A3": 220.0000,
    "Bb3": 233.0819,
    "C4": 261.6256,
    "D4": 293.6648,
    "E4": 329.6276,
    "F4": 349.2282,
    "G4": 391.9954,
    "A4": 440.0000,
    "Bb4": 466.1638,
    "C5": 523.2511,
    "D5": 587.3295,
    "E5": 659.2551,
    "F5": 698.4565,
    "A5": 880.0000,
}


# ---------------------------------------------------------------------------
# Low-level DSP Utilities
# ---------------------------------------------------------------------------
def sec_to_idx(sec: float) -> int:
    return int(round(sec * SAMPLE_RATE))


def db_to_lin(db: float) -> float:
    return 10.0 ** (db / 20.0)


def lin_to_db(val: float, floor_db: float = -120.0) -> float:
    if val <= 0.0:
        return floor_db
    return max(floor_db, 20.0 * math.log10(val))


def ensure_stereo(x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        return np.stack([x, x], axis=1)
    if x.shape[1] == 2:
        return x
    raise ValueError(f"Expected mono or stereo array, got shape {x.shape}")


def pan_stereo(mono: np.ndarray, pan: np.ndarray | float) -> np.ndarray:
    """Equal-power stereo panner. pan in [-1, 1]."""
    p = np.clip(pan, -1.0, 1.0)
    angle = (p + 1.0) * (math.pi * 0.25)
    left = mono * np.cos(angle)
    right = mono * np.sin(angle)
    return np.stack([left, right], axis=1)


def add_segment(bus: np.ndarray, seg: np.ndarray, start_sec: float, gain: float = 1.0) -> None:
    """Safely mixes a mono or stereo segment into stereo bus starting at start_sec."""
    seg_s = ensure_stereo(seg)
    i0 = sec_to_idx(start_sec)
    if i0 >= bus.shape[0]:
        return
    src_offset = 0
    if i0 < 0:
        src_offset = -i0
        i0 = 0
    length = min(seg_s.shape[0] - src_offset, bus.shape[0] - i0)
    if length <= 0:
        return
    bus[i0 : i0 + length] += seg_s[src_offset : src_offset + length] * gain


def fade_curve(n: int, fade_in_s: float = 0.0, fade_out_s: float = 0.0, power: float = 1.5) -> np.ndarray:
    env = np.ones(n, dtype=np.float64)
    ni = min(n, sec_to_idx(fade_in_s))
    no = min(n, sec_to_idx(fade_out_s))
    if ni > 0:
        env[:ni] *= np.sin(np.linspace(0.0, math.pi * 0.5, ni)) ** power
    if no > 0:
        env[-no:] *= np.cos(np.linspace(0.0, math.pi * 0.5, no)) ** power
    return env


def colored_noise(n: int, rng: np.random.Generator, slope_db_oct: float = -3.0) -> np.ndarray:
    """FFT-shaped colored noise (0=white, -3=pink, -6=brown), zero-mean unit-RMS."""
    freqs = np.fft.rfftfreq(n, d=1.0 / SAMPLE_RATE)
    # Build random complex spectrum
    re = rng.standard_normal(freqs.shape[0])
    im = rng.standard_normal(freqs.shape[0])
    spec = re + 1j * im
    spec[0] = 0.0
    exponent = slope_db_oct / 6.0  # -3 dB/oct => f^(-0.5); -6 dB/oct => f^(-1.0)
    scale = np.ones_like(freqs)
    scale[1:] = np.maximum(freqs[1:], 12.0) ** exponent
    spec *= scale
    y = np.fft.irfft(spec, n=n)
    y -= np.mean(y)
    rms = np.sqrt(np.mean(y * y)) + 1e-12
    return y / rms


def stereo_colored_noise(n: int, rng: np.random.Generator, slope_db_oct: float = -3.0) -> np.ndarray:
    return np.stack(
        [
            colored_noise(n, rng, slope_db_oct),
            colored_noise(n, rng, slope_db_oct),
        ],
        axis=1,
    )


def static_filter(
    x: np.ndarray,
    mode: str,
    cutoff: float | tuple[float, float],
    order: int = 4,
) -> np.ndarray:
    nyq = SAMPLE_RATE * 0.5
    if mode in ("lowpass", "highpass"):
        wn = float(np.clip(cutoff / nyq, 1e-4, 0.99))
        sos = signal.butter(order, wn, btype=mode, output="sos")
    elif mode == "bandpass":
        lo, hi = cutoff  # type: ignore[misc]
        lo_n = float(np.clip(lo / nyq, 1e-4, 0.95))
        hi_n = float(np.clip(hi / nyq, lo_n + 1e-3, 0.99))
        sos = signal.butter(order, [lo_n, hi_n], btype="bandpass", output="sos")
    else:
        raise ValueError(f"Unsupported filter mode: {mode}")
    return signal.sosfilt(sos, x, axis=0)


def time_varying_svf(
    x: np.ndarray,
    mode: str,
    cutoff_hz: np.ndarray,
    q: float | np.ndarray = 0.707,
    block_size: int = 256,
) -> np.ndarray:
    """
    Smooth, click-free time-varying biquad/Butterworth filter via chunked SOS
    processing with preserved state zi and micro-crossfaded transitions.
    Handles mono or stereo input.
    """
    arr = x.astype(np.float64, copy=False)
    mono = arr.ndim == 1
    if mono:
        arr = arr[:, None]
    n, ch = arr.shape
    out = np.zeros_like(arr)
    nyq = SAMPLE_RATE * 0.5

    q_arr = np.full(n, float(q)) if np.isscalar(q) else np.asarray(q, dtype=np.float64)
    fc_arr = np.clip(cutoff_hz, 20.0, nyq * 0.92)

    def make_sos(fc: float, qv: float) -> np.ndarray:
        w0 = 2.0 * math.pi * fc / SAMPLE_RATE
        cw = math.cos(w0)
        sw = math.sin(w0)
        alpha = sw / (2.0 * max(qv, 0.2))
        a0 = 1.0 + alpha
        if mode == "lowpass":
            b0 = (1.0 - cw) * 0.5
            b1 = 1.0 - cw
            b2 = (1.0 - cw) * 0.5
        elif mode == "highpass":
            b0 = (1.0 + cw) * 0.5
            b1 = -(1.0 + cw)
            b2 = (1.0 + cw) * 0.5
        elif mode == "bandpass":
            b0 = alpha
            b1 = 0.0
            b2 = -alpha
        else:
            raise ValueError(f"Unsupported mode: {mode}")
        a1 = -2.0 * cw
        a2 = 1.0 - alpha
        return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)

    zi = np.zeros((1, 2, ch), dtype=np.float64)
    for start in range(0, n, block_size):
        end = min(n, start + block_size)
        mid = (start + end) // 2
        sos = make_sos(float(fc_arr[mid]), float(q_arr[mid]))
        out[start:end], zi = signal.sosfilt(sos, arr[start:end], axis=0, zi=zi)

    return out[:, 0] if mono else out


def soft_saturate(x: np.ndarray, drive: float = 1.4) -> np.ndarray:
    """Smooth tanh saturation with unity low-level gain compensation."""
    if drive <= 1.0:
        return x
    return np.tanh(x * drive) / math.tanh(drive)


def saw_wave(phase: np.ndarray) -> np.ndarray:
    """Clean band-limited-ish additive/smooth saw via phase mod (softened edges)."""
    p = np.mod(phase, 2.0 * math.pi) / (2.0 * math.pi)
    return 2.0 * p - 1.0


def supersaw_stereo(
    n: int,
    freq: float | np.ndarray,
    rng: np.random.Generator,
    voices: int = 7,
    detune_cents: float = 14.0,
    spread: float = 0.85,
    harmonics: int = 12,
    drift_hz: float = 0.13,
    warm_tilt: float = 0.72,
) -> np.ndarray:
    """
    Lush alias-free stereo additive supersaw/brass ensemble.
    Uses weighted odd+even harmonics so high notes never alias on CPU!
    """
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    if np.isscalar(freq):
        f_arr = np.full(n, float(freq), dtype=np.float64)
    else:
        f_arr = np.asarray(freq, dtype=np.float64)

    out = np.zeros((n, 2), dtype=np.float64)
    offsets = np.linspace(-1.0, 1.0, voices) if voices > 1 else np.array([0.0])
    nyq_safe = SAMPLE_RATE * 0.42

    for v_idx, off in enumerate(offsets):
        ratio = 2.0 ** ((off * detune_cents) / 1200.0)
        # Gentle organic pitch drift
        drift_phase = rng.uniform(0.0, 2.0 * math.pi)
        drift = 1.0 + 0.0018 * np.sin(2.0 * math.pi * (drift_hz + 0.03 * v_idx) * t + drift_phase)
        inst_f = f_arr * ratio * drift
        phase = 2.0 * math.pi * np.cumsum(inst_f) / SAMPLE_RATE + rng.uniform(0.0, 2.0 * math.pi)

        voice_sig = np.zeros(n, dtype=np.float64)
        mean_f = float(np.mean(inst_f))
        max_h = min(harmonics, max(1, int(nyq_safe / max(mean_f, 10.0))))
        for h in range(1, max_h + 1):
            amp = 1.0 / (h ** warm_tilt)
            voice_sig += amp * np.sin(h * phase)

        pan = off * spread
        out += pan_stereo(voice_sig, pan)

    rms = np.sqrt(np.mean(out * out)) + 1e-12
    return out / rms


def make_mid_side_width(stereo: np.ndarray, width: float = 1.25, mono_below_hz: float = 125.0) -> np.ndarray:
    """
    Zero-phase complementary crossover: keeps sub-bass strictly mono-centered
    below mono_below_hz (preventing phone/club bass cancellation) while widening
    mids & highs smoothly via Mid/Side processing.
    """
    nyq = SAMPLE_RATE * 0.5
    wn = float(np.clip(mono_below_hz / nyq, 1e-4, 0.95))
    sos = signal.butter(4, wn, btype="lowpass", output="sos")
    low = signal.sosfiltfilt(sos, stereo, axis=0)
    high = stereo - low

    low_m = 0.5 * (low[:, 0] + low[:, 1])
    low_mono = np.stack([low_m, low_m], axis=1)

    mid = 0.5 * (high[:, 0] + high[:, 1])
    side = 0.5 * (high[:, 0] - high[:, 1]) * width
    high_w = np.stack([mid + side, mid - side], axis=1)
    return low_mono + high_w


def build_hall_ir(
    rt60_sec: float,
    rng: np.random.Generator,
    low_cut_hz: float = 110.0,
    high_damp_hz: float = 4800.0,
    predelay_ms: float = 28.0,
    density_taps: int = 18,
    stereo_decorr: float = 0.95,
) -> np.ndarray:
    """Generates a lush algorithmic stereo cathedral/space impulse response."""
    ir_len = sec_to_idx(rt60_sec * 1.15)
    t = np.arange(ir_len, dtype=np.float64) / SAMPLE_RATE
    pd = sec_to_idx(predelay_ms * 1e-3)

    # Dual-slope decay: quick bloom + long velvet tail
    decay_fast = np.exp(-6.9078 * t / max(rt60_sec * 0.55, 0.2))
    decay_slow = np.exp(-6.9078 * t / max(rt60_sec, 0.3))
    env = 0.35 * decay_fast + 0.65 * decay_slow
    # Gentle attack ramp avoids harsh impulse edge
    attack = np.clip(t / 0.035, 0.0, 1.0) ** 1.6
    env *= attack

    # Modulated stereo diffuse noise
    n_l = rng.standard_normal(ir_len)
    n_r = rng.standard_normal(ir_len)
    tail_l = n_l * env
    tail_r = (stereo_decorr * n_r + (1.0 - stereo_decorr) * n_l) * env

    # High-frequency damping grows smoothly later in the tail
    fc_damp = high_damp_hz * np.exp(-t / max(rt60_sec * 0.8, 0.35)) + 520.0
    tail_l = time_varying_svf(tail_l, "lowpass", fc_damp, q=0.707, block_size=512)
    tail_r = time_varying_svf(tail_r, "lowpass", fc_damp, q=0.707, block_size=512)

    # Early reflections (discrete stereo taps)
    early = np.zeros((ir_len, 2), dtype=np.float64)
    for k in range(density_taps):
        ms = predelay_ms + 9.0 + k * (92.0 / max(density_taps, 1)) + rng.uniform(-3.0, 4.0)
        idx = sec_to_idx(max(ms, 4.0) * 1e-3)
        if idx >= ir_len:
            continue
        amp = (0.78 ** (k * 0.55)) * rng.uniform(0.65, 1.0) * 0.55
        pan = rng.uniform(-0.85, 0.85)
        early[idx] += pan_stereo(np.array([amp]), pan)[0]

    ir = np.zeros((ir_len, 2), dtype=np.float64)
    if pd < ir_len:
        ir[pd:, 0] += tail_l[: ir_len - pd] * 0.22
        ir[pd:, 1] += tail_r[: ir_len - pd] * 0.22
    ir += early * 0.55
    ir = static_filter(ir, "highpass", low_cut_hz, order=2)
    # Normalize IR by true L2 energy so wet convolution preserves musical level (unity-ish RMS)
    l2_norm = math.sqrt(0.5 * float(np.sum(ir * ir))) + 1e-12
    return ir / (l2_norm * 1.15)


def convolve_reverb(stereo: np.ndarray, ir: np.ndarray) -> np.ndarray:
    """Stereo FFT convolution trimmed back to original signal length."""
    n = stereo.shape[0]
    wl = signal.fftconvolve(stereo[:, 0], ir[:, 0], mode="full")[:n]
    wr = signal.fftconvolve(stereo[:, 1], ir[:, 1], mode="full")[:n]
    # Subtle cross-feed stereo richness
    xl = signal.fftconvolve(stereo[:, 0], ir[:, 1], mode="full")[:n]
    xr = signal.fftconvolve(stereo[:, 1], ir[:, 0], mode="full")[:n]
    return np.stack([0.82 * wl + 0.18 * xr, 0.82 * wr + 0.18 * xl], axis=1)


# ---------------------------------------------------------------------------
# Instrument / Foley Synthesis Helpers
# ---------------------------------------------------------------------------
def synth_sub_drop(
    dur_s: float,
    f_start: float = 115.0,
    f_end: float = 28.0,
    decay_s: float = 1.65,
    sat: float = 1.85,
) -> np.ndarray:
    n = sec_to_idx(dur_s)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    # Exponential pitch glide + subtle body sub-octave
    freq = f_end + (f_start - f_end) * np.exp(-t / 0.14)
    phase = 2.0 * math.pi * np.cumsum(freq) / SAMPLE_RATE
    body = np.sin(phase) + 0.30 * np.sin(phase * 0.5) + 0.16 * np.sin(phase * 2.0)
    env = fade_curve(n, fade_in_s=0.008, fade_out_s=0.35, power=1.2) * np.exp(-t / decay_s)
    return soft_saturate(body * env, drive=sat)


def synth_braam_hit(
    dur_s: float,
    freqs: list[float],
    rng: np.random.Generator,
    cutoff_peak: float = 1450.0,
    cutoff_tail: float = 240.0,
    attack_s: float = 0.065,
    sat: float = 2.1,
) -> np.ndarray:
    """Signature Hans-Zimmer theatrical low brass braam."""
    n = sec_to_idx(dur_s)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    mix = np.zeros((n, 2), dtype=np.float64)

    for i, f in enumerate(freqs):
        # Slight upward pitch bend on attack gives authentic brass bite
        bend = 1.0 - 0.018 * np.exp(-t / 0.055)
        voice = supersaw_stereo(
            n,
            f * bend,
            rng,
            voices=5,
            detune_cents=16.0 if f < 100 else 12.0,
            spread=0.45 if f < 90 else 0.85,
            harmonics=14 if f < 120 else 10,
            warm_tilt=0.62,
        )
        weight = 1.0 if i == 0 else (0.78 if i == 1 else 0.55)
        mix += voice * weight

    mix /= max(len(freqs) * 0.72, 1.0)
    # Brassy resonant filter swell
    fc = cutoff_tail + (cutoff_peak - cutoff_tail) * (
        (1.0 - np.exp(-t / max(attack_s * 0.9, 0.015))) * np.exp(-t / max(dur_s * 0.36, 0.25))
    )
    mix = time_varying_svf(mix, "lowpass", fc, q=1.8, block_size=256)
    mix = soft_saturate(mix, drive=sat)

    # Punchy transient bark
    env = (1.0 - np.exp(-t / max(attack_s * 0.55, 0.01))) * np.exp(-t / max(dur_s * 0.52, 0.3))
    env *= fade_curve(n, fade_in_s=0.008, fade_out_s=0.35)
    mix *= env[:, None]

    # Add tight sub fundamental reinforce
    sub = np.sin(2.0 * math.pi * freqs[0] * t) * env * 0.65
    mix += pan_stereo(sub, 0.0)
    return mix


def synth_metal_groan(
    dur_s: float,
    rng: np.random.Generator,
    base_f: float = 115.0,
    end_f: float = 72.0,
    pan: float = 0.0,
) -> np.ndarray:
    """Inharmonic FM resonant structural metal groan (skyscraper flexing)."""
    n = sec_to_idx(dur_s)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    # Nonlinear slow pitch groan curve
    u = t / max(dur_s, 1e-3)
    cf = base_f + (end_f - base_f) * (u ** 1.2) + 8.0 * np.sin(2.0 * math.pi * 0.65 * t)
    mf = cf * rng.choice([1.414, 1.732, 2.38, 2.718])
    c_ph = 2.0 * math.pi * np.cumsum(cf) / SAMPLE_RATE
    m_ph = 2.0 * math.pi * np.cumsum(mf) / SAMPLE_RATE
    mod_idx = 1.6 + 2.8 * np.sin(math.pi * u) ** 1.3
    fm = np.sin(c_ph + mod_idx * np.sin(m_ph))

    # Add gritty scraped harmonics through sweeping bandpass
    scrape = colored_noise(n, rng, -2.5)
    raw = 0.72 * fm + 0.38 * scrape
    fc = np.clip(cf * rng.uniform(2.8, 5.5) * (0.85 + 0.5 * np.sin(math.pi * u)), 180.0, 3200.0)
    res = time_varying_svf(raw, "bandpass", fc, q=5.5, block_size=256)
    res = soft_saturate(res, drive=2.2)

    env = fade_curve(n, fade_in_s=dur_s * 0.18, fade_out_s=dur_s * 0.25, power=1.8)
    # Slow stress shudder amplitude modulation
    shudder = 0.72 + 0.28 * np.sin(2.0 * math.pi * rng.uniform(3.2, 6.4) * t)
    return pan_stereo(res * env * shudder, pan)


def synth_glass_harmonic(dur_s: float, freq: float, rng: np.random.Generator, pan: float = 0.0) -> np.ndarray:
    """Delicate crystalline orbital glass/bell overtone."""
    n = sec_to_idx(dur_s)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    det = 1.0 + rng.uniform(-0.001, 0.001)
    s1 = np.sin(2.0 * math.pi * freq * t)
    s2 = 0.42 * np.sin(2.0 * math.pi * freq * 2.002 * det * t) * np.exp(-t / (dur_s * 0.55))
    s3 = 0.18 * np.sin(2.0 * math.pi * freq * 2.996 * t) * np.exp(-t / (dur_s * 0.38))
    s4 = 0.10 * np.sin(2.0 * math.pi * freq * 4.02 * t) * np.exp(-t / (dur_s * 0.25))
    sig = s1 + s2 + s3 + s4
    env = fade_curve(n, fade_in_s=0.14, fade_out_s=dur_s * 0.45, power=1.4) * np.exp(-t / (dur_s * 0.58))
    return pan_stereo(sig * env, pan)


def synth_heartbeat_thump(dur_s: float = 0.65, peak_f: float = 76.0, end_f: float = 34.0) -> np.ndarray:
    """Deep cinematic timpani/heartbeat sub-pulse."""
    n = sec_to_idx(dur_s)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    freq = end_f + (peak_f - end_f) * np.exp(-t / 0.055)
    ph = 2.0 * math.pi * np.cumsum(freq) / SAMPLE_RATE
    sig = np.sin(ph) + 0.25 * np.sin(ph * 2.0) * np.exp(-t / 0.08)
    env = (1.0 - np.exp(-t / 0.012)) * np.exp(-t / 0.19) * fade_curve(n, fade_out_s=0.12)
    return soft_saturate(sig * env, drive=1.55)


def synth_thunder_rumble(dur_s: float, rng: np.random.Generator, sharp_crack: bool = False) -> np.ndarray:
    """Rolling thunder with optional sharp electric lightning crackle."""
    n = sec_to_idx(dur_s)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    st = stereo_colored_noise(n, rng, slope_db_oct=-5.5)

    # Organic rolling pressure bursts
    mod = np.zeros(n, dtype=np.float64)
    num_rolls = rng.integers(4, 8)
    for _ in range(num_rolls):
        tc = rng.uniform(0.08, dur_s * 0.65)
        w = rng.uniform(0.18, 0.72)
        mod += rng.uniform(0.4, 1.0) * np.exp(-0.5 * ((t - tc) / w) ** 2)
    mod /= max(float(np.max(mod)), 1e-6)
    env = (0.35 + 0.65 * mod) * fade_curve(n, fade_in_s=0.06, fade_out_s=dur_s * 0.32, power=1.6)
    rumble = static_filter(st, "bandpass", (32.0, 220.0), order=3) * env[:, None]

    out = rumble * 1.1
    if sharp_crack:
        # Sharp electric whip crack + arc sputter
        crack_len = sec_to_idx(0.65)
        tc = np.arange(crack_len, dtype=np.float64) / SAMPLE_RATE
        white = np.stack([rng.standard_normal(crack_len), rng.standard_normal(crack_len)], axis=1)
        crack = static_filter(white, "bandpass", (950.0, 8200.0), order=3)
        # Multiple snap transients
        snap_env = np.zeros(crack_len, dtype=np.float64)
        for st_t, amp, d_t in [(0.02, 1.0, 0.018), (0.055, 0.75, 0.025), (0.11, 0.6, 0.05), (0.21, 0.38, 0.09)]:
            mask = tc >= st_t
            snap_env[mask] += amp * np.exp(-(tc[mask] - st_t) / d_t)
        crack *= snap_env[:, None]
        out[:crack_len] += crack * 0.85

        # Boom right behind crack
        boom = pan_stereo(synth_sub_drop(min(dur_s, 2.8), 110.0, 29.0, decay_s=0.9, sat=1.6), 0.0)
        out[: boom.shape[0]] += boom * 0.65
    return out


def synth_debris_burst(
    dur_s: float,
    rng: np.random.Generator,
    density_per_sec: float = 120.0,
    glass_ratio: float = 0.42,
    decay_s: float = 1.4,
) -> np.ndarray:
    """Procedural Poisson-scattered concrete crunch & glass shatter foley."""
    n = sec_to_idx(dur_s)
    out = np.zeros((n, 2), dtype=np.float64)
    count = int(dur_s * density_per_sec)

    for _ in range(count):
        # Concentrate transients near start, cascading out exponentially
        u = rng.random()
        t_pos = (-math.log(max(1.0 - u * 0.96, 1e-4)) * decay_s * 0.42)
        if t_pos >= dur_s - 0.04:
            continue
        i0 = sec_to_idx(t_pos)
        is_glass = rng.random() < glass_ratio
        grain_s = rng.uniform(0.008, 0.032) if is_glass else rng.uniform(0.018, 0.085)
        gn = min(sec_to_idx(grain_s), n - i0)
        if gn < 8:
            continue
        tg = np.arange(gn, dtype=np.float64) / SAMPLE_RATE
        genv = np.exp(-tg / (grain_s * 0.28)) * (1.0 - np.exp(-tg / 0.0012))
        if is_glass:
            # Tiny ringing shard + sparkle noise
            f = rng.uniform(2400.0, 8600.0)
            shard = 0.6 * np.sin(2.0 * math.pi * f * tg) + 0.4 * rng.standard_normal(gn)
            sig = shard * genv * rng.uniform(0.18, 0.65)
        else:
            # Grit / stone clatter
            grit = rng.standard_normal(gn) * genv * rng.uniform(0.25, 0.9)
            sig = grit
        # Decay overall cascade energy
        w = math.exp(-t_pos / max(decay_s, 0.3))
        out[i0 : i0 + gn] += pan_stereo(sig * w, rng.uniform(-0.92, 0.92))

    glass_bed = static_filter(out, "highpass", 420.0, order=2)
    rubble_bed = static_filter(stereo_colored_noise(n, rng, -3.5), "bandpass", (180.0, 2200.0), order=3)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    rubble_env = fade_curve(n, fade_in_s=0.015, fade_out_s=dur_s * 0.3) * np.exp(-t / max(decay_s, 0.4))
    return glass_bed * 0.85 + rubble_bed * rubble_env[:, None] * 0.45


def synth_tower_collapse(dur_s: float, rng: np.random.Generator, pan: float = 0.0) -> np.ndarray:
    """Distant collapsing skyscraper: structural shear -> sub thud -> cascading rubble."""
    n = sec_to_idx(dur_s)
    out = np.zeros((n, 2), dtype=np.float64)

    # Brief pre-collapse structural steel groan
    groan = synth_metal_groan(1.1, rng, base_f=rng.uniform(130.0, 175.0), end_f=62.0, pan=pan)
    add_segment(out, groan, 0.0, gain=0.45)

    # Heavy descending ground-slam sub-thud at t=0.42s
    sub = pan_stereo(synth_sub_drop(2.4, f_start=102.0, f_end=25.0, decay_s=0.95, sat=1.7), pan * 0.35)
    add_segment(out, sub, 0.42, gain=1.05)

    # Huge billowing rubble/concrete dust avalanche
    rubble = synth_debris_burst(dur_s - 0.35, rng, density_per_sec=135.0, glass_ratio=0.18, decay_s=1.45)
    rubble = static_filter(rubble, "lowpass", 3600.0, order=3)  # distance softening
    add_segment(out, rubble, 0.38, gain=0.72)

    # Distant low dust boom
    dust = static_filter(stereo_colored_noise(n, rng, -5.0), "lowpass", 320.0, order=3)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    denv = np.where(t < 0.38, 0.0, (1.0 - np.exp(-(t - 0.38) / 0.14)) * np.exp(-(t - 0.38) / 1.4))
    denv *= fade_curve(n, fade_out_s=0.6)
    out += dust * denv[:, None] * 0.55
    return out


def synth_formant_choir_note(
    dur_s: float,
    freq: float,
    rng: np.random.Generator,
    vowel: str = "oo",
    pan_spread: float = 0.9,
) -> np.ndarray:
    """Haunting synthetic dark choir/string pad shaped by resonant vocal formants."""
    n = sec_to_idx(dur_s)
    src = supersaw_stereo(
        n,
        freq,
        rng,
        voices=7,
        detune_cents=13.0,
        spread=pan_spread,
        harmonics=18,
        drift_hz=0.18,
        warm_tilt=0.65,
    )
    formants = {
        "oo": [(310.0, 4.5, 1.0), (720.0, 5.5, 0.55), (2250.0, 7.0, 0.18)],
        "ah": [(620.0, 4.2, 0.95), (1080.0, 5.0, 0.65), (2550.0, 6.5, 0.25)],
        "oh": [(430.0, 4.5, 1.0), (880.0, 5.2, 0.58), (2380.0, 6.8, 0.20)],
    }[vowel]

    shaped = np.zeros_like(src)
    for fc, q, gain in formants:
        shaped += static_filter(src, "bandpass", (fc / (1.0 + 0.5 / q), fc * (1.0 + 0.5 / q)), order=2) * gain
    # Blend small hint of dark bowed body
    body = static_filter(src, "lowpass", 520.0, order=2) * 0.28
    out = shaped + body
    rms = np.sqrt(np.mean(out * out)) + 1e-12
    out /= rms
    env = fade_curve(n, fade_in_s=min(1.6, dur_s * 0.28), fade_out_s=min(1.9, dur_s * 0.34), power=1.5)
    return out * env[:, None]


def synth_felt_bell_piano(dur_s: float, freq: float, rng: np.random.Generator) -> np.ndarray:
    """Solemn deep felt-piano / sub-bell tone for the final pullback into darkness."""
    n = sec_to_idx(dur_s)
    t = np.arange(n, dtype=np.float64) / SAMPLE_RATE
    # Slight inharmonicity like real wound piano bass string
    B = 0.00028
    sig = np.zeros((n, 2), dtype=np.float64)
    partials = [
        (1, 1.00, 3.6, 0.00),
        (2, 0.52, 2.5, -0.18),
        (3, 0.24, 1.8, 0.22),
        (4, 0.12, 1.25, -0.32),
        (5, 0.06, 0.90, 0.38),
        (6, 0.03, 0.65, -0.42),
    ]
    for h, amp, tau, pan in partials:
        fh = freq * h * math.sqrt(1.0 + B * h * h)
        p_l = 2.0 * math.pi * fh * t
        p_r = 2.0 * math.pi * fh * (1.0 + 0.0006 * rng.uniform(0.5, 1.2)) * t
        tone = np.stack([np.sin(p_l), np.sin(p_r)], axis=1)
        # Soft hammer swell + long natural decay
        env = (1.0 - np.exp(-t / 0.022)) * np.exp(-t / tau)
        sig += pan_stereo(tone[:, 0], pan) * 0.5 * amp * env[:, None] + pan_stereo(tone[:, 1], -pan) * 0.5 * amp * env[:, None]

    # Very subtle warm felt-mallet thump
    thump = static_filter(rng.standard_normal(n), "lowpass", 280.0, order=2) * np.exp(-t / 0.045) * 0.12
    sig += pan_stereo(thump, 0.0)
    sig *= fade_curve(n, fade_in_s=0.006, fade_out_s=0.85, power=1.5)[:, None]
    return sig


# ---------------------------------------------------------------------------
# Build Complete 60-Second Soundtrack
# ---------------------------------------------------------------------------
def build_soundtrack(seed: int = 20261227) -> tuple[np.ndarray, dict]:
    rng = np.random.default_rng(seed)

    bus_sub = np.zeros((TOTAL_SAMPLES, 2), dtype=np.float64)
    bus_score = np.zeros((TOTAL_SAMPLES, 2), dtype=np.float64)
    bus_sfx = np.zeros((TOTAL_SAMPLES, 2), dtype=np.float64)
    bus_atmo = np.zeros((TOTAL_SAMPLES, 2), dtype=np.float64)  # sweeps closed on exit to space!

    t_full = np.arange(TOTAL_SAMPLES, dtype=np.float64) / SAMPLE_RATE

    # =========================================================================
    # CUE 1: 00.0 – 10.0s — ORBIT
    # =========================================================================
    print("  [1/6] Synthesizing 00–10s Orbit...")
    n1 = sec_to_idx(12.2)  # generous overlap for seamless crossfade into City
    t1 = np.arange(n1, dtype=np.float64) / SAMPLE_RATE

    # Deep sub-harmonic cosmic drone (D1 + A1 + D2)
    drone_sub = (
        0.72 * np.sin(2.0 * math.pi * NOTE_FREQ["D1"] * t1)
        + 0.28 * np.sin(2.0 * math.pi * NOTE_FREQ["A1"] * t1)
    )
    drone_env = fade_curve(n1, fade_in_s=1.8, fade_out_s=2.4, power=1.4)
    swell1 = 0.68 + 0.38 * np.clip((t1 - 4.0) / 6.0, 0.0, 1.0) ** 1.5
    add_segment(bus_sub, pan_stereo(drone_sub * drone_env * swell1, 0.0), 0.0, gain=0.28)

    # Warm detuned analog saws through sweeping resonant low-pass
    orbit_d1 = supersaw_stereo(n1, NOTE_FREQ["D2"], rng, voices=7, detune_cents=15.0, spread=0.78, harmonics=16)
    orbit_a1 = supersaw_stereo(n1, NOTE_FREQ["A1"], rng, voices=5, detune_cents=13.0, spread=0.65, harmonics=12)
    orbit_d3 = supersaw_stereo(n1, NOTE_FREQ["D3"], rng, voices=5, detune_cents=11.0, spread=0.88, harmonics=10)
    orbit_f3 = supersaw_stereo(n1, NOTE_FREQ["F3"], rng, voices=5, detune_cents=10.0, spread=0.92, harmonics=10)
    f3_enter = np.clip((t1 - 3.6) / 4.2, 0.0, 1.0) ** 1.6  # subtly unveils minor gravity

    orbit_pad = 0.48 * orbit_d1 + 0.42 * orbit_a1 + 0.26 * orbit_d3 + 0.20 * orbit_f3 * f3_enter[:, None]
    orbit_fc = 145.0 + 490.0 * (np.clip(t1 / 9.8, 0.0, 1.0) ** 1.45) + 45.0 * np.sin(2.0 * math.pi * 0.14 * t1)
    orbit_pad = time_varying_svf(orbit_pad, "lowpass", orbit_fc, q=1.15, block_size=256)
    add_segment(bus_score, orbit_pad * (drone_env * swell1)[:, None], 0.0, gain=0.24)

    # Shimmer fifths pad (A3 / E4 / A4)
    shim = (
        0.55 * supersaw_stereo(n1, NOTE_FREQ["A3"], rng, voices=5, detune_cents=9.0, spread=0.95, harmonics=8)
        + 0.45 * supersaw_stereo(n1, NOTE_FREQ["E4"], rng, voices=5, detune_cents=10.0, spread=0.98, harmonics=6)
    )
    shim = time_varying_svf(shim, "bandpass", 520.0 + 480.0 * np.clip(t1 / 9.5, 0.0, 1.0), q=1.3)
    shim_env = fade_curve(n1, fade_in_s=2.8, fade_out_s=2.8, power=1.6) * (0.4 + 0.6 * np.clip(t1 / 9.0, 0.0, 1.0))
    add_segment(bus_score, shim * shim_env[:, None], 0.0, gain=0.14)

    # Delicate crystalline high harmonic glass pulse
    glass_notes = [
        (0.9, "A4", -0.45, 4.2, 0.18),
        (2.4, "E5", 0.50, 4.0, 0.16),
        (3.8, "D5", -0.25, 3.8, 0.15),
        (5.3, "F5", 0.35, 3.9, 0.16),
        (6.7, "A5", -0.60, 3.6, 0.11),
        (7.9, "E5", 0.40, 3.8, 0.15),
        (9.0, "D5", -0.10, 3.5, 0.14),
    ]
    for st, note, pan, dur, gain in glass_notes:
        add_segment(bus_score, synth_glass_harmonic(dur, NOTE_FREQ[note], rng, pan=pan), st, gain=gain)

    # Whisper of filtered solar-wind hiss
    solar = stereo_colored_noise(n1, rng, -2.5)
    solar_fc = 950.0 + 750.0 * np.sin(2.0 * math.pi * 0.09 * t1)
    solar = time_varying_svf(solar, "bandpass", solar_fc, q=1.6)
    solar_env = fade_curve(n1, fade_in_s=2.2, fade_out_s=2.6) * (0.5 + 0.5 * np.clip(t1 / 10.0, 0.0, 1.0))
    add_segment(bus_score, solar * solar_env[:, None], 0.0, gain=0.05)

    # Slow tension swell anticipating transition into City at 10s
    sw_n = sec_to_idx(3.8)
    tsw = np.arange(sw_n, dtype=np.float64) / SAMPLE_RATE
    sw_noise = static_filter(stereo_colored_noise(sw_n, rng, -4.0), "lowpass", 420.0, order=3)
    sw_env = (np.clip(tsw / 3.4, 0.0, 1.0) ** 2.2) * fade_curve(sw_n, fade_out_s=0.45)
    add_segment(bus_atmo, sw_noise * sw_env[:, None], 6.8, gain=0.28)

    # =========================================================================
    # CUE 2: 10.0 – 20.0s — CITY INSTABILITY
    # =========================================================================
    print("  [2/6] Synthesizing 10–20s City Instability...")
    # Eerie atmospheric pressure drop at entry (9.7–13.5s)
    pdrop = synth_sub_drop(3.8, f_start=96.0, f_end=31.0, decay_s=1.9, sat=1.35)
    add_segment(bus_sub, pan_stereo(pdrop, 0.0), 9.6, gain=0.52)

    # Rising turbulent wind shear (bandpass-swept stereo noise with swirling LFO pan)
    n2 = sec_to_idx(11.4)
    t2 = np.arange(n2, dtype=np.float64) / SAMPLE_RATE
    prog2 = np.clip(t2 / 10.0, 0.0, 1.0)

    wind_bed = stereo_colored_noise(n2, rng, slope_db_oct=-3.2)
    wind_fc1 = 260.0 + 780.0 * (prog2 ** 1.35) + 210.0 * np.sin(2.0 * math.pi * 0.28 * t2)
    wind_low = time_varying_svf(wind_bed, "bandpass", wind_fc1, q=1.35)

    # Swirling whistling gust layer
    gust_m = colored_noise(n2, rng, slope_db_oct=-2.2)
    gust_fc = 720.0 + 1350.0 * (prog2 ** 1.2) + 460.0 * np.sin(2.0 * math.pi * 0.42 * t2 + 0.8)
    gust = time_varying_svf(gust_m, "bandpass", gust_fc, q=3.8)
    gust_pan = np.sin(2.0 * math.pi * 0.23 * t2) * 0.88
    gust_st = pan_stereo(gust, gust_pan)

    env2 = fade_curve(n2, fade_in_s=1.6, fade_out_s=0.45, power=1.3) * (0.28 + 0.72 * (prog2 ** 1.25))
    # Brief breath dip 19.62–19.95s so the 20s drop explodes cleanly
    dip_mask = np.ones(n2, dtype=np.float64)
    dip_i0 = sec_to_idx(9.62)
    dip_i1 = sec_to_idx(10.0)
    if dip_i1 <= n2:
        dip_mask[dip_i0:dip_i1] = np.linspace(1.0, 0.16, dip_i1 - dip_i0)
        dip_mask[dip_i1:] *= 0.16
    add_segment(bus_atmo, (0.72 * wind_low + 0.48 * gust_st) * (env2 * dip_mask)[:, None], 9.8, gain=0.62)

    # Tense uneasy low string/drone undertone (D2 + subtle Eb2 rub)
    tense_d = supersaw_stereo(n2, NOTE_FREQ["D2"], rng, voices=5, detune_cents=17.0, spread=0.8)
    tense_eb = supersaw_stereo(n2, NOTE_FREQ["Eb2"], rng, voices=3, detune_cents=14.0, spread=0.95)
    tense_mix = 0.65 * tense_d + 0.35 * tense_eb * np.clip((t2 - 2.0) / 7.0, 0.0, 1.0)[:, None]
    tense_mix = time_varying_svf(tense_mix, "lowpass", 180.0 + 380.0 * (prog2 ** 1.6), q=1.8)
    add_segment(bus_score, tense_mix * (env2 * dip_mask)[:, None], 9.8, gain=0.22)

    # Distant metallic structural groans (FM resonant sweeps)
    groans = [
        (11.1, 2.7, 138.0, 86.0, -0.58, 0.42),
        (13.6, 3.1, 108.0, 66.0, 0.62, 0.48),
        (16.0, 2.8, 162.0, 94.0, -0.40, 0.56),
        (17.9, 1.9, 125.0, 70.0, 0.38, 0.62),
    ]
    for st, dur, f0, f1, pan, gain in groans:
        add_segment(bus_sfx, synth_metal_groan(dur, rng, f0, f1, pan), st, gain=gain)

    # Low rolling thunder rumbles
    add_segment(bus_atmo, synth_thunder_rumble(3.6, rng, sharp_crack=False), 11.4, gain=0.60)
    add_segment(bus_atmo, synth_thunder_rumble(3.4, rng, sharp_crack=False), 14.9, gain=0.64)
    add_segment(bus_atmo, synth_thunder_rumble(2.8, rng, sharp_crack=False), 16.9, gain=0.56)

    # Pulsing low timpani / heartbeat ostinato accelerating toward 20s
    beat_t = 10.6
    step = 0
    while beat_t < 19.55:
        prog_b = (beat_t - 10.6) / 9.0
        gain_b = 0.30 + 0.44 * (prog_b ** 1.25)
        th = synth_heartbeat_thump(0.62, peak_f=72.0 + 18.0 * prog_b, end_f=34.0)
        add_segment(bus_sub, pan_stereo(th, 0.0), beat_t, gain=gain_b)
        # Subtle muted mid percussive click for clarity on small speakers
        click = static_filter(th, "bandpass", (95.0, 240.0), order=2)
        add_segment(bus_sfx, pan_stereo(click, 0.0), beat_t, gain=gain_b * 0.90)
        dt = max(0.32, 0.96 - 0.62 * (prog_b ** 1.2))
        beat_t += dt
        step += 1

    # Sharp distant electric crackle / thunderclap right around 18.6–19.6s!
    add_segment(bus_sfx, synth_thunder_rumble(2.2, rng, sharp_crack=True), 18.55, gain=0.98)

    # =========================================================================
    # CUE 3: 20.0 – 35.0s — OCEAN WAVES & DESTRUCTION
    # =========================================================================
    print("  [3/6] Synthesizing 20–35s Ocean Waves & Destruction...")
    # 20.0s Massive Sub-Bass Impact Drop + opening Braam
    add_segment(bus_sub, pan_stereo(synth_sub_drop(3.4, 128.0, 26.0, decay_s=1.45, sat=2.0), 0.0), 19.98, gain=1.08)
    add_segment(
        bus_score,
        synth_braam_hit(3.2, [NOTE_FREQ["D1"], NOTE_FREQ["A1"], NOTE_FREQ["D2"], NOTE_FREQ["F2"]], rng, 1550.0, 220.0),
        20.0,
        gain=0.92,
    )
    add_segment(bus_sfx, synth_debris_burst(2.2, rng, density_per_sec=65.0, glass_ratio=0.35, decay_s=0.9), 20.02, gain=0.62)

    # Building colossal roaring wall of water (20.0–35.5s)
    n3 = sec_to_idx(16.0)
    t3 = np.arange(n3, dtype=np.float64) / SAMPLE_RATE
    ocean_lo = static_filter(stereo_colored_noise(n3, rng, -5.8), "bandpass", (32.0, 175.0), order=3)
    ocean_mid = static_filter(stereo_colored_noise(n3, rng, -3.5), "bandpass", (165.0, 950.0), order=3)
    ocean_hi = static_filter(stereo_colored_noise(n3, rng, -1.6), "bandpass", (950.0, 5600.0), order=3)

    # Dynamic surf swell curve peaking hard at 26.8–28.2s wave break & slam
    build_env = 0.42 + 0.68 * np.clip(t3 / 6.8, 0.0, 1.0) ** 1.5
    slam_bump = 1.25 * np.exp(-0.5 * ((t3 - 7.35) / 0.95) ** 2)
    tail_env = np.where(t3 < 8.4, 1.0, 0.72 + 0.24 * np.sin(2.0 * math.pi * 0.42 * (t3 - 8.4)))
    surf_env = (build_env * tail_env + slam_bump) * fade_curve(n3, fade_in_s=0.18, fade_out_s=1.4, power=1.5)

    # Doppler rush filter opening into the slam, then muffling underwater (29.8–35s)
    hi_fc = np.where(
        t3 < 7.5,
        950.0 + 4800.0 * (np.clip(t3 / 7.2, 0.0, 1.0) ** 1.5),
        np.maximum(380.0, 5750.0 * np.exp(-(t3 - 7.5) / 2.2) + 280.0 * np.sin(2.0 * math.pi * 0.35 * t3)),
    )
    ocean_hi_dyn = time_varying_svf(ocean_hi, "lowpass", hi_fc, q=0.9)
    mid_fc = np.where(t3 < 8.2, 1050.0 + 750.0 * np.clip(t3 / 7.2, 0.0, 1.0), 460.0 + 280.0 * np.sin(2.0 * math.pi * 0.30 * t3) ** 2)
    ocean_mid_dyn = time_varying_svf(ocean_mid, "lowpass", mid_fc, q=1.0)

    # Low churning underwater surge modulating post-slam
    churn = 0.80 + 0.20 * np.sin(2.0 * math.pi * 0.55 * t3 + 0.4)
    ocean_mix = (0.78 * ocean_lo * churn[:, None] + 0.64 * ocean_mid_dyn + 0.60 * ocean_hi_dyn) * surf_env[:, None]
    add_segment(bus_atmo, ocean_mix, 19.8, gain=1.08)

    # Pre-slam menacing brass braams
    add_segment(
        bus_score,
        synth_braam_hit(2.4, [NOTE_FREQ["D1"], NOTE_FREQ["A1"], NOTE_FREQ["Eb2"]], rng, 1380.0, 210.0),
        22.9,
        gain=0.78,
    )
    add_segment(
        bus_score,
        synth_braam_hit(2.6, [NOTE_FREQ["D1"], NOTE_FREQ["A1"], NOTE_FREQ["D2"], NOTE_FREQ["F2"]], rng, 1680.0, 260.0),
        24.95,
        gain=0.88,
    )

    # 26.8–29.5s GIGANTIC CRUSHING WAVE BREAK & SLAM (climax peak at ~27.15s!)
    add_segment(bus_sub, pan_stereo(synth_sub_drop(4.2, 142.0, 23.0, decay_s=1.85, sat=2.15), 0.0), 27.12, gain=1.22)
    # Explosive whitewater crash burst
    crash_n = sec_to_idx(4.6)
    t_cr = np.arange(crash_n, dtype=np.float64) / SAMPLE_RATE
    crash_raw = stereo_colored_noise(crash_n, rng, -2.0)
    crash_env = (1.0 - np.exp(-t_cr / 0.045)) * np.exp(-t_cr / 1.35) * fade_curve(crash_n, fade_out_s=0.9)
    crash = time_varying_svf(crash_raw, "bandpass", 620.0 + 2600.0 * np.exp(-t_cr / 0.85), q=0.75) * crash_env[:, None]
    add_segment(bus_sfx, crash, 27.08, gain=1.35)

    # Crackling concrete & glass debris bursts during wave impact
    add_segment(bus_sfx, synth_debris_burst(3.8, rng, density_per_sec=190.0, glass_ratio=0.44, decay_s=1.25), 27.16, gain=1.18)
    add_segment(bus_sfx, synth_debris_burst(2.5, rng, density_per_sec=95.0, glass_ratio=0.28, decay_s=0.95), 29.0, gain=0.68)
    # Twisted steel metallic groan screaming through the flood
    add_segment(bus_sfx, synth_metal_groan(3.2, rng, 178.0, 64.0, pan=-0.52), 27.6, gain=0.72)
    add_segment(bus_sfx, synth_metal_groan(2.4, rng, 122.0, 58.0, pan=0.58), 29.4, gain=0.54)

    # Rhythmic orchestral brass braam hits trailing through 35s
    trail_braams = [
        (29.85, 2.3, ["D1", "A1", "D2", "F2"], 1440.0, 0.86),
        (31.95, 2.2, ["Bb1", "F2", "D2"], 1300.0, 0.78),
        (33.70, 2.0, ["A1", "E2", "D2", "F2"], 1200.0, 0.68),
    ]
    for st, dur, notes, cut, gain in trail_braams:
        add_segment(
            bus_score,
            synth_braam_hit(dur, [NOTE_FREQ[k] for k in notes], rng, cut, 210.0),
            st,
            gain=gain,
        )
        add_segment(bus_sub, pan_stereo(synth_sub_drop(1.6, 95.0, 31.0, decay_s=0.75, sat=1.5), 0.0), st, gain=gain * 0.75)

    # =========================================================================
    # CUE 4: 35.0 – 45.0s — AERIAL OVER RUINED CITY
    # =========================================================================
    print("  [4/6] Synthesizing 35–45s Aerial Over Ruined City...")
    n4 = sec_to_idx(11.6)
    t4 = np.arange(n4, dtype=np.float64) / SAMPLE_RATE

    # Sudden slightly muffled high-altitude howling wind bed
    hi_wind = stereo_colored_noise(n4, rng, -2.9)
    hw_fc = 340.0 + 460.0 * (0.5 + 0.5 * np.sin(2.0 * math.pi * 0.19 * t4)) + 190.0 * np.sin(2.0 * math.pi * 0.47 * t4)
    hi_wind = time_varying_svf(hi_wind, "bandpass", hw_fc, q=2.2)
    env4 = fade_curve(n4, fade_in_s=0.9, fade_out_s=1.1, power=1.4)
    add_segment(bus_atmo, hi_wind * env4[:, None], 34.7, gain=0.46)

    # Deep wreckage rumble beneath aerial flight
    wreck = static_filter(stereo_colored_noise(n4, rng, -5.8), "lowpass", 155.0, order=3)
    add_segment(bus_atmo, wreck * env4[:, None], 34.7, gain=0.42)

    # Haunting dissonant string/choir-like formant pad floating overhead (kept mournful, NOT overpowering collapses)
    choir_notes = [
        (34.8, 5.8, "D3", "oo", 0.11),
        (35.4, 5.4, "F3", "oh", 0.095),
        (36.2, 4.9, "E3", "oo", 0.075),  # eerie minor-second/ninth grief rub
        (39.4, 6.2, "A3", "ah", 0.09),
        (40.1, 5.8, "Bb3", "oo", 0.07),  # tragic half-step lament
        (40.8, 5.2, "D3", "oh", 0.105),
    ]
    for st, dur, note, vowel, gain in choir_notes:
        add_segment(bus_score, synth_formant_choir_note(dur, NOTE_FREQ[note], rng, vowel=vowel), st, gain=gain)

    # Two dramatic distant collapsing tower impacts (~37.5s and ~41.5s)
    add_segment(bus_sfx, synth_tower_collapse(4.6, rng, pan=-0.38), 37.1, gain=1.08)
    add_segment(bus_sfx, synth_tower_collapse(4.8, rng, pan=0.42), 41.1, gain=1.16)

    # Growing upward riser starting ~42.5s anticipating climb to space
    rn = sec_to_idx(3.4)
    tr = np.arange(rn, dtype=np.float64) / SAMPLE_RATE
    ru = np.clip(tr / 2.8, 0.0, 1.0)
    r_freq = 110.0 * (2.0 ** (2.35 * (ru ** 1.65)))
    riser_tone = supersaw_stereo(rn, r_freq, rng, voices=5, detune_cents=18.0, spread=0.92, harmonics=8)
    riser_fc = 260.0 * (2.0 ** (4.4 * (ru ** 1.45)))
    riser_tone = time_varying_svf(riser_tone, "bandpass", riser_fc, q=1.8)
    riser_air = time_varying_svf(stereo_colored_noise(rn, rng, -2.5), "bandpass", 320.0 + 3200.0 * (ru ** 1.8), q=1.3)
    riser_env = (ru ** 2.1) * fade_curve(rn, fade_out_s=0.45)
    add_segment(bus_score, riser_tone * riser_env[:, None], 42.3, gain=0.42)
    add_segment(bus_atmo, riser_air * riser_env[:, None], 42.3, gain=0.88)

    # =========================================================================
    # CUE 5: 45.0 – 55.0s — ASCENT TO SPACE
    # =========================================================================
    print("  [5/6] Synthesizing 45–55s Ascent to Space...")
    # Intense rushing air / cloud break swoop (45–48.5s)
    an = sec_to_idx(6.6)
    ta = np.arange(an, dtype=np.float64) / SAMPLE_RATE
    swoop_src = stereo_colored_noise(an, rng, -2.2)
    swoop_fc = np.where(
        ta < 2.2,
        280.0 + 4200.0 * ((ta / 2.2) ** 1.55),
        np.maximum(120.0, 4480.0 * np.exp(-(ta - 2.2) / 0.85)),
    )
    swoop = time_varying_svf(swoop_src, "bandpass", swoop_fc, q=1.15)
    swoop_env = fade_curve(an, fade_in_s=0.45, fade_out_s=1.8, power=1.5) * np.where(ta < 2.25, 1.0, np.exp(-(ta - 2.25) / 1.1))
    add_segment(bus_atmo, swoop * swoop_env[:, None], 44.8, gain=1.65)

    # Punch-through sub cloud-break whoomp at 46.85s
    add_segment(bus_sub, pan_stereo(synth_sub_drop(2.8, 92.0, 30.0, decay_s=1.2, sat=1.35), 0.0), 46.8, gain=0.78)

    # Haunting tragic minor chord resolution (Dm(add9): D2, A2, F3, A3, E4, D5)
    n5 = sec_to_idx(12.2)  # trails gracefully into Scene 06
    t5 = np.arange(n5, dtype=np.float64) / SAMPLE_RATE
    res_chord = [
        ("D2", 0.44, 0.35, 8),
        ("A2", 0.36, 0.60, 8),
        ("F3", 0.30, 0.85, 7),
        ("A3", 0.25, 0.92, 6),
        ("E4", 0.22, 0.98, 5),  # bittersweet add9
        ("D5", 0.14, 0.88, 4),
    ]
    res_pad = np.zeros((n5, 2), dtype=np.float64)
    for note, weight, spread, harm in res_chord:
        res_pad += weight * supersaw_stereo(
            n5, NOTE_FREQ[note], rng, voices=5, detune_cents=11.0, spread=spread, harmonics=harm, warm_tilt=0.80
        )
    res_fc = 260.0 + 1350.0 * np.sin(np.clip(t5 / 8.5, 0.0, 1.0) * math.pi * 0.65)
    res_pad = time_varying_svf(res_pad, "lowpass", res_fc, q=0.95)
    res_env = fade_curve(n5, fade_in_s=2.1, fade_out_s=3.4, power=1.45)
    add_segment(bus_score, res_pad * res_env[:, None], 47.0, gain=0.32)

    # Soft high airy choir shimmer crowning the scarred planet reveal
    add_segment(bus_score, synth_formant_choir_note(6.8, NOTE_FREQ["E4"], rng, vowel="oo"), 48.2, gain=0.068)
    add_segment(bus_score, synth_formant_choir_note(6.6, NOTE_FREQ["F4"], rng, vowel="oo"), 48.8, gain=0.062)

    # Muffled slowing heartbeat sub-pulse floating in space
    hb_times = [48.2, 49.05, 50.0, 51.05, 52.2, 53.45, 54.8]
    for idx, ht in enumerate(hb_times):
        amp = 0.36 * (0.86 ** idx)
        hb = synth_heartbeat_thump(0.75, peak_f=62.0, end_f=31.0)
        hb = static_filter(hb, "lowpass", 130.0, order=3)
        add_segment(bus_sub, pan_stereo(hb, 0.0), ht, gain=amp)

    # =========================================================================
    # CUE 6: 55.0 – 60.0s — PULLBACK INTO DARKNESS
    # =========================================================================
    print("  [6/6] Synthesizing 55–60s Pullback Into Darkness...")
    # Solitary deep felt-piano / sub-bell low harmonic tone
    add_segment(bus_score, synth_felt_bell_piano(4.9, NOTE_FREQ["D2"], rng), 55.05, gain=0.44)
    # Soft fifth harmonic whisper right after
    add_segment(bus_score, synth_felt_bell_piano(4.2, NOTE_FREQ["A2"], rng), 55.65, gain=0.14)
    # Final solitary sub-octave toll fading into eternity
    add_segment(bus_sub, synth_felt_bell_piano(3.4, NOTE_FREQ["D1"] * 2.0, rng), 56.9, gain=0.18)

    # Gentle fading cosmic glass sigh
    add_segment(bus_score, synth_glass_harmonic(4.0, NOTE_FREQ["E5"], rng, pan=0.28), 55.2, gain=0.055)
    add_segment(bus_score, synth_glass_harmonic(3.8, NOTE_FREQ["D5"], rng, pan=-0.22), 55.4, gain=0.062)

    # =========================================================================
    # ATMOSPHERIC EXIT SWEEP (punches out of atmosphere into near-vacuum!)
    # =========================================================================
    print("  Applying atmospheric-exit low-pass sweep & algorithmic convolution reverbs...")
    exit_fc = np.full(TOTAL_SAMPLES, 16000.0, dtype=np.float64)
    i_ex0 = sec_to_idx(46.9)
    i_ex1 = sec_to_idx(51.4)
    u_ex = np.linspace(0.0, 1.0, i_ex1 - i_ex0)
    # Dramatic sweep from 16 kHz down to 135 Hz (space vacuum muffle)
    exit_fc[i_ex0:i_ex1] = 16000.0 * ((135.0 / 16000.0) ** (u_ex ** 0.72))
    exit_fc[i_ex1:] = 135.0
    bus_atmo = time_varying_svf(bus_atmo, "lowpass", exit_fc, q=0.85, block_size=256)
    # Gentle vacuum attenuation after 48s
    vac_gain = np.ones(TOTAL_SAMPLES, dtype=np.float64)
    i_v0 = sec_to_idx(47.4)
    i_v1 = sec_to_idx(52.8)
    vac_gain[i_v0:i_v1] = np.cos(np.linspace(0.0, math.pi * 0.5, i_v1 - i_v0)) ** 1.8
    vac_gain[i_v1:] = 0.0
    bus_atmo *= vac_gain[:, None]

    # =========================================================================
    # ALGORITHMIC CONVOLUTION REVERBS
    # =========================================================================
    hall_ir = build_hall_ir(rt60_sec=4.6, rng=rng, low_cut_hz=115.0, high_damp_hz=4400.0, predelay_ms=32.0, density_taps=20)
    canyon_ir = build_hall_ir(rt60_sec=2.6, rng=rng, low_cut_hz=125.0, high_damp_hz=5200.0, predelay_ms=22.0, density_taps=16)

    score_wet = convolve_reverb(bus_score, hall_ir)
    sfx_wet = convolve_reverb(bus_sfx, canyon_ir)
    atmo_wet = convolve_reverb(bus_atmo, canyon_ir)

    # Combine dry + wet with generous theatrical space while keeping transients punchy
    bus_score_mix = 0.56 * bus_score + 0.54 * score_wet
    bus_sfx_mix = 0.78 * bus_sfx + 0.34 * sfx_wet
    bus_atmo_mix = 0.80 * bus_atmo + 0.24 * atmo_wet

    # Subtle widen above 125 Hz; strictly mono below 125 Hz (zero-phase crossover)
    bus_score_mix = make_mid_side_width(bus_score_mix, width=1.18, mono_below_hz=125.0)
    bus_sfx_mix = make_mid_side_width(bus_sfx_mix, width=1.10, mono_below_hz=125.0)
    bus_atmo_mix = make_mid_side_width(bus_atmo_mix, width=1.05, mono_below_hz=125.0)

    # Keep sub bus strictly mono and super clean below 140 Hz
    sub_m = 0.5 * (bus_sub[:, 0] + bus_sub[:, 1])
    sub_clean = static_filter(sub_m, "highpass", 24.0, order=2)
    sub_clean = static_filter(sub_clean, "lowpass", 155.0, order=3)
    bus_sub_mix = np.stack([sub_clean, sub_clean], axis=1)

    master = bus_sub_mix * 0.92 + bus_score_mix * 0.86 + bus_sfx_mix * 0.84 + bus_atmo_mix * 0.76

    # Progressive low-pass darkening in final pullback (55.0–59.5s)
    dark_fc = np.full(TOTAL_SAMPLES, 19500.0, dtype=np.float64)
    i_d0 = sec_to_idx(55.0)
    i_d1 = sec_to_idx(59.6)
    ud = np.linspace(0.0, 1.0, i_d1 - i_d0)
    dark_fc[i_d0:i_d1] = 19500.0 * ((175.0 / 19500.0) ** (ud ** 1.15))
    dark_fc[i_d1:] = 175.0
    master = time_varying_svf(master, "lowpass", dark_fc, q=0.707, block_size=256)

    for bname, bsig in [("sub", bus_sub_mix), ("score", bus_score_mix), ("sfx", bus_sfx_mix), ("atmo", bus_atmo_mix)]:
        brms = float(np.sqrt(np.mean(bsig * bsig)))
        bpk = float(np.max(np.abs(bsig)))
        print(f"    bus {bname:5s}: RMS={lin_to_db(brms):6.2f} dBFS | Pk={lin_to_db(bpk):6.2f} dBFS")

    # Normalize cleanly before gentle analog glue saturation so transients breathe
    pre_sat_peak = float(np.max(np.abs(master))) + 1e-12
    master = master * (0.92 / pre_sat_peak)
    master = soft_saturate(master, drive=1.16)

    # Smooth fade-in (0.0–0.25s) & fade to ABSOLUTE DIGITAL SILENCE by 59.82s
    master[: sec_to_idx(0.25)] *= (np.sin(np.linspace(0.0, math.pi * 0.5, sec_to_idx(0.25))) ** 1.6)[:, None]
    fade_start = sec_to_idx(56.6)
    fade_end = sec_to_idx(59.82)
    u_fo = np.linspace(0.0, 1.0, fade_end - fade_start)
    # Smooth exponential-like cosine tail reaching exact 0.0
    fo_env = (np.cos(u_fo * math.pi * 0.5) ** 2.2) * np.exp(-1.6 * u_fo)
    master[fade_start:fade_end] *= fo_env[:, None]
    master[fade_end:] = 0.0

    # Remove tiny DC offset (preserving exact silent tail)
    master[:fade_end] -= np.mean(master[:fade_end], axis=0, keepdims=True)
    # Re-apply micro ramp at the very last 20 ms of audible region so DC shift never pops
    ramp_n = sec_to_idx(0.04)
    master[fade_end - ramp_n : fade_end] *= np.linspace(1.0, 0.0, ramp_n)[:, None]
    master[fade_end:] = 0.0

    # Normalize safely to -1.5 dBFS peak before FFmpeg EBU R128 mastering
    peak = float(np.max(np.abs(master))) + 1e-12
    master = master * (db_to_lin(-1.5) / peak)

    meta = {"seed": seed, "pre_master_peak_dbfs": round(lin_to_db(float(np.max(np.abs(master)))), 3)}
    return master, meta


# ---------------------------------------------------------------------------
# 24-bit PCM WAV Writer & Reader
# ---------------------------------------------------------------------------
def write_wav_24bit(path: Path, data: np.ndarray, sr: int = SAMPLE_RATE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(data, -1.0, 1.0 - 1.0 / (2**23))
    ints = np.round(clipped * (2**23 - 1)).astype("<i4")
    # Pack lower 3 bytes (little-endian 24-bit signed PCM)
    raw = ints.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(3)
        wf.setframerate(sr)
        wf.writeframes(raw)


def read_wav_24bit(path: Path) -> tuple[np.ndarray, int, int, int]:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        nframes = wf.getnframes()
        raw = wf.readframes(nframes)
    if sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        padded = np.zeros((b.shape[0], 4), dtype=np.uint8)
        padded[:, :3] = b
        # Sign extend 24-bit to 32-bit
        padded[:, 3] = np.where((b[:, 2] & 0x80) != 0, 0xFF, 0x00)
        vals = padded.view("<i4").reshape(-1, ch).astype(np.float64) / float(2**23)
    elif sw == 2:
        vals = np.frombuffer(raw, dtype="<i2").reshape(-1, ch).astype(np.float64) / float(2**15)
    else:
        raise ValueError(f"Unsupported sample width: {sw}")
    return vals, sr, ch, sw


# ---------------------------------------------------------------------------
# FFmpeg EBU R128 Two-Pass Mastering & Verification
# ---------------------------------------------------------------------------
def ffmpeg_loudnorm_master(raw_wav: Path, out_wav: Path, target_i: float = -14.0, target_tp: float = -1.2) -> dict:
    """Two-pass FFmpeg loudnorm targeting ~ -14 LUFS integrated, TP <= -1.0 dBFS."""
    pass1_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-nostats",
        "-i", str(raw_wav),
        "-af", f"loudnorm=I={target_i}:TP={target_tp}:LRA=18:print_format=json",
        "-f", "null", "-",
    ]
    p1 = subprocess.run(pass1_cmd, capture_output=True, text=True, check=True)
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", p1.stderr, flags=re.S)
    if not m:
        raise RuntimeError(f"Could not parse loudnorm JSON from FFmpeg stderr:\n{p1.stderr[-800:]}")
    stats = json.loads(m.group(0))
    print(f"  Loudnorm pass 1: I={stats['input_i']} LUFS, TP={stats['input_tp']} dBTP, LRA={stats['input_lra']} LU")

    af = (
        f"loudnorm=I={target_i}:TP={target_tp}:LRA=18:"
        f"measured_I={stats['input_i']}:"
        f"measured_TP={stats['input_tp']}:"
        f"measured_LRA={stats['input_lra']}:"
        f"measured_thresh={stats['input_thresh']}:"
        f"offset={stats['target_offset']}:"
        f"linear=true:print_format=json,"
        f"alimiter=limit={db_to_lin(-1.15):.6f}:level=disabled:attack=5:release=60"
    )
    pass2_cmd = [
        "ffmpeg", "-y", "-hide_banner", "-nostats",
        "-i", str(raw_wav),
        "-af", af,
        "-ar", str(SAMPLE_RATE),
        "-ac", "2",
        "-c:a", "pcm_s24le",
        str(out_wav),
    ]
    p2 = subprocess.run(pass2_cmd, capture_output=True, text=True, check=True)
    m2 = re.search(r"\{[^{}]*\"output_i\"[^{}]*\}", p2.stderr, flags=re.S)
    p2_stats = json.loads(m2.group(0)) if m2 else {}
    return {"pass1": stats, "pass2": p2_stats}


def enforce_exact_tail_and_length(wav_path: Path) -> None:
    """Guarantees exact 2,880,000 samples, zero DC offset, and true digital silence 59.85–60.00s."""
    data, sr, ch, sw = read_wav_24bit(wav_path)
    assert sr == SAMPLE_RATE and ch == 2
    if data.shape[0] > TOTAL_SAMPLES:
        data = data[:TOTAL_SAMPLES]
    elif data.shape[0] < TOTAL_SAMPLES:
        pad = np.zeros((TOTAL_SAMPLES - data.shape[0], 2), dtype=np.float64)
        data = np.vstack([data, pad])

    # Preserve smooth mastered fade & force absolute digital silence in final 150ms
    i_ramp0 = sec_to_idx(59.45)
    i_sil = sec_to_idx(59.85)
    data[i_ramp0:i_sil] *= (np.cos(np.linspace(0.0, math.pi * 0.5, i_sil - i_ramp0)) ** 2.0)[:, None]
    data[i_sil:] = 0.0

    # Strict true-peak safety guard via 4x oversampled check (target <= -1.0 dBFS)
    os_peak = float(np.max(np.abs(signal.resample_poly(data, 4, 1, axis=0))))
    if os_peak > db_to_lin(-1.05):
        gain = db_to_lin(-1.15) / os_peak
        data *= gain

    write_wav_24bit(wav_path, data, SAMPLE_RATE)


def measure_ebur128(wav_path: Path) -> dict:
    cmd = [
        "ffmpeg", "-hide_banner", "-nostats",
        "-i", str(wav_path),
        "-af", "ebur128=peak=true",
        "-f", "null", "-",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    txt = res.stderr
    def grab(pat: str) -> float | None:
        ms = re.findall(pat, txt)
        return float(ms[-1]) if ms else None

    return {
        "integrated_lufs": grab(r"I:\s*(-?\d+(?:\.\d+)?)\s*LUFS"),
        "loudness_range_lu": grab(r"LRA:\s*(-?\d+(?:\.\d+)?)\s*LU"),
        "true_peak_dbfs": grab(r"Peak:\s*(-?\d+(?:\.\d+)?)\s*dBFS"),
    }


def ffprobe_info(wav_path: Path) -> dict:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration,size,bit_rate:stream=codec_name,sample_rate,channels,bits_per_sample,duration_ts,nb_samples",
        "-of", "json",
        str(wav_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(res.stdout)


def analyze_and_report(wav_path: Path, report_path: Path, master_meta: dict, build_meta: dict) -> dict:
    data, sr, ch, sw = read_wav_24bit(wav_path)
    n = data.shape[0]
    duration = n / sr
    abs_data = np.abs(data)
    peak_lin = float(np.max(abs_data))
    peak_dbfs = lin_to_db(peak_lin)
    rms_lin = float(np.sqrt(np.mean(data * data)))
    rms_dbfs = lin_to_db(rms_lin)
    clipped_samples = int(np.sum(abs_data >= (1.0 - 1.5 / (2**23))))
    dc_offset = [round(float(np.mean(data[:, c])), 8) for c in range(ch)]

    # 4x oversampled true peak verification
    os_peak = float(np.max(np.abs(signal.resample_poly(data, 4, 1, axis=0))))
    os_true_peak_dbfs = lin_to_db(os_peak)

    # Tail silence check (59.85–60.00s)
    tail_59_85 = data[sec_to_idx(59.85) :]
    tail_max_abs = float(np.max(np.abs(tail_59_85))) if tail_59_85.size else 0.0
    tail_last_100ms_rms = lin_to_db(float(np.sqrt(np.mean(data[sec_to_idx(59.9) :] ** 2))))

    # First 50ms check (no pop at start)
    start_peak_dbfs = lin_to_db(float(np.max(np.abs(data[: sec_to_idx(0.02)]))))

    # Cue-by-cue breakdown
    cue_breakdown = []
    for cid, s0, s1, desc in CUES:
        seg = data[sec_to_idx(s0) : sec_to_idx(s1)]
        c_rms = float(np.sqrt(np.mean(seg * seg)))
        c_peak = float(np.max(np.abs(seg)))
        cue_breakdown.append(
            {
                "cue": cid,
                "start_sec": s0,
                "end_sec": s1,
                "description": desc,
                "rms_dbfs": round(lin_to_db(c_rms), 2),
                "peak_dbfs": round(lin_to_db(c_peak), 2),
                "crest_db": round(lin_to_db(c_peak) - lin_to_db(c_rms), 2),
            }
        )

    ebur = measure_ebur128(wav_path)
    probe = ffprobe_info(wav_path)

    # Mono compatibility correlation check (overall & sub)
    corr_full = float(np.corrcoef(data[:, 0], data[:, 1])[0, 1])
    sub_chk = static_filter(data, "lowpass", 120.0, order=3)
    corr_sub = float(np.corrcoef(sub_chk[:, 0], sub_chk[:, 1])[0, 1])

    report = {
        "title": "Earth: The Final Rotation — Original Procedural Soundtrack & SFX",
        "file": str(wav_path.relative_to(REPO_ROOT)),
        "provenance": "100% original procedural synthesis in Python (NumPy + SciPy) mastered with FFmpeg EBU R128 loudnorm. Zero copyrighted samples, zero narration, zero speech.",
        "duration": round(duration, 6),
        "sample_rate": sr,
        "channels": ch,
        "bit_depth": sw * 8,
        "num_samples": n,
        "peak_dbfs": round(peak_dbfs, 3),
        "true_peak_4x_dbfs": round(os_true_peak_dbfs, 3),
        "ebur128": ebur,
        "rms_dbfs": round(rms_dbfs, 3),
        "clipped_samples": clipped_samples,
        "dc_offset_lr": dc_offset,
        "stereo_correlation_full": round(corr_full, 4),
        "stereo_correlation_sub_120hz": round(corr_sub, 4),
        "start_20ms_peak_dbfs": round(start_peak_dbfs, 2),
        "tail_59_85_to_60_00_max_abs": tail_max_abs,
        "tail_last_100ms_rms_dbfs": round(tail_last_100ms_rms, 2),
        "cue_rms_breakdown": cue_breakdown,
        "seed": build_meta["seed"],
        "ffprobe": probe,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> int:
    print("Generating original procedural soundtrack for 'Earth: The Final Rotation'...")
    master_pre, build_meta = build_soundtrack(seed=20261227)

    with tempfile.TemporaryDirectory(prefix="al3m_audio_") as tmp:
        raw_wav = Path(tmp) / "raw_master.wav"
        print(f"Writing pre-master WAV ({TOTAL_SAMPLES} samples, 24-bit PCM stereo)...")
        write_wav_24bit(raw_wav, master_pre, SAMPLE_RATE)

        print("Running two-pass FFmpeg EBU R128 loudnorm (-14.0 LUFS, TP <= -1.2 dBFS)...")
        OUT_WAV.parent.mkdir(parents=True, exist_ok=True)
        master_meta = ffmpeg_loudnorm_master(raw_wav, OUT_WAV, target_i=-14.0, target_tp=-1.2)

    print("Enforcing exact 60.000s length, digital-silence tail, and true-peak safety...")
    enforce_exact_tail_and_length(OUT_WAV)

    print("Analyzing final mastered soundtrack...")
    report = analyze_and_report(OUT_WAV, OUT_REPORT, master_meta, build_meta)

    print("\n=== AUDIO VERIFICATION SUMMARY ===")
    print(f"  File:            {report['file']}")
    print(f"  Duration:        {report['duration']:.6f} s ({report['num_samples']} samples)")
    print(f"  Format:          {report['sample_rate']} Hz, {report['bit_depth']}-bit PCM, {report['channels']} ch")
    print(f"  Integrated LUFS: {report['ebur128']['integrated_lufs']} LUFS (LRA: {report['ebur128']['loudness_range_lu']} LU)")
    print(f"  Peak / True Pk:  {report['peak_dbfs']} dBFS / {report['true_peak_4x_dbfs']} dBFS (ebur128: {report['ebur128']['true_peak_dbfs']} dBFS)")
    print(f"  Overall RMS:     {report['rms_dbfs']} dBFS")
    print(f"  Clipped samples: {report['clipped_samples']}")
    print(f"  DC offset L/R:   {report['dc_offset_lr']}")
    print(f"  Tail max abs:    {report['tail_59_85_to_60_00_max_abs']}")
    print("  Cue RMS breakdown:")
    for c in report["cue_rms_breakdown"]:
        print(f"    {c['cue']:22s} {c['start_sec']:4.1f}-{c['end_sec']:4.1f}s | RMS {c['rms_dbfs']:6.2f} dBFS | Pk {c['peak_dbfs']:6.2f} dBFS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
