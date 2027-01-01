"""BandToNote: simulated neural oscillation -> band power -> pentatonic MIDI.

Single-purpose research software. No clinical, therapeutic or BCI-hardware
claim is made: the input signal is simulated with the Jansen-Rit neural
mass model, integrated with SciPy's established DOP853 solver.
"""
from __future__ import annotations

import struct
import time
from dataclasses import dataclass

import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import welch

# Jansen & Rit (1995) standard parameters
A, B, a, b = 3.25, 22.0, 100.0, 50.0
C = 135.0
C1, C2, C3, C4 = C, 0.8 * C, 0.25 * C, 0.25 * C
V0, E0, R = 6.0, 2.5, 0.56
PENTATONIC = [0, 2, 4, 7, 9]  # major pentatonic semitone offsets
BANDS = {"theta": (4.0, 8.0), "alpha": (8.0, 13.0), "beta": (13.0, 30.0)}


def _sigmoid(v):
    return 2.0 * E0 / (1.0 + np.exp(R * (V0 - v)))


def simulate_jansen_rit(duration=30.0, fs=250, seed=42, p_mean=120.0):
    """Simulate a Jansen-Rit signal. Returns (t, signal_mV)."""
    rng = np.random.default_rng(seed)
    # piecewise-constant noisy input, refreshed every 10 ms
    n_in = int(duration * 100) + 2
    p_in = p_mean + 30.0 * rng.standard_normal(n_in)

    def rhs(t, y):
        y0, y1, y2, y3, y4, y5 = y
        p = p_in[min(int(t * 100), n_in - 1)]
        return [
            y3, y4, y5,
            A * a * _sigmoid(y1 - y2) - 2 * a * y3 - a * a * y0,
            A * a * (p + C2 * _sigmoid(C1 * y0)) - 2 * a * y4 - a * a * y1,
            B * b * C4 * _sigmoid(C3 * y0) - 2 * b * y5 - b * b * y2,
        ]

    t_eval = np.arange(0.0, duration, 1.0 / fs)
    sol = solve_ivp(rhs, (0.0, duration), np.zeros(6), method="DOP853",
                    t_eval=t_eval, rtol=1e-8, atol=1e-10)
    if not sol.success:
        raise RuntimeError(sol.message)
    return sol.t, sol.y[1] - sol.y[2]  # pyramidal membrane potential proxy


def band_powers(signal, fs=250):
    """Relative theta/alpha/beta power of one window (Welch)."""
    freqs, psd = welch(signal - np.mean(signal), fs=fs,
                       nperseg=min(len(signal), fs * 2))
    total = np.trapz(psd[(freqs >= 4) & (freqs <= 30)],
                         freqs[(freqs >= 4) & (freqs <= 30)])
    out = {}
    for name, (lo, hi) in BANDS.items():
        m = (freqs >= lo) & (freqs < hi)
        out[name] = float(np.trapz(psd[m], freqs[m]) / total) if total > 0 else 0.0
    return out


@dataclass
class Note:
    start: float      # seconds
    duration: float   # seconds
    pitch: int        # MIDI note number
    velocity: int     # 1-127


def map_window(powers, start, base_pitch=60):
    """Map one window of relative band powers to pentatonic notes.

    alpha -> tempo/velocity (higher alpha, slower and softer)
    theta -> melodic degree (higher theta, higher degree)
    beta  -> rhythmic subdivision (higher beta, more notes)
    """
    alpha, theta, beta = powers["alpha"], powers["theta"], powers["beta"]
    tempo = 90.0 - 30.0 * min(alpha, 1.0)          # 60-90 bpm
    beat = 60.0 / tempo
    velocity = int(np.clip(100 - 50 * alpha, 40, 110))
    degree = int(np.clip(round(theta * 10), 0, 9))  # two pentatonic octaves
    n_notes = 1 + int(beta > 0.25) + int(beta > 0.45)
    notes = []
    for i in range(n_notes):
        d = int(np.clip(degree + (i % 2), 0, 9))
        pitch = base_pitch + PENTATONIC[d % 5] + 12 * (d // 5)
        notes.append(Note(start + i * beat / n_notes, beat / n_notes * 0.9,
                          pitch, velocity))
    return notes, tempo


def generate(signal, fs=250, window=2.0, hop=1.0):
    """Full pipeline. Returns (notes, per-window records, latency_ms list)."""
    notes, records, latencies = [], [], []
    win, step = int(window * fs), int(hop * fs)
    for s in range(0, len(signal) - win + 1, step):
        t0 = time.perf_counter()
        powers = band_powers(signal[s:s + win], fs)
        win_notes, tempo = map_window(powers, s / fs)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        notes.extend(win_notes)
        records.append({"start_s": s / fs, **powers, "tempo_bpm": tempo,
                        "n_notes": len(win_notes)})
    return notes, records, latencies


def _varlen(n):
    out = [n & 0x7F]
    n >>= 7
    while n:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    return bytes(reversed(out))


def write_midi(notes, path, ticks_per_beat=480, tempo_bpm=75):
    """Write a format-0 MIDI file without external dependencies."""
    events = []  # (tick, bytes)
    us_per_beat = int(60_000_000 / tempo_bpm)
    events.append((0, b"\xff\x51\x03" + struct.pack(">I", us_per_beat)[1:]))
    sec_per_tick = 60.0 / tempo_bpm / ticks_per_beat
    for note in notes:
        on = int(note.start / sec_per_tick)
        off = int((note.start + note.duration) / sec_per_tick)
        events.append((on, bytes([0x90, note.pitch, note.velocity])))
        events.append((off, bytes([0x80, note.pitch, 0])))
    events.sort(key=lambda e: e[0])
    track, last = b"", 0
    for tick, data in events:
        track += _varlen(tick - last) + data
        last = tick
    track += _varlen(0) + b"\xff\x2f\x00"
    with open(path, "wb") as f:
        f.write(b"MThd" + struct.pack(">IHHH", 6, 0, 1, ticks_per_beat))
        f.write(b"MTrk" + struct.pack(">I", len(track)) + track)
