#!/usr/bin/env python3
"""Public-EEG demonstration: run BandToNote on a recorded EEG segment.

Data: PhysioNet EEG Motor Movement/Imagery Database (EEGMMIDB),
subject S001, run R01 (eyes-open baseline), channel Pz, first 30 s.
Goldberger et al. (2000), Schalk et al. (2004). Licence: Open Data
Commons Attribution License (ODC-By) v1.0.
Download: https://physionet.org/files/eegmmidb/1.0.0/S001/S001R01.edf
Place the file next to this script (or pass its path as an argument).
This is a feasibility demonstration only; no statistical or clinical
claim is made from a single recorded segment.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bandtonote import generate, write_midi  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "output"
OUT.mkdir(exist_ok=True)


def read_edf_channel(path, channel="Pz"):
    """Minimal EDF reader: return (signal, fs) for one named channel."""
    raw = Path(path).read_bytes()
    n_signals = int(raw[252:256])
    n_records = int(raw[236:244])
    record_dur = float(raw[244:252])
    header_bytes = int(raw[184:192])
    off = 256
    labels = [raw[off + 16 * i: off + 16 * (i + 1)].decode().strip()
              for i in range(n_signals)]
    off += 16 * n_signals + 80 * n_signals + 8 * n_signals  # transducer, unit
    phys_min = [float(raw[off + 8 * i: off + 8 * (i + 1)])
                for i in range(n_signals)]
    off += 8 * n_signals
    phys_max = [float(raw[off + 8 * i: off + 8 * (i + 1)])
                for i in range(n_signals)]
    off += 8 * n_signals
    dig_min = [float(raw[off + 8 * i: off + 8 * (i + 1)])
               for i in range(n_signals)]
    off += 8 * n_signals
    dig_max = [float(raw[off + 8 * i: off + 8 * (i + 1)])
               for i in range(n_signals)]
    off += 8 * n_signals + 80 * n_signals  # prefiltering
    samples = [int(raw[off + 8 * i: off + 8 * (i + 1)])
               for i in range(n_signals)]
    idx = next(i for i, lab in enumerate(labels)
               if lab.rstrip(".").upper() == channel.upper())
    fs = samples[idx] / record_dur
    data = np.frombuffer(raw[header_bytes:], dtype="<i2")
    record_len = sum(samples)
    data = data[: n_records * record_len].reshape(n_records, record_len)
    start = sum(samples[:idx])
    dig = data[:, start: start + samples[idx]].ravel().astype(float)
    scale = (phys_max[idx] - phys_min[idx]) / (dig_max[idx] - dig_min[idx])
    signal = (dig - dig_min[idx]) * scale + phys_min[idx]
    return signal, fs


def main():
    edf = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        Path(__file__).with_name("S001R01.edf")
    signal, fs = read_edf_channel(edf, "Pz")
    signal = signal[: int(30 * fs)]  # first 30 s
    notes, records, latencies = generate(signal, fs=int(fs))
    write_midi(notes, OUT / "eeg_demo.mid")
    summary = {
        "source": "PhysioNet EEGMMIDB S001R01, channel Pz, first 30 s",
        "fs_hz": fs,
        "mean_relative_power": {
            band: round(float(np.mean([r[band] for r in records])), 3)
            for band in ("theta", "alpha", "beta")},
        "n_notes": len(notes),
        "pitch_range_midi": [min(n.pitch for n in notes),
                             max(n.pitch for n in notes)],
        "tempo_range_bpm": [round(min(r["tempo_bpm"] for r in records), 1),
                            round(max(r["tempo_bpm"] for r in records), 1)],
        "latency_ms_mean": round(float(np.mean(latencies)), 3),
    }
    (OUT / "eeg_demo.json").write_text(json.dumps(summary, indent=2))
    fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
    t = np.arange(len(signal)) / fs
    axes[0].plot(t, signal, lw=0.5)
    axes[0].set_ylabel("Pz (\u00b5V)")
    axes[0].set_title("(a) Public EEG segment (PhysioNet EEGMMIDB S001R01, Pz)", loc="left", fontsize=10)
    starts = [r["start_s"] for r in records]
    for band in ("theta", "alpha", "beta"):
        axes[1].plot(starts, [r[band] for r in records], marker="o",
                     label=band)
    axes[1].set_ylabel("Relative power")
    axes[1].set_title("(b) Relative band power per window", loc="left", fontsize=10)
    axes[1].legend()
    for n in notes:
        axes[2].plot([n.start, n.start + n.duration], [n.pitch, n.pitch],
                     lw=2.5, color="tab:blue", solid_capstyle="butt")
    axes[2].set_title("(c) Generated pentatonic notes", loc="left", fontsize=10)
    axes[2].set_ylabel("MIDI pitch")
    axes[2].set_xlabel("Time (s)")
    axes[2].set_xlim(0, 30)
    fig.tight_layout()
    fig.savefig(OUT / "fig_eeg.png", dpi=300)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
