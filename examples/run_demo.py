"""Illustrative example: 30 s simulated signal -> band power -> MIDI."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bandtonote import simulate_jansen_rit, generate, write_midi

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "output"
OUT.mkdir(exist_ok=True)

t, signal = simulate_jansen_rit(duration=30.0, fs=250, seed=42, p_mean=90.0)
notes, records, latencies = generate(signal, fs=250)
write_midi(notes, OUT / "demo.mid")

summary = {
    "duration_s": 30.0,
    "fs_hz": 250,
    "n_windows": len(records),
    "n_notes": len(notes),
    "pitch_range_midi": [min(n.pitch for n in notes), max(n.pitch for n in notes)],
    "mean_relative_power": {
        k: round(float(np.mean([r[k] for r in records])), 3)
        for k in ("theta", "alpha", "beta")
    },
    "tempo_range_bpm": [round(min(r["tempo_bpm"] for r in records), 1),
                        round(max(r["tempo_bpm"] for r in records), 1)],
    "latency_ms_per_window": {
        "mean": round(float(np.mean(latencies)), 2),
        "p95": round(float(np.percentile(latencies, 95)), 2),
        "max": round(float(np.max(latencies)), 2),
    },
}
(OUT / "results.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))

fig, axes = plt.subplots(3, 1, figsize=(8, 6), sharex=True)
axes[0].plot(t, signal, lw=0.6)
axes[0].set_ylabel("Signal (a.u.)")
axes[0].set_title("(a) Simulated Jansen\u2013Rit signal", loc="left", fontsize=10)
starts = [r["start_s"] for r in records]
for k in ("theta", "alpha", "beta"):
    axes[1].plot(starts, [r[k] for r in records], marker="o", ms=3, label=k)
axes[1].set_ylabel("Relative power")
axes[1].set_title("(b) Relative band power per window", loc="left", fontsize=10)
axes[1].legend()
for n in notes:
    axes[2].plot([n.start, n.start + n.duration], [n.pitch, n.pitch], lw=2.5, color="tab:blue", solid_capstyle="butt")
axes[2].set_xlabel("Time (s)"); axes[2].set_ylabel("MIDI pitch")
axes[2].set_title("(c) Generated pentatonic notes", loc="left", fontsize=10)
fig.tight_layout()
axes[2].set_xlim(0, 30)
fig.savefig(OUT / "fig_demo.png", dpi=300)
print("Wrote", OUT / "demo.mid", OUT / "fig_demo.png", OUT / "results.json")
