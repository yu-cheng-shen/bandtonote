"""Two-regime comparison: does the mapping respond to band composition?

Regime A (input mean 90): mixed theta/alpha/beta.
Regime B (input mean 180): alpha-dominant.
Same seed, duration and mapping configuration; only the simulated
input level changes.
"""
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

results = {}
fig, axes = plt.subplots(2, 1, figsize=(8, 4.5), sharex=True, sharey=True)
for ax, (label, p_mean) in zip(axes, [("A: mixed bands (input mean 90)", 90.0),
                                      ("B: alpha-dominant (input mean 180)", 180.0)]):
    t, signal = simulate_jansen_rit(duration=30.0, fs=250, seed=42, p_mean=p_mean)
    notes, records, latencies = generate(signal, fs=250)
    write_midi(notes, OUT / f"regime_{label[0].lower()}.mid")
    results[label] = {
        "mean_relative_power": {
            k: round(float(np.mean([r[k] for r in records])), 3)
            for k in ("theta", "alpha", "beta")},
        "n_notes": len(notes),
        "pitch_range_midi": [min(n.pitch for n in notes),
                             max(n.pitch for n in notes)],
        "mean_pitch_midi": round(float(np.mean([n.pitch for n in notes])), 1),
        "tempo_range_bpm": [round(min(r["tempo_bpm"] for r in records), 1),
                            round(max(r["tempo_bpm"] for r in records), 1)],
        "mean_tempo_bpm": round(float(np.mean([r["tempo_bpm"] for r in records])), 1),
        "latency_ms_mean": round(float(np.mean(latencies)), 2),
    }
    for n in notes:
        ax.plot([n.start, n.start + n.duration], [n.pitch, n.pitch], lw=2.5, color="tab:blue", solid_capstyle="butt")
    ax.set_ylabel("MIDI pitch")
    ax.set_title(label, loc="left", fontsize=10)
axes[1].set_xlabel("Time (s)")
axes[0].set_ylim(58, 78)
axes[0].set_yticks([60, 65, 70, 75])
axes[1].set_xlim(0, 30)
fig.tight_layout()
fig.savefig(OUT / "fig_regimes.png", dpi=300)
(OUT / "regimes.json").write_text(json.dumps(results, indent=2))
print(json.dumps(results, indent=2))
