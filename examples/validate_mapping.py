"""Controlled validation with synthetic three-band mixtures.

Alpha sweep: alpha amplitude increases, theta/beta fixed.
Expected: recovered alpha power rises; tempo and velocity fall.
Theta sweep: theta amplitude increases, alpha/beta fixed.
Expected: recovered theta power and mapped pitch rise.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bandtonote import band_powers, map_window

rng = np.random.default_rng(0)
fs = 250
t = np.arange(0, 4, 1 / fs)
noise = 0.1 * rng.standard_normal(len(t))

alpha_rows, theta_rows = [], []
for amp in [0.2, 0.5, 1.0, 2.0, 4.0]:
    sig = (np.sin(2 * np.pi * 6 * t) + amp * np.sin(2 * np.pi * 10 * t)
           + 0.5 * np.sin(2 * np.pi * 20 * t) + noise)
    p = band_powers(sig, fs)
    notes, tempo = map_window(p, 0.0)
    alpha_rows.append({"alpha_amplitude": amp,
                       **{k: round(v, 3) for k, v in p.items()},
                       "tempo_bpm": round(tempo, 1),
                       "velocity": notes[0].velocity})
for amp in [0.2, 0.5, 1.0, 2.0, 4.0]:
    sig = (amp * np.sin(2 * np.pi * 6 * t) + np.sin(2 * np.pi * 10 * t)
           + 0.5 * np.sin(2 * np.pi * 20 * t) + noise)
    p = band_powers(sig, fs)
    notes, tempo = map_window(p, 0.0)
    theta_rows.append({"theta_amplitude": amp,
                       **{k: round(v, 3) for k, v in p.items()},
                       "pitch_midi": notes[0].pitch})

out = {"alpha_sweep": alpha_rows, "theta_sweep": theta_rows}
path = Path(__file__).resolve().parents[1] / "output" / "validation.json"
path.write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=2))
