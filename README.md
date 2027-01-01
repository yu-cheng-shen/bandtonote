# BandToNote

A single-purpose Python package that simulates a Jansen–Rit neural-mass
signal, estimates relative theta/alpha/beta band power in sliding windows,
and maps those values to pentatonic MIDI notes.

No clinical, therapeutic or BCI-hardware claim is made. The input is
simulated; the output is a standard MIDI file.

## Install

```bash
pip install -e .        # package only (numpy, scipy)
pip install -e ".[examples,test]"   # plus matplotlib and pytest
```

## Run the illustrative example

```bash
python examples/run_demo.py
```

This writes `output/demo.mid`, `output/fig_demo.png` and
`output/results.json` (30 s simulation, seed 42).

## Mapping rules

| Band | Controls | Rule |
|---|---|---|
| alpha (8–13 Hz) | tempo and velocity | higher alpha → slower (60–90 bpm) and softer |
| theta (4–8 Hz) | melodic degree | higher theta → higher pentatonic degree |
| beta (13–30 Hz) | rhythmic subdivision | higher beta → 1–3 notes per window |

## Test

```bash
pytest tests/ -q        # or: python tests/test_smoke.py
```

## Citation

If you use BandToNote, please cite the SoftwareX article
[full citation to be added on acceptance].

## License

MIT. See `LICENSE.txt`.

## Configuration

Mapping parameters are configurable through `MappingConfig`
(scale: major/minor pentatonic or major; base pitch; tempo and
velocity ranges; beta thresholds; window and hop lengths).
`generate(signal, fs, config)` accepts any 1-D signal array.

## Two-regime comparison

```bash
python examples/compare_regimes.py
```

Mixed-band regime (input mean 90): 47 notes, mean pitch 70.4,
mean tempo 83.0 bpm. Alpha-dominant regime (input mean 180):
29 notes, mean pitch 60.1, mean tempo 62.6 bpm. The mapping
responds to band composition in the intended direction.

## Public EEG demonstration

`examples/eeg_demo.py` runs the same pipeline on a recorded segment from
the PhysioNet EEG Motor Movement/Imagery Database (subject S001, run R01,
channel Pz, first 30 s; Open Data Commons Attribution License). Download
`S001R01.edf` from
https://physionet.org/files/eegmmidb/1.0.0/S001/S001R01.edf and run
`python examples/eeg_demo.py S001R01.edf`. This is a feasibility
demonstration only; no statistical or clinical claim is made.


## Customising the mapping

```python
from bandtonote import MappingConfig, generate

config = MappingConfig(scale="minor_pentatonic", base_pitch=57,
                       tempo_min=50, tempo_max=100,
                       beta_thresholds=(0.2, 0.4))
notes, records, latencies = generate(signal, fs=250, config=config)
```

Scales provided: `major_pentatonic` (default), `minor_pentatonic`, `major`.
