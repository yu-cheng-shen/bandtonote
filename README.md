# BandToNote

A single-purpose Python package that simulates a Jansen–Rit neural-mass
signal, estimates relative theta/alpha/beta band power in sliding windows,
and maps those values to pentatonic MIDI notes.

No clinical, therapeutic or BCI-hardware claim is made. The input is
simulated; the output is a standard MIDI file.

## Install

```bash
pip install numpy scipy matplotlib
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
python tests/test_smoke.py
```

## Citation

If you use BandToNote, please cite the SoftwareX article
[full citation to be added on acceptance].

## License

MIT. See `LICENSE.txt`.
