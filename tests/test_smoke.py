import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from bandtonote import simulate_jansen_rit, band_powers, generate, write_midi


def test_pipeline(tmp_path=None):
    t, signal = simulate_jansen_rit(duration=10.0, fs=250, seed=1)
    assert len(t) == len(signal) == 2500
    powers = band_powers(signal[:500], fs=250)
    assert abs(sum(powers.values()) - 1.0) < 0.05
    notes, records, latencies = generate(signal, fs=250)
    assert notes and records and len(latencies) == len(records)
    assert all(60 <= n.pitch <= 84 for n in notes)
    out = Path(tmp_path or ".") / "test.mid"
    write_midi(notes, out)
    assert out.read_bytes()[:4] == b"MThd"


if __name__ == "__main__":
    test_pipeline()
    print("smoke test passed")


def test_config():
    from bandtonote import MappingConfig, map_window
    powers = {"theta": 0.4, "alpha": 0.3, "beta": 0.3}
    notes_a, tempo_a = map_window(powers, 0.0)
    notes_b, tempo_b = map_window(
        powers, 0.0, MappingConfig(scale="minor_pentatonic",
                                   tempo_min=50, tempo_max=70))
    assert tempo_b < tempo_a
    assert notes_a[0].pitch != notes_b[0].pitch or len(notes_a) == len(notes_b)


def test_robustness():
    import numpy as np
    import pytest
    # silent / constant input: defined fallback, no crash
    notes, records, _ = generate(np.zeros(1000), fs=250)
    assert notes and records[0]["alpha"] == 0.0
    # invalid inputs raise informative errors
    with pytest.raises(ValueError):
        generate(np.full(1000, np.nan), fs=250)
    with pytest.raises(ValueError):
        generate(np.random.randn(100), fs=250)  # shorter than one window
    with pytest.raises(ValueError):
        generate(np.zeros((10, 100)), fs=250)  # not 1-D
