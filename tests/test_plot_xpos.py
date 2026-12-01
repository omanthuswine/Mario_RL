"""Kiểm tra dữ liệu phân tích TV3; dữ liệu bên dưới là fixture, không phải kết quả huấn luyện."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.plot_xpos import load_dataset, main, plot_xpos


def _record(xpos, *, seed=2026, level="1-1", flag_rate=0.5):
    return {"level": level, "checkpoint": "fixture.pt", "seed": seed,
            "episodes": len(xpos), "x_pos": xpos, "flag_rate": flag_rate}


def _write(tmp_path, name, data):
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_load_official_result_keeps_all_episodes(tmp_path):
    path = _write(tmp_path, "official.json", _record([40, 100, 3200, 3200]))
    dataset = load_dataset(path)
    assert dataset["episodes"] == 4
    assert dataset["x_pos"] == [40, 100, 3200, 3200]
    assert dataset["seeds"] == [2026]
    assert dataset["checkpoints"] == ["fixture.pt"]


def test_multiseed_uses_episode_weighted_flag_rate(tmp_path):
    path = _write(tmp_path, "seeds.json", {"level": "1-1", "results": [
        _record([100, 200], seed=1, flag_rate=0.5),
        _record([300, 400, 500, 600], seed=7, flag_rate=0.25),
    ]})
    dataset = load_dataset(path)
    assert dataset["x_pos"] == [100, 200, 300, 400, 500, 600]
    assert dataset["flag_rate"] == pytest.approx(2 / 6)
    assert dataset["seeds"] == [1, 7]


@pytest.mark.parametrize("change,match", [
    ({"x_pos": []}, "x_pos"),
    ({"x_pos": [float("nan"), 20]}, "finite"),
    ({"x_pos": [True, 20]}, "finite"),
    ({"episodes": 10}, "episodes"),
    ({"flag_rate": 1.1}, "flag_rate"),
    ({"level": ""}, "level"),
])
def test_reject_invalid_evaluation_data(tmp_path, change, match):
    path = _write(tmp_path, "invalid.json", _record([10, 20]) | change)
    with pytest.raises(ValueError, match=match):
        load_dataset(path)


def test_reject_mixed_levels_inside_or_across_files(tmp_path):
    one = _record([10, 20], level="1-1")
    two = _record([30, 40], level="4-1")
    mixed = _write(tmp_path, "mixed.json", {"results": [one, two]})
    with pytest.raises(ValueError, match="different levels"):
        load_dataset(mixed)
    paths = [_write(tmp_path, "one.json", one), _write(tmp_path, "two.json", two)]
    with pytest.raises(ValueError, match="different levels"):
        plot_xpos(paths, tmp_path / "out.png")
    assert not (tmp_path / "out.png").exists()


def test_histograms_share_bins_and_include_all_episodes(tmp_path):
    first = _write(tmp_path, "first.json", _record([0, 100], flag_rate=0))
    second = _write(tmp_path, "second.json", {"results": [
        _record([150, 200], seed=7, flag_rate=1),
        _record([175, 190], seed=42, flag_rate=0.5),
    ]})
    out = tmp_path / "figures" / "xpos.png"
    summary_out = tmp_path / "analysis" / "bins.json"
    summary = plot_xpos([first, second], out, bins=2, summary_out=summary_out)
    assert out.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert summary["bin_edges"] == [0, 100, 200]
    assert summary["datasets"][0]["bin_counts"] == [1, 1]
    assert summary["datasets"][1]["bin_counts"] == [0, 4]
    assert summary["population"] == "all_episodes"
    assert "cannot identify deaths" in summary["limitation"]
    assert json.loads(summary_out.read_text(encoding="utf-8")) == summary


def test_output_cannot_overwrite_source(tmp_path):
    path = _write(tmp_path, "source.json", _record([10, 20]))
    original = path.read_bytes()
    with pytest.raises(ValueError, match="overwrite"):
        plot_xpos([path], tmp_path / "plot.png", summary_out=path)
    assert path.read_bytes() == original


def test_cli_rejects_zero_bins_before_reading_files():
    with pytest.raises(SystemExit) as exc:
        main(["missing.json", "--out", "out.png", "--bins", "0"])
    assert exc.value.code == 2


def test_script_help_from_another_directory(tmp_path):
    script = Path(__file__).resolve().parents[1] / "scripts" / "plot_xpos.py"
    result = subprocess.run([sys.executable, str(script), "--help"], cwd=tmp_path,
                            capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0, result.stderr
    assert "--bins" in result.stdout
