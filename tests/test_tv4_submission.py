"""Kiểm tra công cụ đóng gói bằng dữ liệu tổng hợp, không dùng làm kết quả Mario."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import zipfile

import numpy as np
from omegaconf import OmegaConf
import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("tv4_submission", ROOT / "nop-bai" / "dong_goi.py")
submission = importlib.util.module_from_spec(spec)
spec.loader.exec_module(submission)


@pytest.fixture(scope="module")
def repo_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("packaging-source")
    (root / "mario_ppo").mkdir()
    (root / "mario_ppo" / "ppo.py").write_text("# Source fixture\n", encoding="utf-8")
    (root / ".gitignore").write_text(".venv/\n", encoding="utf-8")
    (root / "private-untracked.txt").write_text("not part of the source archive\n")
    (root / "nop-bai" / "output").mkdir(parents=True)
    (root / "nop-bai" / "output" / "archived-submission.zip").write_bytes(b"Previous archive")
    (root / "ghi-chu").mkdir()
    (root / "ghi-chu" / "working-notes.md").write_text("Working notes fixture\n", encoding="utf-8")
    subprocess.run(["git", "init", "--quiet", str(root)], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(root), "add", "mario_ppo/ppo.py", ".gitignore",
                    "nop-bai/output/archived-submission.zip", "ghi-chu/working-notes.md"],
                   check=True, capture_output=True)
    subprocess.run(["git", "-C", str(root), "-c", "user.name=Test User",
                    "-c", "user.email=test@example.invalid", "-c", "commit.gpgsign=false",
                    "commit", "--quiet", "-m", "source fixture"], check=True, capture_output=True)
    return root


@pytest.fixture
def inputs(tmp_path, repo_root):
    report = tmp_path / "report.pdf"
    report.write_bytes(b"%PDF-1.7\nTest fixture, not a submission report.\n")
    slides = tmp_path / "slides.pdf"
    slides.write_bytes(report.read_bytes())
    reproduction = tmp_path / "reproduction.md"
    reproduction.write_text("Synthetic packaging fixture.\n", encoding="utf-8")
    manifest = dict(group="99", report=str(report), slides=str(slides),
                    reproduction=str(reproduction), runs=[], support_runs=[])
    for level in ("1-1", "3-3"):
        run = tmp_path / level
        run.mkdir()
        config = {"level": level, "seed": 1, "resume": None, "init_from": None}
        OmegaConf.save(OmegaConf.create(config), run / "config.yaml")
        columns = ["global_step", "sps", "lr", "policy_loss", "value_loss", "entropy",
                   "approx_kl", "clipfrac", "ep_return", "x_pos", "flag_rate"]
        (run / "progress.csv").write_text(
            ",".join(columns) + "\n4096,100,0.00025,0,1,1,0,0,10,100,0\n", encoding="utf-8"
        )
        (run / "evals.csv").write_text("global_step,flag_rate,x_pos\n4096,0,100\n", encoding="utf-8")
        checkpoint = run / "step_000004096.pt"
        torch.save({"model": {"w": torch.ones(1)}, "optimizer": {},
                    "global_step": 4096, "config": config}, checkpoint)
        result = dict(level=level, global_step=4096, checkpoint=str(checkpoint),
                      episodes=20, seed=2026, x_pos=[100] * 20, steps=[50] * 20,
                      noop_steps=np.random.default_rng(2026).integers(0, 31, size=20).tolist(),
                      flag_rate=0.0, mean_x_pos=100.0, threshold=0.8, solved=False)
        evaluation = run / "eval.json"
        evaluation.write_text(json.dumps(result), encoding="utf-8")
        video = run / "video.mp4"
        video.write_bytes(b"synthetic video fixture")
        manifest["runs"].append(dict(label=level, level=level, run_dir=str(run),
            checkpoint=str(checkpoint), code_commit="HEAD", evaluation=str(evaluation), video=str(video)))
    return manifest


def test_package_includes_committed_source_and_checksums(inputs, tmp_path, repo_root):
    target = tmp_path / "submission.zip"
    result = submission.package(repo_root, inputs, target)
    assert result["archive"] == str(target)
    with zipfile.ZipFile(target) as archive:
        assert archive.testzip() is None
        names = archive.namelist()
        assert "bao-cao.pdf" in names
        assert "tai-tao.md" in names
        assert any(name.endswith("mario_ppo/ppo.py") for name in names)
        assert all("/.git/" not in name and "/.venv/" not in name for name in names)
        assert not any(name.endswith("private-untracked.txt") for name in names)
        assert not any(name.endswith(("archived-submission.zip", "working-notes.md")) for name in names)
        metadata = json.loads(archive.read("manifest.json"))
        assert len(metadata["runs"]) == 2
        for item in metadata["files"]:
            assert hashlib.sha256(archive.read(item["path"])).hexdigest() == item["sha256"]
        assert {item["path"] for item in metadata["files"]} == set(names) - {"manifest.json"}


def test_check_only_does_not_create_archive(inputs, tmp_path, repo_root):
    target = tmp_path / "not-created.zip"
    assert submission.package(repo_root, inputs, target, check_only=True)["files"] > 0
    assert not target.exists()


def test_existing_archive_is_not_overwritten(inputs, tmp_path, repo_root):
    target = tmp_path / "existing.zip"
    target.write_bytes(b"keep")
    with pytest.raises(ValueError, match="Không ghi đè"):
        submission.package(repo_root, inputs, target)
    assert target.read_bytes() == b"keep"


def test_archive_created_by_another_writer_is_preserved(inputs, tmp_path, repo_root, monkeypatch):
    target = tmp_path / "concurrent.zip"
    original_open = Path.open

    def open_after_other_writer(path, mode="r", *args, **kwargs):
        if path == target and mode == "xb":
            with original_open(target, "xb") as stream:
                stream.write(b"other archive")
        return original_open(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", open_after_other_writer)
    with pytest.raises(FileExistsError):
        submission.package(repo_root, inputs, target)
    assert target.read_bytes() == b"other archive"


def test_config_mismatch_is_rejected(inputs, tmp_path, repo_root):
    path = Path(inputs["runs"][0]["run_dir"]) / "config.yaml"
    cfg = OmegaConf.load(path)
    cfg.seed = 2
    OmegaConf.save(cfg, path)
    with pytest.raises(ValueError, match="cấu hình checkpoint"):
        submission.package(repo_root, inputs, tmp_path / "invalid.zip")


@pytest.mark.parametrize("key,value", [
    ("episodes", 5), ("seed", 1), ("global_step", 8192), ("level", "1-2"),
    ("noop_steps", [0] * 20), ("steps", [3001] * 20), ("x_pos", [100]),
    ("flag_rate", 0.123), ("solved", True), ("mean_x_pos", 999),
    ("checkpoint", "different.pt"),
])
def test_invalid_official_evaluation_is_rejected(inputs, tmp_path, repo_root, key, value):
    path = Path(inputs["runs"][0]["evaluation"])
    result = json.loads(path.read_text())
    result[key] = value
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError):
        submission.package(repo_root, inputs, tmp_path / "invalid.zip")
    assert not (tmp_path / "invalid.zip").exists()


def test_missing_video_is_rejected(inputs, tmp_path, repo_root):
    Path(inputs["runs"][0]["video"]).unlink()
    with pytest.raises(ValueError, match="Thiếu tệp"):
        submission.package(repo_root, inputs, tmp_path / "invalid.zip")


def test_checkpoint_step_must_appear_in_logs(inputs, tmp_path, repo_root):
    path = Path(inputs["runs"][0]["run_dir"]) / "progress.csv"
    path.write_text(path.read_text().replace("4096", "8192"))
    with pytest.raises(ValueError, match="progress.csv"):
        submission.package(repo_root, inputs, tmp_path / "invalid.zip")


def test_submission_requires_both_mandatory_levels(inputs, tmp_path, repo_root):
    inputs["runs"] = inputs["runs"][:1]
    with pytest.raises(ValueError, match="màn thưởng"):
        submission.package(repo_root, inputs, tmp_path / "invalid.zip")


def test_invalid_source_commit_is_rejected(inputs, tmp_path, repo_root):
    inputs["runs"][0]["code_commit"] = "commit-that-does-not-exist"
    with pytest.raises(submission.subprocess.CalledProcessError):
        submission.package(repo_root, inputs, tmp_path / "invalid.zip")
