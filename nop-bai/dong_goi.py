"""Kiểm tra đầu vào và đóng gói bài nộp từ manifest, không sửa mã đánh giá.

    python nop-bai/dong_goi.py --manifest nop-bai/manifest.json --check-only
    python nop-bai/dong_goi.py --manifest nop-bai/manifest.json

Đường dẫn đầu vào tính từ gốc repo. Checkpoint chỉ được lấy từ các lần chạy
của nhóm. Công cụ kiểm tra cấu hình/log/JSON; việc chạy lại đánh giá trong môi
trường sạch và mở video vẫn phải thực hiện theo README.
"""
import argparse
import csv
import hashlib
import io
import json
import math
from pathlib import Path, PurePosixPath
from pickle import UnpicklingError
import re
import subprocess
import zipfile


ROOT = Path(__file__).resolve().parents[1]
BONUS_LEVELS = {"1-2", "1-4", "2-1", "3-1", "3-3", "4-1", "5-2", "6-1"}
SOURCE_DIRS = {"mario_ppo", "configs", "scripts", "tests", "tools"}
SOURCE_FILES = {"README.md", "pyproject.toml", ".gitignore", ".gitattributes",
                "nop-bai/dong_goi.py", "nop-bai/manifest.example.json"}
SOURCE_SUFFIXES = {".py", ".yaml", ".yml", ".toml", ".json", ".txt", ".md"}


def _git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.PIPE)


def _source_paths(root, commit):
    tracked = _git(root, "ls-tree", "-r", "-z", "--name-only", commit).decode().split("\0")
    paths = []
    for name in filter(None, tracked):
        path = PurePosixPath(name)
        in_source_dir = (
            path.parts[0] in SOURCE_DIRS
            and path.suffix.lower() in SOURCE_SUFFIXES
            and not any(part.startswith(".") for part in path.parts)
        )
        if name in SOURCE_FILES or in_source_dir:
            paths.append(name)
    return paths


def _file(root, value):
    path = Path(value)
    if not path.is_absolute():
        path = root / path
    if not path.is_file() or path.stat().st_size == 0:
        raise ValueError(f"Thiếu tệp hoặc tệp rỗng: {path}")
    return path


def _rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(required) <= set(reader.fieldnames or []):
            raise ValueError(f"Nhật ký thiếu cột bắt buộc: {path}")
        return list(reader)


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_run(root, run, selected):
    import numpy as np
    from omegaconf import OmegaConf
    import torch

    label = run["label"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", label):
        raise ValueError(f"Tên lần chạy không hợp lệ: {label}")
    commit = _git(root, "rev-parse", "--verify", f"{run['code_commit']}^{{commit}}").decode().strip()
    folder = Path(run["run_dir"])
    if not folder.is_absolute():
        folder = root / folder
    files = {name: _file(root, folder / name) for name in ("config.yaml", "progress.csv", "evals.csv")}
    checkpoint = _file(root, run["checkpoint"])
    if run.get("checkpoint_sha256") and _sha256(checkpoint) != run["checkpoint_sha256"]:
        raise ValueError(f"{label}: sai SHA-256 checkpoint")
    try:
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    except UnpicklingError as exc:
        raise ValueError(f"{label}: checkpoint phải được lưu dưới dạng trọng số và cấu hình dữ liệu") from exc
    config = OmegaConf.to_container(OmegaConf.load(files["config.yaml"]), resolve=True, throw_on_missing=True)
    if ck.get("config") != config:
        raise ValueError(f"{label}: cấu hình checkpoint không khớp config.yaml")
    if not {"model", "optimizer", "global_step"} <= set(ck):
        raise ValueError(f"{label}: checkpoint thiếu model, optimizer hoặc global_step")
    level, step = str(config["level"]), int(ck["global_step"])
    if run.get("global_step", step) != step:
        raise ValueError(f"{label}: số bước không khớp manifest")
    if level != run["level"]:
        raise ValueError(f"{label}: màn trong cấu hình không khớp manifest")
    progress = _rows(files["progress.csv"], ("global_step", "sps", "lr", "policy_loss", "value_loss",
                    "entropy", "approx_kl", "clipfrac", "ep_return", "x_pos", "flag_rate"))
    evaluations = _rows(files["evals.csv"], ("global_step", "flag_rate", "x_pos"))
    if not any(int(row["global_step"]) == step for row in progress):
        raise ValueError(f"{label}: progress.csv không có bước checkpoint {step}")
    if not any(int(row["global_step"]) == step for row in evaluations):
        raise ValueError(f"{label}: evals.csv không có bước checkpoint {step}")
    files[f"checkpoints/{checkpoint.name}"] = checkpoint

    if selected:
        result_path = _file(root, run["evaluation"])
        video = _file(root, run["video"])
        result = json.loads(result_path.read_text(encoding="utf-8-sig"))
        if (result["level"], result["global_step"], result["episodes"], result["seed"]) != (level, step, 20, 2026):
            raise ValueError(f"{label}: JSON không đúng màn, checkpoint hoặc giao thức 20 lượt, seed 2026")
        result_checkpoint = str(result["checkpoint"]).replace("\\", "/").rsplit("/", 1)[-1]
        if result_checkpoint != checkpoint.name:
            raise ValueError(f"{label}: tên checkpoint trong JSON không khớp")
        if any(len(result[key]) != 20 for key in ("x_pos", "steps", "noop_steps")):
            raise ValueError(f"{label}: JSON phải chứa đủ dữ liệu 20 lượt")
        if any(not isinstance(x, int) or isinstance(x, bool) for x in result["x_pos"]):
            raise ValueError(f"{label}: vị trí cuối lượt phải là số nguyên")
        expected_noops = np.random.default_rng(2026).integers(0, 31, size=20).tolist()
        if result["noop_steps"] != expected_noops:
            raise ValueError(f"{label}: chuỗi NOOP không khớp giao thức seed 2026")
        if any(not isinstance(n, int) or isinstance(n, bool) or not 0 <= n <= 3000 for n in result["steps"]):
            raise ValueError(f"{label}: số bước đánh giá ngoài giới hạn 3000")
        rate = result["flag_rate"]
        if "expected_flags" in run and rate * 20 != run["expected_flags"]:
            raise ValueError(f"{label}: số lượt chạm cờ không khớp manifest")
        if run.get("evals_source"):
            row = next(r for r in evaluations if int(r["global_step"]) == step)
            if (int(row["seed"]) != result["seed"] or int(row["episodes"]) != result["episodes"]
                    or float(row["flag_rate"]) != rate
                    or list(map(int, row["x_pos"].split())) != result["x_pos"]):
                raise ValueError(f"{label}: CSV chấm ngoài không khớp JSON")
        if not 0 <= rate <= 1 or abs(rate * 20 - round(rate * 20)) > 1e-6:
            raise ValueError(f"{label}: flag_rate không phù hợp 20 lượt")
        if result["threshold"] != 0.8 or result["solved"] != (rate >= 0.8):
            raise ValueError(f"{label}: ngưỡng hoặc kết luận solved không khớp")
        if (not math.isfinite(result["mean_x_pos"])
                or abs(result["mean_x_pos"] - sum(result["x_pos"]) / 20) > 1e-6):
            raise ValueError(f"{label}: mean_x_pos không khớp dữ liệu từng lượt")
        files["danh-gia/ket-qua.json"] = result_path
        files["danh-gia/video.mp4"] = video

    record = {"label": label, "level": level, "code_commit": commit,
              "global_step": step, "checkpoint": checkpoint.name,
              "init_from": config.get("init_from"), "resume": config.get("resume"),
              "selected": selected}
    prefix = f"cac-lan-chay/{label}"
    record.update(run_dir=prefix, checkpoint_path=f"{prefix}/checkpoints/{checkpoint.name}",
                  checkpoint_sha256=_sha256(checkpoint), config_path=f"{prefix}/config.yaml",
                  progress_path=f"{prefix}/progress.csv", evals_path=f"{prefix}/evals.csv")
    if selected:
        record.update(evaluation_path=f"{prefix}/danh-gia/ket-qua.json",
                      video_path=f"{prefix}/danh-gia/video.mp4", evaluation_seed=2026,
                      evaluation_episodes=20, flag_count=round(rate * 20))
    for key in ("evaluation_torch", "evals_source", "training_source", "training_env",
                "episodes_table", "multi_seed"):
        if key in run:
            record[key] = run[key]
    return files, record


def _ppo_materials(root, records, manifest):
    """Chỉ thêm các tệp cần thiết cho bộ PPO của nhóm, tách riêng dữ liệu thử."""
    if [(r["level"], r["global_step"]) for r in records] != [
            ("1-1", 4997120), ("4-1", 4997120), ("7-1", 9998336)]:
        raise ValueError("Bộ PPO nhóm 4 phải có đúng ba mốc đã chọn")
    last = records[-1]
    if last["checkpoint_sha256"] != "8fa87dddc7750e2c9f486db4bceea31e9fcafef1377074408994ee1a198d7e18" or last["flag_count"] != 19:
        raise ValueError("Cần bản TV4 7-1 seed 1 từ E0, đạt 19/20")
    chain = _rows(root / manifest["runs"][-1]["run_dir"] / "progress.csv", ("global_step", "flag_rate"))
    if [int(r["global_step"]) for r in chain] != list(range(4096, last["global_step"] + 1, 4096)):
        raise ValueError("Chuỗi huấn luyện 7-1 không liên tục")
    scores = _rows(root / last["multi_seed"], ("seed", "flags", "episodes"))
    if (len(scores) != 16 or len({r["seed"] for r in scores}) != 16
            or sum(int(r["flags"]) for r in scores) != 279
            or any(int(r["episodes"]) != 20 for r in scores)):
        raise ValueError("Bảng điểm 7-1 không khớp kết quả 16 seed")
    names = ["pyproject.toml", "de-bai.md", "trinh-chieu/xem-video.html", "nop-bai/dong_goi.py",
             "tools/wheels/nes_py-8.2.1-py3-none-win_amd64.whl",
             "nop-bai/ppo/tai_luyen.py", "nop-bai/ppo/kiem_tra.py",
             "nop-bai/ppo/diem-7-1.csv", "nop-bai/ppo/luot-7-1.csv"]
    for folder in ("bao-cao", "trinh-chieu"):
        tex = f"{folder}/{folder}.tex"
        names.append(tex)
        # Lấy đúng các hình mà tệp .tex dùng, để biên dịch lại được từ gói.
        for chart in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", (root / tex).read_text(encoding="utf-8")):
            names.append(f"{folder}/hinh/{chart}")
    # Số liệu gốc của các bảng và hình trong báo cáo (xem nop-bai/ket-qua/README.md).
    names += ["nop-bai/ket-qua/README.md", "nop-bai/ket-qua/sua-va-cham/README.md",
              "nop-bai/ket-qua/sua-va-cham/tom-tat.txt"]
    names += sorted(p.relative_to(root).as_posix()
                    for p in (root / "nop-bai/ket-qua/sua-va-cham").glob("*/*.json"))
    for run in ("1-1-e0", "1-1-e0-s2", "1-1-e1", "1-1-e1-s2", "4-1-b2", "7-1"):
        names += sorted(p.relative_to(root).as_posix() for p in (root / "nop-bai/ket-qua" / run).iterdir()
                        if p.suffix in {".json", ".csv", ".yaml", ".md"})
    for name in _source_paths(root, "HEAD"):
        if PurePosixPath(name).parts[0] in SOURCE_DIRS and not name.endswith(".md"):
            names.append(name)
    # Phần mở rộng (Mục 6 của báo cáo): cách dạy từng bài, công cụ đếm, số liệu 160 lượt.
    for folder in ("tung-bai", "thu-sai", "thu-sai/configs", "nop-bai/ket-qua/tung-bai"):
        names += sorted(p.relative_to(root).as_posix() for p in (root / folder).iterdir()
                        if p.suffix in {".py", ".yaml", ".md", ".json"})
    entries = {name: _file(root, name) for name in names}
    for policy in ("1-1-an-do-bat-sao", "1-1-chui-ham", "4-1-doi-o", "4-1-chui-ham"):  # chỉ trọng số và cấu hình, không kèm optimizer
        for suffix in (".pt", ".mp4"):
            entries[f"lam-them/{policy}{suffix}"] = _file(root, f"runs/tung-bai/nop/{policy}{suffix}")
    entries["README.md"] = _file(root, "nop-bai/ppo/README.md")
    return entries


def prepare(root, manifest):
    root = Path(root).resolve()
    if not re.fullmatch(r"[0-9]+", str(manifest["group"])):
        raise ValueError("group phải là số nhóm")
    selected = manifest["runs"]
    levels = {run["level"] for run in selected}
    if "1-1" not in levels or not levels.intersection(BONUS_LEVELS):
        raise ValueError("Cần checkpoint 1-1 và ít nhất một màn thưởng trong danh sách đề")
    all_runs = [(run, True) for run in selected] + [(run, False) for run in manifest.get("support_runs", [])]
    labels = [run["label"] for run, _ in all_runs]
    if len(labels) != len(set(labels)):
        raise ValueError("Tên các lần chạy không được trùng")
    entries = {"bao-cao.pdf": _file(root, manifest["report"]),
               "tai-tao.md": _file(root, manifest["reproduction"])}
    slides = _file(root, manifest["slides"])
    if entries["bao-cao.pdf"].read_bytes()[:5] != b"%PDF-":
        raise ValueError("Báo cáo phải là tệp PDF")
    if slides.suffix.lower() not in {".pptx", ".pdf", ".odp"}:
        raise ValueError("Trình chiếu phải là PPTX, PDF hoặc ODP")
    entries[f"trinh-chieu/{slides.name}"] = slides
    records = []
    for run, selected_run in all_runs:
        files, record = _check_run(root, run, selected_run)
        prefix = f"cac-lan-chay/{record['label']}"
        entries.update({f"{prefix}/{name}": path for name, path in files.items()})
        records.append(record)
    if manifest.get("profile") == "nhom-4-ppo":
        entries.update(_ppo_materials(root, records, manifest))
    return entries, records


def package(root, manifest, destination, *, check_only=False):
    entries, records = prepare(root, manifest)
    submission_commit = _git(root, "rev-parse", "--verify",
                             f"{manifest.get('submission_commit', 'HEAD')}^{{commit}}").decode().strip()
    if check_only:
        return {"files": len(entries), "runs": records, "submission_commit": submission_commit}
    destination = Path(destination)
    if destination.exists():
        raise ValueError(f"Không ghi đè tệp nén đã có: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    hashes = []
    output = destination.open("xb")
    try:
        with output, zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, strict_timestamps=False) as archive:
            for name, path in sorted(entries.items()):
                archive.write(path, name)
                hashes.append({"path": name, "sha256": _sha256(path)})
            commits = {run["code_commit"] for run in records} | {submission_commit}
            for commit in sorted(commits):
                paths = _source_paths(root, commit)
                if manifest.get("profile") == "nhom-4-ppo":
                    paths = [p for p in paths if p.startswith("mario_ppo/") and p.endswith(".py")]
                if not paths:
                    raise ValueError(f"Commit {commit[:7]} không có tệp mã nguồn để đóng gói")
                source = _git(root, "--literal-pathspecs", "archive", "--format=zip", commit, "--", *paths)
                with zipfile.ZipFile(io.BytesIO(source)) as snapshot:
                    for info in snapshot.infolist():
                        if info.is_dir():
                            continue
                        name = f"ma-nguon/{commit}/{info.filename}"
                        data = snapshot.read(info)
                        archive.writestr(name, data)
                        hashes.append({"path": name, "sha256": hashlib.sha256(data).hexdigest()})
            metadata = {"group": manifest["group"], "submission_commit": submission_commit,
                        "runs": records, "files": hashes}
            archive.writestr("manifest.json", json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False))
        with zipfile.ZipFile(destination) as archive:
            if archive.testzip() is not None:
                raise ValueError("Tệp nén bị lỗi khi đọc lại")
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    return {"archive": str(destination), "files": len(hashes), "runs": records}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--out", help="mặc định nop-bai/output/nhom-<số>.zip")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8-sig"))
        destination = args.out or ROOT / "nop-bai" / "output" / f"nhom-{manifest['group']}.zip"
        result = package(ROOT, manifest, destination, check_only=args.check_only)
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    import sys
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    main()
