"""Kiểm tra ZIP đã giải nén. Tùy chọn chấm lại từ trọng số, không sửa kết quả gốc."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cham", action="store_true")
    parser.add_argument("--out", default="cham-lai")
    args = parser.parse_args()
    m = json.loads((ROOT / "manifest.json").read_text(encoding="utf8"))
    for item in m["files"]:
        path = (ROOT / item["path"]).resolve()
        if not path.is_relative_to(ROOT) or sha256(path.read_bytes()).hexdigest() != item["sha256"]:
            raise ValueError(item["path"])
    print(len(m["files"]), "tệp khớp SHA-256")
    if not args.cham:
        return
    import torch
    print("PyTorch", torch.__version__)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    search = os.pathsep.join(filter(None, (str(ROOT), os.environ.get("PYTHONPATH"))))
    env = dict(os.environ, PYTHONPATH=search, PYTHONUTF8="1", OMP_NUM_THREADS="2",
               MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    errors = []
    for r in m["runs"]:
        lvl = r["level"]
        dest = out / (lvl + ".json")
        subprocess.run([sys.executable, "-B", "-m", "mario_ppo.evaluate", "--ckpt", r["checkpoint_path"],
                        "--level", lvl, "--episodes", "20", "--seed", "2026", "--max-steps", "3000",
                        "--out", str(dest), "--video", str(out / (lvl + ".mp4"))],
                       cwd=ROOT, env=env, check=True)
        original = json.loads((ROOT/r["evaluation_path"]).read_text(encoding="utf8"))
        actual = json.loads(dest.read_text(encoding="utf8"))
        # Đường dẫn vật lý thay đổi khi chuyển checkpoint vào ZIP.
        if Path(actual.pop("checkpoint")).name != Path(original.pop("checkpoint")).name:
            raise ValueError(lvl)
        changed = [k for k in actual.keys() | original.keys() if actual.get(k) != original.get(k)]
        print(lvl, round(actual["flag_rate"]*20), "/20", "khác" if changed else "khớp", *changed)
        if changed:
            errors.append(lvl)
    if errors:
        raise SystemExit("Chênh lệch kết quả ở " + ", ".join(errors))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    main()
