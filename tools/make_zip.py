"""Package the submission: python tools/make_zip.py <group_index>  -> ../minilab_1.3_group_<index>.zip

Owner: Both members (Task 5). Excludes caches, git metadata, scratch files and unused model weights.
"""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXCLUDE_DIRS = {".git", "__pycache__", "_scratch", ".venv", ".pytest_cache", "build", "dist"}
EXCLUDE_FILES = {"EE5112_MiniLab1.3 S1 AY2627.pdf", "MiniLab1.2_README_TEMPLATE_5112.md",
                 "yolov8n.pt", "yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "eval_parser_partial.jsonl"}


def main():
    idx = sys.argv[1] if len(sys.argv) > 1 else "X"
    out = ROOT.parent / f"minilab_1.3_group_{idx}.zip"
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(ROOT.rglob("*")):
            rel = p.relative_to(ROOT)
            if p.is_dir() or set(rel.parts) & EXCLUDE_DIRS or p.name in EXCLUDE_FILES \
                    or p.name.startswith("~$") \
                    or p.suffix == ".egg-info" or any(part.endswith(".egg-info") for part in rel.parts):
                continue
            z.write(p, f"minilab_1.3_group_{idx}/{rel.as_posix()}")
            n += 1
    print(f"wrote {out} ({n} files, {out.stat().st_size / 1e6:.1f} MB)")
    if not (ROOT / "videos").exists():
        print("NOTE: videos/ folder missing - record Video_Task2/3/4 (see VIDEO_GUIDE.md) and re-run.")


if __name__ == "__main__":
    main()
