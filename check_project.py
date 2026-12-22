"""Read-only health check for TomatoCare AI. Changes nothing, predicts nothing."""
import os
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent

print("Python:", sys.version.split()[0], "(OK)" if sys.version_info[:2] == (3, 12) else "(expected 3.12)")
print("Virtual environment:", "yes" if sys.prefix != sys.base_prefix else "NO")

print("\nLibraries")
for name in [
    "tensorflow",
    "keras",
    "numpy",
    "streamlit",
    "pandas",
    "matplotlib",
    "opencv-python-headless",
    "Pillow",
]:
    try:
        print(f"  {name}: {metadata.version(name)}")
    except metadata.PackageNotFoundError:
        print(f"  {name}: MISSING")

print("\nProject files")
for item in [
    "app.py",
    "disease_info.py",
    "train.py",
    "prepare_data.py",
    "requirements.txt",
    "utils/__init__.py",
    "utils/model_utils.py",
    "utils/image_utils.py",
    "utils/history_utils.py",
    "assets/style.css",
    "model/class_names.json",
]:
    print(f"  {item}: {'found' if (ROOT / item).is_file() else 'missing'}")

print("\nDataset images")
for split in ["train", "val", "test"]:
    folder = ROOT / "data" / "processed" / split
    if not folder.is_dir():
        print(f"  data/processed/{split}: missing")
        continue
    for sub in sorted(p for p in folder.iterdir() if p.is_dir()):
        count = sum(f.suffix.lower() in {".jpg", ".jpeg", ".png"} for f in sub.iterdir())
        print(f"  processed/{split}/{sub.name}: {count}")

print("\nModel files")
models = sorted(p for p in (ROOT / "model").glob("*") if p.suffix.lower() in {".keras", ".h5"})
if not models:
    print("  No .keras or .h5 file in model/")
for path in models:
    print(f"  {path.name} ({path.stat().st_size / 1e6:.1f} MB)")
    try:
        if os.name == "nt":
            venv_root = Path(sys.prefix)
            dll_dirs = [str(venv_root), str(venv_root / "Scripts")]
            for dll_dir in dll_dirs:
                if os.path.isdir(dll_dir) and hasattr(os, "add_dll_directory"):
                    os.add_dll_directory(dll_dir)
            os.environ["PATH"] = os.pathsep.join(dll_dirs + [os.environ.get("PATH", "")])
        import keras
        model = keras.models.load_model(path, compile=False)
        print("    input shape :", model.input_shape, "(expected (None, 256, 256, 3))")
        print("    output shape:", model.output_shape, "(expected (None, 10))")
    except Exception as error:
        print("    could not load:", error)
