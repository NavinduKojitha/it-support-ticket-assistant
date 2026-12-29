"""Cross-platform packaging for an already trained, trusted model directory."""
import argparse
from pathlib import Path
import tarfile

MODEL_FILES = ("complaint_classifier.joblib", "model-version.txt", "metadata.json", "routing-policy.json")


def package_model(model_dir):
    model_dir = Path(model_dir)
    for name in MODEL_FILES:
        if not (model_dir / name).is_file():
            raise ValueError(f"Missing model file: {name}")
    output = model_dir / "model.tar.gz"
    with tarfile.open(output, "w:gz") as archive:
        for name in MODEL_FILES:
            archive.add(model_dir / name, arcname=name)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", nargs="?", type=Path, default=Path("artifacts"))
    print(package_model(parser.parse_args().model_dir))
