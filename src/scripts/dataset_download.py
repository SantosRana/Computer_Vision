import subprocess
from pathlib import Path

def download_kaggle_dataset(dataset: str, path=".", unzip: bool = True):
    """
    Download a Kaggle dataset using the Kaggle CLI.
    """

    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)

    command = [
        "kaggle",
        "datasets",
        "download",
        "-d",
        dataset,
        "-p",
        str(path)  # ← IMPORTANT
    ]

    if unzip:
        command.append("--unzip")

    print(f"Downloading {dataset} into {path.resolve()}...")

    result = subprocess.run(command, capture_output=True, text=True)

    if result.returncode != 0:
        raise RuntimeError("Kaggle download failed.")

    print("✅ Download complete!")
