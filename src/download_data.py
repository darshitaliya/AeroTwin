"""
Download the AirfRANS dataset (NeurIPS 2022): 1000 RANS CFD simulations of 2D airflow
around NACA airfoils at different Reynolds numbers and angles of attack.

    Paper : https://arxiv.org/abs/2212.07564
    Docs  : https://airfrans.readthedocs.io

WARNING: the zip is ~9 GB (unzipped ~10 GB). Make sure you have the disk space.
For this project we only use a small subset (see preprocess.py).

Run:
    python src/download_data.py
"""

import argparse
import os.path as osp

import airfrans as af

from utils import DATA_RAW, ensure_dir


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(DATA_RAW), help="where to save the dataset")
    p.add_argument("--keep-zip", action="store_true", help="keep the .zip after extracting")
    args = p.parse_args()

    root = ensure_dir(args.root)
    if osp.exists(osp.join(root, "Dataset", "manifest.json")):
        print(f"Dataset already present at {root / 'Dataset'}, skipping download.")
        return

    af.dataset.download(root=str(root), file_name="Dataset", unzip=True, OpenFOAM=False)

    if not args.keep_zip:
        zip_path = root / "Dataset.zip"
        if zip_path.exists():
            zip_path.unlink()
            print("Removed zip to save space.")

    print(f"Done. Dataset at: {root / 'Dataset'}")


if __name__ == "__main__":
    main()
