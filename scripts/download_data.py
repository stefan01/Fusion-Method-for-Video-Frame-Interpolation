"""Download the public datasets used for training and evaluation.

    uv run scripts/download_data.py vimeo nfs

Vimeo90k alone is more than 30 GB. Existing downloads are kept.
"""

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

from tqdm import tqdm

VIMEO = "https://data.csail.mit.edu/tofu/dataset/vimeo_triplet.zip"
DAVIS = "https://graphics.ethz.ch/Downloads/Data/Davis/DAVIS-data.zip"
NFS = {
    "airboard_1": "https://cmu.box.com/shared/static/gl5o6qmq7i8da8w4px55ykvffjufw2m6.zip",
    "airplane_landing": "https://cmu.box.com/shared/static/kbx27fz51udgk4k08qh6l0yjmn9h3743.zip",
    "airtable_3": "https://cmu.box.com/shared/static/tuizb68pqafhooo4753nrk4b2iwwrmj8.zip",
    "basketball_1": "https://cmu.box.com/shared/static/k9rkgfqp4ww7hickuo37z68d5l032fdx.zip",
    "water_ski_2": "https://cmu.box.com/shared/static/dsnxt9fqriivqilcqgul2v6b0k2g36xk.zip",
    "yoyo": "https://cmu.box.com/shared/static/9m2bvwtrii9bwwqn4lr1cv09jtvfd4xi.zip",
}


def download_and_unzip(url: str, target: Path) -> None:
    if target.is_dir():
        print(f"Found {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    archive = target.with_suffix(".zip")
    if not archive.exists():
        partial = archive.with_suffix(".part")
        with urllib.request.urlopen(url) as response, partial.open("wb") as file:
            size = int(response.headers.get("content-length") or 0) or None
            with tqdm.wrapattr(response, "read", total=size, desc=target.name) as source:
                shutil.copyfileobj(source, file)
        if size and partial.stat().st_size != size:
            raise OSError(f"Download of {url} is incomplete")
        partial.rename(archive)
    unpacked = target.with_suffix(".unpacking")
    with zipfile.ZipFile(archive) as file:
        file.extractall(unpacked)
    unpacked.rename(target)
    archive.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("datasets", nargs="+", choices=("vimeo", "davis", "nfs"))
    datasets = parser.parse_args().datasets
    if "vimeo" in datasets:
        download_and_unzip(VIMEO, Path("datasets/vimeo"))
    if "davis" in datasets:
        download_and_unzip(DAVIS, Path("datasets/davis"))
    if "nfs" in datasets:
        for name, url in NFS.items():
            download_and_unzip(url, Path("datasets/nfs") / name)


if __name__ == "__main__":
    main()
