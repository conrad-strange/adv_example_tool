import os
import sys
import csv
import gzip
import tarfile
import shutil
from pathlib import Path
from urllib.request import urlretrieve


ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT_DIR / "data"


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def download_file(url: str, dest: Path):
    ensure_dir(dest.parent)
    if dest.exists():
        print(f"[skip] {dest} already exists")
        return dest
    print(f"[download] {url} -> {dest}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


def extract_gzip(src: Path, out: Path):
    if out.exists():
        print(f"[skip] extracted {out} exists")
        return
    print(f"[extract] gzip {src} -> {out}")
    with gzip.open(src, 'rb') as f_in, open(out, 'wb') as f_out:
        shutil.copyfileobj(f_in, f_out)


def extract_tar_gz(src: Path, out_dir: Path):
    marker = out_dir / ".extracted"
    if marker.exists():
        print(f"[skip] {src} already extracted to {out_dir}")
        return
    print(f"[extract] tar.gz {src} -> {out_dir}")
    ensure_dir(out_dir)
    with tarfile.open(src, "r:gz") as tar:
        tar.extractall(path=out_dir)
    marker.touch()


def download_mnist():
    # Try multiple mirrors for robustness
    bases = [
        "https://ossci-datasets.s3.amazonaws.com/mnist/",
        "https://storage.googleapis.com/cvdf-datasets/mnist/",
    ]
    files = [
        "train-images-idx3-ubyte.gz",
        "train-labels-idx1-ubyte.gz",
        "t10k-images-idx3-ubyte.gz",
        "t10k-labels-idx1-ubyte.gz",
    ]
    mnist_dir = DATA_DIR / "mnist" / "raw"
    ensure_dir(mnist_dir)
    for fname in files:
        gz_path = mnist_dir / fname
        # Try each mirror until success
        last_error = None
        for base in bases:
            try:
                download_file(base + fname, gz_path)
                last_error = None
                break
            except Exception as e:
                last_error = e
                print(f"[retry] {fname} failed from {base}: {e}")
        if last_error is not None:
            raise last_error
        # also extract the .gz to raw idx files for convenience
        out_path = mnist_dir / fname.replace('.gz', '')
        try:
            extract_gzip(gz_path, out_path)
        except Exception as e:
            print(f"[warn] failed to extract {gz_path}: {e}")
    print(f"[done] MNIST downloaded to {mnist_dir}")


def download_cifar10():
    url = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
    cifar_dir = DATA_DIR / "cifar10"
    ensure_dir(cifar_dir)
    archive = cifar_dir / "cifar-10-python.tar.gz"
    download_file(url, archive)
    try:
        extract_tar_gz(archive, cifar_dir)
    except Exception as e:
        print(f"[warn] failed to extract {archive}: {e}")
    print(f"[done] CIFAR-10 downloaded to {cifar_dir}")


def download_iris():
    iris_dir = DATA_DIR / "iris"
    ensure_dir(iris_dir)
    data_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"
    raw_path = iris_dir / "iris.data"
    download_file(data_url, raw_path)
    # Convert to CSV with header
    csv_path = iris_dir / "iris.csv"
    if not csv_path.exists():
        print(f"[convert] {raw_path} -> {csv_path}")
        header = [
            "sepal_length",
            "sepal_width",
            "petal_length",
            "petal_width",
            "class",
        ]
        with open(raw_path, 'r') as f_in, open(csv_path, 'w', newline='') as f_out:
            writer = csv.writer(f_out)
            writer.writerow(header)
            for line in f_in:
                line = line.strip()
                if not line:
                    continue
                parts = [p.strip() for p in line.split(',')]
                if len(parts) == 5:
                    writer.writerow(parts)
    else:
        print(f"[skip] {csv_path} already exists")
    print(f"[done] Iris downloaded to {iris_dir}")


def main():
    print(f"[info] root: {ROOT_DIR}")
    print(f"[info] data dir: {DATA_DIR}")
    errors = []
    for name, fn in (('MNIST', download_mnist), ('CIFAR-10', download_cifar10), ('Iris', download_iris)):
        try:
            fn()
        except Exception as e:
            errors.append((name, str(e)))
            print(f"[error] {name} download failed: {e}")
    print("[all done] datasets are ready in the data directory")
    if errors:
        print("[summary] some downloads failed:")
        for name, msg in errors:
            print(f" - {name}: {msg}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("Interrupted.")
        sys.exit(1)