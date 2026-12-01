"""Fetch and read the exact public dataset editions used by the benchmark."""

from pathlib import Path
from urllib.request import urlopen

import numpy as np


UCI = "https://archive.ics.uci.edu/ml/machine-learning-databases/"
SOURCES = {
    "diabetes": (("dataset_37.arff", "https://data.openml.org/datasets/0000/0037/dataset_37.arff"),),
    "forest": (("covtype.data.gz", UCI + "covtype/covtype.data.gz"),),
    "satellite": (
        ("sat.trn", UCI + "statlog/satimage/sat.trn"),
        ("sat.tst", UCI + "statlog/satimage/sat.tst"),
    ),
    "arrhythmia": (("arrhythmia.data", UCI + "arrhythmia/arrhythmia.data"),),
}
PCA_COMPONENTS = {"diabetes": 8, "forest": 6, "satellite": 12, "arrhythmia": 157}
SHAPES = {"diabetes": (768, 9), "forest": (581012, 55),
          "satellite": (6435, 37), "arrhythmia": (452, 280)}


def fetch_files(dataset, directory, download):
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, url in SOURCES[dataset]:
        path = directory / name
        if not path.is_file():
            if not download:
                raise FileNotFoundError(f"{path} is missing. Use --download or place the source file there.")
            with urlopen(url, timeout=60) as response:
                content = response.read()
            temporary = path.with_suffix(path.suffix + ".part")
            temporary.write_bytes(content)
            temporary.replace(path)
        paths.append(path)
    return paths


def load_dataset(dataset, paths):
    official_train_rows = None
    if dataset == "diabetes":
        lines = paths[0].read_text(encoding="utf-8").splitlines()
        data_start = next(i for i, line in enumerate(lines) if line.strip().lower() == "@data")
        records = [line.split(",") for line in lines[data_start + 1:]
                   if line.strip() and not line.lstrip().startswith("%")]
        features = np.asarray([row[:-1] for row in records], dtype=float)
        labels = np.asarray([row[-1].strip() for row in records])
    else:
        if dataset == "satellite":
            training, testing = (np.loadtxt(path) for path in paths)
            official_train_rows = len(training)
            data = np.vstack((training, testing))
        elif dataset == "arrhythmia":
            data = np.genfromtxt(paths[0], delimiter=",", missing_values="?", filling_values=np.nan)
        else:
            data = np.loadtxt(paths[0], delimiter=",")
        features, labels = data[:, :-1], data[:, -1].astype(int).astype(str)
    if (len(features), features.shape[1] + 1) != SHAPES[dataset]:
        raise ValueError(f"Unexpected shape for {dataset}: {features.shape} features.")
    return features, labels, official_train_rows


def live_forest(path):
    """Read compact integer observations and decode the two indicator groups."""
    data = np.loadtxt(path, delimiter=",", dtype=np.int16)
    if data.shape != SHAPES["forest"]:
        raise ValueError("Unexpected Forest Cover shape.")
    x = np.empty((len(data), 12), dtype=np.int16)
    x[:, :10] = data[:, :10]
    for column, group in enumerate((data[:, 10:14], data[:, 14:54]), start=10):
        if not np.all(group.sum(axis=1) == 1):
            raise ValueError("Invalid wilderness or soil indicators.")
        x[:, column] = group.argmax(axis=1) + 1
    return x, data[:, -1].copy(), None


if __name__ == "__main__":
    for name in SOURCES:
        fetch_files(name, Path("benchmark-data"), True)
