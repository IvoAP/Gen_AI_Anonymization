from dataclasses import dataclass
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd


DATASET = "himadri07/ciciot2023"
LABEL_COLUMN = "label"
SCENARIOS = (2, 8, 34)
SPLIT_FILES = {
    "train": Path("CICIOT23/train/train.csv"),
    "validation": Path("CICIOT23/validation/validation.csv"),
    "test": Path("CICIOT23/test/test.csv"),
}
WEB_ATTACKS = {
    "Backdoor_Malware",
    "BrowserHijacking",
    "CommandInjection",
    "SqlInjection",
    "Uploading_Attack",
    "XSS",
}


@dataclass(frozen=True)
class SplitData:
    features: np.ndarray
    label_codes: np.ndarray
    label_names: tuple[str, ...]


def download_splits() -> dict[str, Path]:
    root = Path(kagglehub.dataset_download(DATASET))
    splits = {name: root / relative_path for name, relative_path in SPLIT_FILES.items()}
    missing = [str(path) for path in splits.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"CICIoT2023 split CSV files were not found: {missing}")
    return splits


def read_split(path: Path, expected_features: tuple[str, ...] | None = None) -> tuple[SplitData, tuple[str, ...]]:
    columns = tuple(pd.read_csv(path, nrows=0).columns)
    if LABEL_COLUMN not in columns:
        raise ValueError(f"Expected label column {LABEL_COLUMN!r} in {path}")
    feature_columns = tuple(column for column in columns if column != LABEL_COLUMN)
    if expected_features is not None and feature_columns != expected_features:
        raise ValueError(f"Feature columns in {path} do not match the training split.")

    frame = pd.read_csv(
        path,
        dtype={**dict.fromkeys(feature_columns, np.float32), LABEL_COLUMN: "category"},
    )
    labels = frame[LABEL_COLUMN]
    if labels.isna().any():
        raise ValueError(f"Missing labels found in {path}")
    label_names = tuple(labels.cat.categories.astype(str))
    label_codes = labels.cat.codes.to_numpy(dtype=np.int16, copy=True)
    features = frame.loc[:, feature_columns].to_numpy(dtype=np.float32, copy=True)
    features[~np.isfinite(features)] = np.nan
    if len(features) == 0:
        raise ValueError(f"No records found in {path}")
    return SplitData(features, label_codes, label_names), feature_columns


def _scenario_label(label: str, scenario: int) -> str:
    if scenario == 2:
        return "Benign" if label == "BenignTraffic" else "Attack"
    if scenario == 8:
        if label == "BenignTraffic":
            return "Benign"
        if label.startswith("DDoS-"):
            return "DDoS"
        if label.startswith("DoS-"):
            return "DoS"
        if label.startswith("Mirai-"):
            return "Mirai"
        if label.startswith("Recon-") or label == "VulnerabilityScan":
            return "Recon"
        if label == "DictionaryBruteForce":
            return "Brute Force"
        if label in {"DNS_Spoofing", "MITM-ArpSpoofing"}:
            return "Spoofing"
        if label in WEB_ATTACKS:
            return "Web-based"
        raise ValueError(f"Unknown CICIoT2023 attack label: {label}")
    if scenario == 34:
        return label
    raise ValueError(f"Expected 2, 8 or 34 classes, got {scenario}")


def class_names_for(label_names: tuple[str, ...], scenario: int) -> tuple[str, ...]:
    if scenario == 2:
        expected = {"BenignTraffic"}
        if not expected.issubset(label_names):
            raise ValueError("The training split must contain BenignTraffic for the binary scenario.")
        return ("Benign", "Attack")
    if scenario == 8:
        names = {
            "Benign", "Brute Force", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web-based"
        }
        mapped = {_scenario_label(label, scenario) for label in label_names}
        if mapped != names:
            raise ValueError(f"Expected all eight CICIoT2023 families; found {sorted(mapped)}")
        return ("Benign", "Brute Force", "DDoS", "DoS", "Mirai", "Recon", "Spoofing", "Web-based")
    if scenario == 34:
        if len(label_names) != 34:
            raise ValueError(f"Expected 34 source labels; found {len(label_names)}")
        return tuple(sorted(label_names))
    raise ValueError(f"Expected 2, 8 or 34 classes, got {scenario}")


def encode_split_labels(
    split: SplitData, class_names: tuple[str, ...], scenario: int
) -> np.ndarray:
    class_to_code = {name: index for index, name in enumerate(class_names)}
    lookup = np.empty(len(split.label_names), dtype=np.int64)
    for source_code, name in enumerate(split.label_names):
        mapped = _scenario_label(name, scenario)
        if mapped not in class_to_code:
            raise ValueError(f"Unexpected label {name!r} in a CICIoT2023 split.")
        lookup[source_code] = class_to_code[mapped]
    return lookup[split.label_codes]
