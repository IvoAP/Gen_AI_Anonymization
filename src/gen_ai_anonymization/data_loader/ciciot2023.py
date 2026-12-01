from dataclasses import dataclass
from pathlib import Path

import kagglehub
import numpy as np
import pandas as pd


DATASET = "madhavmalhotra/unb-cic-iot-dataset"
LABEL_COLUMN = "label"
SCENARIOS = (2, 8, 34)
PART_FILES = tuple(
    "wataiData/csv/CICIoT2023/"
    f"part-{part:05d}-363d1ba3-8ab5-4f96-bc25-4d5862db7cb9-c000.csv"
    for part in range(8)
)
SPLIT_SEED = 42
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


@dataclass(frozen=True)
class DatasetSplits:
    train: SplitData
    validation: SplitData
    test: SplitData
    feature_columns: tuple[str, ...]


def read_split(path: Path, expected_features: tuple[str, ...] | None = None) -> tuple[SplitData, tuple[str, ...]]:
    columns = tuple(pd.read_csv(path, nrows=0).columns)
    if LABEL_COLUMN not in columns:
        raise ValueError(f"Expected label column {LABEL_COLUMN!r} in {path}")
    feature_columns = tuple(column for column in columns if column != LABEL_COLUMN)
    if expected_features is not None and feature_columns != expected_features:
        raise ValueError(f"Feature columns in {path} do not match the first source file.")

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


def download_splits() -> DatasetSplits:
    parts = []
    feature_columns = None
    for filename in PART_FILES:
        path = Path(kagglehub.dataset_download(DATASET, path=filename))
        part, feature_columns = read_split(path, feature_columns)
        parts.append(part)

    if feature_columns is None:
        raise ValueError("No CICIoT2023 source files were configured.")
    label_names = tuple(sorted({name for part in parts for name in part.label_names}))
    label_to_code = {name: code for code, name in enumerate(label_names)}
    label_codes = np.concatenate([
        np.array([label_to_code[name] for name in part.label_names], dtype=np.int16)[part.label_codes]
        for part in parts
    ])
    features = np.concatenate([part.features for part in parts])
    del parts, part

    rng = np.random.default_rng(SPLIT_SEED)
    indices: dict[str, list[np.ndarray]] = {"train": [], "validation": [], "test": []}
    for code, name in enumerate(label_names):
        shuffled = rng.permutation(np.flatnonzero(label_codes == code))
        validation_count = max(1, round(len(shuffled) * 0.15))
        test_count = max(1, round(len(shuffled) * 0.15))
        if len(shuffled) - validation_count - test_count < 5:
            raise ValueError(
                f"Source class {name!r} has too few records to populate validation, "
                "test and five training folds."
            )
        indices["validation"].append(shuffled[:validation_count])
        indices["test"].append(shuffled[validation_count:validation_count + test_count])
        indices["train"].append(shuffled[validation_count + test_count:])

    splits = {}
    for name, class_indices in indices.items():
        selected = rng.permutation(np.concatenate(class_indices))
        splits[name] = SplitData(features[selected], label_codes[selected], label_names)
    return DatasetSplits(splits["train"], splits["validation"], splits["test"], feature_columns)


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
