import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.model_selection import StratifiedKFold

from ..anon_methods import GaussianAnonymizer, PPMAnonymizer
from ..data_loader.ciciot2023 import (
    SCENARIOS,
    class_names_for,
    download_splits,
    encode_split_labels,
    read_split,
)
from ..mia import AttackSamples, add_mia_arguments, evaluate_classifier, real_samples
from .models import MODELS, SEED, build_model
from .pipeline import _check_class_coverage, _predict, _preprocessor, save_metrics


METHODS = ("dp_gauss", "ppm_anon")


def _finite(features: np.ndarray) -> np.ndarray:
    return np.nan_to_num(features, nan=0.0, posinf=0.0, neginf=0.0)


def _run_fit(
    method: str,
    columns: tuple[str, ...],
    train_features: np.ndarray,
    train_labels: np.ndarray,
    evaluation: dict[str, np.ndarray],
    scenario: int,
    models: list[str],
    seed: int,
    mia: tuple[AttackSamples, Path] | None = None,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, float]], dict]:
    if method == "dp_gauss":
        anonymizer = GaussianAnonymizer(columns)
        anonymized = anonymizer.anonymize(train_features)
        privacy = {
            "privacy_alpha_fpr": anonymizer.alpha,
            "privacy_beta_fnr_target": anonymizer.beta,
            "gaussian_std": anonymizer.noise_std,
            "privacy_scope": (
                "one Gaussian release under fixed-size feature replacement with public labels; "
                "folds and scenarios are not composed, metrics are not DP-protected, "
                "and the RNG is not cryptographically secure"
            ),
        }
    elif method == "ppm_anon":
        anonymizer = PPMAnonymizer(seed=seed)
        anonymized = anonymizer.fit_transform(_finite(train_features))
        privacy = {"privacy_scope": "PPM provides no differential privacy guarantee"}
    else:
        raise ValueError(f"Unknown anonymization method: {method}")

    transformed = {}
    transform_seconds = {}
    for partition, features in evaluation.items():
        start = perf_counter()
        transformed[partition] = anonymizer.transform(_finite(features))
        transform_seconds[partition] = perf_counter() - start

    predictions: dict[str, dict[str, np.ndarray]] = {}
    seconds: dict[str, dict[str, float]] = {}
    for name in models:
        print(f"{method} | {scenario}_classes | {name} | classifier fit/eval", flush=True)
        prep = _preprocessor(name)
        train_inputs = prep.fit_transform(anonymized)
        classifier = build_model(name, scenario)
        classifier.fit(train_inputs, train_labels)
        del train_inputs
        if mia is not None:
            attack_samples, mia_results = mia
            evaluate_classifier(
                attack_samples, classifier,
                lambda features: prep.transform(anonymizer.transform(_finite(features))),
                mia_results, method, scenario, name, "reais", SEED,
            )
        predictions[name] = {}
        seconds[name] = {}
        for partition, features in transformed.items():
            predicted, elapsed = _predict(classifier, prep, features)
            predictions[name][partition] = predicted
            seconds[name][partition] = transform_seconds[partition] + elapsed
    return predictions, seconds, privacy


def train(
    splits: dict[str, Path],
    results: Path,
    scenarios: list[int],
    models: list[str],
    methods: list[str],
    mia_results: Path | None = None,
    mia_max_per_class: int = 500,
) -> None:
    train_split, columns = read_split(splits["train"])
    validation_split, _ = read_split(splits["validation"], columns)
    test_split, _ = read_split(splits["test"], columns)
    results.mkdir(parents=True, exist_ok=True)

    for scenario in scenarios:
        class_names = class_names_for(train_split.label_names, scenario)
        labels = {
            "train": encode_split_labels(train_split, class_names, scenario),
            "validation": encode_split_labels(validation_split, class_names, scenario),
            "test": encode_split_labels(test_split, class_names, scenario),
        }
        for partition, values in labels.items():
            _check_class_coverage(values, scenario, f"{partition} split")
        if np.bincount(labels["train"], minlength=scenario).min() < 5:
            raise ValueError("Every training class needs at least five rows for 5-fold CV.")

        attack_samples = None
        if mia_results is not None:
            attack_samples = real_samples(
                train_split, validation_split, test_split, labels, mia_max_per_class, SEED,
            )

        for method in methods:
            predictions = {name: np.empty_like(labels["train"]) for name in models}
            elapsed = {name: 0.0 for name in models}
            folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
            for fold, (train_indices, heldout_indices) in enumerate(
                folds.split(train_split.features, labels["train"]), 1
            ):
                print(f"{method} | {scenario}_classes | fold {fold}/5", flush=True)
                fold_predictions, fold_seconds, privacy = _run_fit(
                    method, columns,
                    train_split.features[train_indices], labels["train"][train_indices],
                    {"cv": train_split.features[heldout_indices]}, scenario, models, SEED + fold,
                )
                for name in models:
                    predictions[name][heldout_indices] = fold_predictions[name]["cv"]
                    elapsed[name] += fold_seconds[name]["cv"]

            for name in models:
                save_metrics(
                    results, scenario=scenario, class_names=class_names,
                    labels=labels["train"], predictions=predictions[name], model=name,
                    representation=method, partition="cv", inference_seconds=elapsed[name],
                    extra=privacy,
                )

            print(f"{method} | {scenario}_classes | final fit on training split", flush=True)
            final_predictions, final_seconds, privacy = _run_fit(
                method, columns, train_split.features, labels["train"],
                {"validation": validation_split.features, "test": test_split.features},
                scenario, models, SEED + 10_000,
                (attack_samples, mia_results)
                if attack_samples is not None and mia_results is not None else None,
            )
            for partition in ("validation", "test"):
                for name in models:
                    save_metrics(
                        results, scenario=scenario, class_names=class_names,
                        labels=labels[partition], predictions=final_predictions[name][partition],
                        model=name, representation=method, partition=partition,
                        inference_seconds=final_seconds[name][partition], extra=privacy,
                    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare DP-Gauss and PPM-anon on CICIoT2023.")
    parser.add_argument("--cenarios", type=int, nargs="+", choices=SCENARIOS, default=[2])
    parser.add_argument("--modelos", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--metodos", nargs="+", choices=METHODS, default=list(METHODS))
    add_mia_arguments(parser)
    args = parser.parse_args()
    results = Path("results") / "ciciot2023"
    train(
        download_splits(), results / "comparacao",
        args.cenarios, args.modelos, args.metodos,
        results / "mia" if args.mia else None, args.mia_max_por_classe,
    )


if __name__ == "__main__":
    main()
