import argparse
from pathlib import Path
from time import perf_counter
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from ..data_loader.ciciot2023 import (
    SCENARIOS,
    class_names_for,
    download_splits,
    encode_split_labels,
    read_split,
)
from ..mia import add_mia_arguments, evaluate_classifier, real_samples
from ..mia.attack import ProbabilityClassifier
from .models import MODELS, SEED, build_model


def save_rows(path: Path, rows: list[dict]) -> None:
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        if "representacao" not in old:
            old["representacao"] = "original"
        if "particao" not in old:
            old["particao"] = "cv"
        same = old["cenario"].eq(new.at[0, "cenario"])
        same &= old["modelo"].eq(new.at[0, "modelo"])
        same &= old["representacao"].eq(new.at[0, "representacao"])
        same &= old["particao"].eq(new.at[0, "particao"])
        new = pd.concat([old.loc[~same], new], ignore_index=True)
    temp = path.with_suffix(".tmp")
    new.to_csv(temp, index=False)
    temp.replace(path)


def save_metrics(
    results: Path,
    *,
    scenario: int,
    class_names: tuple[str, ...],
    labels: np.ndarray,
    predictions: np.ndarray,
    model: str,
    representation: str,
    partition: str,
    inference_seconds: float,
    extra: dict | None = None,
) -> None:
    precision, recall, f1, support = precision_recall_fscore_support(
        labels,
        predictions,
        labels=np.arange(len(class_names)),
        zero_division=0,
    )
    key = {
        "representacao": representation,
        "cenario": f"{scenario}_classes",
        "particao": partition,
        "modelo": model,
    }
    save_rows(
        results / "por_classe.csv",
        [
            {
                **key,
                "classe": class_names[index],
                "n_amostras": support[index],
                "precisao": precision[index],
                "recall": recall[index],
                "f1": f1[index],
            }
            for index in range(len(class_names))
        ],
    )
    summary = {
        **key,
        "n_amostras": len(labels),
        "acuracia": accuracy_score(labels, predictions),
        "acuracia_balanceada": balanced_accuracy_score(labels, predictions),
        "mcc": matthews_corrcoef(labels, predictions),
        "kappa_cohen": cohen_kappa_score(labels, predictions),
        "f1_macro": f1.mean(),
        "precisao_macro": precision.mean(),
        "recall_macro": recall.mean(),
        "inferencia_total_s": inference_seconds,
        "inferencia_ms_por_amostra": 1000 * inference_seconds / len(labels),
    }
    if extra:
        summary.update(extra)
    save_rows(results / "resumo.csv", [summary])


def _preprocessor(name: str):
    steps = [SimpleImputer(strategy="median", keep_empty_features=True)]
    if name in {"KNN", "LR", "MLP", "DNN"}:
        steps.append(StandardScaler())
    return make_pipeline(*steps)


def _predict(model, preprocessor, features: np.ndarray) -> tuple[np.ndarray, float]:
    predictions = np.empty(len(features), dtype=np.int64)
    elapsed = 0.0
    for start in range(0, len(features), 8192):
        stop = min(start + 8192, len(features))
        inputs = preprocessor.transform(features[start:stop])
        begin = perf_counter()
        predictions[start:stop] = model.predict(inputs)
        elapsed += perf_counter() - begin
    return predictions, elapsed


def _fit_predict_many(
    training_features: np.ndarray,
    training_labels: np.ndarray,
    evaluation_splits: dict[str, np.ndarray],
    name: str,
    classes: int,
    on_fitted: Callable[[ProbabilityClassifier, Pipeline], None] | None = None,
) -> dict[str, tuple[np.ndarray, float]]:
    preprocessor = _preprocessor(name)
    features = preprocessor.fit_transform(training_features)
    model = build_model(name, classes)
    model.fit(features, training_labels)
    del features
    evaluated = {
        split_name: _predict(model, preprocessor, split_features)
        for split_name, split_features in evaluation_splits.items()
    }
    if on_fitted is not None:
        on_fitted(model, preprocessor)
    del model
    return evaluated


def _evaluate_cross_validation(
    features: np.ndarray, labels: np.ndarray, name: str, classes: int
) -> tuple[np.ndarray, float]:
    predictions = np.empty_like(labels)
    elapsed = 0.0
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (train_indices, test_indices) in enumerate(folds.split(features, labels), 1):
        print(f"original | {classes}_classes | {name} | fold {fold}/5", flush=True)
        fold_evaluations = _fit_predict_many(
            features[train_indices],
            labels[train_indices],
            {"fold": features[test_indices]},
            name,
            classes,
        )
        fold_predictions, fold_elapsed = fold_evaluations["fold"]
        predictions[test_indices] = fold_predictions
        elapsed += fold_elapsed
    return predictions, elapsed


def _check_class_coverage(labels: np.ndarray, classes: int, split_name: str) -> None:
    counts = np.bincount(labels, minlength=classes)
    if len(counts) != classes or np.any(counts == 0):
        missing = [index for index, count in enumerate(counts) if count == 0]
        raise ValueError(f"{split_name} is missing classes {missing} in the {classes}-class scenario.")


def train(
    splits: dict[str, Path],
    results: Path,
    scenarios: list[int],
    models: list[str],
    mia_results: Path | None = None,
    mia_max_per_class: int = 500,
) -> None:
    train_split, feature_columns = read_split(splits["train"])
    validation_split, _ = read_split(splits["validation"], feature_columns)
    test_split, _ = read_split(splits["test"], feature_columns)
    results.mkdir(parents=True, exist_ok=True)

    for scenario in scenarios:
        class_names = class_names_for(train_split.label_names, scenario)
        train_labels = encode_split_labels(train_split, class_names, scenario)
        validation_labels = encode_split_labels(validation_split, class_names, scenario)
        test_labels = encode_split_labels(test_split, class_names, scenario)
        _check_class_coverage(train_labels, scenario, "Training split")
        _check_class_coverage(validation_labels, scenario, "Validation split")
        _check_class_coverage(test_labels, scenario, "Test split")
        if np.bincount(train_labels, minlength=scenario).min() < 5:
            raise ValueError(f"Every training class needs at least five rows for 5-fold CV.")

        attack_samples = None
        if mia_results is not None:
            attack_samples = real_samples(
                train_split, validation_split, test_split,
                {"train": train_labels, "validation": validation_labels, "test": test_labels},
                mia_max_per_class, SEED,
            )

        for name in models:
            cv_predictions, cv_elapsed = _evaluate_cross_validation(
                train_split.features, train_labels, name, scenario
            )
            save_metrics(
                results,
                scenario=scenario,
                class_names=class_names,
                labels=train_labels,
                predictions=cv_predictions,
                model=name,
                representation="original",
                partition="cv",
                inference_seconds=cv_elapsed,
            )

            print(f"original | {scenario}_classes | {name} | final fit on train split", flush=True)
            on_fitted = None
            if attack_samples is not None and mia_results is not None:
                def evaluate_fitted(classifier: ProbabilityClassifier, preprocessor: Pipeline) -> None:
                    evaluate_classifier(
                        attack_samples, classifier, preprocessor.transform, mia_results,
                        "original", scenario, name, "reais", SEED,
                    )

                on_fitted = evaluate_fitted
            final_evaluations = _fit_predict_many(
                train_split.features,
                train_labels,
                {
                    "validation": validation_split.features,
                    "test": test_split.features,
                },
                name,
                scenario,
                on_fitted,
            )
            validation_predictions, validation_elapsed = final_evaluations["validation"]
            save_metrics(
                results,
                scenario=scenario,
                class_names=class_names,
                labels=validation_labels,
                predictions=validation_predictions,
                model=name,
                representation="original",
                partition="validation",
                inference_seconds=validation_elapsed,
            )
            test_predictions, test_elapsed = final_evaluations["test"]
            save_metrics(
                results,
                scenario=scenario,
                class_names=class_names,
                labels=test_labels,
                predictions=test_predictions,
                model=name,
                representation="original",
                partition="test",
                inference_seconds=test_elapsed,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="CICIoT2023: stratified five-fold evaluation")
    parser.add_argument("--cenarios", type=int, nargs="+", choices=SCENARIOS, default=[2, 8, 34])
    parser.add_argument("--modelos", nargs="+", choices=MODELS, default=list(MODELS))
    add_mia_arguments(parser)
    args = parser.parse_args()
    results = Path("results") / "ciciot2023"
    train(
        download_splits(), results, args.cenarios, args.modelos,
        results / "mia" if args.mia else None, args.mia_max_por_classe,
    )


if __name__ == "__main__":
    main()
