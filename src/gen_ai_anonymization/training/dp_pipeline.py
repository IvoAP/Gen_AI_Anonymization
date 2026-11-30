import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.model_selection import StratifiedKFold

from ..data_loader.ciciot2023 import (
    SCENARIOS,
    class_names_for,
    download_splits,
    encode_split_labels,
    read_split,
)
from ..model import (
    ModelConfig,
    TrainingConfig,
    encode_features,
    generate_latents,
    train_generator,
)
from ..mia import add_mia_arguments, evaluate_classifier, evaluate_encoder, real_samples, synthetic_samples
from .features import encode_public_features
from .models import MODELS, SEED, build_model
from .pipeline import _check_class_coverage, save_metrics


def _predict(classifier, features: np.ndarray) -> tuple[np.ndarray, float]:
    predictions = np.empty(len(features), dtype=np.int64)
    elapsed = 0.0
    for start in range(0, len(features), 8192):
        stop = min(start + 8192, len(features))
        begin = perf_counter()
        predictions[start:stop] = classifier.predict(features[start:stop])
        elapsed += perf_counter() - begin
    return predictions, elapsed


def _privacy_metrics(folds: list[dict], training_config: TrainingConfig) -> dict:
    return {
        "privacy_alpha_fpr": training_config.alpha,
        "privacy_beta_fnr_target": training_config.beta,
        "privacy_beta_fnr_min": min(fold["privacy_beta_fnr_bound"] for fold in folds),
        "noise_multiplier_mean": np.mean([fold["noise_multiplier"] for fold in folds]),
        "secure_rng": training_config.secure_rng,
        "privacy_scope": (
            "per-training-run f-DP bound only; five-fold runs and the final run are not composed, "
            "and evaluation metrics are not DP-protected"
        ),
    }


def _save_scenario_metrics(
    results: Path,
    *,
    scenario: int,
    class_names: tuple[str, ...],
    labels: np.ndarray,
    predictions: dict[str, np.ndarray],
    inference_seconds: dict[str, float],
    partition: str,
    models: list[str],
    privacy: dict,
) -> None:
    for name in models:
        save_metrics(
            results,
            scenario=scenario,
            class_names=class_names,
            labels=labels,
            predictions=predictions[name],
            model=name,
            representation="dp_tal",
            partition=partition,
            inference_seconds=inference_seconds[name],
            extra=privacy,
        )


def train(
    splits: dict[str, Path],
    results: Path,
    scenarios: list[int],
    models: list[str],
    model_config: ModelConfig,
    training_config: TrainingConfig,
    mia_results: Path | None = None,
    mia_max_per_class: int = 500,
) -> None:
    if mia_results is not None and any(
        training_config.synthetic_samples < 2 * scenario for scenario in scenarios
    ):
        raise ValueError("Synthetic MIA requires at least two synthetic samples per class.")
    train_split, feature_columns = read_split(splits["train"])
    validation_split, _ = read_split(splits["validation"], feature_columns)
    test_split, _ = read_split(splits["test"], feature_columns)
    encode_public_features(train_split.features)
    encode_public_features(validation_split.features)
    encode_public_features(test_split.features)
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
            raise ValueError("Every training class needs at least five rows for 5-fold CV.")

        attack_samples = None
        if mia_results is not None:
            attack_samples = real_samples(
                train_split, validation_split, test_split,
                {"train": train_labels, "validation": validation_labels, "test": test_labels},
                mia_max_per_class, SEED,
            )

        cv_predictions = {name: np.empty_like(train_labels) for name in models}
        cv_inference_seconds = {name: 0.0 for name in models}
        cv_privacy = []
        folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        for fold, (train_indices, validation_indices) in enumerate(
            folds.split(train_split.features, train_labels), 1
        ):
            print(f"DP-TAL | {scenario}_classes | fold {fold}/5", flush=True)
            generator, privacy = train_generator(
                train_split.features[train_indices],
                train_labels[train_indices],
                scenario,
                model_config,
                training_config,
            )
            cv_privacy.append(privacy)
            synthetic, synthetic_labels, generation_seconds = generate_latents(
                generator,
                training_config.synthetic_samples,
                scenario,
                training_config.seed + fold,
            )
            start = perf_counter()
            fold_latents = encode_features(generator, train_split.features[validation_indices])
            encoding_seconds = perf_counter() - start

            for name in models:
                print(f"DP-TAL | fold {fold}/5 | {name} | classifier fit/eval", flush=True)
                classifier = build_model(name, scenario)
                classifier.fit(synthetic, synthetic_labels)
                fold_predictions, prediction_seconds = _predict(classifier, fold_latents)
                cv_predictions[name][validation_indices] = fold_predictions
                cv_inference_seconds[name] += encoding_seconds + prediction_seconds
                del classifier
            print(
                f"DP-TAL | fold {fold}/5 | synthetic generation {generation_seconds:.3f}s | "
                f"noise multiplier {privacy['noise_multiplier']:.4f}",
                flush=True,
            )
            del generator, synthetic, synthetic_labels, fold_latents

        _save_scenario_metrics(
            results,
            scenario=scenario,
            class_names=class_names,
            labels=train_labels,
            predictions=cv_predictions,
            inference_seconds=cv_inference_seconds,
            partition="cv",
            models=models,
            privacy=_privacy_metrics(cv_privacy, training_config),
        )

        print(f"DP-TAL | {scenario}_classes | final generator fit on train split", flush=True)
        generator, final_privacy = train_generator(
            train_split.features,
            train_labels,
            scenario,
            model_config,
            training_config,
        )
        final_privacy_metrics = _privacy_metrics([final_privacy], training_config)
        synthetic, synthetic_labels, generation_seconds = generate_latents(
            generator,
            training_config.synthetic_samples,
            scenario,
            training_config.seed + 10_000,
        )
        synthetic_attack_samples = None
        if attack_samples is not None and mia_results is not None:
            print(f"MIA | dp_tal | {scenario}_classes | frozen encoder", flush=True)
            evaluate_encoder(
                attack_samples, lambda features: encode_features(generator, features),
                mia_results, scenario, SEED,
            )
            synthetic_nonmembers, synthetic_nonmember_labels, _ = generate_latents(
                generator, len(synthetic), scenario, training_config.seed + 20_000,
            )
            synthetic_attack_samples = synthetic_samples(
                synthetic, synthetic_labels, synthetic_nonmembers, synthetic_nonmember_labels,
                scenario, mia_max_per_class, SEED,
            )
            del synthetic_nonmembers, synthetic_nonmember_labels
        start = perf_counter()
        validation_latents = encode_features(generator, validation_split.features)
        validation_encoding_seconds = perf_counter() - start
        start = perf_counter()
        test_latents = encode_features(generator, test_split.features)
        test_encoding_seconds = perf_counter() - start

        validation_predictions = {}
        validation_inference_seconds = {}
        test_predictions = {}
        test_inference_seconds = {}
        for name in models:
            print(f"DP-TAL | {scenario}_classes | {name} | final fit/evaluation", flush=True)
            classifier = build_model(name, scenario)
            classifier.fit(synthetic, synthetic_labels)
            if attack_samples is not None and synthetic_attack_samples is not None and mia_results is not None:
                evaluate_classifier(
                    attack_samples, classifier,
                    lambda features: encode_features(generator, features),
                    mia_results, "dp_tal", scenario, name, "reais", SEED,
                )
                evaluate_classifier(
                    synthetic_attack_samples, classifier, lambda features: features,
                    mia_results, "dp_tal", scenario, name, "sinteticos", SEED,
                )
            validation_predictions[name], validation_prediction_seconds = _predict(
                classifier, validation_latents
            )
            test_predictions[name], test_prediction_seconds = _predict(classifier, test_latents)
            validation_inference_seconds[name] = (
                validation_encoding_seconds + validation_prediction_seconds
            )
            test_inference_seconds[name] = test_encoding_seconds + test_prediction_seconds
            del classifier

        _save_scenario_metrics(
            results,
            scenario=scenario,
            class_names=class_names,
            labels=validation_labels,
            predictions=validation_predictions,
            inference_seconds=validation_inference_seconds,
            partition="validation",
            models=models,
            privacy=final_privacy_metrics,
        )
        _save_scenario_metrics(
            results,
            scenario=scenario,
            class_names=class_names,
            labels=test_labels,
            predictions=test_predictions,
            inference_seconds=test_inference_seconds,
            partition="test",
            models=models,
            privacy=final_privacy_metrics,
        )
        print(f"DP-TAL | {scenario}_classes | final synthetic generation {generation_seconds:.3f}s")
        del generator, synthetic, synthetic_labels, validation_latents, test_latents


def add_training_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--cenarios", type=int, nargs="+", choices=SCENARIOS, default=[2])
    parser.add_argument("--modelos", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--amostras-sinteticas", type=int, default=100_000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--beta", type=float, default=0.50)
    parser.add_argument("--secure-rng", action="store_true")
    add_mia_arguments(parser)


def training_config_from_args(args: argparse.Namespace) -> TrainingConfig:
    return TrainingConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        alpha=args.alpha,
        beta=args.beta,
        synthetic_samples=args.amostras_sinteticas,
        secure_rng=args.secure_rng,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate DP-TAL on CICIoT2023.")
    add_training_arguments(parser)
    args = parser.parse_args()
    results = Path("results") / "ciciot2023"
    train(
        download_splits(),
        results / "dp_tal",
        args.cenarios,
        args.modelos,
        ModelConfig(),
        training_config_from_args(args),
        results / "mia" if args.mia else None,
        args.mia_max_por_classe,
    )


if __name__ == "__main__":
    main()
