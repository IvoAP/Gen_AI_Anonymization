"""Supervised membership inference on the final classifier or frozen encoder.

Real-member attack training uses validation nonmembers; attack evaluation uses
test nonmembers and different training members. Sampling matches source labels.
Synthetic nonmembers are independently generated from the same DP-TAL model.
FPR thresholds are fitted only on attack training data; these empirical attacks
and their metrics do not establish or themselves provide differential privacy.
"""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ..data_loader.ciciot2023 import SplitData


class ProbabilityClassifier(Protocol):
    classes_: np.ndarray

    def predict_proba(self, features: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class AttackBatch:
    features: np.ndarray
    labels: np.ndarray


@dataclass(frozen=True)
class AttackSamples:
    train_members: AttackBatch
    train_nonmembers: AttackBatch
    test_members: AttackBatch
    test_nonmembers: AttackBatch


def add_mia_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--mia",
        action="store_true",
        help="Run membership inference attacks on the final trained models",
    )
    parser.add_argument(
        "--mia-max-por-classe",
        type=int,
        default=500,
        help=(
            "Maximum records per class, membership group and attack partition "
            "(source class for real data; scenario class for synthetic data)"
        ),
    )


def _validate_limit(max_per_class: int) -> None:
    if max_per_class < 1:
        raise ValueError("The MIA per-class sample limit must be positive.")


def _batch(features: np.ndarray, labels: np.ndarray, indices: list[int]) -> AttackBatch:
    return AttackBatch(features[indices], labels[indices])


def real_samples(
    train: SplitData,
    validation: SplitData,
    test: SplitData,
    labels: dict[str, np.ndarray],
    max_per_class: int,
    seed: int,
) -> AttackSamples:
    _validate_limit(max_per_class)
    splits = {"train": train, "validation": validation, "test": test}
    for name, split in splits.items():
        if len(labels[name]) != len(split.features):
            raise ValueError(f"MIA labels and features are not aligned in {name}.")
        if set(split.label_names) != set(train.label_names):
            raise ValueError(f"MIA requires the same source classes in {name} and train.")

    rng = np.random.default_rng(seed)
    selected: dict[str, list[int]] = {
        "train_members": [],
        "train_nonmembers": [],
        "test_members": [],
        "test_nonmembers": [],
    }
    codes = {
        name: {label: code for code, label in enumerate(split.label_names)}
        for name, split in splits.items()
    }
    for label in sorted(train.label_names):
        indices = {
            name: np.flatnonzero(split.label_codes == codes[name][label])
            for name, split in splits.items()
        }
        count = min(
            max_per_class,
            len(indices["train"]) // 2,
            len(indices["validation"]),
            len(indices["test"]),
        )
        if count < 1:
            raise ValueError(
                f"MIA requires at least two training and one validation and test "
                f"records for source class {label!r}."
            )
        members = rng.choice(indices["train"], size=2 * count, replace=False)
        selected["train_members"].extend(members[:count])
        selected["test_members"].extend(members[count:])
        selected["train_nonmembers"].extend(
            rng.choice(indices["validation"], size=count, replace=False)
        )
        selected["test_nonmembers"].extend(
            rng.choice(indices["test"], size=count, replace=False)
        )
    return AttackSamples(
        _batch(train.features, labels["train"], selected["train_members"]),
        _batch(validation.features, labels["validation"], selected["train_nonmembers"]),
        _batch(train.features, labels["train"], selected["test_members"]),
        _batch(test.features, labels["test"], selected["test_nonmembers"]),
    )


def synthetic_samples(
    members: np.ndarray,
    member_labels: np.ndarray,
    nonmembers: np.ndarray,
    nonmember_labels: np.ndarray,
    classes: int,
    max_per_class: int,
    seed: int,
) -> AttackSamples:
    _validate_limit(max_per_class)
    if len(members) != len(member_labels) or len(nonmembers) != len(nonmember_labels):
        raise ValueError("Synthetic features and labels must be aligned for MIA.")
    rng = np.random.default_rng(seed)
    selected: dict[str, list[int]] = {
        "train_members": [],
        "train_nonmembers": [],
        "test_members": [],
        "test_nonmembers": [],
    }
    for label in range(classes):
        member_indices = np.flatnonzero(member_labels == label)
        nonmember_indices = np.flatnonzero(nonmember_labels == label)
        count = min(max_per_class, len(member_indices) // 2, len(nonmember_indices) // 2)
        if count < 1:
            raise ValueError(
                f"Synthetic MIA requires at least two member and two nonmember "
                f"records for class {label}."
            )
        chosen_members = rng.choice(member_indices, size=2 * count, replace=False)
        chosen_nonmembers = rng.choice(nonmember_indices, size=2 * count, replace=False)
        selected["train_members"].extend(chosen_members[:count])
        selected["test_members"].extend(chosen_members[count:])
        selected["train_nonmembers"].extend(chosen_nonmembers[:count])
        selected["test_nonmembers"].extend(chosen_nonmembers[count:])
    return AttackSamples(
        _batch(members, member_labels, selected["train_members"]),
        _batch(nonmembers, nonmember_labels, selected["train_nonmembers"]),
        _batch(members, member_labels, selected["test_members"]),
        _batch(nonmembers, nonmember_labels, selected["test_nonmembers"]),
    )


def _observations(
    samples: AttackSamples, observe: Callable[[AttackBatch], np.ndarray]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    batches = (
        samples.train_members,
        samples.train_nonmembers,
        samples.test_members,
        samples.test_nonmembers,
    )
    observed = [observe(batch) for batch in batches]
    if any(values.ndim != 2 or len(values) != len(batch.labels)
           or not np.isfinite(values).all() for values, batch in zip(observed, batches)):
        raise ValueError("MIA observations must be finite matrices aligned with their labels.")
    train_x = np.concatenate(observed[:2])
    test_x = np.concatenate(observed[2:])
    train_y = np.concatenate((np.ones(len(observed[0])), np.zeros(len(observed[1]))))
    test_y = np.concatenate((np.ones(len(observed[2])), np.zeros(len(observed[3]))))
    return train_x, train_y, test_x, test_y


def _evaluate(
    samples: AttackSamples,
    observe: Callable[[AttackBatch], np.ndarray],
    results: Path,
    representation: str,
    scenario: int,
    target: str,
    domain: str,
    seed: int,
) -> None:
    train_x, train_y, test_x, test_y = _observations(samples, observe)
    attacker = make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=500, random_state=seed)
    )
    attacker.fit(train_x, train_y)
    train_scores = attacker.predict_proba(train_x)[:, 1]
    test_scores = attacker.predict_proba(test_x)[:, 1]
    alpha = 0.05
    negative_scores = np.sort(train_scores[train_y == 0])
    allowed_false_positives = int(np.floor(alpha * len(negative_scores)))
    threshold = np.nextafter(negative_scores[-allowed_false_positives - 1], np.inf)
    train_predictions = train_scores >= threshold
    predictions = test_scores >= threshold
    members = test_y == 1
    nonmembers = ~members
    fpr = float(predictions[nonmembers].mean())
    tpr = float(predictions[members].mean())

    from ..training.pipeline import save_rows

    results.mkdir(parents=True, exist_ok=True)
    save_rows(results / "resumo.csv", [{
        "representacao": representation,
        "cenario": f"{scenario}_classes",
        "modelo": target,
        "particao": domain,
        "tipo_alvo": "encoder" if target == "encoder" else "classificador",
        "ataque": "regressao_logistica",
        "n_treino_membros": int(train_y.sum()),
        "n_treino_nao_membros": int((1 - train_y).sum()),
        "n_teste_membros": int(test_y.sum()),
        "n_teste_nao_membros": int((1 - test_y).sum()),
        "auc_roc": roc_auc_score(test_y, test_scores),
        "acuracia": accuracy_score(test_y, predictions),
        "precisao": precision_score(test_y, predictions, zero_division=0),
        "fpr_alvo": alpha,
        "limiar": threshold,
        "fpr_treino": float(train_predictions[train_y == 0].mean()),
        "fpr_teste": fpr,
        "tpr_teste": tpr,
        "fnr_teste": 1.0 - tpr,
        "vantagem_teste": tpr - fpr,
        "seed_ataque": seed,
    }])
    print(
        f"MIA | {representation} | {scenario}_classes | {target} | {domain} | "
        f"AUC {roc_auc_score(test_y, test_scores):.4f} | FPR {fpr:.4f} | FNR {1-tpr:.4f}",
        flush=True,
    )


def evaluate_classifier(
    samples: AttackSamples,
    classifier: ProbabilityClassifier,
    transform: Callable[[np.ndarray], np.ndarray],
    results: Path,
    representation: str,
    scenario: int,
    model: str,
    domain: str,
    seed: int,
) -> None:
    if not np.array_equal(classifier.classes_, np.arange(scenario)):
        raise ValueError("Classifier probability columns must cover the scenario classes in order.")

    def observe(batch: AttackBatch) -> np.ndarray:
        chunks = []
        for start in range(0, len(batch.labels), 8192):
            stop = min(start + 8192, len(batch.labels))
            probabilities = classifier.predict_proba(transform(batch.features[start:stop]))
            if (
                probabilities.shape != (stop - start, scenario)
                or not np.isfinite(probabilities).all()
                or np.any(probabilities < 0)
                or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)
            ):
                raise ValueError(f"Invalid probability output from classifier {model}.")
            labels = batch.labels[start:stop]
            true_prob = probabilities[np.arange(len(labels)), labels]
            log_prob = np.log(np.clip(probabilities, 1e-12, 1.0))
            entropy = -(probabilities * log_prob).sum(axis=1)
            correct = probabilities.argmax(axis=1) == labels
            chunks.append(np.column_stack((
                np.sort(probabilities, axis=1)[:, ::-1],
                true_prob,
                -np.log(np.clip(true_prob, 1e-12, 1.0)),
                entropy,
                correct,
            )))
        return np.concatenate(chunks)

    _evaluate(samples, observe, results, representation, scenario, model, domain, seed)


def evaluate_encoder(
    samples: AttackSamples,
    encode: Callable[[np.ndarray], np.ndarray],
    results: Path,
    scenario: int,
    seed: int,
) -> None:
    _evaluate(
        samples, lambda batch: encode(batch.features), results,
        "dp_tal", scenario, "encoder", "reais", seed,
    )
