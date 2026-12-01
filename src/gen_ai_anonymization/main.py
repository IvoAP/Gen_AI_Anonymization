import argparse
from pathlib import Path
import sys

import pandas as pd

from .data_loader.ciciot2023 import DatasetSplits, LABEL_COLUMN, download_splits


def _inspect_splits(splits: DatasetSplits) -> None:
    for name in ("train", "validation", "test"):
        split = getattr(splits, name)
        print(f"\n[{name}]")
        preview = pd.DataFrame(split.features[:10], columns=splits.feature_columns)
        preview[LABEL_COLUMN] = [split.label_names[code] for code in split.label_codes[:10]]
        print(preview.to_string(index=False, max_cols=12))
        counts = pd.Series(split.label_codes).value_counts()
        if len(counts) != 34:
            raise ValueError(f"{name} split should contain 34 source labels; found {len(counts)}.")
        print(f"{len(split.features):,} rows; {len(counts)} source labels")
        for label, count in sorted((split.label_names[code], count) for code, count in counts.items()):
            print(f"  {label}: {count:,}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect CICIoT2023 or run its training experiments.",
        allow_abbrev=False,
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--comparar", action="store_true", help="Compare original features and DP-TAL")
    mode.add_argument("--todos", action="store_true", help="Run all methods with MIA")
    if "--todos" in sys.argv[1:]:
        from .training import anon_pipeline, dp_pipeline, pipeline

        dp_pipeline.add_training_arguments(parser)
        parser.add_argument(
            "--metodos", nargs="+",
            choices=("original", "dp_tal", *anon_pipeline.METHODS),
            default=["original", "dp_tal", *anon_pipeline.METHODS],
        )
        parser.add_argument("--sem-mia", dest="mia", action="store_false", help="Skip MIA")
        parser.set_defaults(cenarios=[2, 8, 34], mia=True)
        args = parser.parse_args()
        splits = download_splits()
        results = Path("results") / "ciciot2023" / "experimentos"
        for method in dict.fromkeys(args.metodos):
            method_results = results / method
            mia_results = method_results / "mia" if args.mia else None
            print(f"\nExperimento: {method} | resultados: {method_results}", flush=True)
            if method == "original":
                pipeline.train(
                    splits, method_results, args.cenarios, args.modelos,
                    mia_results, args.mia_max_por_classe,
                )
            elif method == "dp_tal":
                dp_pipeline.train(
                    splits, method_results, args.cenarios, args.modelos,
                    dp_pipeline.ModelConfig(), dp_pipeline.training_config_from_args(args),
                    mia_results, args.mia_max_por_classe,
                )
            else:
                anon_pipeline.train(
                    splits, method_results, args.cenarios, args.modelos, [method],
                    mia_results, args.mia_max_por_classe,
                )
        print(f"Experiment results: {results.resolve()}")
        return

    if "--comparar" in sys.argv[1:]:
        from .training import dp_pipeline, pipeline

        dp_pipeline.add_training_arguments(parser)
        args = parser.parse_args()
        splits = download_splits()
        results = Path("results") / "ciciot2023" / "comparacao"
        mia_results = results.parent / "mia" if args.mia else None
        pipeline.train(
            splits, results, args.cenarios, args.modelos,
            mia_results, args.mia_max_por_classe,
        )
        dp_pipeline.train(
            splits,
            results,
            args.cenarios,
            args.modelos,
            dp_pipeline.ModelConfig(),
            dp_pipeline.training_config_from_args(args),
            mia_results,
            args.mia_max_por_classe,
        )
        print(f"Comparison results: {results.resolve()}")
        return

    parser.parse_args()
    _inspect_splits(download_splits())


if __name__ == "__main__":
    main()
