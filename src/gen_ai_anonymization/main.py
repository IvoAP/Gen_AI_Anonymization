import argparse
from pathlib import Path
import sys

import pandas as pd

from .data_loader.ciciot2023 import LABEL_COLUMN, download_splits


def _inspect_splits(splits: dict[str, Path]) -> None:
    for name, csv in splits.items():
        print(f"\n[{name}] CSV: {csv}")
        counts: dict[str, int] = {}
        rows = 0
        with pd.read_csv(csv, chunksize=50_000, low_memory=False) as reader:
            for chunk in reader:
                if rows == 0:
                    print(chunk.head(10).to_string(index=False, max_cols=12))
                values = chunk[LABEL_COLUMN].value_counts()
                for label, count in values.items():
                    counts[str(label)] = counts.get(str(label), 0) + int(count)
                rows += len(chunk)
        if len(counts) != 34:
            raise ValueError(f"{name} split should contain 34 source labels; found {len(counts)}.")
        print(f"{rows:,} rows; {len(counts)} source labels")
        for label, count in sorted(counts.items()):
            print(f"  {label}: {count:,}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inspect CICIoT2023 or compare original features against DP-TAL.",
        allow_abbrev=False,
    )
    parser.add_argument("--comparar", action="store_true", help="Run 5-fold CV and holdout evaluation")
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
