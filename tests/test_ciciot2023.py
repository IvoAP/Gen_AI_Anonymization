import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from gen_ai_anonymization.data_loader import ciciot2023


class DatasetSplitTests(unittest.TestCase):
    def test_parts_are_combined_and_split_reproducibly_by_source_label(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = {}
            expected_labels = {}
            next_id = 0
            for part, filename in enumerate(ciciot2023.PART_FILES):
                labels = ["BenignTraffic", "DDoS-UDP_Flood"]
                if part == 2:
                    labels.append("XSS")
                rows = []
                for label in labels:
                    for _ in range(10):
                        rows.append({"row_id": next_id, "value": next_id + 0.5, "label": label})
                        expected_labels[next_id] = label
                        next_id += 1
                path = Path(directory) / f"part-{part}.csv"
                pd.DataFrame(rows).to_csv(path, index=False)
                paths[filename] = str(path)

            with patch.object(
                ciciot2023.kagglehub,
                "dataset_download",
                side_effect=lambda dataset, path: paths[path],
            ) as download:
                first = ciciot2023.download_splits()
                second = ciciot2023.download_splits()

            self.assertEqual(download.call_count, 12)
            self.assertEqual(
                [call.kwargs["path"] for call in download.call_args_list[:6]],
                [
                    "wataiData/csv/CICIoT2023/"
                    f"part-{part:05d}-363d1ba3-8ab5-4f96-bc25-4d5862db7cb9-c000.csv"
                    for part in range(6)
                ],
            )
            for call in download.call_args_list:
                self.assertEqual(call.args[0], "madhavmalhotra/unb-cic-iot-dataset")
            self.assertEqual(first.feature_columns, ("row_id", "value"))
            seen = set()
            for name in ("train", "validation", "test"):
                split = getattr(first, name)
                again = getattr(second, name)
                np.testing.assert_array_equal(split.features, again.features)
                np.testing.assert_array_equal(split.label_codes, again.label_codes)
                ids = {int(value) for value in split.features[:, 0]}
                self.assertFalse(seen & ids)
                seen.update(ids)
                for row, code in zip(split.features, split.label_codes):
                    self.assertEqual(split.label_names[code], expected_labels[int(row[0])])
                for label in first.train.label_names:
                    count = sum(split.label_names[code] == label for code in split.label_codes)
                    self.assertGreaterEqual(count, 5 if name == "train" else 1)
            self.assertEqual(seen, set(expected_labels))

    def test_rejects_source_class_too_small_for_all_partitions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "part.csv"
            pd.DataFrame({"value": range(6), "label": ["rare"] * 6}).to_csv(path, index=False)
            with (
                patch.object(ciciot2023, "PART_FILES", ("part.csv",)),
                patch.object(ciciot2023.kagglehub, "dataset_download", return_value=str(path)),
            ):
                with self.assertRaisesRegex(ValueError, "Source class 'rare'.*too few records"):
                    ciciot2023.download_splits()

    def test_rejects_incompatible_feature_columns(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "first.csv"
            second = Path(directory) / "second.csv"
            pd.DataFrame({"value": range(10), "label": ["class"] * 10}).to_csv(first, index=False)
            pd.DataFrame({"other": range(10), "label": ["class"] * 10}).to_csv(second, index=False)
            with (
                patch.object(ciciot2023, "PART_FILES", ("first.csv", "second.csv")),
                patch.object(
                    ciciot2023.kagglehub,
                    "dataset_download",
                    side_effect=[str(first), str(second)],
                ),
            ):
                with self.assertRaisesRegex(ValueError, "Feature columns.*do not match"):
                    ciciot2023.download_splits()

    def test_dp_tal_does_not_modify_shared_features(self):
        from gen_ai_anonymization.model import ModelConfig, TrainingConfig
        from gen_ai_anonymization.training import dp_pipeline

        def part():
            return ciciot2023.SplitData(
                np.array([[2.0], [np.nan]], dtype=np.float32),
                np.array([0, 0], dtype=np.int16),
                ("BenignTraffic",),
            )

        splits = ciciot2023.DatasetSplits(part(), part(), part(), ("value",))
        with tempfile.TemporaryDirectory() as directory:
            dp_pipeline.train(
                splits, Path(directory), [], [], ModelConfig(), TrainingConfig()
            )
        for split in (splits.train, splits.validation, splits.test):
            np.testing.assert_array_equal(split.features, [[2.0], [np.nan]])


if __name__ == "__main__":
    unittest.main()
