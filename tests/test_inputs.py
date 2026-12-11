"""Input contract and fixture-integrity checks."""

import json
from pathlib import Path
import tempfile
import unittest

from src.data import FIXTURE_COLUMNS, load_data, sha256


class DatasetContractTests(unittest.TestCase):
    def test_synthetic_checkout_matches_configured_digest(self):
        root = Path(__file__).resolve().parents[1]
        config = json.loads((root / "configs/smoke.json").read_text(encoding="utf-8"))
        data = load_data(root / config["dataset"], config["verify_dataset_sha256"], config["dataset_schema"])
        self.assertEqual(tuple(data.columns), FIXTURE_COLUMNS)
        self.assertEqual(len(data), 1_600)
        self.assertEqual(set(data["month"]), {0, 1, 2, 3})

    def test_missing_and_modified_inputs_are_explained(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "fixture.csv"
            with self.assertRaisesRegex(ValueError, "data/README.md"):
                load_data(file, "bad", "synthetic_fixture")
            file.write_text("unsupported\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_data(file, "bad", "synthetic_fixture")
            with self.assertRaisesRegex(ValueError, "columns"):
                load_data(file, sha256(file), "synthetic_fixture")

    def test_malformed_target_is_rejected_even_with_matching_digest(self):
        with tempfile.TemporaryDirectory() as directory:
            file = Path(directory) / "fixture.csv"
            file.write_text(",".join(FIXTURE_COLUMNS) + "\n0,2,19,1,x\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "binary"):
                load_data(file, sha256(file), "synthetic_fixture")


if __name__ == "__main__":
    unittest.main()
