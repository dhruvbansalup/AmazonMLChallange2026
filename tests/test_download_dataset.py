"""Unit tests for dataset downloader and verification utilities."""

import os
import tempfile
import unittest

from utils.download_dataset import EXPECTED_FILES, verify_dataset, find_existing_local_zip


class TestDownloadDataset(unittest.TestCase):
    def test_verify_dataset_empty_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            self.assertFalse(verify_dataset(tmpdir))

    def test_verify_dataset_nonexistent_dir(self):
        self.assertFalse(verify_dataset("nonexistent_directory_xyz_123"))

    def test_verify_dataset_valid_mock(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create all expected files with non-zero size
            for rel_path in EXPECTED_FILES:
                full_path = os.path.join(tmpdir, rel_path)
                os.makedirs(os.path.dirname(full_path), exist_ok=True)
                with open(full_path, "w", encoding="utf-8") as f:
                    f.write("mock data\n")

            self.assertTrue(verify_dataset(tmpdir))

    def test_verify_dataset_missing_one_file(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create all except the last file
            for rel_path in EXPECTED_FILES[:-1]:
                full_path = os.path.join(tmpdir, rel_path)
                os.makedirs(os.path.dirname(full_path), exist_ok=True)
                with open(full_path, "w", encoding="utf-8") as f:
                    f.write("mock data\n")

            self.assertFalse(verify_dataset(tmpdir))


if __name__ == "__main__":
    unittest.main()
