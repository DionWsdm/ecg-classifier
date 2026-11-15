import unittest
from pathlib import Path

from scripts.audit_datasets import audit


class DatasetAuditTests(unittest.TestCase):
    def test_missing_mimic_directory_is_reported_without_error(self):
        root = Path(__file__).resolve().parent / "_empty_audit_fixture"
        root.mkdir()
        try:
            report = audit(root)
        finally:
            root.rmdir()
        self.assertEqual(report["datasets"]["MIMIC_IV_ECG"]["status"], "not_downloaded")
        self.assertEqual(report["datasets"]["MIMIC_IV_ECG"]["files_by_extension"], {})


if __name__ == "__main__":
    unittest.main()
