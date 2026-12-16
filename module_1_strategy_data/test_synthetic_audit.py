import contextlib
import io
import json
import os
from pathlib import Path
import re
import unittest
from unittest.mock import patch


MODULE_DIR = Path(__file__).resolve().parent


def cell_source(filename, cell_id):
    notebook = json.loads((MODULE_DIR / filename).read_text(encoding="utf-8"))
    return next(
        "".join(cell["source"])
        for cell in notebook["cells"]
        if cell["id"] == cell_id
    )


LOADERS = {
    "exercise": cell_source("exercises.ipynb", "4fb769fb"),
    "solution": cell_source("exercise_solutions.ipynb", "5e38f340"),
}
AUDIT = cell_source("exercise_solutions.ipynb", "eab7fb6d")


@contextlib.contextmanager
def working_directory(path):
    previous = Path.cwd()
    try:
        os.chdir(path)
        yield
    finally:
        os.chdir(previous)


class SyntheticAuditTests(unittest.TestCase):
    def test_bundled_exercise_runs_offline_from_both_directories(self):
        for directory in (MODULE_DIR, MODULE_DIR.parent):
            for name, loader in LOADERS.items():
                with self.subTest(directory=directory, notebook=name):
                    namespace = {}
                    output = io.StringIO()
                    with working_directory(directory), contextlib.redirect_stdout(output):
                        with patch(
                            "socket.socket.connect",
                            side_effect=AssertionError("Exercise 1 must work offline"),
                        ):
                            exec(loader, namespace)
                            exec(AUDIT, namespace)
                    rows = namespace["ds"]
                    self.assertEqual(len(rows), 200)
                    self.assertTrue(all(set(row) == {"Context", "Response"} for row in rows))
                    self.assertTrue(
                        all(value is None or isinstance(value, str) for row in rows for value in row.values())
                    )
                    expected = {
                        "persona_count": 16,
                        "boilerplate_count": 13,
                        "safety_count": 14,
                        "short_count": 12,
                        "missing_count": 10,
                        "duplicate_count": 10,
                    }
                    self.assertEqual({key: namespace[key] for key in expected}, expected)
                    if name == "solution":
                        self.assertEqual(output.getvalue().count("Record: "), 10)
                        self.assertEqual(len(set(namespace["indices"])), 10)

    def test_missing_dataset_reports_setup_instructions(self):
        for name, loader in LOADERS.items():
            with self.subTest(notebook=name):
                with patch("pathlib.Path.is_file", return_value=False):
                    with self.assertRaisesRegex(FileNotFoundError, "DATA_PATH"):
                        exec(loader, {})

    def test_missing_text_duplicates_and_trimmed_length_boundary(self):
        rows = [
            {"Context": "Question A", "Response": None},
            {"Context": "Question B", "Response": ""},
            {"Context": "Question C", "Response": "   "},
            {"Context": None, "Response": "x" * 50},
            {"Context": "", "Response": "y" * 50},
            {"Context": "   ", "Response": "z" * 50},
            {"Context": "Question D", "Response": "  " + "x" * 49 + "  "},
            {"Context": "Question E", "Response": "x" * 50},
            {"Context": "Question F", "Response": "As a therapist, I suggest professional help. Hope this helps."},
            {"Context": "Question D", "Response": "  " + "x" * 49 + "  "},
        ]
        namespace = {"ds": rows, "re": re}
        with contextlib.redirect_stdout(io.StringIO()) as output:
            exec(AUDIT, namespace)
        self.assertEqual(namespace["missing_count"], 6)
        self.assertEqual(namespace["duplicate_count"], 1)
        self.assertEqual(namespace["short_count"], 2)
        self.assertEqual(namespace["persona_count"], 1)
        self.assertEqual(namespace["boilerplate_count"], 1)
        self.assertEqual(namespace["safety_count"], 1)
        self.assertIn("Very short (<50ch):    2 (20.0%)", output.getvalue())
        self.assertEqual(namespace["ds"], rows)

    def test_empty_audit_fails_explicitly(self):
        with self.assertRaisesRegex(ValueError, "empty dataset"):
            exec(AUDIT, {"ds": [], "re": re})


if __name__ == "__main__":
    unittest.main()
