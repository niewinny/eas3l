"""Every example in docs/api.md runs, and says what it prints."""

import contextlib
import os
from pathlib import Path
import re
import tempfile
import unittest

import eas3l

DOCUMENT = Path(__file__).resolve().parents[1] / "docs" / "api.md"


class DocumentTests(unittest.TestCase):
    def blocks(self):
        text = DOCUMENT.read_text(encoding="utf-8")
        return re.findall(r"^```python\n(.*?)^```$", text, re.M | re.S)

    def test_every_example_runs_and_prints_what_its_comment_says(self):
        blocks = self.blocks()
        self.assertGreaterEqual(len(blocks), 8)
        for index, block in enumerate(blocks):
            with self.subTest(index=index, first=block.splitlines()[1:2]):
                self.assertTrue(block.startswith("from eas3l import *\n"))
                printed = []
                namespace = {"print": lambda *values: printed.extend(values)}
                with tempfile.TemporaryDirectory() as folder, contextlib.chdir(folder):
                    exec(
                        compile(block, f"{DOCUMENT.name} block {index}", "exec"),
                        namespace,
                    )
                    written = sorted(os.listdir(folder))
                    for name in re.findall(r'(?:export|write)\("([^"]+)"', block):
                        self.assertIn(name, written)
                        self.assertGreater(
                            os.path.getsize(os.path.join(folder, name)), 84
                        )
                expected = re.findall(r"^print\(.*\)  # (-?[0-9.]+)$", block, re.M)
                self.assertEqual(
                    len(expected),
                    len(re.findall(r"^print\(", block, re.M)),
                    "every print in the document states its value",
                )
                self.assertEqual(len(printed), len(expected))
                for value, comment in zip(printed, expected):
                    self.assertAlmostEqual(value, float(comment), places=5)

    def test_the_document_names_every_shape_and_placement(self):
        text = DOCUMENT.read_text(encoding="utf-8")
        for name in eas3l.__all__:
            if name != "Shape":
                with self.subTest(name):
                    self.assertIn(f"`{name}(", text)

    def test_its_links_lead_to_files(self):
        text = DOCUMENT.read_text(encoding="utf-8")
        links = re.findall(r"\]\(([^)#:]+\.md)(?:#[^)]*)?\)", text)
        self.assertGreaterEqual(len(links), 1)
        for link in links:
            with self.subTest(link):
                self.assertTrue((DOCUMENT.parent / link).is_file())

    def test_its_section_links_lead_to_headings(self):
        text = DOCUMENT.read_text(encoding="utf-8")
        headings = {
            re.sub(r"[^a-z0-9 -]", "", heading.lower()).replace(" ", "-")
            for heading in re.findall(r"^#+ (.+)$", text, re.M)
        }
        links = re.findall(r"\]\(#([^)]+)\)", text)
        self.assertGreaterEqual(len(links), 1)
        for link in links:
            with self.subTest(link):
                self.assertIn(link, headings)


if __name__ == "__main__":
    unittest.main()
