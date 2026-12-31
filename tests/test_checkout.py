"""Checks for a fresh checkout without ML dependencies."""
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
COMPARE = ROOT / "experiments/run30/benchmark/compare.py"


class CheckoutTests(unittest.TestCase):
    def test_internal_links_and_python_syntax(self):
        for base in ("docs", "experiments", "swift_training", "tests"):
            for p in (ROOT / base).rglob("*.py"):
                compile(p.read_bytes(), str(p), "exec")
        for p in [ROOT / "README.md", *(ROOT / "docs").rglob("*.md"), *(ROOT / "experiments").rglob("*.md")]:
            for link in re.findall(r"\]\(([^)]+)\)", p.read_text(encoding="utf-8")):
                if ":" in link:
                    continue
                path, _, fragment = link.partition("#")
                target = p.parent / path if path else p
                self.assertTrue(target.is_file(), (p, link))
                if fragment:
                    headings = re.findall(r"^#+ (.+)$", target.read_text(encoding="utf-8"), re.M)
                    anchors = [re.sub(r"[^\w -]", "", h.lower()).replace(" ", "-") for h in headings]
                    self.assertIn(fragment, anchors, (p, link))

    def test_comparison(self):
        names = "code german dutch pubmed french web c4 pile".split()
        with tempfile.TemporaryDirectory() as tmp:
            files = []
            for n, value in enumerate((4, 3, 2)):
                p = Path(tmp) / str(n)
                sets = {k: {"nll": {"full_nll": value}} for k in names}
                p.write_text(json.dumps({"benchmark": "run30-fresh-v1", "sets": sets}))
                files.append(p)
            cmd = [sys.executable, COMPARE, *files]
            self.assertIn("| All eight sets | 4.0000 | 3.0000 | 2.0000 |", subprocess.check_output(cmd, text=True))
            files[0].write_text(json.dumps({"benchmark": "run30-fresh-v1-smoke"}))
            result = subprocess.run(cmd, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("smoke", result.stderr)
