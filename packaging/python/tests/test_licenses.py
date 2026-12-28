"""The installed wheel carries the licence texts of smf and of every library bundled in it."""

from __future__ import annotations

import importlib.metadata
import unittest


class WheelLicensesTest(unittest.TestCase):
    def setUp(self) -> None:
        try:
            files = importlib.metadata.files("smf-solver")
        except importlib.metadata.PackageNotFoundError:
            files = None
        if not files:
            self.skipTest("smf-solver is not installed from a wheel")
        self.files = files
        self.licenses = {
            f.as_posix().split(".dist-info/licenses/", 1)[1]: f.read_text(encoding="utf-8")
            for f in files
            if ".dist-info/licenses/" in f.as_posix()
        }

    def test_smf_license(self) -> None:
        self.assertIn("LICENSE", self.licenses)
        self.assertIn("MIT License", self.licenses["LICENSE"])

    def test_bundled_libraries(self) -> None:
        # Where auditwheel, delvewheel and delocate put the libraries they bundle.
        bundled = [
            f.name
            for f in self.files
            if f.parent.name in ("smf_solver.libs", ".dylibs") and not f.name.startswith(".load-order")
        ]
        if not bundled:
            self.skipTest("no bundled libraries: not a repaired wheel")
        self.assertIn("THIRD_PARTY_NOTICES.txt", self.licenses)
        notices = self.licenses["THIRD_PARTY_NOTICES.txt"].splitlines()
        for name in bundled:
            self.assertIn(f"  {name}", notices)
        texts = [line.strip() for line in notices if line.startswith("  third_party/")]
        self.assertTrue(texts)
        for text in texts:
            self.assertTrue(self.licenses.get(text, "").strip(), f"{text} is missing or empty")


if __name__ == "__main__":
    unittest.main()
