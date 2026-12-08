"""Pytest configuration: put src/ and tests/ on sys.path."""
import sys
from pathlib import Path

# make the tcellpert package (src/) and test helpers (tests/) importable without installing
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))
