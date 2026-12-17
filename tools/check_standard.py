"""Check the repository against the portfolio standard before publishing it.

    python tools/check_standard.py

Uses only the standard library, so it can be copied into any repository.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SECTIONS = [
    "Business question",
    "Product question and success metric",
    "Data",
    "Method",
    "Results",
    "Limitations",
    "Next step if I built this at a company",
]
FILES = [
    "LICENSE",
    "Dockerfile",
    "docker-compose.yml",
    ".pre-commit-config.yaml",
    ".github/workflows/ci.yml",
    "docs/design.md",
]


def problems(root: Path) -> list[str]:
    found = [f"missing file: {name}" for name in FILES if not (root / name).exists()]
    if not list(root.glob("tests/test_*.py")):
        found.append("no tests in tests/")

    readme = root / "README.md"
    if not readme.exists():
        return [*found, "missing file: README.md"]
    text = readme.read_text(encoding="utf-8")

    headings = {h.strip().lower() for h in re.findall(r"^#{2,3} (.+)$", text, flags=re.M)}
    found += [f"README: missing section '{s}'" for s in SECTIONS if s.lower() not in headings]

    if count := len(re.findall(r"\bTODO\b", text)):
        found.append(f"README: {count} TODO markers left")

    # A result picture must be visible before the first section (badges do not count)
    top = text.split("\n## ", 1)[0]
    images = [p for p in re.findall(r"!\[[^\]]*\]\(([^)\s]+)", top) if not p.startswith("http")]
    if not images:
        found.append("README: no result picture above the first section")
    found += [f"README: picture not found: {p}" for p in images if not (root / p).exists()]
    return found


if __name__ == "__main__":
    issues = problems(ROOT)
    for issue in issues:
        print(f"  x {issue}")
    print(f"{len(issues)} problem(s) to fix before publishing." if issues else "Ready to publish.")
    sys.exit(bool(issues))
