"""mdir(label): optional alias lookup for model or training directories.
A label not in the mapping resolves to itself."""
from pathlib import Path

_TSV = Path(__file__).resolve().parents[1] / "scripts/train/renamed.tsv"
RENAMED = (
    dict(l.rstrip("\n").split("\t")[:2] for l in open(_TSV) if l.strip() and not l.startswith("#"))
    if _TSV.exists()
    else {}
)


def mdir(label: str) -> str:
    return RENAMED.get(label, label)
