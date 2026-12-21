"""CTC division and reference metadata used by agentic case construction."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def doubtful_spurious():
    """{(sequence, tracker track)} that the reference's answers call spurious and that may well be cells: tracks in the
    border band, where the reference has no cell by rule, and in PhC-C2DL-PSC, whose reference leaves cells out, tracks
    of a cell's size that live ten frames or more and never lie on a reference cell (work/ctc/unrecorded.json)."""
    f = ROOT / "work/ctc/unrecorded.json"
    rows = json.loads(f.read_text()).get("spurious", []) if f.exists() else []
    return {(x["seq"], x["track"]) for x in rows
            if x["band"] or (x["seq"].startswith("PhC-C2DL-PSC") and x["cell_sized"] and x["life"] >= 10 and x["on_ref"] < 0.1)}
