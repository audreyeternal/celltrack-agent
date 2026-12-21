"""agentic_probe.py with the three text tools taken away (DROP_TEXT=1): the model gets pictures (zoom_in,
inspect_frames), run_sam, apply_edit and finish. Same arguments as agentic_probe.py; without DROP_TEXT=1 it is
agentic_probe.py unchanged, which is how the comparison run of the same hour was started.

The harness files are not touched: the tool list and the one sentence of the system prompt that names the text tools
(harness v1, agent mode) are replaced in memory. Written on 2026-11-25 while another session was editing the harness.
"""
import os, runpy, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import harness.agentic.loop as L, harness.agentic.tools as T

DROP = {"inspect_lineage", "inspect_motion", "find_candidates"}
if os.environ.get("DROP_TEXT") == "1":
    full = T.schemas
    cut = lambda mode, version=1: [t for t in full(mode, version) if t["function"]["name"] not in DROP]
    T.schemas = L.schemas = cut
    old = ("(zoom_in, inspect_frames), numbers on motion and size (inspect_motion), a track's whole life and what "
           "happens at its ends (inspect_lineage), tracks that could continue it (find_candidates), and a segmentation model")
    assert old in L.HOW_AGENT, "the system prompt changed: adapt the sentence that is replaced here"
    L.HOW_AGENT = L.HOW_AGENT.replace(old, "(zoom_in, inspect_frames), and a segmentation model")
    print("text tools dropped; tools:", [t["function"]["name"] for t in cut("agent", 1)], flush=True)
sys.argv = [str(ROOT / "scripts" / "run" / "agentic_probe.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
