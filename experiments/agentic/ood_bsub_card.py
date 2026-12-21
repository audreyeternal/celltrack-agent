"""Dataset card (cards/ood_bsub/<well>.yaml) for the B. subtilis OOD set (data/bsub, bright field, 44 sequences):
harness.profile on the cpsam_allsets_v1 + Trackastra greedy tracking, human block written here (condition and minutes
per frame from data/bsub/manifest.tsv; the Zenodo record 21805068 for the rest). Same layout as ood_pub_card.py.

  python experiments/agentic/ood_bsub_card.py <seq> <tracking>      e.g. 01 01f
"""
import csv, os, subprocess, sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]
PY = os.environ.get("PYTHON_BIN", sys.executable)

seq, trk = sys.argv[1:3]
root = "data/bsub"
well = f"bsub_{trk}"
card = f"cards/ood_bsub/{well}.yaml"
ws = f"work/ood_bsub/wells/{well}"
os.chdir(ROOT)
Path(card).parent.mkdir(parents=True, exist_ok=True)
prof = Path(ws) / "profile"
prof.mkdir(parents=True, exist_ok=True)
man = {r["sequence"]: r for r in csv.DictReader(open(f"{root}/manifest.tsv"), delimiter="\t")}[seq]

subprocess.run([PY, "-W", "ignore", "-m", "harness.profile", root, str(prof), trk, "--images", seq, "--write-card", card],
               check=True, stdout=subprocess.DEVNULL)
c = yaml.safe_load(open(card))
c["name"] = f"bsub {seq} (Cellpose-SAM cpsam_allsets_v1 + Trackastra greedy)"
c["dataset"] = "bsub"
c["paths"].update(data=root, images=seq, sequence=trk, reference=seq, workspace=ws, render_root=f"{ws}/render")
c["tracker"] = {"segmentation": "Cellpose-SAM models/cpsam_allsets_v1, cellprob 0", "linker": "Trackastra general_2d",
                "mode": "greedy", "why": "the cells divide: the linker may make divisions"}
c["human"] = {
    "cell_type": "Bacillus subtilis spores germinating and growing out into rod-shaped bacteria in a microfluidic chamber, "
                 f"{man['condition']}",
    "instrument": f"automated microscope, 0.065 um per px, a frame every {man['minutes_per_frame']} minutes",
    "modality": "bright field",
    "shape_stable": False,
    "debris": "occasional (empty spore coats, crescent-shaped, are not cells)",
    "divides": True,
    "division": "A spore first swells and turns from bright to dark, then grows out into a rod that keeps its number. "
                "A rod divides across its middle into two shorter rods lying end to end.",
    "priorities": "centroid, identity and lineage; mask boundaries do not matter",
}
c = {k: c[k] for k in ["name", "dataset", "paths", "tracker"] + [k for k in c if k not in ("name", "dataset", "paths", "tracker")]}
head = (f"# Dataset card (L1) of the B. subtilis OOD set, sequence {seq} ({man['condition']}).\n"
        f"# Tracking under review: Cellpose-SAM models/cpsam_allsets_v1 (cellprob 0; zero-shot) + Trackastra general_2d greedy.\n"
        f"# Reference: {root}/{seq}_GT (Zenodo 21805068, manually curated).\n")
dump = lambda k, flow: yaml.safe_dump({k: c[k]}, sort_keys=False, allow_unicode=True, default_flow_style=flow, width=1000)
open(card, "w").write(head + "".join(dump(k, None if k == "measured" else False) for k in c))
print(f"{card}: {c['measured']['n_frames']} frames, {c['measured']['cells_per_frame']} cells/frame, d={c['measured']['diameter_px']} px")
