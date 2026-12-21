# Method: error taxonomy, screening, repair, and whole-movie composition

This document summarizes how tracking errors are defined, screened, repaired in the interactive harness, and composed back into whole-movie trackings.

## Tracking error taxonomy

`harness.eval.taxonomy` compares a candidate tracking against a reference tracking in Cell Tracking Challenge (CTC) format and counts errors as **events** (a recurring error across consecutive frames counts as one event). Masks are matched between tracker and reference when one covers more than half of the other.

| Category | Error kind | Definition |
| --- | --- | --- |
| Segmentation | **merge** | Multiple reference cells covered by a single tracker mask |
| | **split** | One reference cell fragmented into multiple tracker masks |
| | **miss** | Reference cell with no matched tracker mask (excluding interior gap frames of a break) |
| | **artifact** | Tracker mask where no reference cell exists |
| Linking | **break** | Same cell tracked cleanly before and after an ID switch (with or without a short gap) |
| | **wrong link** | Tracker ID jumps from one reference cell to a different reference cell |
| Division | **false division** | Tracker splits a track into daughter tracks where the reference does not divide |
| | **missed division** | Reference cell divides but the tracker fails to connect mother and daughter tracks |

Evaluate any CTC tracking directory against a dataset card with:

```bash
python scripts/eval/error_taxonomy.py --card cards/complexeye/01_A1c.yaml --seg <tracking_dir>
```

## Error screening

Most tracking errors leave a visible structural signature: a track ends or starts in the interior of the image (away from the first/last frame and more than one cell diameter from the frame border), or a division event terminates a mother track and spawns two daughter tracks.

- **Unclassified endpoint screening** (`scripts/ctc/endpoints.py`): collects all interior track starts and ends and pairs tracker divisions with their mother track. Used as the training-free screener across diverse collections and in Round 2.
- **Learned endpoint screening** (`scripts/screen/break_detector.py`, `scripts/screen/endpoint_detector.py`): LightGBM models trained on tracking geometry features in cell-diameter units (no imaging-specific features) to pair broken track endpoints and classify error types.
- **Screener evaluation** (`experiments/agentic/screener_eval.py`): measures recall and alarm efficiency across all 110 held-out movies.

## Interactive repair harness

Each repair episode (`harness/agentic/`) initializes an editable copy of the tracking state (`State`) centered on a screened event and runs a multi-turn vision-language agent (`loop.py`) with a bounded tool-call budget:

- **Evidence tools** (`harness/agentic/tools.py`, `harness/agentic/view.py`):
  - `inspect_frames`: render multi-frame image strips around requested frames and tracks
  - `zoom_in`: crop and magnify a target region with mask contours and labels
  - `inspect_motion`: compute displacements, velocities, areas, and neighbor distances
  - `inspect_lineage`: inspect track lifetimes, parent/daughter links, and nearby endpoints
  - `run_sam`: prompt a local SAM 2 service (`harness/agentic/sam.py`) with points or boxes to generate candidate masks
- **Validated editing** (`apply_edit` in `harness/agentic/state.py`): applies typed mask, linking, and lineage edits (such as linking tracks, splitting or merging masks, adding or deleting detections, and updating parent links). Invalid or inconsistent edits are rejected with an informative diagnostic before mutating state, and accepted edits return an updated track summary.
- **Case scoring** (`harness/agentic/score.py`): compares the repaired local state against reference annotations to measure target error removal, clean episodes (all targets removed with zero introduced errors), introduced errors, edit rejection rate, and runtime.

## Whole-movie composition and two-round repair

To repair full movies (`scripts/run/agentic_compose.py`, `experiments/agentic/whole_movie_all.py`):

1. **Round 1**: every screened event in a movie is repaired independently by the agent. Accepted local edits are merged back onto the full-movie tracking graph (`harness/merge.py`, `harness/eval/compose.py`) while resolving overlaps consistently.
2. **Round 2**: the endpoint screener runs again on the Round 1 output (`scripts/run/round2.py`), focusing on newly exposed or paired residual endpoints (such as remaining track breaks), and composes the second-round edits on top of Round 1.
3. **Evaluation** (`experiments/agentic/whole_movie_eval.py`): scores all 110 held-out movies with both event-level error taxonomy and official CTC/MOT metrics (`TRA`, `DET`, `LNK`, `SEG`, `CHOTA`, `HOTA`, `IDF1`, `MOTA`) via `py-ctcmetrics`.
