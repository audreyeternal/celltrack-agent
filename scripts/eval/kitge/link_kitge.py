"""KIT-GE (3) (Loeffler, Scherr, Mikut, PLoS ONE 2021: the graph-based tracker with automated segmentation error
correction) on our masks. Run with output/envs/kitge (Python 3.8; numpy 1.23.5, scipy 1.10.1, scikit-image 0.19.3,
tifffile 2021.1.14, highspy 1.14.0).

The authors' code, unchanged, at commit 293cbb7 of github.com/kaloeffler/KIT-GE-3-Cell-Tracking-for-CTC, cloned to
output/envs/kitge/src/. It is run as its run_tracking.py runs it, at that script's defaults: delta_t 3, ROI twice the
median mask size (a tenth of the image with ten masks or fewer in the last frame), every post-processing step on
(untangling: tracks split, merged or cut so that no cell has more than two successors or more than one predecessor;
then a mask put into every frame a track skipped). Nothing is tuned.
  --divides false   the package's own switch allow_cell_division=False (TrackingConfig), which run_tracking.py does not
                    pass on.

The one change is the solver. The code solves two integer programs with Gurobi (the coupled minimum cost flow of each
matching step, tracker/graph.py, and the untangling, tracker/postprocessing.py). There is no Gurobi licence on this
machine, and the size-limited licence inside gurobipy 9.1.1 (the pinned version) ran out in 2022. Both programs are
built by the authors' code as before and handed to HiGHS 1.14 (highspy) instead: the same variables, bounds, costs
and constraints, the same relative gap (1e-4, the default of both solvers). Where a program has several best
solutions the two solvers may pick different ones. Every solution is checked against the program's rows and bounds
before it is used, and a program that is not solved to the gap stops the run with an error (the authors' code exits
silently). Not scipy.optimize.milp: the HiGHS inside scipy 1.10.1, the last scipy for Python 3.8, calls programs
infeasible that Gurobi and HiGHS 1.14 solve (its presolve; first met on BF-C2DL-HSC02, 219 variables).

Repeatable runs: the authors' code walks over Python sets of names, whose order changes with the interpreter's hash
seed, and with it the choice among equally good solutions (B. subtilis 21: 149, 150, 150 tracks at seeds 0, 1, 2).
The script therefore starts itself again with PYTHONHASHSEED set (--hash-seed, default 0); two runs with one seed
give the same tracking.

Checks: `--selftest` runs the authors' own unit tests of the untangling on HiGHS (their tracker tests need the
challenge's TRAMeasure program), and kitge_solver_check.py solves programs written out with --dump again with Gurobi
where they fit its size-limited licence (only those are written). That check found one difference, which is Gurobi's: the untangling program
charges a fixed cost of 1 for using a split, switched on by `100000 * used - split >= 0` with `used` binary. At
Gurobi's default integrality tolerance (1e-5) `used` = 0.00001 passes for 0 and still allows split = 1, so Gurobi at
its defaults reports an objective without some of these costs. HiGHS charges them, as the program is written, and
so does Gurobi with its tolerance at 1e-9 (same objective as HiGHS). See README.md for the counts.

What the tracker changes in the masks: it may split a mask in two (seeded by the two cells it follows into it), join
masks it takes for pieces of one cell, and draw a mask where a track skipped frames. It never removes a mask it
could not link, so every Cellpose-SAM mask is in some track.
"""
import os, re, sys, tempfile, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "output/envs/kitge/src/KIT-GE-3-Cell-Tracking-for-CTC"
COMMIT = "293cbb73cd080ea5d64ffcb7169dbbc734d66b3a"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SRC))

from scipy.sparse import csr_matrix, vstack
import highspy

DUMP = None          # a folder: the programs Gurobi's size-limited licence takes are written there (kitge_solver_check.py)
DUMP_MAX = 2000      # variables, and constraints
STATS = {"programs": 0, "variables_max": 0, "solver_seconds": 0.0}


def _matrix(rows, n, index=None):
    """rows: a list of {column (or its name): factor} -> csr matrix with n columns."""
    i, j, v = [], [], []
    for r, row in enumerate(rows):
        for k, f in row.items():
            i.append(r); j.append(k if index is None else index[k]); v.append(f)
    return csr_matrix((v, (i, j)), shape=(len(rows), n), dtype=float)


def solve(cost, lower, upper, a_eq, b_eq, a_ub, b_ub, what, switches=0):
    """min cost.x  with  a_eq x = b_eq,  a_ub x <= b_ub,  lower <= x <= upper,  x integer. -> x (rounded).
    switches: how many of the first rows of a_ub are `split - 100000 * used <= 0` (written to the dump)."""
    t0 = time.time()
    n = len(cost)
    if n == 0:
        return np.zeros(0, int)
    cost, lower, upper = (np.asarray(v, float) for v in (cost, lower, upper))
    b_eq, b_ub = np.asarray(b_eq, float).reshape(-1), np.asarray(b_ub, float).reshape(-1)
    A = vstack([a_eq, a_ub]).tocsr()
    inf = highspy.kHighsInf
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = n, A.shape[0]
    lp.col_cost_, lp.col_lower_, lp.col_upper_ = cost, lower, np.where(np.isinf(upper), inf, upper)
    lp.row_lower_, lp.row_upper_ = np.concatenate([b_eq, np.full(len(b_ub), -inf)]), np.concatenate([b_eq, b_ub])
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = A.indptr, A.indices, A.data
    lp.integrality_ = [highspy.HighsVarType.kInteger] * n
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.passModel(lp)
    h.run()
    status = h.getModelStatus()
    ok = status == highspy.HighsModelStatus.kOptimal
    x = np.rint(np.asarray(h.getSolution().col_value)) if ok else None
    STATS["programs"] += 1; STATS["variables_max"] = max(STATS["variables_max"], n)
    STATS["solver_seconds"] += time.time() - t0
    dump = lambda name, **more: np.savez_compressed(
        Path(DUMP) / f"{name}_{STATS['programs']:05d}.npz", cost=cost, lower=lower, upper=upper, b_eq=b_eq, b_ub=b_ub, switches=switches, **more,
        **{f"{m}_{k}": getattr(M, k) for m, M in (("eq", a_eq), ("ub", a_ub)) for k in ("data", "indices", "indptr", "shape")})
    if not ok:
        if DUMP is not None:           # the program that failed, whatever its size
            dump(f"failed_{what}")
        raise RuntimeError(f"{what}: HiGHS did not solve the program ({n} variables): {h.modelStatusToString(status)}")
    # the rounded solution against the program, row by row
    assert (x >= lower).all() and (x <= upper).all(), f"{what}: a variable outside its bounds"
    assert a_eq.shape[0] == 0 or np.abs(a_eq @ x - b_eq).max() < 1e-6, f"{what}: an equality is broken"
    assert a_ub.shape[0] == 0 or (a_ub @ x - b_ub).max() < 1e-6, f"{what}: an inequality is broken"
    if DUMP is not None and n <= DUMP_MAX and A.shape[0] <= DUMP_MAX:
        dump(what, x=x, objective=float(cost @ x))
    return x.astype(int)


def flow_optimize(self):
    """SparseGraph.gurobi_optimize with HiGHS: integer flow on every edge, 0 <= flow <= capacity."""
    eq, b_eq, ieq, b_ieq, index_flow_vars = self.compute_constraints()
    self.prune_edges()
    name = {v: k for k, v in index_flow_vars.items()}
    n = len(name)
    cost = np.array([self.edges[name[i]].cost for i in range(n)], float)
    upper = np.array([self.edges[name[i]].capacity for i in range(n)], float)
    x = solve(cost, np.zeros(n), upper, _matrix(eq, n), b_eq, _matrix(ieq, n), b_ieq, "flow")
    self.result = {name[i]: int(x[i]) for i in range(n)}
    return self.result


def untangle(costs, A_eq, b_eq, A_ieq, b_ieq):
    """postprocessing.solve_untangling_problem with HiGHS. As there: a split variable (name s...) is an integer >= 0,
    every other one is binary and costs 1 more, and each split variable has a binary of cost 1 that is 1 when it is
    used (100000 * used - split >= 0)."""
    names = list(costs.keys())
    index = {k: i for i, k in enumerate(names)}
    n = len(names)
    split = [i for i, k in enumerate(names) if k.startswith("s")]
    is_split = np.zeros(n, bool); is_split[split] = True
    cost = np.array([costs[k] for k in names], float)
    cost[~is_split] += 1
    N = n + len(split)
    cost = np.concatenate([cost, np.ones(len(split))])
    upper = np.concatenate([np.where(is_split, np.inf, 1.0), np.ones(len(split))])
    rows = [{s: 1.0, n + j: -100000.0} for j, s in enumerate(split)]          # split - 100000 * used <= 0
    a_ub = vstack([_matrix(rows, N), _matrix(A_ieq, N, index)]).tocsr()
    b_ub = np.concatenate([np.zeros(len(rows)), np.asarray(b_ieq, float)])
    x = solve(cost, np.zeros(N), upper, _matrix(A_eq, N, index), b_eq, a_ub, b_ub, "untangle", len(rows))
    return {k: int(x[i]) for i, k in enumerate(names)}


def patch():
    """The two Gurobi calls of the authors' code replaced by the functions above. Deprecation warnings of numpy
    (np.int) are theirs."""
    import warnings
    warnings.filterwarnings("ignore")
    from tracker import graph, postprocessing
    graph.SparseGraph.gurobi_optimize = flow_optimize
    postprocessing.solve_untangling_problem = untangle


if __name__ == "__main__":
    seed = sys.argv[sys.argv.index("--hash-seed") + 1] if "--hash-seed" in sys.argv else "0"
    if os.environ.get("PYTHONHASHSEED") != seed:          # the order of the code's sets, fixed (see the module's text)
        os.environ["PYTHONHASHSEED"] = seed
        os.execv(sys.executable, [sys.executable, "-W", "ignore", *sys.argv])
    if "--selftest" in sys.argv:       # the authors' unit tests of the untangling with HiGHS in place of Gurobi
        patch()
        import pytest
        os.chdir(SRC)
        sys.exit(pytest.main(["-q", "-p", "no:cacheprovider", "tracker/test_postprocessing.py"]))

    import ctc_io
    p = ctc_io.args(__doc__)
    p.add_argument("--delta-t", type=int, default=3, help="run_tracking.py's default")
    p.add_argument("--roi-size", type=int, default=2, help="run_tracking.py's default_roi_size")
    p.add_argument("--dump", type=Path, help="write the integer programs of at most 2000 variables and constraints there (kitge_solver_check.py)")
    p.add_argument("--hash-seed", default="0", help="PYTHONHASHSEED of the run")
    a = p.parse_args()
    div = a.divides == "true"
    if a.dump:
        a.dump.mkdir(parents=True, exist_ok=True); DUMP = a.dump
    patch()
    import tifffile
    from tracker.export import ExportResults
    from tracker.extract_data import get_img_files, get_indices_pandas
    from tracker.tracking import TrackingConfig, MultiCellTracker

    files = sorted(Path(a.frames).glob("t*.tif"), key=ctc_io.number)
    assert files, f"no t*.tif in {a.frames}"
    with tempfile.TemporaryDirectory(prefix="kitge_") as tmp:
        tmp = Path(tmp)
        for d in ("img", "seg", "res"):
            (tmp / d).mkdir()
        shape = None
        for t, f in enumerate(files):             # the package reads t<number>.tif and mask<number>.tif, one 2D image each
            img = tifffile.imread(f)
            if img.ndim == 3:                     # RGB frames: the mean of the channels, as ctc_io.read
                tifffile.imwrite(tmp / "img" / f"t{t:04d}.tif", img.mean(-1).astype(np.float32))
            else:
                os.symlink(f.resolve(), tmp / "img" / f"t{t:04d}.tif")
            m = Path(a.masks) / f"m{f.stem[1:]}.tif"
            assert m.exists(), f"no mask {m}"
            os.symlink(m.resolve(), tmp / "seg" / f"mask{t:04d}.tif")
            shape = shape or tifffile.imread(m).shape
        n_in = sum(len(np.unique(tifffile.imread(tmp / "seg" / f"mask{t:04d}.tif"))) - 1 for t in range(len(files)))

        # run_tracking.run_tracker, with allow_cell_division passed on
        img_files, segm_files = get_img_files(tmp / "img"), get_img_files(tmp / "seg", "mask")
        last = tifffile.imread(segm_files[max(segm_files)]).squeeze()
        masks = get_indices_pandas(last)
        if len(masks) > 10:
            m_shape = np.stack(masks.apply(lambda x: np.max(np.array(x), axis=-1) - np.min(np.array(x), axis=-1) + 1))
            roi = tuple([int(np.median(m_shape)) * a.roi_size] * 2)
        else:
            roi = tuple((np.array(last.shape) // 10).astype(int))
        config = TrackingConfig(img_files, segm_files, roi, delta_t=a.delta_t, cut_off_distance=None, allow_cell_division=div)
        t0 = time.time()
        stdout = sys.stdout; sys.stdout = open(os.devnull, "w")          # the package prints every time point
        try:
            tracks = MultiCellTracker(config)()
            t_track = time.time() - t0
            ExportResults()(tracks, tmp / "res", last.shape, time_steps=sorted(img_files.keys()))
        finally:
            sys.stdout = stdout
        res = {int(re.search(r"(\d+)", f.stem).group(1)): f for f in (tmp / "res").glob("mask*.tif")}
        labels = [tifffile.imread(res[t]).reshape(shape) if t in res else np.zeros(shape, np.uint16) for t in range(len(files))]
        parent = {}
        for line in (tmp / "res" / "res_track.txt").read_text().split("\n"):
            if line.strip():
                i, _, _, q = map(int, line.split())
                parent[i] = q
    n_out = sum(len(np.unique(m)) - 1 for m in labels)
    ctc_io.write(a.out, labels, parent,
                 {"method": "kitge", "source": "github.com/kaloeffler/KIT-GE-3-Cell-Tracking-for-CTC", "commit": COMMIT,
                  "solver": f"HiGHS {highspy.Highs().version()} (highspy) in place of Gurobi", "hash_seed": int(a.hash_seed), "delta_t": a.delta_t, "roi": list(map(int, roi)),
                  "cut_off_distance": float(config.cut_off_distance), "allow_cell_division": div, "postprocessing": "untangling + masks in skipped frames",
                  "masks_in": int(n_in), "masks_out": int(n_out), "programs": STATS["programs"], "variables_max": STATS["variables_max"],
                  "solver_seconds": round(STATS["solver_seconds"], 1), "tracking_seconds": round(t_track, 1)})
