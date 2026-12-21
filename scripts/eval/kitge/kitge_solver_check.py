"""Is HiGHS's answer as good as Gurobi's on the integer programs of KIT-GE? Solves the programs link_kitge.py wrote
out with --dump again with Gurobi and compares the objective values. Run with an environment that has gurobipy with
a licence that works (output/envs/ultrack: gurobipy 14, the size-limited licence inside the package: at most 2000
variables and 2000 constraints, so only the programs that fit are solved again; the others are counted).

  output/envs/ultrack/bin/python scripts/eval/kitge/kitge_solver_check.py <dump folder> ...

Gurobi is run twice: at its defaults, as the authors' code runs it, and with its integrality tolerance at the
smallest value it takes (IntFeasTol 1e-9). The untangling program switches the fixed cost of a split on with
`100000 * used - split >= 0`; at Gurobi's default tolerance (1e-5) `used` = 0.00001 passes for 0 and still allows
split = 1, so Gurobi at its defaults may leave that cost out (its solution, rounded, then breaks the constraint).
HiGHS and Gurobi with the tight tolerance charge it, as the program is written.

Printed over all folders, per kind of program (flow, untangle): programs, how many fit the licence, and of those
  tight      Gurobi (tight) has HiGHS's objective (to 1e-6 relative: the costs are not whole numbers)
  default    Gurobi (default) has HiGHS's objective
  charged    Gurobi's default solution costs what HiGHS's does once the split costs it left out are charged
             (`used` set to 1 wherever its split is used): it chose operations of the same total cost
  identical  Gurobi's default solution, so charged, is HiGHS's solution, variable by variable
"""
import sys
from pathlib import Path
import numpy as np
import gurobipy as gp
from gurobipy import GRB
from scipy.sparse import csr_matrix

LIMIT = 2000


def gurobi(z, A, tight=False):
    with gp.Env(empty=True) as env:
        env.setParam("OutputFlag", 0)
        if tight:
            env.setParam("IntFeasTol", 1e-9)
        env.start()
        with gp.Model(env=env) as m:
            x = m.addMVar(len(z["cost"]), lb=z["lower"], ub=z["upper"], obj=z["cost"], vtype=GRB.INTEGER)
            if A["eq"].shape[0]:
                m.addConstr(A["eq"] @ x == z["b_eq"])
            if A["ub"].shape[0]:
                m.addConstr(A["ub"] @ x <= z["b_ub"])
            m.modelSense = GRB.MINIMIZE
            m.optimize()
            assert m.status == GRB.OPTIMAL, m.status
            return m.objVal, np.rint(x.X)


same = lambda a, b: abs(a - b) / max(1.0, abs(b)) <= 1e-6
n = {k: dict(programs=0, fit=0, tight=0, default=0, charged=0, identical=0) for k in ("flow", "untangle")}
for d in sys.argv[1:]:
    for f in sorted(Path(d).glob("*.npz")):
        c = n[f.name.rsplit("_", 1)[0]]
        z = np.load(f)
        c["programs"] += 1
        if len(z["cost"]) > LIMIT or len(z["b_eq"]) + len(z["b_ub"]) > LIMIT:
            continue
        c["fit"] += 1
        A = {k: csr_matrix((z[f"{k}_data"], z[f"{k}_indices"], z[f"{k}_indptr"]), shape=tuple(z[f"{k}_shape"])) for k in ("eq", "ub")}
        mine = float(z["cost"] @ z["x"])              # the rounded solution link_kitge.py went on with
        c["tight"] += same(gurobi(z, A, tight=True)[0], mine)
        obj, x = gurobi(z, A)
        c["default"] += same(obj, mine)
        for r in range(int(z["switches"])):          # split - 100000 * used <= 0
            row = A["ub"].getrow(r)
            split, used = row.indices[row.data > 0][0], row.indices[row.data < 0][0]
            if x[split] > 0:
                x[used] = 1
        c["charged"] += same(float(z["cost"] @ x), mine)
        c["identical"] += bool(np.array_equal(x, z["x"]))
for k, c in n.items():
    print(k + ": " + ", ".join(f"{a} {b}" for a, b in c.items()))
