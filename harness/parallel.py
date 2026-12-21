"""Process pools for the CPU-bound steps (L0): replaying chains and per-frame scoring are pure Python and numpy on
small arrays, so threads are held back by the GIL (16 threads were no faster than one). Workers are forked, so they
inherit the active card and policy (harness.config); fn must be a module-level function.

  out = pmap(fn, items, workers)     # list, in the order of items
"""
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor


def pmap(fn, items, workers=16):
    items = list(items)
    if workers <= 1 or len(items) < 2:
        return [fn(x) for x in items]
    n = min(workers, len(items))
    with ProcessPoolExecutor(n, mp_context=mp.get_context("fork")) as ex:
        return list(ex.map(fn, items, chunksize=max(1, len(items) // (n * 4))))
