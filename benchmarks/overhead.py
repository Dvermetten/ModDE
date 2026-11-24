"""CPU-time check for Phase 6 (M6.0, D-F5).

Measures the core overhead per evaluation of the standard configurations: a
vectorised null objective (all zeros), so the time is spent in modde itself.
This is the worst case for any slowdown a new module causes. New modules must
keep these numbers within a few percent of 1.0 (working limit 3 %).

Compare two builds, each installed in its own environment::

    # reference: modde 1.0 in a separate venv, e.g.
    #   python -m venv ref && ref/Scripts/pip install "modde==1.0.0"
    #   (or `pip install <path to a 1.0 checkout>`)
    python benchmarks/overhead.py ab --ref path/to/ref/python --new path/to/new/python

Both builds run as persistent worker processes. For every configuration they
alternate measurement by measurement (ABBA order), and the result is the median
of the per-pair time ratios new/ref. Clock-speed drift (turbo, heat, other load)
then affects both builds alike; comparing separate sessions, or whole passes,
is not precise enough for a 3 % limit on a laptop.

Each worker pins itself to one logical CPU (``--cpu``, default 2) at raised
priority: on CPUs with performance and efficiency cores the scheduler otherwise
moves the process between core types, which changes timings by a factor of
2-3. Pick a performance core. Each measurement repeats the run until it has
taken at least ``MIN_TIME`` seconds.

Verdict per configuration: **slower** if even the lower quartile of the ratios
exceeds the limit (a clear slowdown), **inconclusive** if only the median does
(repeat on a quieter machine, or with more ``--pairs``), otherwise within the
limit. An A/A run (the same build as ref and new) shows the machine's noise.

For absolute numbers of one build (e.g. for ``dev/benchmarks.md``)::

    python benchmarks/overhead.py run

Run on an otherwise idle machine, on mains power.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from statistics import median

CONFIGS = {
    "DE": {},
    "jDE": {"preset": "jDE"},
    "SHADE": {"preset": "SHADE"},
    "L-SHADE": {"preset": "L-SHADE"},
    "jSO-like": {"preset": "jSO-like"},
    "jDE + eigen crossover": {"preset": "jDE", "eigenvalue_crossover": True},
}
DIMS = (2, 10, 50, 100)
LIMIT = 0.03  # D-F5 working limit
MIN_TIME = 0.2  # seconds per measurement


def _budget(d: int) -> int:
    return 2000 * d


def pin(cpu: int) -> str:
    """Pin this process to one logical CPU and raise its priority (best effort)."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32")
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            k32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
            k32.SetProcessAffinityMask.restype = wintypes.BOOL
            k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            h = k32.GetCurrentProcess()
            ok = k32.SetProcessAffinityMask(h, 1 << cpu)
            k32.SetPriorityClass(h, 0x00000080)  # HIGH_PRIORITY_CLASS
            return f"cpu {cpu}" if ok else "unpinned"
        import os

        os.sched_setaffinity(0, {cpu})
        return f"cpu {cpu}"
    except (AttributeError, OSError):
        return "unpinned"


class Bench:
    """Times full runs of one configuration with the installed modde."""

    def __init__(self):
        import warnings

        import numpy as np

        import modde

        warnings.filterwarnings("ignore")
        self.modde = modde
        self.null = lambda X: np.zeros(len(X))

    def run_once(self, name: str, d: int) -> float:
        opt = self.modde.ModularDE(self.null, budget=_budget(d), dim=d, lb=-5, ub=5, wrap=False,
                                   vectorized=True, seed=1, **CONFIGS[name])
        t = time.perf_counter()
        opt.run()
        return time.perf_counter() - t

    def measure(self, name: str, d: int) -> float:
        """Mean seconds per run over at least MIN_TIME seconds."""
        total, n = 0.0, 0
        while total < MIN_TIME:
            total += self.run_once(name, d)
            n += 1
        return total / n


def environment() -> dict:
    import modde

    info = modde._core.build_info()
    return {"modde": modde.__version__, "compiler": info.get("compiler"),
            "python": platform.python_version(), "platform": platform.platform(),
            "processor": platform.processor()}


def serve(cpu: int) -> None:
    """Worker loop: one JSON request per line on stdin, one JSON answer per line."""
    pinned = pin(cpu) if cpu >= 0 else "unpinned"
    bench = Bench()
    print(json.dumps({**environment(), "pinned": pinned}), flush=True)
    for line in sys.stdin:
        req = json.loads(line)
        if req.get("warmup"):
            for name in CONFIGS:
                bench.run_once(name, 10)
            print("{}", flush=True)
        else:
            print(json.dumps(bench.measure(req["name"], req["d"])), flush=True)


class Worker:
    def __init__(self, python: str, cpu: int):
        self.p = subprocess.Popen([python, "-I", __file__, "serve", "--cpu", str(cpu)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert self.p.stdin is not None and self.p.stdout is not None
        self.env = json.loads(self.p.stdout.readline())

    def ask(self, **req):
        self.p.stdin.write(json.dumps(req) + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())

    def close(self):
        self.p.stdin.close()
        self.p.wait()


def ab(ref: str, new: str, pairs: int, cpu: int) -> int:
    workers = {"ref": Worker(ref, cpu), "new": Worker(new, cpu)}
    try:
        for w in workers.values():
            w.ask(warmup=True)
        rows = ["| Configuration | d | ref µs/eval | new µs/eval | change (median) | "
                "middle 50 % of ratios | verdict |", "|---|---|---|---|---|---|---|"]
        flagged = unclear = 0
        for name in CONFIGS:
            for d in DIMS:
                t: dict[str, list[float]] = {"ref": [], "new": []}
                for k in range(pairs):  # ABBA: ref,new / new,ref / ...
                    order = ("ref", "new") if k % 2 == 0 else ("new", "ref")
                    for label in order:
                        t[label].append(workers[label].ask(name=name, d=d))
                ratios = sorted(n / r for n, r in zip(t["new"], t["ref"]))
                change = median(ratios) - 1
                q1, q3 = ratios[len(ratios) // 4] - 1, ratios[(3 * len(ratios)) // 4] - 1
                verdict = "slower ⚠" if q1 > LIMIT else ("inconclusive" if change > LIMIT else "")
                flagged += q1 > LIMIT
                unclear += bool(verdict) and q1 <= LIMIT
                b = _budget(d)
                rows.append(f"| {name} | {d} | {1e6 * median(t['ref']) / b:.3f} | "
                            f"{1e6 * median(t['new']) / b:.3f} | {100 * change:+.1f} %"
                            f" | {100 * q1:+.1f} … {100 * q3:+.1f} % | {verdict} |")
                print(f"{name}, d = {d}: {100 * change:+.1f} %", file=sys.stderr, flush=True)
    finally:
        for w in workers.values():
            w.close()
    e = workers["new"].env
    print(f"# Core overhead: {workers['ref'].env['modde']} (ref) vs {e['modde']} (new)\n")
    print(f"{e['platform']}, {e['processor']}, Python {e['python']}, {e['compiler']}, "
          f"{e['pinned']}. {pairs} alternating measurements per build and configuration "
          f"(each ≥ {MIN_TIME} s); budget 2000·d, null objective.\n")
    print("\n".join(rows))
    print(f"\nLimit {100 * LIMIT:.0f} %: {flagged} configuration(s) slower, {unclear} "
          "inconclusive.")
    return 1 if flagged else 0


def run(cpu: int) -> None:
    pinned = pin(cpu) if cpu >= 0 else "unpinned"
    bench = Bench()
    for name in CONFIGS:
        bench.run_once(name, 10)
    e = environment()
    print(f"{e['platform']}, {e['processor']}, Python {e['python']}, {e['compiler']}, "
          f"modde {e['modde']}, {pinned}. Median of 5 measurements (each ≥ {MIN_TIME} s); "
          "budget 2000·d, null objective.\n")
    print("| Configuration | d | µs / evaluation |\n|---|---|---|")
    for name in CONFIGS:
        for d in DIMS:
            t = median(bench.measure(name, d) for _ in range(5))
            print(f"| {name} | {d} | {1e6 * t / _budget(d):.3f} |", flush=True)


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="mode", required=True)
    for m in ("run", "serve", "ab"):
        s = sub.add_parser(m)
        s.add_argument("--cpu", type=int, default=2,
                       help="logical CPU to pin to, a performance core (-1: no pinning)")
        if m == "ab":
            s.add_argument("--ref", required=True, help="python executable with the reference build")
            s.add_argument("--new", default=sys.executable,
                           help="python executable with the new build (default: this one)")
            s.add_argument("--pairs", type=int, default=8,
                           help="measurements per build and configuration")
    args = p.parse_args(argv)
    if args.mode == "serve":
        serve(args.cpu)
        return 0
    if args.mode == "run":
        run(args.cpu)
        return 0
    return ab(args.ref, args.new, args.pairs, args.cpu)


if __name__ == "__main__":
    sys.exit(main())
