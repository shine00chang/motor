import csv
import copy
import os
import time
from dataclasses import dataclass, fields, replace
from datetime import datetime
from itertools import product
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np

from post import Parameters, Results, design_sim

def search(min_params: Parameters, max_params: Parameters, n: int):
    """Run design_sim over a grid of Parameters between min_params and max_params.

    Every parameter that differs between min_params and max_params becomes an axis with n evenly
    spaced values; all combinations are simulated. Returns a list of Results (each carries its
    input in .params) and writes them to a CSV.
    """
    if n < 2:
        raise ValueError("n must be at least 2 (one point for the min, one for the max)")

    # 1. Create search space
    axes = {}
    for f in fields(Parameters):
        lo, hi = getattr(min_params, f.name), getattr(max_params, f.name)
        if lo == hi:
            continue
        print(f"[search] using axis {f.name}")
        if isinstance(lo, (bool, np.bool_)):  # checked before int, since bool is a subclass of int
            values = [False, True]  # a boolean axis has just these two values, whatever n is
        else:
            values = np.linspace(lo, hi, n)
            if isinstance(lo, int):  # integer parameters (S, P, N) can't take fractional values
                values = np.unique(np.round(values).astype(int))
        axes[f.name] = values

    space = [replace(min_params, **dict(zip(axes, combo))) for combo in product(*axes.values())]

    # 2. Run search. Drop a point if the sim errors out
    results = []
    n_total = len(space)
    n_dropped = 0
    print(f"[search] START: {n_total} points")
    wall_start = time.perf_counter()

    for k, params in enumerate(space, start=1):
        try:
            results.append(design_sim(params))
        except Exception as e:
            n_dropped += 1
            print(f"[search] dropped point {k}/{n_total}: {e}")
            continue

        if k % 10 == 0 or k == n_total:
            print(f"[search] {k}/{n_total} done")

    wall = time.perf_counter() - wall_start
    print(f"[search] END: {len(results)} points kept, {n_dropped} dropped, solved in {wall:.1f} s wall time")

    # 3. Write output CSV: the searched parameters, then the results
    if not results:
        print("[search] no points to write")
        return results

    os.makedirs("design_search_out", exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    filename = f"design_search_out/design_search_out_{timestamp}.csv"
    print(f"[search] writing output points in {filename}...")

    result_fields = ["axial_load_maxwell", "axial_load_bn", "L_ph", "B_g", "holding_torque", "rpm_noload", "rpm_corner", "peak_power_uncapped"]
    with open(filename, mode="w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(axes) + result_fields)
        writer.writeheader()
        for r in results:
            row = {name: getattr(r.params, name) for name in axes}
            row.update({name: getattr(r, name) for name in result_fields})
            writer.writerow({key: f"{val:.6g}" if isinstance(val, (float, np.floating)) else val
                             for key, val in row.items()})

    print("[search] writing done.")
    return results


if __name__ == "__main__":
    # Example search: current limit and turns per coil
    lo = Parameters()
    lo.N = 10
    lo.D = 0.0025  # m
    lo.t_coil = 0.025  # m
    lo.t_nd = 0.0025  # m
    lo.R = 0.05
    lo.cored = False

    hi = copy.copy(lo)
    hi.N = 30
    hi.D = 0.005
    #hi.t_nd = 0.0064  # m
    #hi.R = 0.1
    hi.cored = True
    
    points = search(lo, hi, 5)
    for p in points:
        print(f"I_max={p.params.I_max:g} N={p.params.N}: T={p.holding_torque:.3f} Nm, "
              f"{p.rpm_noload:.0f} rpm no load, corner {p.rpm_corner:.0f} rpm")

