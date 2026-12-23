"""FEMM model of the axial flux motor (all slots and poles), built with pyfemm.

The machine is unrolled at the mean radius into a 2D planar model of width 2*pi*r_mean, with periodic
boundaries on the left and right edges and a model depth of R - R_in. From the bottom up:

    air margin | rotor backiron | magnets | air gap | coils + teeth | stator backiron | air margin

The magnets are one pole pitch apart, centre to centre, with MAGNET_GAP of air between neighbours.

make_template() builds the geometry, boundaries, materials and circuits once and saves it.
design_sim(params) opens that template, moves the nodes to the geometry in params (whole layers and
columns at a time, see _move_template), places the block
labels (materials, magnets, windings), sets the currents, saves a copy and runs the solver. It does
no post processing: post.py loads the solution from the returned file.

Needs pyfemm, which drives FEMM through COM, so it runs on Windows with FEMM installed.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import TYPE_CHECKING

import numpy as np

import femm  # pyfemm

from .core import Parameters, Results

MU0 = 1.25663706127e-6

# Fixed modelling choices
T_BACKIRON_ROTOR = 0.004  # m. backiron thickness, rotor and stator
T_BACKIRON_STATOR = 0.004  # m. backiron thickness, rotor and stator
AIR_MARGIN = 0.02  # m. air above and below the machine, closed with A = 0
MU_MAGNET = 1.05  # relative permeability of the magnets (same value the analytic model uses)
MAT_BACKIRON = "1010 Steel (hot rolled)"  # FEMM library names. Change here if your library differs.
MAT_CORE = "1010 Steel (hot rolled)"  # silicon steel, used for the teeth when params.cored
MAT_MAGNET = "N38"  # defined in the template, remanence set from params.B_nd
MESH_FINE = 0.002  # m. max element size in the magnets, gap and coils
MESH_COARSE = 0.006  # m. max element size in the outer air
MAGNET_GAP = 0.004  # m. air between neighbouring magnets. Each magnet is one pole pitch minus this wide

# Block label groups, for the force and torque integrals in post.py
GROUP_ROTOR = 1  # rotor backiron + magnets
GROUP_STATOR = 2  # coils, teeth, stator backiron

PHASES = ("A", "B", "C")

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "femm_out")
TEMPLATE_FEM = os.path.join(OUT_DIR, "template.fem")
TEMPLATE_JSON = os.path.join(OUT_DIR, "template.json")

_femm_open = False


def _open_femm():
    global _femm_open
    if not _femm_open:
        femm.openfemm()
        _femm_open = True


# --- Geometry ---------------------------------------------------------------------------------

def _winding(S, P):
    """(phase index, direction) of the coil on each tooth, by the star-of-slots method.

    Tooth k has electrical angle k * (P/2) * 360 / S. Split the circle into 60 degree sectors:
    A+ C- B+ A- C+ B-. For 12s10p this gives A+ A- B- B+ C+ C- A- A+ B+ B- C- C+.
    """
    if S % 3:
        raise ValueError("S must be a multiple of 3 for a three phase winding")
    layout = [(0, +1), (2, -1), (1, +1), (0, -1), (2, +1), (1, -1)]
    return [layout[int(((k * (P // 2) * 360.0 / S + 30.0 + 1e-9) % 360.0) // 60.0)] for k in range(S)]


def _geometry(params):
    """Dimensions and node coordinates (name -> (x, y)) for params. Names do not depend on the values."""
    S, P = params.S, params.P
    r_mean = 0.5 * (params.R + params.R_in)
    W = 2 * np.pi * r_mean  # unrolled circumference
    wc = W / S  # coil width = 0.5 (R + R_in) * 2 pi / S
    wm = W / P  # pole pitch = 0.5 (R + R_in) * 2 pi / P
    wmag = wm - MAGNET_GAP  # magnet width. The gap is centred on each pole boundary
    if wmag <= 0:
        raise ValueError("MAGNET_GAP is wider than the pole pitch")
    wt = params.tooth_frac * wc  # tooth width
    s = 0.5 * (wc - wt)  # width of one copper side of a coil

    # y levels: 0 outer bottom, 1 rotor backiron bottom, 2 magnet bottom, 3 magnet top,
    # 4 coil bottom, 5 coil top, 6 stator backiron top, 7 outer top
    y = np.cumsum([0, AIR_MARGIN, T_BACKIRON_ROTOR, params.t_nd, params.D, params.t_coil, T_BACKIRON_STATOR, AIR_MARGIN])

    nodes = {}
    for k in range(8):
        nodes[f"L{k}"] = (0.0, y[k])
        nodes[f"R{k}"] = (W, y[k])
    for j in range(P):  # magnet j: left edge "a", right edge "b"
        nodes[f"M{j}alo"] = (j * wm + 0.5 * MAGNET_GAP, y[2])
        nodes[f"M{j}ahi"] = (j * wm + 0.5 * MAGNET_GAP, y[3])
        nodes[f"M{j}blo"] = ((j + 1) * wm - 0.5 * MAGNET_GAP, y[2])
        nodes[f"M{j}bhi"] = ((j + 1) * wm - 0.5 * MAGNET_GAP, y[3])
    for i in range(S):  # per tooth: copper | tooth | copper
        x0 = i * wc
        if i > 0:
            nodes[f"C{i}lo"] = (x0, y[4])
            nodes[f"C{i}hi"] = (x0, y[5])
        nodes[f"T{i}alo"] = (x0 + s, y[4])
        nodes[f"T{i}ahi"] = (x0 + s, y[5])
        nodes[f"T{i}blo"] = (x0 + s + wt, y[4])
        nodes[f"T{i}bhi"] = (x0 + s + wt, y[5])

    return dict(W=W, wc=wc, wm=wm, wmag=wmag, wt=wt, s=s, y=[float(v) for v in y], depth=params.R - params.R_in,
                nodes={k: (float(a), float(b)) for k, (a, b) in nodes.items()})


def _segments(S, P):
    """(node a, node b, boundary property or None). Left/right edge pieces are periodic pairs."""
    segs = [("L0", "R0", "A0"), ("L7", "R7", "A0"), ("L1", "R1", None), ("L6", "R6", None)]

    def chain(names):
        return [(a, b, None) for a, b in zip(names, names[1:])]

    segs += chain(["L2"] + [f"M{j}{e}lo" for j in range(P) for e in "ab"] + ["R2"])
    segs += chain(["L3"] + [f"M{j}{e}hi" for j in range(P) for e in "ab"] + ["R3"])
    for level, side in ((4, "lo"), (5, "hi")):
        names = [f"L{level}"]
        for i in range(S):
            if i > 0:
                names.append(f"C{i}{side}")
            names += [f"T{i}a{side}", f"T{i}b{side}"]
        segs += chain(names + [f"R{level}"])

    for k in range(7):  # left and right edges, one periodic pair per layer
        segs.append((f"L{k}", f"L{k + 1}", f"per{k}"))
        segs.append((f"R{k}", f"R{k + 1}", f"per{k}"))
    for j in range(P):
        for e in "ab":
            segs.append((f"M{j}{e}lo", f"M{j}{e}hi", None))
    for i in range(S):
        if i > 0:
            segs.append((f"C{i}lo", f"C{i}hi", None))
        segs += [(f"T{i}alo", f"T{i}ahi", None), (f"T{i}blo", f"T{i}bhi", None)]
    return segs


def _labels(params, geom):
    """Block labels: position, material, mesh size, circuit, magnetization, group and turns."""
    S, P, N = params.S, params.P, params.N
    y, W, wc, wm, wt, s = geom["y"], geom["W"], geom["wc"], geom["wm"], geom["wt"], geom["s"]
    gap_mesh = MAGNET_GAP / 4  # the outer strips are only half a gap wide
    fine = min(MESH_FINE, params.D / 2, params.t_nd / 2)
    ymid = lambda a, b: 0.5 * (y[a] + y[b])

    def label(x, yy, material, mesh, group=0, circuit="<None>", magdir=0, turns=0):
        return dict(x=x, y=yy, material=material, mesh=mesh, group=group, circuit=circuit,
                    magdir=magdir, turns=turns)

    out = [
        label(W / 2, ymid(0, 1), "Air", MESH_COARSE),
        label(W / 2, ymid(1, 2), MAT_BACKIRON, T_BACKIRON_ROTOR / 2, GROUP_ROTOR),
        label(W / 2, ymid(3, 4), "Air", fine),
        label(W / 2, ymid(5, 6), MAT_BACKIRON, T_BACKIRON_STATOR / 2, GROUP_STATOR),
        label(W / 2, ymid(6, 7), "Air", MESH_COARSE),
    ]
    for j in range(P):  # alternating N-S magnets
        out.append(label((j + 0.5) * wm, ymid(2, 3), MAT_MAGNET, fine, GROUP_ROTOR,
                         magdir=90 if j % 2 == 0 else 270))
    # air between the magnets: P - 1 gaps, plus the two half gaps at the periodic edges
    for x in [j * wm for j in range(1, P)] + [0.25 * MAGNET_GAP, W - 0.25 * MAGNET_GAP]:
        out.append(label(x, ymid(2, 3), "Air", gap_mesh, GROUP_ROTOR))
    core = MAT_CORE if params.cored else "Air"
    for i, (phase, sign) in enumerate(_winding(S, P)):
        x0, ym = i * wc, ymid(4, 5)
        out.append(label(x0 + 0.5 * s, ym, "Copper", fine, GROUP_STATOR, PHASES[phase], turns=sign * N))
        out.append(label(x0 + s + 0.5 * wt, ym, core, fine, GROUP_STATOR))
        out.append(label(x0 + s + wt + 0.5 * s, ym, "Copper", fine, GROUP_STATOR, PHASES[phase], turns=-sign * N))
    return out


# --- Moving the template -------------------------------------------------------------------------
# FEMM re-checks the geometry after every move: a node that lands on a segment splits it, and
# crossing segments get new nodes. Moving nodes one at a time lets them pass through each other half
# way (the stator top moves 10 mm while the layer above it has not moved yet), which permanently
# scrambles the model. So nodes move in rigid groups, one layer or one column at a time, in an order
# where no group ever passes its neighbours.

def _level(name):
    """Layer index (0 to 7) of a node."""
    if name[0] in "LR":
        return int(name[1:])
    return {"M": 2, "C": 4, "T": 4}[name[0]] + (1 if name.endswith("hi") else 0)


def _safe_order(cur, new, below, above):
    """Order in which to move items along one axis so that none passes a neighbour on the way.

    cur, new: key -> position. below, above: key -> keys of the items that bound it on each side.
    An item may move once its target sits strictly between its neighbours' current positions.
    """
    cur = dict(cur)
    pending = [k for k in new if abs(new[k] - cur[k]) > 1e-12]
    order = []
    while pending:
        for k in pending:
            lo = max((cur[n] for n in below.get(k, [])), default=-np.inf)
            hi = min((cur[n] for n in above.get(k, [])), default=np.inf)
            if lo + 1e-9 < new[k] < hi - 1e-9:
                order.append(k)
                cur[k] = new[k]
                pending.remove(k)
                break
        else:
            raise ValueError("these parameters cannot be reached from the template without nodes crossing")
    return order


def _move_nodes(names, pos, dx, dy):
    """Move the named nodes together, in a single FEMM operation."""
    femm.mi_clearselected()
    for n in names:
        femm.mi_selectnode(*pos[n])
    femm.mi_movetranslate(dx, dy, 0)  # 0 = nodes. The segments follow their nodes.
    femm.mi_clearselected()
    for n in names:
        pos[n] = (pos[n][0] + dx, pos[n][1] + dy)


def _move_template(old, new):
    """Move the nodes of the template (old: name -> (x, y)) to the geometry in new, same format."""
    pos = {k: tuple(v) for k, v in old.items()}

    # 1. Up and down: every node of a layer moves by the same amount
    layers = {k: [n for n in old if _level(n) == k] for k in range(8)}
    y_old = {k: old[f"L{k}"][1] for k in range(8)}
    y_new = {k: new[f"L{k}"][1] for k in range(8)}
    below = {k: [k - 1] for k in range(1, 8)}
    above = {k: [k + 1] for k in range(7)}
    for k in _safe_order(y_old, y_new, below, above):
        _move_nodes(layers[k], pos, 0.0, y_new[k] - y_old[k])

    # 2. Left and right: a column is a lo/hi pair of nodes, or the whole right edge
    units = {}
    for n in old:
        if n[0] == "L":
            continue
        units.setdefault("R" if n[0] == "R" else n[:-2], []).append(n)  # "M3lo" -> "M3", "T2ahi" -> "T2a"
    x_old = {u: old[names[0]][0] for u, names in units.items()}
    x_new = {u: new[names[0]][0] for u, names in units.items()}
    x_old["L"] = x_new["L"] = 0.0
    bands = [sorted((u for u in units if u[0] == "M"), key=x_old.get),  # magnet columns
             sorted((u for u in units if u[0] in "CT"), key=x_old.get)]  # coil and tooth columns
    below, above = {"R": [b[-1] for b in bands if b]}, {}
    for band in bands:
        chain = ["L"] + band + ["R"]
        for a, b, c in zip(chain, chain[1:], chain[2:]):
            below[b], above[b] = [a], [c]
    for u in _safe_order(x_old, x_new, below, above):
        _move_nodes(units[u], pos, x_new[u] - x_old[u], 0.0)


# --- FEMM ---------------------------------------------------------------------------------------

def make_template(params: Parameters | None = None):
    """Build the template model (geometry, boundaries, materials, circuits) and save it.

    Uses the default Parameters unless given others. Saves femm_out/template.fem and a
    template.json that records where each node sits, so design_sim knows how far to move it.
    """
    if params is None:
        from . import Parameters  # imported here because post.py imports this module
        params = Parameters()
    if params.S % 3:
        raise ValueError("S must be a multiple of 3")
    geom = _geometry(params)
    os.makedirs(OUT_DIR, exist_ok=True)

    _open_femm()
    femm.newdocument(0)  # magnetics
    femm.mi_probdef(0, "meters", "planar", 1e-8, geom["depth"], 30)

    for name in ("Air", "Copper", MAT_BACKIRON, MAT_CORE):
        femm.mi_getmaterial(name)
    # mu_x, mu_y, H_c, J, Cduct, Lam_d, Phi_hmax, lam_fill, LamType, Phi_hx, Phi_hy, nstr, dwire
    femm.mi_addmaterial(MAT_MAGNET, MU_MAGNET, MU_MAGNET, params.B_nd / (MU0 * MU_MAGNET), 0, 0, 0, 0, 1, 0, 0, 0, 0, 0)

    for phase in PHASES:
        femm.mi_addcircprop(phase, 0, 1)  # series connected, 0 A

    femm.mi_addboundprop("A0", 0, 0, 0, 0, 0, 0, 0, 0, 0)  # A = 0 on the outer air
    for k in range(7):  # periodic boundaries pair up by name, so each layer needs its own
        femm.mi_addboundprop(f"per{k}", 0, 0, 0, 0, 0, 0, 0, 0, 4)

    nodes = geom["nodes"]
    for x, y in nodes.values():
        femm.mi_addnode(x, y)

    for a, b, bc in _segments(params.S, params.P):
        (xa, ya), (xb, yb) = nodes[a], nodes[b]
        femm.mi_addsegment(xa, ya, xb, yb)
        if bc:
            femm.mi_selectsegment(0.5 * (xa + xb), 0.5 * (ya + yb))
            femm.mi_setsegmentprop(bc, 0, 1, 0, 0)
            femm.mi_clearselected()

    femm.mi_saveas(TEMPLATE_FEM)
    with open(TEMPLATE_JSON, "w") as f:
        json.dump(dict(S=params.S, P=params.P, nodes=nodes), f, indent=1)
    return TEMPLATE_FEM


def make_sim(params: Parameters, currents=None, filename=None) -> str:
    """Move the template to params, set the excitation, save and solve. Returns the .fem path.

    currents: (iA, iB, iC) in amps. Default is a DC test with phase A at I_max and B, C at -I_max/2.
    The solution (.ans) is written next to the returned .fem file and the document is left open in
    FEMM, so post.py can call femm.mi_loadsolution() straight away.
    """
    if not (os.path.exists(TEMPLATE_FEM) and os.path.exists(TEMPLATE_JSON)):
        make_template()
    with open(TEMPLATE_JSON) as f:
        tpl = json.load(f)

    geom = _geometry(params)
    if set(tpl["nodes"]) != set(geom["nodes"]):
        raise ValueError(f"the template (built for S={tpl['S']}, P={tpl['P']}) does not match this model's "
                         "nodes; call make_template() again")
    if currents is None:
        currents = (params.I_max, -0.5 * params.I_max, -0.5 * params.I_max)

    if filename is None:
        tag = hashlib.md5(repr((params, tuple(currents))).encode()).hexdigest()[:10]
        filename = os.path.join(OUT_DIR, f"design_{tag}.fem")

    _open_femm()
    femm.opendocument(TEMPLATE_FEM)
    femm.mi_saveas(filename)  # work on a copy, never on the template

    # 1. Move the nodes from the template geometry to this design. The segments follow their nodes.
    femm.mi_probdef(0, "meters", "planar", 1e-8, geom["depth"], 30)
    _move_template(tpl["nodes"], geom["nodes"])

    # 2. Magnet remanence, then the block labels (materials, windings, magnetization)
    femm.mi_modifymaterial(MAT_MAGNET, 3, params.B_nd / (MU0 * MU_MAGNET))  # 3 = H_c
    for lb in _labels(params, geom):
        femm.mi_addblocklabel(lb["x"], lb["y"])
        femm.mi_selectlabel(lb["x"], lb["y"])
        femm.mi_setblockprop(lb["material"], 0, lb["mesh"], lb["circuit"], lb["magdir"], lb["group"], lb["turns"])
        femm.mi_clearselected()

    # 3. Phase currents
    for phase, i in zip(PHASES, currents):
        femm.mi_modifycircprop(phase, 1, float(i))  # 1 = total current

    # 4. Save and solve
    femm.mi_saveas(filename)
    femm.mi_analyze(1)
    return filename
