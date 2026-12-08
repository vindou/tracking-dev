"""The constants that flow/deploy/trk_flow.cpp shares with the Python code, as a C++ header.

    python -m flow.export.constants            writes flow/deploy/constants.inc
    python -m flow.export.constants --check    exit status 1 if the file differs from the values in the code

The values are defined once, in flow/core/model.py (point sets), flow/core/rig.py (images, stride of the cloud) and
flow/reference/propose.py (sizes and tolerances of the pipeline). trk_flow.cpp has no copies of them: it includes
the header. The header is in git, because the Jetson gets only flow/deploy; flow.tests fails when it is not the one
this module writes. It also compares the copies in flow/deploy/live.py, which runs without the rest of flow/."""
import ast
import sys

from ..core import model, rig
from ..reference import propose

PATH = rig.ROOT / "flow/deploy/constants.inc"


def header():
    """The text of constants.inc."""
    f = lambda v: repr(float(v))
    return "\n".join([
        "// Written by `python -m flow.export.constants` from flow/core/model.py, flow/core/rig.py and",
        "// flow/reference/propose.py. Not edited by hand: change the value there and run it again (flow.tests compares).",
        f"constexpr int K1 = {propose.K1}, CENTERS = {propose.CENTERS}, ORIENT = {propose.ORIENT}, K2 = CENTERS * ORIENT, "
        f"NP = {model.N_POINTS}, NHINT = {propose.N_HINTS};",
        f"constexpr float SET_RADIUS = {f(model.SET_RADIUS)}f, CELL = {f(propose.SEED_CELL)}f;",
        f"constexpr double MIN_SCORE = {f(propose.MIN_SCORE)}, GROUP_M = {f(propose.GROUP_TOL_M)}, GROUP_DEG = {f(propose.GROUP_TOL_DEG)}, "
        f"CENTER_M = {f(propose.CENTER_TOL)};",
        f"constexpr int STRIDE = {rig.CLOUD_STRIDE}, MAX_CLOUD = 2 * ({rig.W} / STRIDE) * ({rig.H} / STRIDE), "
        f"MIN_CELL_POINTS = {propose.SEED_MIN_POINTS};", ""])


def live_py():
    """The copies in flow/deploy/live.py (read from its source: the file needs TensorRT to be imported) and the
    values they must have: {name: (value there, value here)}."""
    tree = ast.parse((rig.ROOT / "flow/deploy/live.py").read_text())
    have = {}
    for node in tree.body:                  # module-level assignments of literals, also "A, B = 1, 2"
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t, v = node.targets[0], node.value
            pairs = zip(t.elts, v.elts) if isinstance(t, ast.Tuple) and isinstance(v, ast.Tuple) else [(t, v)]
            for name, value in pairs:
                if isinstance(name, ast.Name) and isinstance(value, ast.Constant):
                    have[name.id] = value.value
    defaults = lambda fn: dict(zip([a.arg for a in fn.args.args][-len(fn.args.defaults):], [d.value for d in fn.args.defaults]))
    fns = {n.name: defaults(n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.args.defaults}
    want = {"K1": propose.K1, "CENTERS": propose.CENTERS, "ORIENT": propose.ORIENT, "N_POINTS": model.N_POINTS, "N_HINTS": propose.N_HINTS,
            "SET_RADIUS": model.SET_RADIUS, "MIN_SCORE": propose.MIN_SCORE, "CENTER_TOL": propose.CENTER_TOL, "STRIDE": rig.CLOUD_STRIDE}
    out = {k: (have.get(k), v) for k, v in want.items()}
    out["seeds_fps voxel"] = (fns["seeds_fps"].get("voxel"), propose.SEED_CELL)
    out["seeds_fps min_pts"] = (fns["seeds_fps"].get("min_pts"), propose.SEED_MIN_POINTS)
    out["group tol_m"] = (fns["group"].get("tol_m"), propose.GROUP_TOL_M)
    out["group tol_deg"] = (fns["group"].get("tol_deg"), propose.GROUP_TOL_DEG)
    return out


def main():
    if "--check" in sys.argv[1:]:
        bad = [f"live.py {k}: {a!r}, expected {b!r}" for k, (a, b) in live_py().items() if a != b]
        if not PATH.exists() or PATH.read_text() != header():
            bad.append(f"{PATH} is not what this module writes: run python -m flow.export.constants")
        print("\n".join(bad) or "constants.inc and live.py agree with the code")
        sys.exit(1 if bad else 0)
    PATH.write_text(header())
    print(PATH)


if __name__ == "__main__":
    main()
