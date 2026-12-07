# Model tools

`model_tools/` turns a CAD or mesh file of the object into the representations the tracker reads. The scripts run on
the Mac from the repository root (`uv run python model_tools/...`); nothing here runs on the Jetson. No script
contains anything about one particular object: the source file is the only input.

| Script | Input | Output (in `--out`, default `models/`) | Read by |
|---|---|---|---|
| `make_model.py` | STEP, or a mesh (STL, OBJ, PLY) | `<name>.stl` (meters, vertices joined), `<name>.model` (surface points with face normals), `<name>.model.json` (check values) | tracker: `mesh_file`, `model_file` in `tracker/config/tracker.json` |
| `make_model.py --rig` | STEP of the rig | `rig.stl`, `rig.json` | viewer (display only) |
| `make_sdf.py` | the `.stl` of `make_model.py`, or any STEP / mesh | `<name>.sdf` (signed distance at the nodes of a regular grid), `<name>.sdf.json` (grid and check values) | nothing yet (see below) |
| `mesh.py` | | shared: loading, check values, the exact distance the checks compare against | |
| `tests.py` | | 4 tests on a box and a torus | |

The file formats are in the docstrings of `make_model.py` and `make_sdf.py`.

## A new object

```
uv run python model_tools/make_model.py path/to/part.step               # models/part.stl, .model, .model.json
uv run python model_tools/make_sdf.py models/part.stl                   # models/part.sdf, .sdf.json
uv run python model_tools/tests.py                                      # the tools themselves: 4 tests
```

- A mesh file has no unit. `--units mm` says its numbers are millimeters; the outputs are always meters. STEP files
  come in meters from the loader. Look at `size_mm` in the printed check values.
- Both scripts stop with exit status 1 if the surface is not closed with consistent winding: the tracker's
  visibility test needs outward normals, and a signed distance needs an inside.
- `make_sdf.py` takes the `.stl` written by `make_model.py` by default, so the field is in the frame of the model.
- Then point `model_file` and `mesh_file` in `tracker/config/tracker.json` at the new files. The pose proposals
  (`flow/`) are trained for one object and are a separate step.

## The signed distance field

- Grid: the bounding box of the object plus `--margin` on every side (default 0.05 m, the largest ICP correspondence
  distance `icp.distances_m[0]`), node spacing `--voxel` (default 1 mm), float32, values not truncated, negative
  inside. Between nodes the reader interpolates trilinearly; `make_sdf.sample` is the reference of that.
- Built with Open3D's `RaycastingScene`. Checked on every run against a second computation that goes through every
  triangle (`mesh.exact_signed_distance`: closest point per triangle, winding number for the sign): the node values
  agree to 1e-5 m and the interpolated sign is right away from the surface, or the script fails.
- For the test object (74 triangles, 102.5 x 92.5 x 67.8 mm):

  | Node spacing | Nodes | File | Interpolation error within 10 mm of the surface (max / rms) |
  |---|---|---|---|
  | 1 mm | 204 x 194 x 169 | 26.8 MB | 0.21 mm / 0.027 mm |
  | 2 mm | 103 x 98 x 85 | 3.4 MB | 0.51 mm / 0.065 mm |

  The error is zero next to a flat face and is largest at edges and corners.

## Not done

- The tracker does not read `.sdf` files: there is no C++ reader and no ICP path that uses the field. The format is
  fixed here so that the reader can be written against it.
- No `.sdf` file is in the repository. At 1 mm it is 27 MB, so it would go in Git LFS or be generated after cloning.
