// Written by `python -m flow.export.constants` from flow/core/model.py, flow/core/rig.py and
// flow/reference/propose.py. Not edited by hand: change the value there and run it again (flow.tests compares).
constexpr int K1 = 32, CENTERS = 4, ORIENT = 32, K2 = CENTERS * ORIENT, NP = 512, NHINT = 16;
constexpr float SET_RADIUS = 0.16f, CELL = 0.03f;
constexpr double MIN_SCORE = 0.85, GROUP_M = 0.015, GROUP_DEG = 15.0, CENTER_M = 0.03;
constexpr int STRIDE = 2, MAX_CLOUD = 2 * (848 / STRIDE) * (480 / STRIDE), MIN_CELL_POINTS = 4;
