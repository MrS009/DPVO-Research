from yacs.config import CfgNode as CN

_C = CN()

# max number of keyframes
_C.BUFFER_SIZE = 4096

# bias patch selection towards high gradient regions?
_C.CENTROID_SEL_STRAT = 'RANDOM'

# VO config (increase for better accuracy)
_C.PATCHES_PER_FRAME = 80
_C.REMOVAL_WINDOW = 20
_C.OPTIMIZATION_WINDOW = 12
_C.PATCH_LIFETIME = 12

# threshold for keyframe removal
_C.KEYFRAME_INDEX = 4
_C.KEYFRAME_THRESH = 12.5

# camera motion model
_C.MOTION_MODEL = 'DAMPED_LINEAR'
_C.MOTION_DAMPING = 0.5

_C.MIXED_PRECISION = True

# Correlation-aware calibration of the learned edge weights before BA.
# Disabled by default so existing DPVO behavior is unchanged.
_C.CORR_WEIGHT_CALIBRATION = False
_C.CORR_WEIGHT_CALIBRATION_STRENGTH = 0.05
_C.CORR_WEIGHT_CALIBRATION_EPS = 1e-3
_C.CORR_WEIGHT_CALIBRATION_MIN_SCALE = 0.10
_C.CORR_WEIGHT_CALIBRATION_START_FRAME = 0
# Preserve the network's total BA confidence while redistributing it across edges.
_C.CORR_WEIGHT_CALIBRATION_PRESERVE_TOTAL = False

# Temporally limit the BA influence of newly created Patch cohorts. The learned
# network outputs and Patch sampling remain unchanged; only the weights supplied
# to BA are linearly promoted from INITIAL_SCALE to 1 over WARMUP_UPDATES.
_C.PATCH_COHORT_GATING = False
_C.PATCH_COHORT_GATING_MODE = "AGE_RAMP"
_C.PATCH_COHORT_GATING_WARMUP_UPDATES = 3
_C.PATCH_COHORT_GATING_INITIAL_SCALE = 0.25
_C.PATCH_COHORT_GATING_START_FRAME = 0

# Loop closure
_C.LOOP_CLOSURE = False
_C.BACKEND_THRESH = 64.0
_C.MAX_EDGE_AGE = 1000
_C.GLOBAL_OPT_FREQ = 15

# Classic loop closure
_C.CLASSIC_LOOP_CLOSURE = False
_C.LOOP_CLOSE_WINDOW_SIZE = 3
_C.LOOP_RETR_THRESH = 0.04

cfg = _C
