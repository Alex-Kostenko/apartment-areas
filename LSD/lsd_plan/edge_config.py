"""Thresholds for room corners and wall interiors in the fill (T25)."""

# Wedges cut off a room corner by a door chord or an exterior seal (not by wall ink).
CUT_CORNER_MAX_M2 = 0.35          # larger leftovers are closets or landings, not corners
CUT_CORNER_MIN_WIDTH_M = 0.12     # inscribed width; wall cavities are narrower
CUT_CORNER_MAX_ASPECT = 4         # area <= aspect * width²: a wedge, not a strip

# Paper between two straight parallel wall lines (cavity, hatched core) is wall.
WALL_CAVITY_LINE_M = 0.9          # straight wall-line run bounding a cavity; door leaves are shorter
WALL_CAVITY_RETURN_M = 0.40       # shorter return joining a confirmed facade wall
WALL_CAVITY_RETURN_GAP_M = 0.13   # short end of a scan line can have a larger break
WALL_CAVITY_LINE_GAP_M = 0.05     # scan breaks bridged along the line
WALL_CAVITY_LINE_MAX_THICK_M = 0.09  # thicker ink across the run is a wall core or a word
WALL_CAVITY_WIDTH_M = 0.28        # paper this wide between two lines is wall; wider gaps are floor
WALL_CAVITY_STEP_PX = 2           # split of the width between the two sides, sampled every this many px
WALL_CAVITY_FIXTURE_MARGIN_M = 0.10  # bathtub and basin rims are fixtures, not walls
WALL_CAVITY_RIM_HOLE_M2 = (0.4, 2.0)  # paper cell closed by ink alone: a bathtub, not a room
