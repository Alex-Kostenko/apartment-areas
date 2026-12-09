"""Thresholds for confirming the second run of a two-run stair from raster ink (T19)."""

STAIR_PARTNER_COVER = 0.5          # a row this inked across the run width is a tread line
STAIR_PARTNER_EDGE_MARGIN = 0.1    # share of the tread width skipped at each end (stringers, walls)
STAIR_PARTNER_MATCH_SHARE = 0.8    # share of the found flight's treads repeated beside it
STAIR_PARTNER_SOLID_RATIO = 2.0    # more inked rows than this times the flight's is a wall or hatch
STAIR_PARTNER_OFFSET_STEP_M = 0.05  # step of the centre-to-centre offsets tried across the treads

STAIR_EXIT_JAMB_REACH_M = 0.25
STAIR_EXIT_OVERLAP_M = 0.12
STAIR_EXIT_MAX_M = 1.05
STAIR_EXIT_MIN_M = 0.35
STAIR_EXIT_WIDTH_MIN_M = 0.70
STAIR_EXIT_JAMB_GAP_M = 0.12
