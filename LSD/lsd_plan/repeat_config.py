"""Constants for repeated-apartment silhouette matching (candidates only)."""
from __future__ import annotations

# Fixed common downsampling cell. Never derived from the shapes being compared.
CELL_M = 0.1

# Ownership spurs (strays, narrow attachments) thinner than this are masked before comparing.
SPUR_WIDTH_M = 0.5

# Largest rigid translation searched after aligning bounding boxes.
SEARCH_M = 0.3

# Conservative minimum IoU of two aligned silhouettes.
MIN_IOU = 0.94

# Absolute bounding-box dimension tolerance (between the tolerated 0.3 m scan strip and 0.6 m).
DIM_TOL_M = 0.45

# Ignore apartments whose silhouette is smaller than this (m2): too little evidence.
MIN_AREA_M2 = 4.0

# --- shape repair (comparison mask only) ---
# Gaps up to this width between pieces of one apartment are wall-width and get closed.
WALL_GAP_M = 0.5
# A piece (after closing) smaller than this share of the largest piece is a detached sliver.
MAJOR_PIECE_FRAC = 0.1

# --- interior wall evidence (independent of the silhouette) ---
# Perimeter band ignored on both sides: exterior and party walls are not interior evidence.
PERIMETER_BAND_M = 0.5
# Shortest straight run kept as a persistent interior wall track.
MIN_STROKE_M = 0.8
# Cell coverage (of the downsampled grid) for a wall stroke pixel block to count as track.
TRACK_CELL_FILL = 0.2
# Scan-offset tolerance between corresponding tracks.
TRACK_TOL_M = 0.2
# Minimum track area (m2, downsampled grid) per apartment, else evidence is absent.
MIN_TRACK_AREA_M2 = 0.3
# Minimum fraction of one apartment's tracks lying on the other's, in both directions.
MIN_TRACK_MATCH = 0.8
# With such evidence the contour may mismatch by up to this share of the larger silhouette.
MAX_EVIDENCE_MISMATCH = 0.055

# --- wall-supported matching only (geometry-only keeps DIM_TOL_M) ---
# Broad prefilter: bbox extent or silhouette area may differ by this share of the smaller one
# (a stray owned spur can enlarge a bbox). Overlap, area and wall checks do the real rejection.
WALL_DIM_TOL_FRAC = 0.25
# Unilateral extra track (dark/red scan): with an actual outline IoU at least this high,
# a weaker min coverage is accepted as long as the other direction is strong.
RELAXED_OUTLINE_IOU = 0.98
RELAXED_TRACK_MIN = 0.76
RELAXED_TRACK_MAX = 0.90
# Near-exact outline only: scan cropping can shift/remove noisy red runs, so correspondence is
# retried once with this larger bounded tolerance before applying the relaxed bounds.
RELAXED_TRACK_TOL_M = 0.4

# --- layout consensus of repeated apartment totals (T27) ---
# Largest relative distance of one member total from the group mean; wider groups abstain.
CONSENSUS_MAX_SPREAD = 0.06
# Measured indoor area (m2, weighted) a member needs to absorb its share of the difference.
CONSENSUS_MIN_FLEX_M2 = 5.0
# Largest relative change of any single measured room.
CONSENSUS_MAX_ROOM_SCALE = 0.15
# A member's reported total must equal the sum of its rooms within this (m2).
CONSENSUS_SUM_TOL_M2 = 0.01
