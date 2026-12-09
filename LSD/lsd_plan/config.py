"""Усі пороги — у метрах (`*_M`), кутах (`*_DEG`) або безрозмірні. У пікселі перераховує `Scale.px`."""
from __future__ import annotations

# --- відрізки ---
SEGMENT_MIN_LEN_M = 0.25          # коротші відрізки — шум/текст
DOMINANT_ANGLE_MIN_SHARE = 0.08   # частка сумарної довжини, щоб кут вважався окремим «крилом»
ANGLE_BIN_DEG = 0.5
PARALLEL_TOL_DEG = 3.0

# --- пари паралельних ліній (порожні стіни) ---
PAIR_GAP_MIN_M = 0.055            # відстань між лініями (світло між ними)
PAIR_GAP_MAX_M = 0.5
PARTITION_GAP_MAX_M = 0.16        # тонка перегородка; більше — несуча стіна
PAIR_MIN_LEN_M = 1.2
PAIR_STUB_MIN_LEN_M = 0.4         # короткий відрізок — лише якщо торкається довгої смуги
PAIR_TOUCH_M = 0.06
PAIR_MIN_OVERLAP = 0.6            # частка перекриття проєкцій двох відрізків
PAIR_MAX_LINES = 3                # ланцюг із 2–3 ліній; 4+ — вікно
FIXTURE_RING_MAX_M2 = 2.5         # a band ring enclosing this little area is a bathtub/tray rim
CHAIN_SPLIT_RATIO = 1.4           # 3-line chain with one gap this much wider: thin wall + fixture line
LINE_MIN_THICK_M = 0.025          # скани: лінія 1–2 px

# --- стіни й кімнати ---
STRUCTURAL_MIN_EXT_M = 1.6        # зв'язне чорнило довше за це — стіна
STRUCTURAL_THICK_M = 0.12
OPENING_MAX_M = 1.3               # двері/арки до цієї ширини закриваємо
MIN_ROOM_M2 = 1.0
OUTSIDE_TOUCH_FRAME = True
FURNITURE_FILL_M = 0.2
HOLE_MAX_M2 = 4.0
WINDOW_LINES = 4

# --- масштаб ---
DEFAULT_PAPER_SCALE = 100.0
RENDER_PX_PER_M = 70.0            # растеризація PDF ≈ 70 px/м на папері 1:100
MAX_UPLOAD_BYTES = 50 * 1024 * 1024

# --- OCR, grouping and overlays ---
OCR_TIMEOUT_SECONDS = 30
# Tesseract languages by preference; "deu+eng" needs both models (German labels, Latin digits/units).
OCR_LANGUAGES = ("deu", "eng")
OCR_LABEL_SIMILARITY = 0.78
# An apartment ID printed on the plan (A12) is taken only from confident OCR, not from scan speckles.
OCR_ID_MIN_CONFIDENCE = 60.0
OCR_AREA_TOKEN_GAP_HEIGHT_RATIO = 2.0
PRINTED_AREA_REL_TOL = 0.10
OVERLAY_ALPHA = 0.35

# --- plan ingestion, ink cleanup, and exterior ---
ASSUMED_RASTER_DPI = 150.0
INK_MIN_COMPONENT_PX = 3
INK_ADAPTIVE_BLOCK_PX = 31
INK_ADAPTIVE_CONTRAST = 5
OUTSIDE_MAX_SHARE = 0.80

# --- додано segments/orientation/pairs ---
LINE_GAP_M = 0.16                 # розрив лінії (скан), який склеюємо
SPECKLE_SHORT_M = 0.45            # відрізки коротші за це — кандидати в «крапки»
SPECKLE_CELL_M = 0.4              # комірка підрахунку щільності
SPECKLE_MIN_COUNT = 10            # стільки коротких у 3x3 комірках — шум
SEG_TILE_PX = 2048                # плитка для LSD на великих кадрах
SEG_TILE_OVERLAP_PX = 96
SEG_TILE_TRIGGER_PX = 3072
ANGLE_PEAK_WINDOW_DEG = 3.0       # півширина піка при уточненні/придушенні
PAIR_INK_MAX_FRAC = 0.15          # частка чорнила посеред смуги, вище — не порожня стіна
STRUCTURAL_OPEN_M = 0.03          # лише прибирає крапки; стіни скану — тонкі контури

# --- exterior leak recovery ---
EXTERIOR_SEAL_M = 0.65
EXTERIOR_MAX_M2 = 200.0
EXTERIOR_MIN_COMPACTNESS = 0.50   # occupied fraction of the bounding box

OPENING_ROOM_TOUCH_M = 0.06       # dilation radius for opening contact with room labels
OPENING_CONTACT_CORE_M = 0.07     # thinner room fingers (pores of stippled walls) make no contact
TINY_ROOM_M2 = 3.0

# --- stairs ---
STAIR_TREAD_FRAGMENT_MIN_M = 0.25
STAIR_TREAD_WIDTH_MIN_M = 0.9
STAIR_TREAD_WIDTH_MAX_M = 1.65
STAIR_TREAD_PITCH_MIN_M = 0.25
STAIR_TREAD_PITCH_MAX_M = 0.35
STAIR_TREAD_PITCH_STEP_M = 0.01
STAIR_TREAD_POSITION_TOL_M = 0.075
STAIR_TREAD_ALIGNMENT_M = 0.65
STAIR_TREAD_COUNT_MIN = 7
STAIR_TREAD_COUNT_MAX = 18
STAIR_RUN_SIDE_PAD_M = 0.30
STAIR_LANDING_PAD_M = 1.50
STAIR_COMMON_SHARE = 0.5
STAIR_RUN_DUPLICATE_SHARE = 0.5

# --- apartment grouping plausibility ---
APARTMENT_MIN_M2 = 30.0           # smaller groups are fragments to attach to a neighbour
APARTMENT_MAX_M2 = 130.0          # larger groups are split along the thickest walls
FRAGMENT_M2 = 8.0                 # fragments this small may cross even a party wall
PARTY_WALL_M = 0.30               # median wall thickness at or above this separates flats
SPLIT_MIN_THICK_M = 0.20          # only walls at least this thick may be cut when splitting
BOUNDARY_MAX_GAP_M = 0.8          # rooms facing each other across a wall run shorter than this
BOUNDARY_MIN_LEN_M = 0.3          # shared boundary shorter than this is a corner touch
SPLIT_LINE_MAX_M = 0.05           # rooms parted by a thinner single line (fixture outline) are one space
STAIR_TREAD_GAP_TOL_M = 0.055
STAIR_PAIRED_TREAD_COUNT_MIN = 5
STAIR_PAIRED_RUN_MIN_OFFSET_M = 0.85
STAIR_PAIRED_RUN_MAX_OFFSET_M = 1.55
STAIR_PAIRED_RUN_END_TOL_M = 0.5
STAIR_CORE_WALL_MARGIN_M = 0.15   # wall runs this close to a tread end are stringers, not dividers
STAIR_CORE_WALL_SHARE = 0.8       # a wall covering this share of a comb lengthwise splits it
STAIR_BARRIER_CLOSE_M = 0.08      # closes hatching so hatched walls bound the landing allowance
STAIR_CORE_TOUCH_M = 0.08         # landing space this close to a flight (across a tread line) belongs to it
STAIR_SIDE_WALL_RUN_M = 0.45      # minimum wall run parallel to a flight

# --- input and execution limits ---
MAX_PIXELS = 60_000_000
MAX_CONCURRENT = 2
PAPER_SCALE_RANGE = (10.0, 5000.0)
PX_PER_M_RANGE = (5.0, 400.0)
# OCR runs on full-resolution tiles (small handwritten labels vanish when a sheet is shrunk);
# the overlap must exceed the widest label so that one tile sees each label whole.
OCR_MAX_SIDE_PX = 16000
OCR_TILE_PX = 2400
OCR_TILE_OVERLAP_PX = 240
OCR_WORKERS = 4
OCR_STDERR_MAX_CHARS = 300

# --- wing junctions and wider facade breaks ---
EXTERIOR_RECOVERY_SEAL_M = 1.90
EXTERIOR_RECOVERY_MIN_M2 = 8.0
MIN_ROOM_INRADIUS_M = 0.14
PARTY_OPENING_MIN_CONTACT_RATIO = 0.50
FRAGMENT_PARTITION_PREFERENCE_M = 0.12

# --- overlay boundaries ---
FILL_EDGE_TRIM_M = 0.055
FILL_EDGE_INK_REACH_M = 0.03
FILL_EDGE_INK_MAX_GRAY = 155
FILL_EDGE_EXTERIOR_REACH_M = 0.25
FILL_HOLE_SLIVER_WIDTH_M = 0.22
FILL_HOLE_SLIVER_ASPECT = 8
FILL_POCKET_AREA_M2 = (0.12, 1.6)
FILL_POCKET_MIN_WIDTH_M = 0.25
FILL_POCKET_MAX_ASPECT = 4
FILL_POCKET_CONTACT_M = 0.14
FILL_POCKET_MIN_CONTACT_SHARE = 0.28
FILL_POCKET_MIN_OWNER_SHARE = 0.75
FILL_LINE_CLOSE_M = 0.04          # outline ink this thin inside one apartment's fill is painted
FILL_POCKET_ROUNDS = 4            # cells boxed in by assigned cells are settled in later rounds

# --- swing doors and faint linework ---
DOOR_RADIUS_M = (0.60, 1.20)
DOOR_DETECTION_PX_PER_M = 32.0
DOOR_HOUGH_EDGE_THRESHOLD = 80
DOOR_HOUGH_VOTES = 12
DOOR_ARC_SAMPLES = 12
DOOR_ARC_MIN_SHARE = 0.75
DOOR_ARC_TOL_M = 0.065
DOOR_JAMB_REACH_M = 0.16
DOOR_JAMB_SUPPORT_M = 0.12
DOOR_JAMB_COLLINEAR_TOL_M = 0.015  # wall dilation for jamb support (1 px at 70 px/m)
DOOR_JAMB_PARALLEL_M = 0.07  # parallel jamb lines sampled each side of the axis (offset wall faces)
DOOR_JAMB_MIN_SUPPORT_SHARE = 0.8  # share of the support span (1x..3x support) that must be wall
DOOR_BRIDGE_THICK_M = 0.06
DOOR_ARC_INSIDE_ANGLES_DEG = (12, 78)
COLOR_WALL_MIN_CHROMA = 12
COLOR_WALL_MIN_RUN_M = 1.6
COLOR_WALL_INTERRUPTION_M = 0.06
# Caption-driven grouping (CAD drawings, example1): most indoor rooms of at least 4 m² carry a B.F. caption.
# Measured: example1 0.75-0.95, the old scan example2 0.26-0.30 once OCR reads it at full resolution.
FLOOR_CAPTION_ROOM_MIN_M2 = 4.0
FLOOR_PLAN_MIN_CAPTION_COVERAGE = 0.6
MAX_UNPUNCTUATED_FLOOR_M2 = 65.0
LIVING_ANCHOR_MIN_M2 = 20.0
FAINT_WALL_ADAPTIVE_CONTRAST = 6
DOOR_LEAF_MIN_SHARE = 0.85
COLOR_WALL_DRAWING_MIN_SHARE = 0.04

PAIR_PROFILE_RADIUS_M = 0.24
PAIR_PROFILE_MAX_GAP_M = 0.10
LINE_PROFILE_MIN_INK = 0.70
LINE_PROFILE_MAX_THICK_M = 0.045

# --- local wall-orientation zones (directional closings act only along local walls) ---
ZONE_PX_PER_M = 35.0              # resolution of the zone map
ZONE_RUN_M = 1.0                  # straight wall run that defines a local orientation
ZONE_MARGIN_M = 0.25              # a family also governs where its walls are this much farther
DOUBLE_WALL_MAX_M = 0.20          # a doorway in a thinner double-line wall is filled across
BRIDGE_CLEARANCE_PX = 2           # edge bridges outside a zone keep this clearance from parallel ink

# --- outdoor strips ---
TERRACE_WALL_SAMPLE_M = 0.32
TERRACE_EDGE_INK_M = 0.06
TERRACE_MIN_EDGE_M = 1.6
TERRACE_EDGE_SHARE = 0.35
TERRACE_MIN_ASPECT = 1.5

# --- glazed recesses at exterior walls ---
WINDOW_OUTLINE_GAPS_M = (0.03, 0.045, 0.06)  # closing radii for gaps in the scan linework
WINDOW_FAINT_MAX_GRAY = 190
WINDOW_EXTERIOR_REACH_M = 0.34
WINDOW_SPAN_M = (0.50, 2.7)
WINDOW_DEPTH_M = (0.075, 0.48)
WINDOW_MIN_ASPECT = 2.25
WINDOW_MIN_RECTANGULARITY = 0.62
WINDOW_ALIGNMENT_DEG = 8.0
WINDOW_GLASS_GAP_M = 0.045
WINDOW_GLASS_DEPTH_M = (0.10, 0.27)
WINDOW_INNER_REACH_M = (0.085, 0.24)
WINDOW_OUTWARD_SAMPLE_M = 0.16
WINDOW_EXTERIOR_SHARE = 0.50
WINDOW_RAIL_TOL_M = 0.015
WINDOW_RAIL_SHARE = 0.60
WINDOW_FLOOR_SAMPLE_M = 0.085
WINDOW_FLOOR_SHARE = 0.55
WINDOW_SHOULDER_M = (0.10, 0.24)
WINDOW_JAMB_TOL_M = 0.13
WINDOW_JAMB_SHARE = 0.40

# --- glazed frames drawn across a wall between two rooms ("Fenster") ---
GLAZING_SPAN_M = (0.80, 2.2)       # clear glass strip between the jamb boxes
GLAZING_DEPTH_M = (0.13, 0.30)     # wider than the core of a thin wall
GLAZING_MIN_ASPECT = 4.0
GLAZING_JAMB_AREA_M2 = (0.03, 0.20)  # closed jamb box at each end of the strip
GLAZING_JAMB_GAP_M = 0.08          # jamb line between the strip and its box
GLAZING_LINE_SHARE = 0.40          # a dashed frame line covers this share of the span
GLAZING_LINE_GAP_M = 0.12          # paper between frame lines; the floor is wider
GLAZING_SHOULDER_M = (0.03, 0.15)  # the outermost line runs past the strip ends
GLAZING_SHOULDER_SHARE = 0.60
GLAZING_OUTLINE_SHARE = 0.80       # the outermost line is solid, unlike a caption below it
GLAZING_REACH_M = 0.45             # frame lines beyond the strip on one side
GLAZING_MIN_LINES = 4              # frame lines on both sides, outlines included

from .fixture_config import *  # noqa: F403
from .edge_config import *  # noqa: F403,E402
