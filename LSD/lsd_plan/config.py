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
OCR_LABEL_SIMILARITY = 0.78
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
TINY_ROOM_M2 = 3.0
