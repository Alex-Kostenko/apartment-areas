"""Constants for room typing (T26): caption vocabulary, fixture rules, geometry fallback."""
from __future__ import annotations

# Room types in the order captions are tried when one text names several rooms.
ROOM_TYPES = ("living", "kitchen", "bath", "wc", "hall", "storage", "outdoor", "other")

# Caption vocabulary per type, written without diacritics and in lower case.
ROOM_LABELS: dict[str, tuple[str, ...]] = {
    "living": ("zimmer", "wohnzimmer", "wohnen", "esszimmer", "schlafzimmer", "kinderzimmer",
               "studio", "living"),
    "kitchen": ("kuche", "kueche", "kitchen"),
    "bath": ("bad", "badezimmer", "dusche", "bath"),
    "wc": ("wc",),
    "hall": ("flur", "diele", "vorplatz", "entree", "korridor"),
    "storage": ("abstellraum", "abst", "abstell"),
    "outdoor": ("balkon", "loggia", "terrasse"),
}

# OCR noise tolerance: edit distance by label length. Short labels must match exactly, otherwise
# noise such as "AD" would read as "Bad".
LABEL_EXACT_MAX_LEN = 3
LABEL_ONE_EDIT_MAX_LEN = 5
LABEL_MAX_EDITS = 2
LABEL_MIN_TOKEN_LEN = 3

# Fixture kinds that type an unlabelled room, first matching rule wins (kinds are all required).
FIXTURE_RULES: tuple[tuple[frozenset[str], str], ...] = (
    (frozenset({"bathtub", "wc"}), "bath"),
    (frozenset({"stove"}), "kitchen"),
    (frozenset({"bathtub"}), "bath"),
    (frozenset({"wc", "basin"}), "bath"),
    (frozenset({"counter", "basin"}), "kitchen"),
)

# A narrow connector touching at least this many rooms is a hall.
HALL_MIN_TOUCHING_ROOMS = 3

# Fragment merge: a piece below this area or narrower than this width is not a room.
ROOM_MIN_M2 = 1.0
ROOM_MIN_WIDTH_M = 0.6
# An isolated fragment (no neighbour to merge into) below this area is unassigned, not a room.
ROOM_STUB_M2 = 0.1

# Neck split: a doorway between two room cores is this wide (shared border length, metres).
ROOM_NECK_MIN_M = 0.6
ROOM_NECK_MAX_M = 1.3

# Printed B.F. value replaces the measured area when within this relative tolerance (T26).
ROOM_PRINTED_TOL = 0.15
PRINTED_AREA_DECIMALS = 2

# Weight of outdoor rooms (balcony, loggia, terrace) in the flat total, WoFlV § 4 Nr. 4; 0.0 disables.
OUTDOOR_AREA_WEIGHT = 0.25
INDOOR_AREA_WEIGHT = 1.0

# Deskew OCR fallback for diagonal flats lacking kitchen/bath captions.
DESKEW_MIN_DEG = 3.0          # smaller skews are already read by the upright OCR
DESKEW_AXIS_AGREE_DEG = 10.0   # dominant angle further than this from the flat's own axis is ignored
DESKEW_MIN_CONF = 30.0        # rotated words below this confidence are noise
DESKEW_OVERLAP = 0.5          # share of the smaller box that makes two words the same word
DESKEW_MASK_MARGIN_M = 0.3    # context kept around the flat; everything else is blanked

# Hall geometry fallback: a connector narrower than this (clear width, metres).
ROOM_HALL_MAX_WIDTH_M = 1.8

# Outdoor exclusivity: no other flat's floor within this distance of the room (metres, covers a wall).
OUTDOOR_NEIGHBOUR_GAP_M = 0.5

# Bathtub cell: a small room mostly inside one detected tub is that tub interior, not a room.
TUB_CELL_INSIDE_SHARE = 0.6   # share of the small room lying inside the tub outline
TUB_CELL_MAX_M2 = 2.5         # larger rooms are never a tub interior
TUB_RING_M = 0.12             # immediate rim outside the tub outline; wider rings cross unrelated partitions
TUB_RING_MIN_SHARE = 0.6      # the enclosing room must own this share of the labelled ring
TUB_RING_OTHER_MAX_SHARE = 0.2  # any other room touching the ring stays below this share
