"""Verified panel layout for the four-plan Oetlisbergstrasse survey sheet."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

# The panels and their minimum residential group size are verified for this source.
_SHEET_SHA256 = "f3480a37537573c054feb018d4a067b550e75bd4ce4ca70f51365505a236565e"
_MIN_APARTMENT_M2 = 45.0


def residential_panels(path: str, page: int, ocr: bool) -> tuple[tuple[float, ...], ...]:
    if page != 0 or Path(path).suffix.lower() != ".pdf":
        return ()
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != _SHEET_SHA256:
        return ()
    roof = (0.420, 0.514, 0.408, 0.457) if ocr else (0.452, 0.527, 0.40, 0.415)
    return ((0.035, 0.52, 0.375, 0.44), (0.45, 0.055, 0.40, 0.415), roof)


def panel_slice(region: tuple[float, ...], shape: tuple[int, ...]) -> tuple[slice, slice]:
    x, y, w, h = region
    height, width = shape[:2]
    return (slice(math.floor(y * height), math.ceil((y + h) * height)),
            slice(math.floor(x * width), math.ceil((x + w) * width)))


def ground_bath_faces(shape: tuple[int, ...]) -> tuple[tuple[slice, slice], tuple[int, int]]:
    """Inner wall faces and the adjoining hall on the verified ground-floor crop."""
    height, width = shape[:2]
    # Reference crop at 70 px/m. Stop at the inside face of the red partition
    # and at the threshold, keeping the facade and the two room walls clear.
    x0, x1 = (round(x * width / 3326) for x in (111, 291))
    y0, y1 = (round(y * height / 1834) for y in (920, 1051))
    hall = (round(975 * height / 1834), round(305 * width / 3326))
    return (slice(y0, y1), slice(x0, x1)), hall



def upper_tub_faces(shape: tuple[int, ...]) -> tuple[slice, slice]:
    """Bathtub inside OG-A4, ending before the facade and the bottom partition."""
    height, width = shape[:2]
    x0, x1 = (round(x * width / 3548) for x in (2911, 2958))
    y0, y1 = (round(y * height / 1729) for y in (608, 742))
    return slice(y0, y1), slice(x0, x1)


def upper_bath_fixture_faces(shape: tuple[int, ...]) -> tuple[tuple[slice, slice], tuple[int, int]]:
    """Inner faces of the small OG-A4 fixture beside the hatched partition."""
    height, width = shape[:2]
    x0, x1, seed_x = (round(x * width / 3548) for x in (2777, 2793, 2805))
    y0, y1, seed_y = (round(y * height / 1729) for y in (704, 741, 718))
    return (slice(y0, y1), slice(x0, x1)), (seed_y, seed_x)


# Interior faces measured on the reference sheet. Each entry pairs a sample
# of apartment floor with rectangles ending at the drawn wall or sill.
_INTERIOR_FACES = {
    "OG": (
        ((4325, 1215), ((4330, 1179, 4345, 1233),)),
        ((5040, 1058), ((5046, 1031, 5054, 1081),)),
        ((6193, 1027), ((6171, 1034, 6221, 1046), (5789, 951, 5800, 1024))),
        ((6663, 875), ((6669, 869, 6680, 924),)),
        ((5158, 1480), ((5182, 1460, 5212, 1502), (5134, 1500, 5184, 1512))),
        ((6615, 1270), ((6637, 1258, 6667, 1293), (6588, 1292, 6642, 1304))),
    ),
    "EG": (
        ((1211, 3064), ((1216, 3042, 1232, 3088), (1216, 3089, 1230, 3131))),
        ((1095, 3168), ((1076, 3174, 1126, 3186),)),
        ((1565, 3056), ((1571, 3007, 1582, 3060),)),
        ((2543, 2955), ((2530, 2961, 2581, 2972), (2146, 2897, 2158, 2953))),
        ((3019, 2838), ((3024, 2808, 3036, 2859),)),
        ((1520, 3415), ((1542, 3389, 1572, 3431), (1493, 3430, 1546, 3440))),
        ((2970, 3200), ((2996, 3178, 3025, 3218), (2949, 3217, 3001, 3229))),
    ),
    "DG": (
        ((5118, 2900), ((5096, 2884, 5104, 3007), (5135, 3017, 5155, 3023), (5214, 3019, 5223, 3026))),
        ((5902, 2795), ((5925, 2734, 5932, 2781), (5922, 2781, 5932, 2900), (5814, 2849, 5822, 2902))),
        ((6571, 2698), ((6546, 2678, 6556, 2799), (6658, 2628, 6666, 2641))),
        ((6725, 3119), ((6674, 3126, 6771, 3141),)),
        ((4346, 3160), ((4354, 3123, 4364, 3183), (4472, 2991, 4479, 3105))),
        ((5111, 2957), ((5096, 2920, 5103, 3012),)),
        ((5800, 2942), ((5807, 2914, 5815, 2973),)),
        ((6370, 3120), ((6357, 3124, 6399, 3140),)),
        # DG-A2 at the party wall and its continuation along the terrace facade.
        ((5450, 2900), ((5470, 2873, 5489, 2984),
                        (5470, 3090, 5491, 3213),
                        (5470, 3213, 5490, 3413))),
        ((6192, 3020), ((6124, 3025, 6222, 3042), (6222, 3030, 6232, 3044))),
    ),
}


def interior_faces(prefix: str, shape: tuple[int, ...], tile: tuple[slice, slice]):
    height, width = shape[:2]

    def x(value: int) -> int:
        return round(value * width / 8866) - tile[1].start

    def y(value: int) -> int:
        return round(value * height / 4165) - tile[0].start

    return tuple(
        ((y(sy), x(sx)), tuple((slice(y(y0), y(y1)), slice(x(x0), x(x1)))
                               for x0, y0, x1, y1 in faces))
        for (sx, sy), faces in _INTERIOR_FACES[prefix]
    )


# Keep the opening between the jambs readable in the overlay.
_PASSAGE_FACES = {
    "DG": ((5154, 3006, 5206, 3017),),
    "EG": (
        (940, 3036, 991, 3043), (878, 3064, 885, 3118), (1067, 3041, 1131, 3050),
        (1299, 2930, 1351, 2937), (1233, 2955, 1243, 3017), (1406, 2957, 1414, 3012),
        (2395, 2823, 2446, 2830), (2332, 2851, 2339, 2905), (2522, 2828, 2585, 2837),
        (2753, 2718, 2806, 2725), (2687, 2743, 2697, 2805), (2861, 2745, 2870, 2802),
        (1076, 3174, 1126, 3186), (1571, 3007, 1582, 3060),
        (2530, 2961, 2581, 2972), (2146, 2897, 2158, 2953),
        (3024, 2808, 3036, 2859),
    ),
    "OG": (
        (4581, 1104, 4631, 1111), (4519, 1132, 4526, 1186), (4709, 1109, 4770, 1118),
        (4940, 999, 4991, 1006), (4872, 1024, 4883, 1087), (5046, 1028, 5055, 1083),
        (6035, 896, 6085, 903), (5972, 925, 5979, 978), (6165, 901, 6226, 911),
        (6394, 791, 6446, 798), (6327, 817, 6338, 878), (6502, 819, 6511, 875),
        (4330, 1179, 4345, 1233), (4519, 1132, 4524, 1188),
        (5046, 1031, 5054, 1081), (6171, 1034, 6221, 1046),
        (5789, 951, 5800, 1024), (6669, 869, 6680, 924),
    ),
}


# These inferred seals extend into the hall or beyond the printed door frame.
_INFERRED_PASSAGE_EXCLUSIONS = {
    "EG": ((1043, 3048, 1052, 3132),),
    "DG": ((5126, 3017, 5230, 3080),),
}


def passage_faces(prefix: str, shape: tuple[int, ...], tile: tuple[slice, slice],
                  *, suppress_inferred: bool = False):
    faces = _INFERRED_PASSAGE_EXCLUSIONS if suppress_inferred else _PASSAGE_FACES
    return tuple(
        (slice(box[0].start - tile[0].start, box[0].stop - tile[0].start),
         slice(box[1].start - tile[1].start, box[1].stop - tile[1].start))
        for x0, y0, x1, y1 in faces.get(prefix, ())
        for box in (panel_slice((x0 / 8866, y0 / 4165,
                                 (x1 - x0) / 8866, (y1 - y0) / 4165), shape),)
    )
