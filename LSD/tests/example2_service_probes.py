"""Example 2 bathroom and kitchen floor coordinates at 70 px/m."""

# Bathrooms (W.C./Bad) left out of every flat although their fixtures are drawn (T17): floor points.
BATHROOM_FLOORS = {
    "A12 W.C./Bad": (6741, 1414),
    "A13 W.C./Bad": (7015, 1411),
    "A14 W.C./Bad (right wing)": (7592, 1170),
}


# Floor patches in every kitchen and bathroom, including the lower A4 and both rotated wings.
SERVICE_FLOORS = {
    "A1": ((1125, 917), (922, 861)),
    "A2": ((1309, 1148), (1504, 1233)),
    "A3": ((2058, 1450), (1846, 1525)),
    "A4": ((2290, 1980), (2095, 1947)),
    "A5": ((2337, 1450), (2520, 1530)),
    "A6": ((3155, 1455), (2920, 1510)),
    "A7": ((3430, 1455), (3640, 1522)),
    "A8": ((4259, 1463), (4063, 1520)),
    "A9": ((4535, 1456), (4738, 1515)),
    "A10": ((5375, 1440), (5136, 1505)),
    "A11": ((5635, 1452), (5870, 1525)),
    "A12": (BATHROOM_FLOORS["A12 W.C./Bad"], (6517, 1515)),
    "A13": (BATHROOM_FLOORS["A13 W.C./Bad"], (7174, 1516)),
    "A14": (BATHROOM_FLOORS["A14 W.C./Bad (right wing)"], (7490, 1404)),
    "A15": ((7851, 997), (7940, 851)),
}
SERVICE_GAPS = {
    "A1 kitchen entrance wedge": ("A1", (890, 964)),
    "A5 floor beside bathtub": ("A5", (2336, 1540)),
    "A12 floor beside bathtub": ("A12", (6741, 1510)),
    "A13 floor below the WC": ("A13", (7010, 1460)),
    "A14 floor beside bathtub": ("A14", (7643, 1266)),
    # T22: closet off A3's hall at the joint with the left wing (white up to 4ab50f2)
    "A3 closet by the wing wall": ("A3", (1656, 1675)),
    "A3 closet inner corner": ("A3", (1620, 1640)),
}


# Clear 5×5 patches between glazing and the wall face, covering sections 6–12.
WINDOW_NICHES = {
    "A1 W.C. window (left wing)": (1150, 845),
    "A1 W.C. inner recess (left wing)": (1156, 855),
    "A2 W.C. window (left wing)": (1376, 1052),
    "A2 kitchen window (left wing)": (1522, 1156),
    "A3 W.C. window": (2032, 1398),
    "A3 kitchen window": (1867, 1399),
    "A4 Zimmer 1 window (lower facade)": (1952, 2257),
    "A5 W.C. window": (2345, 1398),
    "A5 kitchen window": (2515, 1398),
    "A6 kitchen window": (2953, 1398),
    "A7 Zimmer 2 window (lower facade)": (3580, 2137),
    "A8 kitchen window": (4069, 1395),
    "A9 Zimmer 1 window (lower facade)": (5030, 2250),
    "A10 W.C. window": (5362, 1392),
    "A11 W.C. window": (5674, 1388),
    "A12 kitchen window": (6538, 1389),
    "A13 Zimmer 4 window (lower facade)": (7054, 2131),
    "A14 kitchen window (right wing)": (7421, 1293),
    "A15 W.C. window (right wing)": (7760, 930),
    "A15 kitchen window (right wing)": (7883, 811),
}


# Paper on the room side of stairwell walls (T20). Main-block slivers use pixel probes.
STAIRWALL_STRIPS = {
    "A1 bath upper (left wing)": ((1152, 915), 2),
    "A1 bath lower (left wing)": ((1100, 982), 2),
    "A2 bath (left wing)": ((1234, 1147), 2),
    "A3 bath": ((2087, 1500), 0),
    "A5 bath": ((2294, 1497), 2),
    "A6 bath": ((3189, 1523), 0),
    "A7 bath": ((3394, 1518), 0),
    "A9 bath": ((4513, 1539), 0),
    "A10 bath": ((5414, 1485), 0),
    "A12 bath": ((6760, 1501), 2),
    "A14 bath (right wing)": ((7679, 1203), 2),
    "A15 bath (right wing)": ((7806, 1032), 2),
}

STAIRWELL_CLEAR = {
    "left wing wall core": (1165, 926),
    "right wing wall core": (7793, 1047),
    "main block wall core": (2282, 1497),
    "left wing flight": (1230, 1034),
    "left wing landing": (1175, 1145),
    "right wing landing": (7615, 1100),
    "main block landing": (2180, 1690),
}


# Комірки кухонного ряду (мийка, стільниця) в інших секціях і крилах (T14), центри комірок
KITCHEN_CELLS = {
    "A2 sink (left wing)": (1395, 1168),
    "A6 plain counter cell": (3038, 1569),
    "A8 counter top": (4148, 1440),
    "A8 sink": (4153, 1478),
    "A10 sink": (5263, 1448),
    "A11 counter top": (5761, 1455),
    "A11 counter low": (5758, 1572),
    "A13 sink": (7109, 1455),
}


# Області для перевірки «краї заливки йдуть уздовж стін»: (x0, y0, x1, y1)
ROIS = {
    "main A3": ((1850, 1350, 2300, 1750), "main"),
    "left wing": ((600, 700, 1700, 1700), "wing"),
    "right wing": ((7400, 500, 8800, 1800), "wing"),
}
# Кухонні столи вздовж стіни (A3), центри комірок
COUNTER_CELLS = [(1940, 1435), (1940, 1555), (1940, 1595), (1940, 1635)]
