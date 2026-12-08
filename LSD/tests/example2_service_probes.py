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
}
