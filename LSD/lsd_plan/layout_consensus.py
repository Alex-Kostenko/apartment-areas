"""Consensus of apartment totals inside proven repeat groups (T27).

Input groups come from ``repeat_layouts`` (same scale, outline and interior evidence found
separately); no benchmark value is ever used. The independent T26 totals of the members are
averaged (arithmetic mean) and every member is moved onto that target, so repeats display one
identical total. Only measured indoor rooms absorb the difference, each in proportion to its
own weighted area. Printed B.F. rooms, outdoor rooms and weights stay as they are, and
``measured_m2`` always keeps the raster measurement. A changed room gets source ``layout``.

A group abstains (members returned untouched, reason in the metadata) when any member lacks
usable measured flexibility, has unsupported or inconsistent data, when the spread of the
totals is implausible, or when the groups conflict. Nothing is rounded.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace

from . import room_config as RC
from .repeat_config import (CONSENSUS_MAX_ROOM_SCALE, CONSENSUS_MAX_SPREAD, CONSENSUS_MIN_FLEX_M2,
                            CONSENSUS_SUM_TOL_M2)
from .room_sum import weighted_total
from .types import Apartment, RoomArea

_SOURCES = ("measured", "printed")


def _flexible(room: RoomArea) -> bool:
    return room.source == "measured" and room.weight == RC.INDOOR_AREA_WEIGHT and room.type != "outdoor"


def _flex_area(apartment: Apartment) -> float:
    return float(sum(r.area_m2 * r.weight for r in apartment.room_areas if _flexible(r)))


def _member_problem(apartment: Apartment) -> str | None:
    """Reason a member cannot take part, or None."""
    if not apartment.room_areas:
        return "member without rooms"
    if apartment.layout_group is not None:
        return "member already adjusted"
    for room in apartment.room_areas:
        if room.source not in _SOURCES:
            return f"unsupported room source {room.source!r}"
        if not (math.isfinite(room.area_m2) and math.isfinite(room.weight)) or room.area_m2 <= 0:
            return "non-finite or non-positive room area"
    if abs(weighted_total(apartment.room_areas) - apartment.area_m2) > CONSENSUS_SUM_TOL_M2:
        return "total differs from the sum of rooms"
    if _flex_area(apartment) < CONSENSUS_MIN_FLEX_M2:
        return "no usable measured indoor flexibility"
    return None


def _scale_factor(apartment: Apartment, target: float) -> float:
    flex = _flex_area(apartment)
    return 1.0 + (target - apartment.area_m2) / flex


def _adjust_rooms(apartment: Apartment, target: float) -> tuple[RoomArea, ...]:
    """New rooms whose weighted sum is exactly ``target`` (last flexible room closes the sum)."""
    factor = _scale_factor(apartment, target)
    rooms = [replace(r, area_m2=r.area_m2 * factor, source="layout") if _flexible(r) else r
             for r in apartment.room_areas]
    last = max(i for i, r in enumerate(rooms) if _flexible(apartment.room_areas[i]))
    rest = sum(r.area_m2 * r.weight for i, r in enumerate(rooms) if i != last)
    rooms[last] = replace(rooms[last], area_m2=(target - rest) / rooms[last].weight)
    return tuple(rooms)


def _verdict(members: list[Apartment]) -> tuple[str | None, float, float]:
    """(abstain reason, target, spread) of a group of members."""
    for apartment in members:
        problem = _member_problem(apartment)
        if problem:
            return f"{apartment.id}: {problem}", 0.0, 0.0
    totals = [a.area_m2 for a in members]
    target = float(sum(totals) / len(totals))
    spread = max(abs(t - target) for t in totals) / target
    if spread > CONSENSUS_MAX_SPREAD:
        return "spread of totals implausible", target, spread
    if any(abs(_scale_factor(a, target) - 1.0) > CONSENSUS_MAX_ROOM_SCALE for a in members):
        return "room change too large", target, spread
    return None, target, spread


def _conflicts(groups: Sequence[Sequence[int]], count: int) -> set[int]:
    """Indexes of groups that are malformed or share an apartment with another group."""
    owners: dict[int, list[int]] = {}
    bad: set[int] = set()
    for g, group in enumerate(groups):
        if len(set(group)) != len(group) or any(not 0 <= m < count for m in group):
            bad.add(g)
        for m in set(group):
            owners.setdefault(m, []).append(g)
    for sharing in owners.values():
        if len(sharing) > 1:
            bad.update(sharing)
    return bad


def apply_layout_consensus(apartments: Sequence[Apartment],
                           groups: Sequence[Sequence[int]]) -> tuple[list[Apartment], list[dict]]:
    """Return (new apartments, per-group metadata). Inputs are never mutated.

    ``groups``: lists of apartment indexes into ``apartments``. Groups smaller than two
    members are ignored. Metadata: ``group``, ``members`` (ids), ``status`` ("applied" |
    "abstained"), ``reason``, ``target_m2``, ``spread``, ``totals_before`` (id -> m2).
    """
    result = list(apartments)
    meta: list[dict] = []
    conflicted = _conflicts(groups, len(apartments))
    ordered = sorted((g for g in range(len(groups)) if len(groups[g]) > 1), key=lambda g: min(groups[g]))
    for number, g in enumerate(ordered, 1):
        name = f"L{number}"
        if g in conflicted:
            meta.append(_meta(name, [], "abstained", "conflicting or invalid group", 0.0, 0.0, {}))
            continue
        members = sorted(groups[g])
        ids = sorted(apartments[m].id for m in members)
        before = {apartments[m].id: apartments[m].area_m2 for m in members}
        reason, target, spread = _verdict([apartments[m] for m in members])
        if reason is None:
            for m in members:
                result[m] = replace(apartments[m], room_areas=_adjust_rooms(apartments[m], target),
                                    area_m2=target, layout_group=name, layout_members=tuple(ids))
        meta.append(_meta(name, ids, "abstained" if reason else "applied", reason, target, spread, before))
    return result, meta


def _meta(name: str, ids: list[str], status: str, reason: str | None, target: float, spread: float,
          before: dict[str, float]) -> dict:
    return {"group": name, "members": ids, "status": status, "reason": reason,
            "target_m2": target, "spread": spread, "totals_before": before}
