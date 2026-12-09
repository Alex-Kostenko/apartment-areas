"""Pipeline stage: repeat detection and total consensus, then the single final render.

Candidates come from the displayed ownership silhouette (owner minus overlay masks) and the
physical walls as interior evidence. Consensus runs once on the complete apartment set (a
whole sheet, never one panel), so numbers, JSON and the overlay all describe the same totals.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .layout_consensus import apply_layout_consensus
from .render import render_overlay
from .repeat_layouts import repeat_layouts
from .types import Apartment, Scale


@dataclass(frozen=True)
class PlanParts:
    """One analysed plan (or panel) before repeat consensus and rendering."""
    apartments: tuple[Apartment, ...]
    owner: np.ndarray            # int16, apartment index or -1
    walls: np.ndarray            # physical walls (openings excluded)
    overlay_mask: np.ndarray     # pixels the overlay leaves uncoloured
    warnings: tuple[str, ...]
    extra: dict = field(default_factory=dict)


def apply_repeats(apartments: tuple[Apartment, ...], owner: np.ndarray, walls: np.ndarray,
                  overlay_mask: np.ndarray, scale: Scale) -> tuple[tuple[Apartment, ...], list[dict]]:
    """Consensus over proven repeats; apartments returned untouched when there are none."""
    if len(apartments) < 2:
        return apartments, []
    visible = np.where(overlay_mask != 0, -1, owner)
    groups = repeat_layouts(visible, scale, walls)
    if not groups:
        return apartments, []
    adjusted, meta = apply_layout_consensus(apartments, groups)
    return tuple(adjusted), meta


def render_final(parts: PlanParts, rgb: np.ndarray, scale: Scale, *, repeats: bool = True
                 ) -> tuple[tuple[Apartment, ...], bytes, dict]:
    """(apartments, overlay PNG, extra including ``repeat_layouts`` metadata)."""
    if repeats:
        apartments, meta = apply_repeats(parts.apartments, parts.owner, parts.walls,
                                         parts.overlay_mask, scale)
    else:
        apartments, meta = parts.apartments, []
    png = render_overlay(rgb, parts.owner, list(apartments), parts.overlay_mask, scale.px_per_m)
    extra = dict(parts.extra)
    extra["repeat_layouts"] = meta
    return apartments, png, extra
