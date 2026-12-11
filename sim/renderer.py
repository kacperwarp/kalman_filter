"""Drawing helpers for the pygame simulation: trajectory, drone, legend."""

from __future__ import annotations

import math
from typing import Callable

import numpy as np
import pygame

_AXIS_COL = (88, 96, 115)

from .constants import (
    C_GRID, C_TRUE_DIM, C_MEAS, C_EST, C_PRED, C_FUTURE, C_DRONE, C_OUTLIER,
    C_TRUE, DIV,
)


# ── Coordinate transform ───────────────────────────────────────────────

def make_transform(bounds: tuple, field_rect: pygame.Rect) -> Callable:
    """
    Return conv(pt) mapping simulation coordinates to screen pixels.
    The Y axis is flipped (screen y grows down, simulation y grows up).
    """
    xmin, xmax, ymin, ymax = bounds
    rw = (xmax - xmin) or 1
    rh = (ymax - ymin) or 1
    scale = min(field_rect.w / rw, field_rect.h / rh)
    ox = field_rect.x + (field_rect.w - rw * scale) / 2
    oy = field_rect.bottom - (field_rect.h - rh * scale) / 2

    def conv(pt) -> tuple[int, int]:
        return (int(ox + (pt[0] - xmin) * scale),
                int(oy - (pt[1] - ymin) * scale))
    return conv


# ── Plot area drawing ──────────────────────────────────────────────────

def draw_grid(surf: pygame.Surface, conv: Callable,
              bounds: tuple, field_rect: pygame.Rect) -> None:
    xmin, xmax, ymin, ymax = bounds
    step_x = max(1, round((xmax - xmin) / 10))
    step_y = max(1, round((ymax - ymin) /  8))
    for x in range(int(xmin) - 1, int(xmax) + step_x + 1, step_x):
        pygame.draw.line(surf, C_GRID, conv((x, ymin)), conv((x, ymax)))
    for y in range(int(ymin) - 1, int(ymax) + step_y + 1, step_y):
        pygame.draw.line(surf, C_GRID, conv((xmin, y)), conv((xmax, y)))
    pygame.draw.rect(surf, DIV, field_rect, 1)


def draw_polyline(surf: pygame.Surface, color: tuple,
                  pts: list, width: int = 2) -> None:
    if len(pts) >= 2:
        pygame.draw.lines(surf, color, False, pts, width)


def draw_dashed(surf: pygame.Surface, color: tuple,
                p1: tuple, p2: tuple,
                dash: int = 10, gap: int = 5, width: int = 2) -> None:
    x1, y1 = p1; x2, y2 = p2
    length = math.hypot(x2 - x1, y2 - y1)
    if length < 1:
        return
    ux, uy = (x2 - x1) / length, (y2 - y1) / length
    pos, on = 0.0, True
    while pos < length:
        seg = dash if on else gap
        end = min(pos + seg, length)
        if on:
            pygame.draw.line(surf, color,
                             (int(x1 + ux * pos), int(y1 + uy * pos)),
                             (int(x1 + ux * end), int(y1 + uy * end)), width)
        pos, on = end, not on


# ── Object icons ────────────────────────────────────────────────────────────

def draw_drone(surf: pygame.Surface, pos: tuple,
               color: tuple = C_DRONE, size: int = 15) -> None:
    """Drone: 4 diagonal arms (X layout) + rotor circles + body."""
    cx, cy = int(pos[0]), int(pos[1])
    d = int(size * 0.72)
    for dx, dy in [(d, d), (-d, d), (d, -d), (-d, -d)]:
        pygame.draw.line(surf, color, (cx, cy), (cx + dx, cy + dy), 2)
        pygame.draw.circle(surf, color, (cx + dx, cy + dy), 5, 2)
    pygame.draw.circle(surf, color, (cx, cy), 4)
    pygame.draw.circle(surf, (230, 240, 255), (cx, cy), 2)


def draw_diamond(surf: pygame.Surface, pos: tuple,
                 size: int = 9, color: tuple = C_FUTURE, width: int = 2) -> None:
    """Diamond marking the true future position (prediction target)."""
    cx, cy = int(pos[0]), int(pos[1])
    pygame.draw.polygon(surf, color,
        [(cx, cy - size), (cx + size, cy), (cx, cy + size), (cx - size, cy)],
        width)


# ── Numeric axes ───────────────────────────────────────────────────────────

def draw_axes(surf: pygame.Surface, conv: Callable,
              bounds: tuple, field_rect: pygame.Rect,
              font: pygame.font.Font) -> None:
    """Numeric labels for the X axis (below the plot) and Y axis (left of the plot)."""
    xmin, xmax, ymin, ymax = bounds
    step_x = max(1, round((xmax - xmin) / 10))
    step_y = max(1, round((ymax - ymin) / 8))

    start_x = math.ceil(xmin / step_x) * step_x
    start_y = math.ceil(ymin / step_y) * step_y

    # X axis labels, just below the bottom edge
    xi = start_x
    while xi <= xmax + step_x:
        px, _ = conv((xi, ymin))
        if field_rect.left + 2 <= px <= field_rect.right - 2:
            lbl = font.render(str(int(xi)), True, _AXIS_COL)
            surf.blit(lbl, (px - lbl.get_width() // 2, field_rect.bottom + 2))
        xi += step_x

    # Y axis labels, just left of the left edge
    yi = start_y
    while yi <= ymax + step_y:
        _, py = conv((xmin, yi))
        if field_rect.top + 2 <= py <= field_rect.bottom - 2:
            lbl = font.render(str(int(yi)), True, _AXIS_COL)
            surf.blit(lbl, (field_rect.left - lbl.get_width() - 4, py - lbl.get_height() // 2))
        yi += step_y


# ── Legend overlay ───────────────────────────────────────────────────────────

def draw_legend_overlay(surf: pygame.Surface, field_rect: pygame.Rect,
                        font: pygame.font.Font) -> None:
    """Semi-transparent mini legend in the bottom-right corner of the plot area."""
    items = [
        (C_TRUE,    "True trajectory"),
        (C_MEAS,    "Sensor measurements"),
        (C_OUTLIER, "Outlier measurement"),
        (C_EST,     "KF estimate / drone"),
        (C_PRED,    "KF prediction"),
        (C_FUTURE,  "Prediction target (+n steps)"),
    ]
    pad    = 8
    line_h = 20
    # width from the actual font (system fonts differ on Win/macOS/Linux)
    leg_w  = 23 + max(font.size(label)[0] for _, label in items) + pad
    leg_h  = len(items) * line_h + 2 * pad

    leg = pygame.Surface((leg_w, leg_h), pygame.SRCALPHA)
    leg.fill((10, 12, 20, 178))

    for i, (color, label) in enumerate(items):
        y = pad + i * line_h
        pygame.draw.circle(leg, color, (10, y + 8), 5)
        leg.blit(font.render(label, True, (182, 188, 202)), (23, y + 1))

    surf.blit(leg, (field_rect.right - leg_w - 8,
                    field_rect.bottom - leg_h - 8))
