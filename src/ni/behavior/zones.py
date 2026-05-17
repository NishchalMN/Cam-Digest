"""Camera zone geometry.

Zones let the system make temporal claims from track motion instead of asking a
VLM to guess direction from one still image. Points may be absolute pixels or
normalized coordinates in [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class Zone:
    """Polygonal camera zone."""

    name: str
    points: tuple[tuple[float, float], ...]

    def contains(
        self,
        point: tuple[float, float],
        frame_shape: tuple[int, int] | None = None,
    ) -> bool:
        """Return True if a point is inside the polygon."""
        polygon = self._scaled_points(frame_shape)
        x, y = point
        inside = False
        j = len(polygon) - 1

        for i, (xi, yi) in enumerate(polygon):
            xj, yj = polygon[j]
            crosses = (yi > y) != (yj > y)
            if crosses:
                x_at_y = (xj - xi) * (y - yi) / max(yj - yi, 1e-9) + xi
                if x < x_at_y:
                    inside = not inside
            j = i

        return inside

    def _scaled_points(
        self,
        frame_shape: tuple[int, int] | None,
    ) -> tuple[tuple[float, float], ...]:
        if frame_shape is None:
            return self.points

        max_coord = max(max(abs(x), abs(y)) for x, y in self.points)
        if max_coord > 1.0:
            return self.points

        height, width = frame_shape
        return tuple((x * width, y * height) for x, y in self.points)


def zones_from_config(raw_zones: Any) -> list[Zone]:
    """Parse a camera zone mapping from YAML-loaded config."""
    if not raw_zones:
        return []

    zones = []
    if isinstance(raw_zones, dict):
        items = raw_zones.items()
    else:
        items = ((z.get("name"), z) for z in raw_zones)

    for name, raw in items:
        if not name or not isinstance(raw, dict):
            continue
        points = raw.get("points", [])
        if len(points) < 3:
            continue
        zones.append(
            Zone(
                name=str(name),
                points=tuple((float(p[0]), float(p[1])) for p in points),
            )
        )

    return zones
