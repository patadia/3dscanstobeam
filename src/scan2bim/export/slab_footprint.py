"""Tight 2D storey slab footprint derivation for IFC4 Floor & Ceiling slabs."""

from __future__ import annotations

import logging

import numpy as np
from scipy import ndimage
from shapely.geometry import LineString, MultiPolygon, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from scan2bim.schemas import PointCloudBatch, StoreyModel, WallElement

logger = logging.getLogger(__name__)

_CEILING_CLASS_ID = 0
_FLOOR_CLASS_ID = 1


def _build_storey_wall_union(
    storey_walls: list[WallElement],
    wall_polygons: dict[str, Polygon] | None,
) -> BaseGeometry | None:
    """Return the exact 2D XY union of wall footprints on a storey (0.0 m extra pad)."""
    geoms: list[BaseGeometry] = []
    for wall in storey_walls:
        if wall_polygons is not None and wall.wall_id in wall_polygons:
            poly = wall_polygons[wall.wall_id]
            if poly is not None and not poly.is_empty and poly.area > 1e-6:
                geoms.append(Polygon(poly.exterior))
                continue
        p1 = (float(wall.start_xyz[0]), float(wall.start_xyz[1]))
        p2 = (float(wall.end_xyz[0]), float(wall.end_xyz[1]))
        if abs(p1[0] - p2[0]) < 1e-6 and abs(p1[1] - p2[1]) < 1e-6:
            continue
        half_t = 0.5 * max(0.05, float(wall.thickness))
        seg_poly = LineString([p1, p2]).buffer(half_t, cap_style=2, join_style=2)
        if not seg_poly.is_empty and seg_poly.area > 1e-6:
            geoms.append(seg_poly)

    if not geoms:
        return None
    merged = unary_union(geoms)
    return merged if (merged is not None and not merged.is_empty) else None


def _extract_storey_slab_points_xy(
    cloud: PointCloudBatch | None,
    storey: StoreyModel,
    kind: str,
    z_band_m: float = 0.25,
) -> np.ndarray:
    """Extract XY coordinates belonging to a storey's floor or ceiling plane."""
    if cloud is None or len(cloud.xyz) == 0:
        return np.zeros((0, 2), dtype=np.float64)

    xyz = np.asarray(cloud.xyz, dtype=np.float64)
    z = xyz[:, 2]
    is_floor = kind == "floor"
    z_target = float(storey.z_floor if is_floor else storey.z_ceiling)
    target_cls = _FLOOR_CLASS_ID if is_floor else _CEILING_CLASS_ID

    near_z = np.abs(z - z_target) <= z_band_m
    if cloud.semantic_labels is not None:
        labels = np.asarray(cloud.semantic_labels)
        mask = near_z & (labels == target_cls)
        if int(mask.sum()) >= 20:
            return xyz[mask, :2]

    if cloud.normals is not None and len(cloud.normals) == len(xyz):
        normals = np.asarray(cloud.normals, dtype=np.float64)
        mask = (np.abs(z - z_target) <= 0.15) & (np.abs(normals[:, 2]) > 0.85)
        if int(mask.sum()) >= 20:
            return xyz[mask, :2]

    mask = np.abs(z - z_target) <= 0.12
    return xyz[mask, :2]


def _rasterize_polygon_mask(
    geom: BaseGeometry | None,
    minx: float,
    miny: float,
    res: float,
    nx: int,
    ny: int,
) -> np.ndarray:
    """Rasterize a Shapely geometry conservatively onto a boolean (ny, nx) grid."""
    grid = np.zeros((ny, nx), dtype=bool)
    if geom is None or geom.is_empty:
        return grid

    parts = list(geom.geoms) if isinstance(geom, MultiPolygon) else [geom]
    for part in parts:
        if part.is_empty:
            continue
        bx0, by0, bx1, by1 = part.bounds
        c0 = max(0, int(np.floor((bx0 - minx) / res)))
        c1 = min(nx - 1, int(np.floor((bx1 - minx) / res)))
        r0 = max(0, int(np.floor((by0 - miny) / res)))
        r1 = min(ny - 1, int(np.floor((by1 - miny) / res)))
        for r in range(r0, r1 + 1):
            cy = miny + (r + 0.5) * res
            y_box = box(
                minx + c0 * res,
                miny + r * res,
                minx + (c1 + 1) * res,
                miny + (r + 1) * res,
            )
            if not part.intersects(y_box):
                continue
            for c in range(c0, c1 + 1):
                cx = minx + (c + 0.5) * res
                cell = box(cx - 0.5 * res, cy - 0.5 * res, cx + 0.5 * res, cy + 0.5 * res)
                if part.intersects(cell):
                    grid[r, c] = True
    return grid


def _mask_to_shapely_union(
    mask: np.ndarray,
    minx: float,
    miny: float,
    res: float,
) -> BaseGeometry | None:
    """Vectorize a boolean grid into horizontal strip boxes and union cleanly."""
    ny, nx = mask.shape
    boxes: list[Polygon] = []
    for r in range(ny):
        row = mask[r]
        if not np.any(row):
            continue
        diffs = np.diff(row.astype(np.int8), prepend=0, append=0)
        starts = np.flatnonzero(diffs == 1)
        ends = np.flatnonzero(diffs == -1)
        y0 = miny + r * res
        y1 = y0 + res
        for s, e in zip(starts, ends, strict=True):
            boxes.append(box(minx + int(s) * res, y0, minx + int(e) * res, y1))

    if not boxes:
        return None
    return unary_union(boxes)


def _select_clean_exterior_polygon(
    geom: BaseGeometry | None,
    simplify_tol_m: float,
) -> Polygon | None:
    """Extract the dominant valid exterior ring Polygon from a Shapely geometry."""
    if geom is None or geom.is_empty:
        return None

    candidate = geom
    if not candidate.is_valid:
        candidate = candidate.buffer(0.0)
    if candidate.is_empty:
        return None

    if isinstance(candidate, MultiPolygon) or candidate.geom_type == "GeometryCollection":
        polys = [g for g in candidate.geoms if isinstance(g, Polygon) and g.area > 1e-6]
        if not polys:
            return None
        candidate = max(polys, key=lambda g: g.area)
    elif not isinstance(candidate, Polygon):
        return None

    ext = Polygon(candidate.exterior)
    if simplify_tol_m > 0.0:
        simplified = ext.simplify(simplify_tol_m, preserve_topology=True)
        if isinstance(simplified, Polygon) and simplified.is_valid and simplified.area > 1e-6:
            ext = simplified

    return ext if (ext.is_valid and ext.area > 1e-6 and len(ext.exterior.coords) >= 4) else None


def _derive_single_slab_polygon(
    pts_xy: np.ndarray,
    wall_union: BaseGeometry | None,
    *,
    grid_res_m: float,
    closing_iters: int,
    anchor_radius_m: float,
    simplify_tol_m: float,
) -> Polygon:
    """Derive one tight 2D slab polygon from observed plane points + wall footprints."""
    has_pts = len(pts_xy) > 0
    has_walls = wall_union is not None and not wall_union.is_empty

    if not has_pts and not has_walls:
        return box(-1.0, -1.0, 1.0, 1.0)

    bounds_list = []
    if has_pts:
        bounds_list.append(
            (
                float(pts_xy[:, 0].min()),
                float(pts_xy[:, 1].min()),
                float(pts_xy[:, 0].max()),
                float(pts_xy[:, 1].max()),
            )
        )
    if has_walls and wall_union is not None:
        bounds_list.append(tuple(float(v) for v in wall_union.bounds))

    minx = min(b[0] for b in bounds_list) - grid_res_m
    miny = min(b[1] for b in bounds_list) - grid_res_m
    maxx = max(b[2] for b in bounds_list) + grid_res_m
    maxy = max(b[3] for b in bounds_list) + grid_res_m

    nx = max(4, int(np.ceil((maxx - minx) / grid_res_m)) + 1)
    ny = max(4, int(np.ceil((maxy - miny) / grid_res_m)) + 1)

    grid = np.zeros((ny, nx), dtype=bool)
    if has_pts:
        cols = np.clip(((pts_xy[:, 0] - minx) / grid_res_m).astype(int), 0, nx - 1)
        rows = np.clip(((pts_xy[:, 1] - miny) / grid_res_m).astype(int), 0, ny - 1)
        grid[rows, cols] = True

    wall_mask = _rasterize_polygon_mask(wall_union, minx, miny, grid_res_m, nx, ny)
    combined = grid | wall_mask if has_pts else wall_mask

    if closing_iters > 0:
        combined = ndimage.binary_closing(combined, iterations=closing_iters)
    combined = ndimage.binary_fill_holes(combined)
    if has_pts:
        combined = ndimage.binary_opening(combined, iterations=1)

    # Filter out detached outdoor scatter components far from the building walls.
    if has_walls and anchor_radius_m > 0.0:
        labeled, num_feat = ndimage.label(combined)
        if num_feat > 1:
            pad_cells = max(1, int(np.ceil(anchor_radius_m / grid_res_m)))
            anchor_mask = ndimage.binary_dilation(wall_mask, iterations=pad_cells)
            keep_mask = np.zeros_like(combined)
            for cid in range(1, num_feat + 1):
                comp = labeled == cid
                if np.any(comp & anchor_mask):
                    keep_mask |= comp
            if np.any(keep_mask):
                combined = keep_mask

    poly_union = _mask_to_shapely_union(combined, minx, miny, grid_res_m)
    if has_walls and wall_union is not None:
        poly_union = wall_union if poly_union is None else poly_union.union(wall_union)

    ext = _select_clean_exterior_polygon(poly_union, simplify_tol_m=simplify_tol_m)
    if ext is not None:
        return ext

    # Tight zero-overhang bounding box fallback (preserving wall footprint extent).
    bx0, by0, bx1, by1 = (
        wall_union.bounds if (has_walls and wall_union is not None) else bounds_list[0]
    )
    if bx1 - bx0 < 0.20:
        cx = 0.5 * (bx0 + bx1)
        bx0, bx1 = cx - 0.10, cx + 0.10
    if by1 - by0 < 0.20:
        cy = 0.5 * (by0 + by1)
        by0, by1 = cy - 0.10, cy + 0.10
    return box(bx0, by0, bx1, by1)


def build_storey_slab_polygons(
    storeys: list[StoreyModel],
    walls: list[WallElement],
    *,
    wall_polygons: dict[str, Polygon] | None = None,
    cloud: PointCloudBatch | None = None,
    grid_res_m: float = 0.20,
    closing_radius_m: float = 0.60,
    wall_only_closing_radius_m: float = 0.80,
    simplify_tol_m: float = 0.12,
    anchor_radius_m: float = 0.50,
) -> dict[str, tuple[Polygon, Polygon]]:
    """Compute tight (floor_polygon, ceiling_polygon) pairs in local coordinates per storey."""
    out: dict[str, tuple[Polygon, Polygon]] = {}
    pts_closing_iters = max(0, int(round(closing_radius_m / grid_res_m)))
    wall_closing_iters = max(0, int(round(wall_only_closing_radius_m / grid_res_m)))

    for storey in storeys:
        storey_walls = [w for w in walls if w.storey_id == storey.storey_id]
        wall_union = _build_storey_wall_union(storey_walls, wall_polygons)

        floor_xy = _extract_storey_slab_points_xy(cloud, storey, "floor")
        ceil_xy = _extract_storey_slab_points_xy(cloud, storey, "ceiling")

        floor_poly = _derive_single_slab_polygon(
            floor_xy,
            wall_union,
            grid_res_m=grid_res_m,
            closing_iters=pts_closing_iters if len(floor_xy) > 0 else wall_closing_iters,
            anchor_radius_m=anchor_radius_m,
            simplify_tol_m=simplify_tol_m,
        )
        ceil_poly = _derive_single_slab_polygon(
            ceil_xy,
            wall_union,
            grid_res_m=grid_res_m,
            closing_iters=pts_closing_iters if len(ceil_xy) > 0 else wall_closing_iters,
            anchor_radius_m=anchor_radius_m,
            simplify_tol_m=simplify_tol_m,
        )
        out[storey.storey_id] = (floor_poly, ceil_poly)

    return out
