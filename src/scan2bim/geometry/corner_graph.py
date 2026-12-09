"""Stage 3c: Topological NetworkX corner snapping and watertight wall polygons."""

from __future__ import annotations

import math
from dataclasses import dataclass

import networkx as nx
import numpy as np
from pydantic import BaseModel, ConfigDict
from shapely import make_valid
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon

from scan2bim.config import GeometryConfig
from scan2bim.geometry.wall_extractor import WallCandidate
from scan2bim.schemas import StoreyModel, WallElement


class CornerGraphResult(BaseModel):
    """Output contract of Stage 3c corner graph snapping and polygon generation."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    walls: list[WallElement]
    graph: nx.Graph
    wall_polygons: dict[str, Polygon]
    supporting_indices_by_wall: dict[str, np.ndarray]


@dataclass
class _Segment:
    start_xy: np.ndarray
    end_xy: np.ndarray
    thickness: float
    thickness_source: str
    supporting_indices: np.ndarray


def _normalize(vec: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vec))
    if norm < 1e-12:
        return np.array([1.0, 0.0], dtype=np.float64)
    return (vec / norm).astype(np.float64)


def _node_key(pt: np.ndarray | tuple[float, float]) -> tuple[float, float]:
    return (round(float(pt[0]), 6), round(float(pt[1]), 6))


def _intersect_lines_2d(
    p1: np.ndarray,
    d1: np.ndarray,
    p2: np.ndarray,
    d2: np.ndarray,
) -> tuple[float, float, np.ndarray] | None:
    """Intersect p1 + s*d1 and p2 + t*d2; returns (s, t, point) or None if parallel."""
    det = float(d1[1] * d2[0] - d1[0] * d2[1])
    if abs(det) < 1e-12:
        return None
    r = p2 - p1
    s = float((r[1] * d2[0] - r[0] * d2[1]) / det)
    t = float((d1[0] * r[1] - d1[1] * r[0]) / det)
    return s, t, (p1 + s * d1).astype(np.float64)


def _merge_collinear_segments(
    segments: list[_Segment],
    cfg: GeometryConfig,
) -> list[_Segment]:
    """Step 1: Iteratively merge near-collinear wall segments within snap radius."""
    segs = list(segments)
    cos_tol = math.cos(math.radians(cfg.face_angle_tol_deg))

    while len(segs) >= 2:
        best_score: tuple[float, float, int, int] | None = None
        best_merged: _Segment | None = None
        n = len(segs)

        for i in range(n):
            si = segs[i]
            li = float(np.linalg.norm(si.end_xy - si.start_xy))
            ui = _normalize(si.end_xy - si.start_xy)
            mi = 0.5 * (si.start_xy + si.end_xy)
            wi = (
                float(len(si.supporting_indices))
                if len(si.supporting_indices) > 0
                else max(li, 1.0)
            )

            for j in range(i + 1, n):
                sj = segs[j]
                lj = float(np.linalg.norm(sj.end_xy - sj.start_xy))
                uj = _normalize(sj.end_xy - sj.start_xy)
                if abs(float(np.dot(ui, uj))) < cos_tol:
                    continue
                if float(np.dot(ui, uj)) < 0.0:
                    uj = -uj
                mj = 0.5 * (sj.start_xy + sj.end_xy)
                wj = (
                    float(len(sj.supporting_indices))
                    if len(sj.supporting_indices) > 0
                    else max(lj, 1.0)
                )

                u_avg = _normalize(wi * ui + wj * uj)
                n_avg = np.array([-u_avg[1], u_avg[0]], dtype=np.float64)
                p0 = (wi * mi + wj * mj) / (wi + wj)

                perp_dists = [
                    abs(float(np.dot(pt - p0, n_avg)))
                    for pt in (si.start_xy, si.end_xy, sj.start_xy, sj.end_xy)
                ]
                max_perp = max(perp_dists)

                if (
                    si.thickness_source == "measured_dual_face"
                    and sj.thickness_source == "measured_dual_face"
                    and abs(si.thickness - sj.thickness) <= 0.03
                ):
                    perp_tol = max(cfg.face_offset_tol_m, 0.03)
                else:
                    perp_tol = max(cfg.face_offset_tol_m * 2.0, 0.05)

                if max_perp > perp_tol:
                    continue

                si0 = float(np.dot(si.start_xy - p0, u_avg))
                si1 = float(np.dot(si.end_xy - p0, u_avg))
                sj0 = float(np.dot(sj.start_xy - p0, u_avg))
                sj1 = float(np.dot(sj.end_xy - p0, u_avg))
                a0, a1 = min(si0, si1), max(si0, si1)
                b0, b1 = min(sj0, sj1), max(sj0, sj1)
                gap = max(a0, b0) - min(a1, b1)
                if gap > cfg.corner_snap_radius_m:
                    continue

                score = (max(0.0, gap), max_perp, i, j)
                if best_score is None or score < best_score:
                    best_score = score
                    s_new0 = min(a0, b0)
                    s_new1 = max(a1, b1)
                    if si.thickness_source == sj.thickness_source:
                        t_new = (wi * si.thickness + wj * sj.thickness) / (wi + wj)
                        src_new = si.thickness_source
                    elif si.thickness_source == "measured_dual_face":
                        t_new = si.thickness
                        src_new = "measured_dual_face"
                    else:
                        t_new = sj.thickness
                        src_new = "measured_dual_face"

                    if len(si.supporting_indices) > 0 and len(sj.supporting_indices) > 0:
                        supp = np.unique(
                            np.concatenate([si.supporting_indices, sj.supporting_indices])
                        ).astype(np.int64)
                    elif len(si.supporting_indices) > 0:
                        supp = si.supporting_indices.astype(np.int64)
                    else:
                        supp = sj.supporting_indices.astype(np.int64)

                    best_merged = _Segment(
                        start_xy=(p0 + s_new0 * u_avg).astype(np.float64),
                        end_xy=(p0 + s_new1 * u_avg).astype(np.float64),
                        thickness=float(t_new),
                        thickness_source=src_new,
                        supporting_indices=supp,
                    )

        if best_score is None or best_merged is None:
            break
        _, _, idx_i, idx_j = best_score
        segs = [s for idx, s in enumerate(segs) if idx not in (idx_i, idx_j)]
        segs.append(best_merged)

    return segs


def _extract_valid_polygon(geom: object, *, _depth: int = 0) -> Polygon | None:
    """Convert any Shapely geometry result into a valid non-empty Polygon if possible."""
    if geom is None or _depth > 4:
        return None
    if getattr(geom, "is_empty", False):
        return None
    if isinstance(geom, Polygon):
        if geom.area <= 1e-8:
            return None
        if geom.is_valid:
            return geom
        fixed = make_valid(geom)
        if fixed is None or fixed.is_empty or fixed is geom:
            return None
        if isinstance(fixed, Polygon) and fixed.area <= 1e-8:
            return None
        return _extract_valid_polygon(fixed, _depth=_depth + 1)
    if isinstance(geom, (MultiPolygon, GeometryCollection)):
        polys = [
            p
            for p in (_extract_valid_polygon(g, _depth=_depth + 1) for g in geom.geoms)
            if p is not None
        ]
        if not polys:
            return None
        return max(polys, key=lambda p: p.area)
    return None


def _build_wall_polygon_from_caps(
    v0: np.ndarray,
    v1: np.ndarray,
    thickness: float,
    cap0: tuple[np.ndarray, np.ndarray] | None,
    cap1: tuple[np.ndarray, np.ndarray] | None,
) -> Polygon:
    """Build a valid CCW wall footprint Polygon from endpoint caps."""
    u = _normalize(v1 - v0)
    n_left = np.array([-u[1], u[0]], dtype=np.float64)
    h = 0.5 * thickness

    if cap0 is None:
        p0_left = v0 + h * n_left
        p0_right = v0 - h * n_left
    else:
        c0a, c0b = cap0
        if float(np.dot(c0a - v0, n_left)) >= float(np.dot(c0b - v0, n_left)):
            p0_left, p0_right = c0a, c0b
        else:
            p0_left, p0_right = c0b, c0a

    if cap1 is None:
        p1_left = v1 + h * n_left
        p1_right = v1 - h * n_left
    else:
        c1a, c1b = cap1
        if float(np.dot(c1a - v1, n_left)) >= float(np.dot(c1b - v1, n_left)):
            p1_left, p1_right = c1a, c1b
        else:
            p1_left, p1_right = c1b, c1a

    poly = Polygon([tuple(p0_right), tuple(p1_right), tuple(p1_left), tuple(p0_left)])
    extracted = _extract_valid_polygon(poly)
    if extracted is not None:
        return extracted

    # Fallback flat-capped rectangle if mitered cap inverted
    fallback = Polygon(
        [
            tuple(v0 - h * n_left),
            tuple(v1 - h * n_left),
            tuple(v1 + h * n_left),
            tuple(v0 + h * n_left),
        ]
    )
    extracted_fb = _extract_valid_polygon(fallback)
    if extracted_fb is None:
        raise ValueError("Failed to construct valid non-empty wall polygon.")
    return extracted_fb


def build_corner_graph_and_snap(
    candidates: list[WallCandidate],
    storey: StoreyModel,
    cfg: GeometryConfig | None = None,
) -> CornerGraphResult:
    """Snap wall centerlines into L/T/X corner junctions and watertight wall polygons."""
    cfg = cfg or GeometryConfig()
    if storey.z_ceiling <= storey.z_floor:
        raise ValueError(
            f"Storey {storey.storey_id} has z_ceiling ({storey.z_ceiling}) "
            f"<= z_floor ({storey.z_floor})"
        )

    raw_segments: list[_Segment] = []
    for cand in candidates:
        a = np.asarray(cand.start_xy, dtype=np.float64)
        b = np.asarray(cand.end_xy, dtype=np.float64)
        if float(np.linalg.norm(b - a)) < 1e-3:
            continue
        raw_segments.append(
            _Segment(
                start_xy=a,
                end_xy=b,
                thickness=float(cand.thickness),
                thickness_source=cand.thickness_source,
                supporting_indices=np.asarray(cand.supporting_indices, dtype=np.int64),
            )
        )

    if not raw_segments:
        return CornerGraphResult(
            walls=[],
            graph=nx.Graph(),
            wall_polygons={},
            supporting_indices_by_wall={},
        )

    # Step 1: Collinear segment merging
    segments = _merge_collinear_segments(raw_segments, cfg)
    n_segs = len(segments)
    snap_r = float(cfg.corner_snap_radius_m)

    # Step 2: Determinant-guarded pairwise line-line intersection
    det_eps = max(1e-6, math.sin(math.radians(cfg.face_angle_tol_deg)))
    events: list[tuple[np.ndarray, int, int]] = []

    lengths = [float(np.linalg.norm(s.end_xy - s.start_xy)) for s in segments]
    tangents = [_normalize(s.end_xy - s.start_xy) for s in segments]

    for i in range(n_segs):
        si = segments[i]
        ui = tangents[i]
        li = lengths[i]
        for j in range(i + 1, n_segs):
            sj = segments[j]
            uj = tangents[j]
            lj = lengths[j]

            det = float(ui[1] * uj[0] - ui[0] * uj[1])
            if abs(det) < det_eps:
                continue

            r = sj.start_xy - si.start_xy
            s_q = float((r[1] * uj[0] - r[0] * uj[1]) / det)
            t_q = float((ui[0] * r[1] - ui[1] * r[0]) / det)

            d_i = max(0.0, -s_q, s_q - li)
            d_j = max(0.0, -t_q, t_q - lj)
            if d_i <= snap_r and d_j <= snap_r:
                q = (si.start_xy + s_q * ui).astype(np.float64)
                events.append((q, i, j))

    # Step 3: Cluster nearby intersection vertices & snap/trim segments
    n_ev = len(events)
    parent = list(range(n_ev))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    cluster_tol = min(0.03, float(cfg.face_offset_tol_m))
    for a in range(n_ev):
        qa = events[a][0]
        for b in range(a + 1, n_ev):
            if float(np.linalg.norm(qa - events[b][0])) <= cluster_tol:
                union(a, b)

    clusters_raw: dict[int, list[int]] = {}
    for idx in range(n_ev):
        clusters_raw.setdefault(find(idx), []).append(idx)

    cluster_vertices: dict[int, np.ndarray] = {}
    seg_attached: list[list[tuple[int, float]]] = [[] for _ in range(n_segs)]

    for cid, ev_indices in clusters_raw.items():
        pts = np.vstack([events[e][0] for e in ev_indices])
        v_c = pts.mean(axis=0)
        cluster_vertices[cid] = v_c
        seg_ids = {events[e][1] for e in ev_indices} | {events[e][2] for e in ev_indices}
        for k in seg_ids:
            p_param = float(np.dot(v_c - segments[k].start_xy, tangents[k]))
            seg_attached[k].append((cid, p_param))

    # Resolve snapped endpoints and interior topological split vertices per segment
    snapped_chains: list[list[np.ndarray]] = []
    snapped_endpoints: list[tuple[np.ndarray, np.ndarray]] = []
    interior_t_hosts: list[list[int]] = [[] for _ in range(n_segs)]

    for k in range(n_segs):
        sk = segments[k]
        lk = lengths[k]
        uk = tangents[k]
        attached = sorted(seg_attached[k], key=lambda item: item[1])

        start_cands = [
            (cid, p)
            for cid, p in attached
            if (-snap_r - 1e-6) <= p <= (snap_r + 1e-6)
            and (lk > 2.0 * snap_r or p <= 0.5 * lk)
        ]
        end_cands = [
            (cid, p)
            for cid, p in attached
            if (lk - snap_r - 1e-6) <= p <= (lk + snap_r + 1e-6)
            and (lk > 2.0 * snap_r or p > 0.5 * lk)
        ]

        start_cid: int | None = None
        s_start = 0.0
        v_start = sk.start_xy.copy()
        if start_cands:
            ext_s = [(cid, p) for cid, p in start_cands if p <= 1e-6]
            if ext_s:
                start_cid, s_start = min(ext_s, key=lambda item: item[1])
            else:
                start_cid, s_start = min(start_cands, key=lambda item: item[1])
            v_start = cluster_vertices[start_cid].copy()

        end_cid: int | None = None
        s_end = lk
        v_end = sk.end_xy.copy()
        if end_cands:
            ext_e = [(cid, p) for cid, p in end_cands if p >= lk - 1e-6]
            if ext_e:
                end_cid, s_end = max(ext_e, key=lambda item: item[1])
            else:
                end_cid, s_end = max(end_cands, key=lambda item: item[1])
            v_end = cluster_vertices[end_cid].copy()

        # Prevent collapsing both ends onto the same cluster or < 0.05 m
        if start_cid is not None and end_cid is not None and start_cid == end_cid:
            if abs(s_start) <= abs(lk - s_end):
                end_cid = None
                s_end = lk
                v_end = sk.end_xy.copy()
            else:
                start_cid = None
                s_start = 0.0
                v_start = sk.start_xy.copy()

        if float(np.linalg.norm(v_end - v_start)) < 0.05 or (s_end - s_start) < 0.05:
            # Revert overshoot trim if it would destroy segment
            if s_start > 0.0:
                start_cid = None
                s_start = 0.0
                v_start = sk.start_xy.copy()
            if s_end < lk and (
                float(np.linalg.norm(v_end - v_start)) < 0.05 or (s_end - s_start) < 0.05
            ):
                end_cid = None
                s_end = lk
                v_end = sk.end_xy.copy()

        # Collect interior junction vertices strictly between snapped endpoints
        interior_verts: list[tuple[float, np.ndarray, int]] = []
        last_p = s_start
        for cid, p in attached:
            if cid in (start_cid, end_cid):
                continue
            if (s_start + 0.03) < p < (s_end - 0.03):
                vc = cluster_vertices[cid]
                # Ensure vertex is actually close to line (sk.start_xy, uk)
                perp_dist = abs(float(np.dot(vc - sk.start_xy, np.array([-uk[1], uk[0]]))))
                if perp_dist <= max(0.05, cfg.face_offset_tol_m * 2.0) and (p - last_p) >= 0.01:
                    interior_verts.append((p, vc.copy(), cid))
                    last_p = p

        chain = [v_start] + [vc for _, vc, _ in interior_verts] + [v_end]
        snapped_endpoints.append((v_start, v_end))
        snapped_chains.append(chain)
        interior_t_hosts[k] = [cid for _, _, cid in interior_verts]

    # Step 4: Canonicalize order & assign deterministic wall IDs
    order_records: list[dict[str, object]] = []
    for k in range(n_segs):
        v0, v1 = snapped_endpoints[k]
        chain = snapped_chains[k]
        if _node_key(v1) < _node_key(v0):
            v0, v1 = v1, v0
            chain = list(reversed(chain))
        order_records.append(
            {
                "orig_idx": k,
                "start_xy": v0,
                "end_xy": v1,
                "chain": chain,
                "segment": segments[k],
            }
        )

    order_records.sort(
        key=lambda r: (
            round(float(r["start_xy"][0]), 4),  # type: ignore[index]
            round(float(r["start_xy"][1]), 4),  # type: ignore[index]
            round(float(r["end_xy"][0]), 4),  # type: ignore[index]
            round(float(r["end_xy"][1]), 4),  # type: ignore[index]
        )
    )

    z_base = float(storey.z_floor)
    wall_height = float(storey.z_ceiling - storey.z_floor)
    walls: list[WallElement] = []
    supporting_indices_by_wall: dict[str, np.ndarray] = {}
    graph = nx.Graph()

    # Track which walls terminate at each node key for mitered L-caps & T-abutments
    node_terminating_walls: dict[tuple[float, float], list[int]] = {}
    node_interior_walls: dict[tuple[float, float], list[int]] = {}

    for wall_idx, rec in enumerate(order_records):
        seg: _Segment = rec["segment"]  # type: ignore[assignment]
        v0: np.ndarray = rec["start_xy"]  # type: ignore[assignment]
        v1: np.ndarray = rec["end_xy"]  # type: ignore[assignment]
        chain: list[np.ndarray] = rec["chain"]  # type: ignore[assignment]

        wall_id = f"{storey.storey_id}-W-{wall_idx + 1:03d}"
        wall = WallElement(
            wall_id=wall_id,
            storey_id=storey.storey_id,
            start_xyz=(float(v0[0]), float(v0[1]), z_base),
            end_xyz=(float(v1[0]), float(v1[1]), z_base),
            height=wall_height,
            thickness=float(seg.thickness),
            thickness_source=seg.thickness_source,  # type: ignore[arg-type]
        )
        walls.append(wall)
        supporting_indices_by_wall[wall_id] = seg.supporting_indices.astype(np.int64)

        k0 = _node_key(v0)
        k1 = _node_key(v1)
        node_terminating_walls.setdefault(k0, []).append(wall_idx)
        node_terminating_walls.setdefault(k1, []).append(wall_idx)
        for v_mid in chain[1:-1]:
            node_interior_walls.setdefault(_node_key(v_mid), []).append(wall_idx)

        for idx_c in range(len(chain) - 1):
            va = chain[idx_c]
            vb = chain[idx_c + 1]
            na = _node_key(va)
            nb = _node_key(vb)
            if na == nb:
                continue
            seg_len = float(np.linalg.norm(vb - va))
            graph.add_node(na, pos=na, x=na[0], y=na[1])
            graph.add_node(nb, pos=nb, x=nb[0], y=nb[1])
            graph.add_edge(
                na,
                nb,
                wall_id=wall_id,
                length=seg_len,
                thickness=wall.thickness,
                thickness_source=wall.thickness_source,
                start_xy=(float(va[0]), float(va[1])),
                end_xy=(float(vb[0]), float(vb[1])),
            )

    for node, deg in list(graph.degree()):
        if deg <= 1:
            jtype = "dead_end"
        elif deg == 2:
            jtype = "L"
        elif deg == 3:
            jtype = "T"
        elif deg == 4:
            jtype = "X"
        else:
            jtype = "multi"
        graph.nodes[node]["junction_type"] = jtype

    # Build watertight wall_polygons
    # Precompute mitered L-caps for degree-2 nodes where 2 walls terminate
    caps_start: list[tuple[np.ndarray, np.ndarray] | None] = [None] * len(walls)
    caps_end: list[tuple[np.ndarray, np.ndarray] | None] = [None] * len(walls)
    sin_min_miter = math.sin(math.radians(15.0))

    for n_key, term_list in node_terminating_walls.items():
        if graph.degree(n_key) != 2 or len(term_list) != 2:
            continue
        wi, wj = term_list
        if wi == wj:
            continue

        v_node = np.array(n_key, dtype=np.float64)
        wall_i, wall_j = walls[wi], walls[wj]
        si0 = np.array(wall_i.start_xyz[:2], dtype=np.float64)
        si1 = np.array(wall_i.end_xyz[:2], dtype=np.float64)
        sj0 = np.array(wall_j.start_xyz[:2], dtype=np.float64)
        sj1 = np.array(wall_j.end_xyz[:2], dtype=np.float64)

        i_at_start = _node_key(si0) == n_key
        j_at_start = _node_key(sj0) == n_key
        other_i = si1 if i_at_start else si0
        other_j = sj1 if j_at_start else sj0

        len_i = float(np.linalg.norm(other_i - v_node))
        len_j = float(np.linalg.norm(other_j - v_node))
        if len_i < 1e-6 or len_j < 1e-6:
            continue

        e_i = (other_i - v_node) / len_i
        e_j = (other_j - v_node) / len_j
        if abs(float(e_i[0] * e_j[1] - e_i[1] * e_j[0])) < sin_min_miter:
            continue

        n_i = np.array([-e_i[1], e_i[0]], dtype=np.float64)
        n_j = np.array([-e_j[1], e_j[0]], dtype=np.float64)
        h_i = 0.5 * wall_i.thickness
        h_j = 0.5 * wall_j.thickness

        s_i_in = 1.0 if float(np.dot(n_i, e_j)) > 0.0 else -1.0
        s_j_in = 1.0 if float(np.dot(n_j, e_i)) > 0.0 else -1.0

        res_in = _intersect_lines_2d(
            v_node + s_i_in * h_i * n_i, e_i, v_node + s_j_in * h_j * n_j, e_j
        )
        res_out = _intersect_lines_2d(
            v_node - s_i_in * h_i * n_i, e_i, v_node - s_j_in * h_j * n_j, e_j
        )
        if res_in is None or res_out is None:
            continue

        s_in, t_in, m_in = res_in
        s_out, t_out, m_out = res_out
        max_miter = 8.0 * max(h_i, h_j)
        if (
            float(np.linalg.norm(m_in - v_node)) > max_miter
            or float(np.linalg.norm(m_out - v_node)) > max_miter
            or s_in >= len_i - 0.01
            or s_out >= len_i - 0.01
            or t_in >= len_j - 0.01
            or t_out >= len_j - 0.01
        ):
            continue

        if i_at_start:
            caps_start[wi] = (m_in, m_out)
        else:
            caps_end[wi] = (m_in, m_out)
        if j_at_start:
            caps_start[wj] = (m_in, m_out)
        else:
            caps_end[wj] = (m_in, m_out)

    raw_polys: list[Polygon] = [
        _build_wall_polygon_from_caps(
            np.array(w.start_xyz[:2], dtype=np.float64),
            np.array(w.end_xyz[:2], dtype=np.float64),
            w.thickness,
            caps_start[idx],
            caps_end[idx],
        )
        for idx, w in enumerate(walls)
    ]

    # T-junction face abutment: subtract continuous host wall polygon from abutting wall
    final_polys: list[Polygon] = list(raw_polys)
    for n_key, host_indices in node_interior_walls.items():
        term_indices = node_terminating_walls.get(n_key, [])
        for w_term in term_indices:
            poly_a = final_polys[w_term]
            for w_host in host_indices:
                if w_host == w_term:
                    continue
                poly_b = raw_polys[w_host]
                diff = _extract_valid_polygon(poly_a.difference(poly_b))
                if diff is not None:
                    poly_a = diff
            final_polys[w_term] = poly_a

    wall_polygons = {walls[idx].wall_id: final_polys[idx] for idx in range(len(walls))}

    return CornerGraphResult(
        walls=walls,
        graph=graph,
        wall_polygons=wall_polygons,
        supporting_indices_by_wall=supporting_indices_by_wall,
    )
