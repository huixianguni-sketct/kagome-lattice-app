from __future__ import annotations

import json
import math


def _coerce_hex_color(value: str) -> str:
    """
    Accept either a hex string or a color name and return a hex color.
    """
    color_map = {
        "red": "#ef4444",
        "green": "#22c55e",
        "blue": "#3b82f6",
        "Red": "#ef4444",
        "Green": "#22c55e",
        "Blue": "#3b82f6",
    }

    if not isinstance(value, str):
        return "#9ca3af"

    if value.startswith("#") or value.startswith("rgb"):
        return value

    return color_map.get(value, "#9ca3af")


def _site_color(site) -> str:
    """
    Try a few possible attribute names for color.
    """
    for attr in ("color_hex", "hex_color", "plot_color", "display_color", "color", "color_name"):
        if hasattr(site, attr):
            return _coerce_hex_color(getattr(site, attr))
    return "#9ca3af"


def _canonical_cycle(cycle):
    """Canonicalize a cyclic list up to rotation and reversal."""
    seq = list(cycle)
    n = len(seq)
    variants = []

    for arr in (seq, list(reversed(seq))):
        for shift in range(n):
            variants.append(tuple(arr[shift:] + arr[:shift]))

    return min(variants)


def _detect_complete_stars(lattice):
    """
    Find complete 12-body D4 star operators in the visible open patch.

    Fig. 2 of the paper shows that a star is NOT simply the six vertices of a
    Kagome hexagon.  Instead it contains:

      * inner_qubits: the six vertices of the central Kagome hexagon.  The
        six CZ gates form a closed ring on these vertices.

      * x_qubits: the six outward-pointing triangle tips surrounding that
        hexagon.  X acts on these six qubits.

    All six x_qubits have the same Red/Green/Blue colour, which is the colour
    of the star.  If even one of the six outward tips is missing at an open
    boundary, that star is excluded.
    """
    sites = sorted(lattice.sites, key=lambda s: int(s.site_id))
    site_by_id = {int(s.site_id): s for s in sites}
    neighbors = {
        int(q): {int(v) for v in values}
        for q, values in lattice.neighbors.items()
    }

    cycles = set()

    # First locate elementary Kagome hexagons as induced 6-cycles.
    for start in sorted(neighbors):

        def dfs(current, path):
            if len(path) == 6:
                if start in neighbors[current]:
                    cyc = _canonical_cycle(path)
                    subset = set(cyc)

                    internal_edges = (
                        sum(
                            1
                            for q in subset
                            for v in neighbors[q]
                            if v in subset
                        )
                        // 2
                    )

                    if internal_edges == 6:
                        cycles.add(cyc)

                return

            for nxt in neighbors[current]:
                if nxt == start:
                    continue
                if nxt in path:
                    continue
                if nxt < start:
                    continue

                dfs(nxt, path + [nxt])

        dfs(start, [start])

    stars = []

    for cyc in cycles:
        cx = sum(float(site_by_id[q].x) for q in cyc) / 6.0
        cy = sum(float(site_by_id[q].y) for q in cyc) / 6.0

        # Geometric cyclic ordering of the six inner hexagon vertices.
        inner = sorted(
            cyc,
            key=lambda q: math.atan2(
                float(site_by_id[q].y) - cy,
                float(site_by_id[q].x) - cx,
            ),
        )

        inner_set = set(inner)
        x_qubits = []
        complete = True

        # Every edge of a complete Kagome hexagon belongs to a small triangle.
        # The third vertex of that triangle is one of the six X-support tips.
        for idx, a in enumerate(inner):
            b = inner[(idx + 1) % 6]

            common_external = (
                neighbors[a]
                .intersection(neighbors[b])
                .difference(inner_set)
            )

            if len(common_external) != 1:
                complete = False
                break

            x_qubits.append(next(iter(common_external)))

        # Open-boundary rule: ignore any star that does not have all 12 qubits.
        if not complete or len(set(x_qubits)) != 6:
            continue

        tip_colors = {str(site_by_id[q].color) for q in x_qubits}

        # In the paper's three-colouring, all six X tips of one star have the
        # same colour.  Reject anything inconsistent with that geometry.
        if len(tip_colors) != 1:
            continue

        star_color = next(iter(tip_colors))

        stars.append(
            {
                "inner_qubits": [int(q) for q in inner],
                "x_qubits": [int(q) for q in x_qubits],
                "cz_edges": [
                    [
                        int(inner[idx]),
                        int(inner[(idx + 1) % 6]),
                    ]
                    for idx in range(6)
                ],
                "color": star_color,
                "center": [cx, cy],
            }
        )

    stars.sort(key=lambda item: (item["center"][1], item["center"][0]))

    for idx, star in enumerate(stars):
        star["id"] = idx

    return stars

def _detect_complete_triangles(lattice):
    """
    Find every complete 3-body Bt triangle in the visible open patch.

    The Bt terms are the nearest equilateral triangles formed by three qubits
    of the same Red/Green/Blue colour.  Their side length is sqrt(3) when the
    Kagome nearest-neighbour spacing is 1.
    """
    sites = sorted(lattice.sites, key=lambda s: int(s.site_id))
    site_by_id = {int(s.site_id): s for s in sites}

    ids_by_color = {"Red": [], "Green": [], "Blue": []}

    for site in sites:
        color = str(site.color)
        if color in ids_by_color:
            ids_by_color[color].append(int(site.site_id))

    triangles = []
    target_distance_squared = 3.0
    tol = 1e-8

    for color, ids in ids_by_color.items():
        same_color_neighbors = {q: set() for q in ids}

        for i, a in enumerate(ids):
            sa = site_by_id[a]

            for b in ids[i + 1 :]:
                sb = site_by_id[b]

                dx = float(sa.x) - float(sb.x)
                dy = float(sa.y) - float(sb.y)
                d2 = dx * dx + dy * dy

                if abs(d2 - target_distance_squared) < tol:
                    same_color_neighbors[a].add(b)
                    same_color_neighbors[b].add(a)

        # Every 3-clique of this nearest-same-colour graph is one Bt triangle.
        for a in ids:
            for b in sorted(q for q in same_color_neighbors[a] if q > a):
                common = same_color_neighbors[a].intersection(
                    same_color_neighbors[b]
                )

                for c in sorted(q for q in common if q > b):
                    cx = (
                        float(site_by_id[a].x)
                        + float(site_by_id[b].x)
                        + float(site_by_id[c].x)
                    ) / 3.0

                    cy = (
                        float(site_by_id[a].y)
                        + float(site_by_id[b].y)
                        + float(site_by_id[c].y)
                    ) / 3.0

                    ordered = sorted(
                        [a, b, c],
                        key=lambda q: math.atan2(
                            float(site_by_id[q].y) - cy,
                            float(site_by_id[q].x) - cx,
                        ),
                    )

                    triangles.append(
                        {
                            "qubits": [int(q) for q in ordered],
                            "color": color,
                            "center": [cx, cy],
                        }
                    )

    triangles.sort(
        key=lambda item: (
            item["center"][1],
            item["center"][0],
            item["color"],
        )
    )

    for idx, triangle in enumerate(triangles):
        triangle["id"] = idx

    return triangles

def build_interactive_lattice_html(lattice) -> str:
    """
    Build the interactive Plotly/HTML component used inside Streamlit.

    Expected lattice interface:
      - lattice.sites : iterable of site objects with attributes
            site_id, x, y, and a color-ish attribute
      - lattice.edges : iterable of (i, j) nearest-neighbour pairs
    """

    sites = sorted(lattice.sites, key=lambda s: int(s.site_id))
    edge_pairs = [(int(i), int(j)) for i, j in lattice.edges]

    # Open-boundary physics objects: only complete stars/triangles are kept.
    # Guided electric strings use complete same-colour star dual edges.
    # Guided magnetic strings use the graph of complete monochromatic Bt
    # triangles: an eligible X qubit joins two of those triangles. Both
    # guides respect the requested open-boundary convention.
    star_data = _detect_complete_stars(lattice)
    triangle_data = _detect_complete_triangles(lattice)

    site_data = [
        {
            "id": int(site.site_id),
            "x": float(site.x),
            "y": float(site.y),
            "color": _site_color(site),
            "colorName": str(site.color),
        }
        for site in sites
    ]

    # Base lattice edges for the permanent grey Kagome bonds
    base_edge_x = []
    base_edge_y = []
    for i, j in edge_pairs:
        si = sites[i]
        sj = sites[j]
        base_edge_x.extend([float(si.x), float(sj.x), None])
        base_edge_y.extend([float(si.y), float(sj.y), None])

    template = r"""
<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8"/>
  <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
  <style>
    html, body {
      margin: 0;
      padding: 0;
      background: white;
      font-family: Arial, Helvetica, sans-serif;
    }

    .wrapper {
      width: 100%;
      box-sizing: border-box;
      padding: 8px 8px 0 8px;
    }

    .toolbar {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
      margin-bottom: 10px;
    }

    .toolbar-label {
      font-weight: 700;
      font-size: 14px;
      margin-right: 4px;
    }

    .anyon-toolbar {
      margin-bottom: 12px;
    }

    .anyon-selector {
      border: 1px solid #cbd5e1;
      border-radius: 8px;
      padding: 7px 10px;
      min-width: 186px;
      background: #ffffff;
      color: #111827;
      font-size: 14px;
      font-weight: 600;
      cursor: pointer;
    }

    .anyon-hint {
      color: #64748b;
      font-size: 12px;
    }

    .anyon-summary {
      color: #0f766e;
      font-size: 12px;
      font-weight: 700;
      white-space: nowrap;
    }

    .visibility-toolbar {
      margin-top: -4px;
      margin-bottom: 10px;
    }

    .violation-toolbar {
      margin-top: -4px;
      margin-bottom: 10px;
    }

    .btn {
      border: 1px solid #cbd5e1;
      background: #f8fafc;
      color: #111827;
      padding: 7px 12px;
      border-radius: 8px;
      cursor: pointer;
      font-size: 14px;
      font-weight: 600;
    }

    .btn:hover {
      background: #eef2ff;
    }

    .btn.active {
      background: #dbeafe;
      border-color: #60a5fa;
      color: #1d4ed8;
    }

    .btn.action {
      background: #f9fafb;
    }

    .status {
      margin: 4px 0 8px 0;
      min-height: 20px;
      font-size: 14px;
      color: #374151;
    }

    .content-layout {
      display: grid;
      grid-template-columns: minmax(0, 1fr) 340px;
      gap: 16px;
      align-items: start;
    }

    .plot-pane {
      min-width: 0;
    }

    .qubit-panel {
      border: 1px solid #e2e8f0;
      border-radius: 10px;
      background: #ffffff;
      padding: 12px;
      box-sizing: border-box;
      max-height: 760px;
      overflow-y: auto;
    }

    .qubit-panel h3 {
      margin: 0 0 10px 0;
      font-size: 16px;
      color: #111827;
    }

    .tracker-controls {
      display: flex;
      gap: 8px;
      margin-bottom: 12px;
    }

    .tracker-controls select {
      flex: 1;
      min-width: 0;
      border: 1px solid #cbd5e1;
      border-radius: 8px;
      padding: 7px 9px;
      background: white;
      color: #111827;
      font-size: 14px;
    }

    .tracker-table {
      width: 100%;
      border-collapse: collapse;
      table-layout: fixed;
      font-size: 13px;
    }

    .tracker-table th,
    .tracker-table td {
      border-bottom: 1px solid #e5e7eb;
      padding: 8px 6px;
      text-align: left;
      vertical-align: top;
      overflow-wrap: anywhere;
    }

    .tracker-table th {
      color: #475569;
      font-weight: 700;
      background: #f8fafc;
    }

    .tracker-table th:first-child,
    .tracker-table td:first-child {
      width: 58px;
    }

    .tracker-table th:last-child,
    .tracker-table td:last-child {
      width: 32px;
      text-align: center;
    }

    .op-sequence {
      display: flex;
      flex-direction: column;
      gap: 4px;
    }

    .op-entry {
      line-height: 1.3;
      color: #111827;
    }

    .empty-ops {
      color: #94a3b8;
    }

    .tracker-empty {
      margin: 8px 0 0 0;
      color: #64748b;
      font-size: 13px;
    }

    .remove-track {
      border: none;
      background: transparent;
      color: #64748b;
      cursor: pointer;
      font-size: 18px;
      line-height: 1;
      padding: 0 2px;
    }

    .remove-track:hover {
      color: #dc2626;
    }

    .expectation-panel {
      margin-top: 20px;
      padding-top: 15px;
      border-top: 1px solid #dbe3ee;
      color: #1f2937;
      font-size: 12px;
      line-height: 1.55;
    }

    .expectation-panel h3 { margin-bottom: 8px; }
    .expectation-intro { color: #64748b; font-size: 12px; }
    .expectation-result { margin: 10px 0; font-size: 16px; font-weight: 800; }
    .expectation-result.good { color: #166534; }
    .expectation-result.bad { color: #991b1b; }
    .expectation-panel code { background: #f1f5f9; padding: 1px 3px; border-radius: 3px; overflow-wrap: anywhere; }
    .expectation-panel details { margin: 8px 0; }
    .expectation-panel summary { cursor: pointer; font-weight: 700; }
    .expectation-steps { list-style: decimal; padding-left: 22px; max-height: 235px; overflow-y: auto; }
    .expectation-steps li { margin: 5px 0; overflow-wrap: anywhere; }
    .expectation-equation { background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 6px; padding: 9px; overflow-wrap: anywhere; }
    .expectation-qubits { font-size: 11px; overflow-wrap: anywhere; color: #475569; }
    .expectation-note { color: #64748b; font-size: 11px; }
    .calculation-working {margin:12px 0;}
    .calculation-working h4 {margin:12px 0 6px;}
    .calculation-working pre, .expectation-panel pre {max-height:260px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;font-size:11px;background:white;padding:9px;border:1px solid #e2e8f0;border-radius:5px;}
    .ip-term-working {border-top:1px solid #e2e8f0;padding-top:8px;}
    .projection-entry { border-bottom: 1px solid #e2e8f0; padding: 8px 0; }
    .projection-entry:last-child { border-bottom: none; }
    .projection-plus { color: #1d4ed8; font-weight: 700; }
    .projection-minus { color: #b45309; font-weight: 700; }

    #plot {
      width: 100%;
      height: 760px;
    }

    @media (max-width: 900px) {
      .content-layout {
        grid-template-columns: 1fr;
      }

      .qubit-panel {
        max-height: none;
      }
    }
 
    /* Kawagoe-Levin T-junction experiment (independent second canvas). */
    .r-studio[hidden] { display: none !important; }
    .r-studio {margin:20px 0 28px; border-top:2px solid #e2e8f0; padding-top:15px;}
    .r-toolbar {display:flex;align-items:center;flex-wrap:wrap;gap:10px;margin:10px 0;}
    .r-heading {font-size:17px;font-weight:800;color:#0f172a;}
    .r-step-row {display:flex;align-items:center;flex-wrap:wrap;gap:7px;margin:8px 0;}
    .r-process-title {font-size:13px;color:#334155;font-weight:800;min-width:105px;}
    .r-step {font-size:13px;padding:7px 9px;}
    .r-step.r-done:not(.active){border-color:#86efac;background:#f0fdf4;}
    .r-overview,.r-stage-caption {color:#475569;font-size:12px;line-height:1.55;margin:9px 0;}
    .r-layout {display:grid;grid-template-columns:minmax(0,1fr) 350px;gap:14px;align-items:start;}
    #r-plot {height:530px;min-width:0;width:100%;border:1px solid #dbe3ee;border-radius:9px;}
    .r-panel {border:1px solid #dbe3ee;border-radius:9px;padding:12px;max-height:545px;overflow-y:auto;background:#fff;font-size:12px;line-height:1.55;overflow-wrap:anywhere;}
    .r-panel h3 {font-size:16px;color:#0f172a;margin:0 0 10px;}
    .r-panel label{display:block;margin:8px 0 3px;font-weight:700;}
    .r-panel input{box-sizing:border-box;width:100%;padding:6px 8px;border:1px solid #cbd5e1;border-radius:6px;font-size:12px;}
    .r-panel button{margin-top:8px;}
    .r-math{background:#f8fafc;border:1px solid #e2e8f0;padding:9px;border-radius:7px;margin:10px 0;}
    .r-error{color:#9f1239;font-weight:700;}
    .r-caveat{color:#64748b;font-size:11px;}
    .r-fixed-note{font-size:12px;font-weight:700;color:#065f46;background:#ecfdf5;border:1px solid #a7f3d0;padding:7px;border-radius:6px;}
    .r-validation{padding-bottom:10px;}
    .r-validation h3{font-size:14px;margin:0 0 7px;}
    .r-validation select{width:100%;padding:7px;border:1px solid #cbd5e1;border-radius:6px;background:#fff;color:#0f172a;font-size:12px;}
    .r-validation table{width:100%;border-collapse:collapse;font-size:11px;margin:8px 0;}
    .r-validation th,.r-validation td{border-bottom:1px solid #e2e8f0;padding:5px 3px;text-align:left;vertical-align:top;}
    .r-validation th{color:#475569;font-weight:700;}
    .r-v-ok{color:#166534;font-weight:700;}.r-v-bad{color:#9f1239;font-weight:700;}.r-v-neutral{color:#64748b;}
    .r-validation .r-validation-codes{font-family:ui-monospace,SFMono-Regular,Consolas,monospace;overflow-wrap:anywhere;font-size:10px;}
    .r-validation .r-v-row{margin:6px 0;}
    .r-validation .r-v-hint{color:#64748b;font-size:11px;margin:5px 0;}

    .r-symbolic-badge{color:#075985;background:#f0f9ff;border:1px solid #bae6fd;padding:6px 8px;border-radius:6px;font-weight:700;}
    .r-symbolic-table{width:100%;border-collapse:collapse;font-size:11px;margin:8px 0;}
    .r-symbolic-table th,.r-symbolic-table td{padding:5px 3px;border-bottom:1px solid #e2e8f0;text-align:left;vertical-align:top;}
    .r-symbolic-table small{color:#64748b;}
    #r-calc details{margin:9px 0;}
    #r-calc summary{cursor:pointer;}
    @media(max-width:900px){.r-layout{grid-template-columns:1fr}.r-panel{max-height:none}}


    /* Two in-component workspaces share the same live state library.  Keeping
       them in one iframe avoids a Streamlit rerun or cross-iframe state loss. */
    .workspace-tabs {display:flex;gap:7px;padding:5px 0 13px;border-bottom:1px solid #dbe3ee;margin-bottom:14px;}
    .workspace-tab {border:1px solid #cbd5e1;background:#f8fafc;color:#334155;border-radius:8px;padding:9px 20px;font-size:15px;font-weight:700;cursor:pointer;}
    .workspace-tab.active {background:#e0e7ff;border-color:#818cf8;color:#3730a3;}
    .workspace-panel[hidden] {display:none!important;}
    .state-name-input {border:1px solid #cbd5e1;border-radius:7px;padding:7px 9px;font-size:13px;width:155px;max-width:100%;}
    .playground-state-select {border:1px solid #cbd5e1;border-radius:7px;padding:7px 9px;font-size:13px;min-width:220px;max-width:100%;background:#fff;}
    .state-controls {display:flex;align-items:center;flex-wrap:wrap;gap:9px;margin-bottom:12px;}
    .state-controls select {min-width:240px;max-width:100%;border:1px solid #cbd5e1;background:#fff;border-radius:7px;padding:8px;font-size:13px;}
    .state-msg {font-size:13px;color:#475569;margin:6px 0 12px;}
    .ip-panel {border:1px solid #cbd5e1;border-radius:9px;padding:13px 15px;margin:5px 0 15px;background:#f8fafc;}
    .ip-panel h3 {font-size:15px;margin:0 0 10px;color:#0f172a;}
    .ip-controls {display:flex;align-items:center;flex-wrap:wrap;gap:10px;}
    .ip-field {display:flex;align-items:center;gap:7px;font-size:13px;font-weight:600;min-width:0;max-width:100%;}
    .ip-operator-controls {margin-bottom:8px;}
    .ip-operator-equation {font-size:20px;overflow-x:auto;max-width:100%;padding:6px 0 12px;}
    .ip-operator-equation math {font-size:1em;}
    .ip-operator-controls select {min-width:220px;}
    .ip-field select {min-width:180px;max-width:100%;border:1px solid #cbd5e1;border-radius:7px;padding:8px;background:white;}
    .ip-note {font-size:12px;color:#475569;line-height:1.6;margin:8px 0 0;}
    .ip-output {font-size:13px;line-height:1.65;margin-top:10px;overflow-wrap:anywhere;}
    .ip-value {font-size:18px;font-weight:750;color:#0f172a;margin:8px 0;}
    .ip-output details {margin-top:10px;}
    .ip-output summary {cursor:pointer;font-weight:650;}
    .ip-output pre {max-height:230px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;font-size:11px;background:white;padding:9px;border:1px solid #e2e8f0;border-radius:5px;}
    .ip-norms {display:flex;gap:20px;flex-wrap:wrap;margin:7px 0;}
    .ip-error {color:#991b1b;font-weight:600;}
    @media(max-width:600px){.ip-field{width:100%;}.ip-field select{min-width:0;flex:1;}}
    .calculation-layout {display:grid;grid-template-columns:minmax(0,1fr) 320px;gap:15px;align-items:start;}
    #calculation-plot {width:100%;height:760px;min-width:0;}
    .calculation-side {background:white;border:1px solid #e2e8f0;border-radius:10px;padding:13px;max-height:760px;overflow:auto;font-size:12px;line-height:1.5;}
    .calculation-side h3 {font-size:15px;margin:0 0 9px;color:#0f172a;}
    .calculation-side p {overflow-wrap:anywhere;}
    .state-event-list {margin:8px 0;padding-left:23px;max-height:350px;overflow-y:auto;overflow-wrap:anywhere;}
    .state-event-list li {margin:4px 0;}
    .btn:disabled {opacity:0.48;cursor:not-allowed;}
    @media(max-width:900px) {.calculation-layout {grid-template-columns:1fr;} .calculation-side{max-height:none;}}
    .playground-op-panel[hidden] {display:none!important;}
    .playground-op-panel {border:1px solid #cbd5e1;border-radius:9px;background:#f8fafc;padding:10px 12px;margin:0 0 10px;max-width:100%;}
    .playground-op-header {display:flex;justify-content:space-between;align-items:center;gap:10px;font-size:14px;color:#0f172a;}
    .playground-op-equivalence {font-size:17px;margin:7px 0 3px;}
    .playground-op-panel .playground-op-equation {font-size:19px;max-height:220px;overflow:auto;white-space:nowrap;padding:6px 2px;border-top:1px solid #e2e8f0;}
    .playground-op-note {font-size:12px;line-height:1.45;color:#64748b;margin:5px 0 0;}
    /* Calculation-only operator drafts. These never enter a state's gate log. */
    .designer-toolbar {margin:8px 0;}
    .designer-toolbar .designer-mode.active {background:#ccfbf1;border-color:#0d9488;color:#115e59;}
    .designer-toolbar #defined-operators-select {min-width:180px;max-width:100%;border:1px solid #cbd5e1;border-radius:7px;padding:7px 9px;background:white;font-size:13px;}
    .designer-toolbar #defined-operators-select:disabled {opacity:.48;cursor:not-allowed;}
    .designer-save-row {display:flex;align-items:center;flex-wrap:wrap;gap:8px;margin:8px 0 12px;}
    .designer-save-row select {min-width:190px;max-width:100%;border:1px solid #cbd5e1;border-radius:7px;padding:8px;background:white;font-size:13px;}
    .designer-save-row label {font-size:13px;color:#475569;}
    .designer-order {margin:8px 0 12px;padding:6px 0;min-width:0;}
    .designer-product {font-size:25px;line-height:1.5;overflow-x:auto;max-width:100%;padding:6px 0;}
    .designer-product math {font-family:"Cambria Math","STIX Two Math",math;font-size:1em;white-space:nowrap;}
    .designer-status {font-size:13px;color:#991b1b;line-height:1.5;margin:8px 0;}
    .designer-status[hidden] {display:none!important;}
    .operator-scalar-dialog {border:1px solid #cbd5e1;border-radius:12px;padding:20px;width:min(330px,calc(100vw - 70px));color:#0f172a;box-shadow:0 12px 35px rgba(15,23,42,.20);}
    .operator-scalar-dialog::backdrop {background:rgba(15,23,42,.28);}
    .operator-scalar-dialog h3 {margin:0 0 16px;font-size:17px;}
    .operator-scalar-dialog label {display:block;font-size:13px;margin-bottom:6px;}
    .operator-scalar-dialog input {box-sizing:border-box;width:100%;border:1px solid #94a3b8;border-radius:7px;padding:9px;font-size:16px;}
    .operator-scalar-actions {display:flex;justify-content:flex-end;gap:8px;margin-top:14px;}
    #calculation-tab > .ip-panel {margin-top:18px;}
    @media(max-width:600px){.designer-save-row select{min-width:0;flex:1;}.designer-save-row .state-name-input{flex:1;}}
  </style>
</head>
<body>
  <div class="wrapper">
    <nav class="workspace-tabs" aria-label="Kagome workspace tabs">
      <button type="button" class="workspace-tab active" id="playground-tab-btn" aria-selected="true">Playground</button>
      <button type="button" class="workspace-tab" id="calculation-tab-btn" aria-selected="false">Calculation</button>
    </nav>
    <section class="workspace-panel" id="playground-tab" aria-label="Playground">
    <div class="toolbar anyon-toolbar">
      <span class="toolbar-label">Anyon</span>
      <select class="anyon-selector" id="anyon-select" aria-label="Choose an anyon to construct">
        <option value="">Select an anyon…</option>
        <option value="e_R">e_R</option>
        <option value="e_B">e_B</option>
        <option value="e_G">e_G</option>
        <option value="e_BG">e_BG (Blue + Green Z strings)</option>
        <option value="e_BR">e_BR (Blue + Red Z strings)</option>
        <option value="e_RG">e_RG (Red + Green Z strings)</option>
        <option value="e_RGB">e_RGB (Red + Green + Blue Z strings)</option>
        <option value="m_R">m_R</option>
        <option value="m_B">m_B</option>
        <option value="m_G">m_G</option>
        <option value="m_BG">m_BG (Blue then Green)</option>
        <option value="m_BR">m_BR (Blue then Red)</option>
        <option value="m_RG">m_RG (Red then Green)</option>
        <option value="f_R">f_R (m_R with red Z string)</option>
        <option value="f_B">f_B (m_B with blue Z string)</option>
        <option value="f_G">f_G (m_G with green Z string)</option>
        <option value="f_BG">f_BG (m_BG with blue Z string)</option>
        <option value="f_BR">f_BR (m_BR with blue Z string)</option>
        <option value="f_RG">f_RG (m_RG with red Z string)</option>
        <option value="s">s (C01 cyclic CZ · straight + acute bends)</option>
        <option value="sbar">sbar (C01 cyclic CZ · straight + acute bends)</option>
      </select>
      <span class="anyon-hint" id="anyon-hint">Choose an anyon, then click a highlighted qubit.</span>
      <span class="anyon-summary" id="anyon-summary"></span>
      <button class="btn action" id="finish-s-btn" hidden
        title="Finish the current s/sbar ribbon, audit bulk stars, and apply P+ only at nontrivial clean endpoints">Finish s string</button>
    </div>

    <div class="toolbar" aria-label="Operations toolbar">
      <span class="toolbar-label">Operations</span>
      <button class="btn mode-btn active" data-mode="Z" title="Append Z to the ordered circuit; use Undo or Erase to remove">Z</button>
      <button class="btn mode-btn" data-mode="X" title="Append X to the ordered circuit, including on a qubit used before">X</button>
      <button class="btn mode-btn" data-mode="R" title="Append R = exp(+iπ Z/4) to the ordered circuit">R</button>
      <button class="btn mode-btn" data-mode="Rdag" title="Append R† = exp(−iπ Z/4) to the ordered circuit">R†</button>
      <button class="btn mode-btn" data-mode="CZ" title="Append CZ between two qubits; repeating a pair adds another gate">CZ</button>
      <button class="btn mode-btn" data-mode="A" title="Apply the complete 12-qubit star operator Aₛ (six X tips and six CZ ring gates); click a complete star">Aₛ</button>
      <button class="btn mode-btn" data-mode="B" title="Apply Bₜ = Z·Z·Z on a complete Kagome triangle; click a complete triangle">Bₜ</button>
      <button class="btn mode-btn" data-mode="P_PLUS" title="Postselect star Aₛ = +1; Pₛ⁺ = (I + Aₛ)/2">P+</button>
      <button class="btn mode-btn" data-mode="P_MINUS" title="Postselect star Aₛ = −1; Pₛ⁻ = (I − Aₛ)/2">P-</button>
      <button class="btn mode-btn" data-mode="S_PLUS" title="Project on +1 of a C01 semion loop around a three-star triangle: (I+O+O²+O³)/4">s+</button>
      <button class="btn mode-btn" data-mode="S_MINUS" title="Project on −1 of a C01 semion loop around a three-star triangle: (I−O+O²−O³)/4">s-</button>
      <button class="btn mode-btn" data-mode="ERASE">Erase</button>
      <button class="btn action" id="undo-btn">Undo</button>
      <button class="btn action" id="clear-btn">Clear</button>
      <button class="btn expectation-btn" data-expectation="STAR"
        title="Click a complete hexagonal star to inspect its expectation">Aₛ Exp.</button>
      <button class="btn expectation-btn" data-expectation="TRIANGLE"
        title="Click a complete monochromatic triangle to inspect its expectation">Bₜ Exp.</button>
    </div>

    <div class="toolbar functions-toolbar" aria-label="Functions toolbar">
      <span class="toolbar-label">Functions</span>
      <button class="btn action" id="import-states-btn" title="Import one saved state or a collection of states">Import</button>
      <input type="file" id="import-states-file" accept=".json,application/json" hidden aria-label="Choose a saved Kagome JSON file" />
      <button class="btn action" id="export-states-btn" title="Download saved states and operator combinations in one JSON file">Export</button>
      <button class="btn action" id="zoom-btn">Zoom</button>
      <button class="btn action" id="save-btn">Save PNG</button>
      <input class="state-name-input" id="state-name-input" type="text" maxlength="100"
        placeholder="State or operator name" aria-label="State or operator name" />
      <button class="btn action" id="save-state-btn" title="Store the named state in the in-app library (use Export to download JSON)">Save state</button>
      <button type="button" class="btn action" id="save-as-operator-btn" title="Save the gates currently on the Playground as a named operator for Calculation">Save as operator</button>
      <select class="playground-state-select" id="playground-state-select" aria-label="Choose a saved state to edit or create a new state">
        <option value="__NEW__">Create a new state…</option>
      </select>
    </div>

    <div class="toolbar visibility-toolbar" aria-label="Visibility toolbar">
      <span class="toolbar-label">Visibility</span>
      <button class="btn visibility-btn active" data-visibility="Z" title="Show or hide Z labels">Z</button>
      <button class="btn visibility-btn active" data-visibility="X" title="Show or hide X labels">X</button>
      <button class="btn visibility-btn active" data-visibility="R" title="Show or hide R and R† labels (also within XR/RX)">R</button>
      <button class="btn visibility-btn active" data-visibility="CZ" title="Show or hide CZ connections and labels">CZ</button>
      <button class="btn visibility-btn active" data-visibility="P" title="Show or hide postselected star projector marks">Projectors</button>
      <button class="btn violation-btn active" data-violation="STAR" title="Show or hide violated star operators">Aₛ Vio.</button>
      <button class="btn violation-btn active" data-violation="TRIANGLE" title="Show or hide violated triangle operators">Bₜ Violation</button>
      <button type="button" class="btn visibility-btn" data-visibility="DISPLAY_OP"
        title="Show or hide the mathematical preparation operator in the actual saved/Undo order" aria-pressed="false">Display Op.</button>
    </div>

    <section class="playground-op-panel" id="playground-op-panel" aria-label="Playground state-preparation operator" hidden>
      <div class="playground-op-header"><strong>State-preparation operator</strong>
        <span id="playground-op-count" class="anyon-hint"></span></div>
      <div class="playground-op-equivalence" id="playground-op-equivalence"></div>
      <div class="designer-product playground-op-equation" id="playground-op-equation" aria-live="polite"></div>
      <p class="playground-op-note">Rightmost operator acts first. P± and s± remain postselections; their outcome-normalization factors are not included in O. This is the exact ordered preparation product, without gate cancellation.</p>
    </section>

    <div class="status" id="status">Mode: Z</div>

    <div class="content-layout">
      <div class="plot-pane">
        <div id="plot"></div>
      </div>

      <aside class="qubit-panel">
        <h3>Tracked qubits</h3>

        <div class="tracker-controls">
          <select id="qubit-select" aria-label="Choose qubit to track"></select>
          <button class="btn action" id="add-qubit-btn">Add</button>
        </div>

        <table class="tracker-table" aria-label="Tracked qubit operations">
          <thead>
            <tr>
              <th>Qubit</th>
              <th>Applied operators</th>
              <th></th>
            </tr>
          </thead>
          <tbody id="tracker-table-body"></tbody>
        </table>

        <p class="tracker-empty" id="tracker-empty">
          No qubits added yet.
        </p>

        <section id="expectation-panel" class="expectation-panel" aria-live="polite">
          <h3>Expectation calculation</h3>
          <p class="expectation-intro" id="expectation-content">
            Press <strong>Star exp.</strong> or <strong>Triangle exp.</strong>, then click inside a complete polygon on the lattice.
          </p>
        </section>
        <section id="projector-panel" class="expectation-panel" aria-live="polite">
          <h3>Projectors (postselected)</h3>
          <div id="projector-content" class="expectation-intro">No star projectors have been applied.</div>
        </section>
      </aside>
    </div>
    <div class="r-toolbar">
      <span class="toolbar-label">R calculation</span>
      <select class="anyon-selector" id="r-select" aria-label="Choose a candidate string for microscopic R calculation">
        <option value="">Select s or sbar…</option>
        <option value="s">s (C01)</option>
        <option value="sbar">sbar (C01)</option>
      </select>
      <label class="toolbar-label" for="r-arm-steps">Horizontal arm length</label>
      <select id="r-arm-steps" aria-label="Number of nearest-neighbour steps per microscopic R arm">
        <option value="8" selected>8 steps (9 spine qubits)</option>
      </select>
      <label class="toolbar-label" for="r-source-projections">Interface repair</label>
      <select id="r-source-projections" aria-label="Microscopic R interface repair protocol">
        <option value="charge" selected>Clean endpoint P+ + electric Z transport</option>
        <option value="2">Legacy two P+ (exploratory)</option>
        <option value="4">Legacy four P+ (zero-branch diagnostic)</option>
      </select>
      <span class="anyon-hint">Inward acute-bend Y arm: two paired 60° turns after the diagonal run. For these tests use at least 20 × 20 unit cells. Check all source-star projections and residual violations before interpreting R.</span>
    </div>

    <section class="r-studio" id="r-studio" hidden>
      <div class="r-toolbar">
        <span class="r-heading">Microscopic R calculation — symbolic</span>
      </div>
      <p id="r-overview" class="r-overview"></p>
      <div class="r-step-row"><span class="r-process-title">Process (1)</span>
        <button class="btn r-step" data-r-process="A" data-r-step="1">1. Split S(1,2)</button>
        <button class="btn r-step" data-r-process="A" data-r-step="2">2. Move 1 → Y</button>
        <button class="btn r-step" data-r-process="A" data-r-step="3">3. Move 2 → 1</button>
        <button class="btn r-step" data-r-process="A" data-r-step="4">4. Move 1 → 0</button>
      </div>
      <div class="r-step-row"><span class="r-process-title">Process (2)</span>
        <button class="btn r-step" data-r-process="B" data-r-step="1">1. Split S(1,2)</button>
        <button class="btn r-step" data-r-process="B" data-r-step="2">2. Move 1 → 0</button>
        <button class="btn r-step" data-r-process="B" data-r-step="3">3. Move 2 → 1</button>
        <button class="btn r-step" data-r-process="B" data-r-step="4">4. Move 1 → Y</button>
      </div>
      <div id="r-stage-caption" class="r-stage-caption"></div>
      <div class="r-layout">
        <div id="r-plot" aria-label="Selected microscopic T-junction process lattice"></div>
        <aside class="r-panel">
          <section class="r-validation" aria-label="Validate selected microscopic movement">
            <h3>Interface validation</h3>
            <p class="r-v-hint">Inspect each stage of the currently selected process. This only tests the specified finite-patch transport circuit; it does not assume a semion phase.</p>
            <label for="r-checkpoint">Display on lattice</label>
            <select id="r-checkpoint" aria-label="Displayed checkpoint within selected movement">
              <option value="before">Before this movement</option>
              <option value="ribbon">After fresh s ribbon</option>
              <option value="x">After interface X</option>
              <option value="projected" selected>After interface projectors</option>
            </select>
            <div id="r-validation-content" aria-live="polite">Choose a movement button to inspect its interface.</div>
          </section>
          <h3 style="margin-top:14px;border-top:1px solid #e2e8f0;padding-top:10px;">R overlap / consistency checks</h3>
          <div id="r-calc" aria-live="polite">Complete both processes to evaluate their overlap.</div>
          <details open>
            <summary><strong>Interface corrections for displayed move</strong></summary>
            <p class="r-caveat">The suggested X and star-projector IDs are <strong>not</strong> guaranteed by the drawing. Verify them against the physical interface. A +1 star projection is a postselected measurement, not an X/Z/CZ gate.</p>
            <p class="r-fixed-note" id="r-fixed-x-note" aria-live="polite"></p>
            <label for="r-edit-x">Additional interface X qubit IDs, comma-separated</label>
            <input id="r-edit-x" placeholder="e.g. 42, 73" aria-label="Interface X correction qubit IDs"/>
            <label for="r-edit-stars">Complete star IDs to project onto A=+1</label>
            <input id="r-edit-stars" placeholder="e.g. 5, 8, 9" aria-label="Interface projected star IDs"/>
            <button class="btn" id="r-save-adjust" disabled>Apply to this movement (both processes)</button>
          </details>
          <p class="r-caveat">The calculation uses the C01 cyclic CZ dressing, X/R/R† gates and ordered P=(I+A)/2 projectors. Its T-junction result requires separate physical validation as an exchange phase. The symbolic engine preserves complex phases and normalizes every successful projection without enumerating 2^N amplitudes. The finite-open-patch reference state is unchanged.</p>
        </aside>
      </div>
    </section>
    </section><!-- Playground -->
    <section class="workspace-panel" id="calculation-tab" aria-label="Calculation" hidden>
      <div class="state-controls">
        <label class="toolbar-label" for="calculation-state-select">Saved state</label>
        <select id="calculation-state-select" aria-label="Choose a saved state"><option value="">Select a state…</option></select>
        <button class="btn action" id="calculation-import-btn">Import</button>
        <button class="btn action" id="calculation-export-btn">Export</button>
        <span class="anyon-hint" id="saved-count">0 states saved</span>
      </div>
      <div class="toolbar designer-toolbar" aria-label="Calculation Operators toolbar">
        <span class="toolbar-label">Operators</span>
        <button type="button" class="btn designer-mode" data-designer-mode="Z" title="Design Z on a qubit" aria-pressed="false">Z</button>
        <button type="button" class="btn designer-mode" data-designer-mode="X" title="Design X on a qubit" aria-pressed="false">X</button>
        <button type="button" class="btn designer-mode" data-designer-mode="Y" title="Design Pauli Y on a qubit" aria-pressed="false">Y</button>
        <button type="button" class="btn designer-mode" data-designer-mode="CZ" title="Choose two distinct qubits for CZ" aria-pressed="false">CZ</button>
        <button type="button" class="btn designer-mode" data-designer-mode="R" title="R = exp(+iπ Z/4)" aria-pressed="false">R</button>
        <button type="button" class="btn designer-mode" data-designer-mode="Rdag" title="R† = exp(−iπ Z/4)" aria-pressed="false">R†</button>
        <button type="button" class="btn designer-mode" data-designer-mode="P_PLUS" title="Design (I + Aₛ)/2 on a complete star; no postselection is performed" aria-pressed="false">P+</button>
        <button type="button" class="btn designer-mode" data-designer-mode="P_MINUS" title="Design (I − Aₛ)/2 on a complete star; no postselection is performed" aria-pressed="false">P-</button>
        <button type="button" class="btn designer-mode" data-designer-mode="S_PLUS" title="Design (I+O+O²+O³)/4 around an up/down three-star triangle" aria-pressed="false">s+</button>
        <button type="button" class="btn designer-mode" data-designer-mode="S_MINUS" title="Design (I−O+O²−O³)/4 around an up/down three-star triangle" aria-pressed="false">s-</button>
        <button type="button" class="btn designer-mode" data-designer-mode="A" title="Design the full Aₛ operator on a complete star" aria-pressed="false">Aₛ</button>
        <button type="button" class="btn designer-mode" data-designer-mode="B" title="Design Bₜ on a complete monochromatic triangle" aria-pressed="false">Bₜ</button>
        <button type="button" class="btn designer-expression" data-designer-expression="I" title="Insert the identity operator">I</button>
        <button type="button" class="btn designer-expression" data-designer-expression="PLUS" title="Add the next term">+</button>
        <button type="button" class="btn designer-expression" data-designer-expression="MINUS" title="Subtract the next term or start a negative term">−</button>
        <button type="button" class="btn designer-expression" data-designer-expression="TIMES" title="Enter a scalar coefficient (or multiply the preceding factor by a scalar)">×</button>
        <button type="button" class="btn designer-expression" data-designer-expression="DIVIDE" title="Divide the preceding product or bracketed expression by a scalar">÷</button>
        <button type="button" class="btn designer-expression" data-designer-expression="LPAREN" title="Open a bracket">(</button>
        <button type="button" class="btn designer-expression" data-designer-expression="RPAREN" title="Close a bracket">)</button>
        <label class="toolbar-label" for="defined-operators-select">Defined operators</label>
        <select id="defined-operators-select" aria-label="Insert a previously defined operator into this expression" title="Insert a saved operator as a reusable symbolic factor">
          <option value="">Insert saved operator…</option>
        </select>
      </div>
      <div class="designer-save-row" aria-label="Save operator combinations">
        <input class="state-name-input" id="operator-name-input" type="text" maxlength="100" placeholder="Operator name" aria-label="Name for operator combination" />
        <button type="button" class="btn action" id="save-operators-btn">Save Operators</button>
        <label for="saved-operators-select">Saved operators</label>
        <select id="saved-operators-select" aria-label="Choose a saved operator combination"><option value="">New combination…</option></select>
        <button type="button" class="btn action" id="operator-undo-btn" title="Undo only the last proposed operator or cancel a pending CZ">Undo last</button>
        <button type="button" class="btn action" id="operator-clear-btn" title="Start a new empty operator draft; saved combinations are kept">Clear draft</button>
        <span id="operator-saved-count" class="anyon-hint">0 operator combinations saved</span>
      </div>
      <dialog id="operator-scalar-dialog" class="operator-scalar-dialog" aria-labelledby="operator-scalar-title">
        <form id="operator-scalar-form">
          <h3 id="operator-scalar-title">Multiply by a scalar</h3>
          <label for="operator-scalar-input">Scalar</label>
          <input id="operator-scalar-input" type="text" maxlength="90" autocomplete="off" placeholder="e.g. 4i or 5+6i" aria-describedby="operator-scalar-error" />
          <div id="operator-scalar-error" class="designer-status" role="alert"></div>
          <div class="operator-scalar-actions">
            <button type="button" class="btn action" id="operator-scalar-cancel">Cancel</button>
            <button type="submit" class="btn" id="operator-scalar-confirm">Insert</button>
          </div>
        </form>
      </dialog>
      <div id="operator-designer-status" class="designer-status" role="status" aria-live="polite" hidden></div>
      <section class="designer-order" aria-label="Designed operator">
        <div id="operator-product" class="designer-product" aria-live="polite" aria-atomic="true"></div>
      </section>
      <p class="state-msg" id="calculation-status" role="status">Save a state on Playground or import JSON to display it here. This canvas does not modify the saved state.</p>
      <div class="calculation-layout">
        <div id="calculation-plot" role="img" aria-label="Saved Kagome state with an editable, non-acting operator-design overlay"></div>
        <aside class="calculation-side">
          <h3>Saved-state details</h3>
          <div id="calculation-state-info">Select a saved state from the dropdown above.</div>
          <h3 style="margin-top:16px">State preparation (read-only)</h3>
          <div id="calculation-operation-list" class="state-msg">No state selected.</div>
          <p class="expectation-note">States retain their ordered X/Z/R/CZ/P operations. Inner Product uses these saved operations, not any unsaved Playground edits. The saved state is read-only; teal annotations belong only to the separate operator draft.</p>
        </aside>
      </div>
      <section class="ip-panel" aria-labelledby="ip-heading">
        <h3 id="ip-heading">Inner Product</h3>
        <div class="ip-controls ip-operator-controls">
          <label class="ip-field" for="ip-operator-select">Saved operator O
            <select id="ip-operator-select" aria-label="Saved operator for the matrix element"><option value="">I (identity)</option></select>
          </label>
        </div>
        <div id="ip-operator-equation" class="ip-operator-equation" aria-label="Selected saved operator">O = I</div>
        <div class="ip-controls">
          <label class="ip-field" for="ip-state-1">Ket |1⟩
            <select id="ip-state-1" aria-label="State 1 (ket)"><option value="">Choose |1⟩…</option></select>
          </label>
          <label class="ip-field" for="ip-state-2">Bra ⟨2|
            <select id="ip-state-2" aria-label="State 2 (bra)"><option value="">Choose |2⟩…</option></select>
          </label>
          <button class="btn action" id="ip-calculate-btn" disabled>Calculate ⟨2|O|1⟩</button>
          <button class="btn action" id="ip-normalized-btn" disabled
            title="Divide ⟨2|O|1⟩ by √(⟨2|2⟩ ⟨1|1⟩); the operator O is unchanged">Normalized ⟨2|O|1⟩</button>
        </div>
        <p class="ip-note">|j⟩ = Oⱼ|Ω⟩. Calculate returns ⟨2|O|1⟩; Normalized returns ⟨2|O|1⟩ / √(⟨2|2⟩ ⟨1|1⟩).
          O is unchanged. Choose I for an overlap, or the same state twice for an expectation value. Normalization requires both input norms to be nonzero. The canvas and unsaved operator draft are independent.</p>
        <div id="ip-result" class="ip-output" role="status" aria-live="polite">Save or import states, then choose both inputs.</div>
      </section>
    </section><!-- Calculation -->
  </div>

  <script>
    const siteData = __SITE_DATA__;
    const edgePairs = __EDGE_PAIRS__;
    const baseEdgeX = __BASE_EDGE_X__;
    const baseEdgeY = __BASE_EDGE_Y__;
    const starData = __STAR_DATA__;
    const triangleData = __TRIANGLE_DATA__;

    const plotDiv = document.getElementById("plot");
    const statusDiv = document.getElementById("status");
    const anyonSelect = document.getElementById("anyon-select");
    const anyonHint = document.getElementById("anyon-hint");
    const anyonSummary = document.getElementById("anyon-summary");
    const finishSBtn = document.getElementById("finish-s-btn");
    const modeButtons = Array.from(document.querySelectorAll(".mode-btn"));
    const visibilityButtons = Array.from(document.querySelectorAll(".visibility-btn"));
    const playgroundOpPanel = document.getElementById('playground-op-panel');
    const playgroundOpCount = document.getElementById('playground-op-count');
    const playgroundOpEquivalence = document.getElementById('playground-op-equivalence');
    const playgroundOpEquation = document.getElementById('playground-op-equation');
    const violationButtons = Array.from(document.querySelectorAll(".violation-btn"));
    const expectationButtons = Array.from(document.querySelectorAll(".expectation-btn"));
    const expectationContent = document.getElementById("expectation-content");
    const expectationPanel = document.getElementById("expectation-panel");
    const projectorContent = document.getElementById("projector-content");
    const zoomBtn = document.getElementById("zoom-btn");
    const saveBtn = document.getElementById("save-btn");
    const undoBtn = document.getElementById("undo-btn");
    const clearBtn = document.getElementById("clear-btn");
    const qubitSelect = document.getElementById("qubit-select");
    const addQubitBtn = document.getElementById("add-qubit-btn");
    const trackerTableBody = document.getElementById("tracker-table-body");
    const trackerEmpty = document.getElementById("tracker-empty");
    const playgroundTabBtn = document.getElementById("playground-tab-btn");
    const calculationTabBtn = document.getElementById("calculation-tab-btn");
    const playgroundTab = document.getElementById("playground-tab");
    const calculationTab = document.getElementById("calculation-tab");
    const stateNameInput = document.getElementById("state-name-input");
    const saveStateBtn = document.getElementById("save-state-btn");
    const playgroundStateSelect = document.getElementById("playground-state-select");
    const exportStatesBtn = document.getElementById("export-states-btn");
    const importStatesBtn = document.getElementById("import-states-btn");
    const importStatesFile = document.getElementById("import-states-file");
    const calculationSelect = document.getElementById("calculation-state-select");
    const calculationStatus = document.getElementById("calculation-status");
    const calculationPlot = document.getElementById("calculation-plot");
    const calculationStateInfo = document.getElementById("calculation-state-info");
    const calculationOperationList = document.getElementById("calculation-operation-list");
    const savedCount = document.getElementById("saved-count");
    const ipOperatorSelect = document.getElementById("ip-operator-select");
    const ipOperatorEquation = document.getElementById("ip-operator-equation");
    let ipSelectedOperatorSignature = null;
    const ipState1Select = document.getElementById("ip-state-1");
    const ipState2Select = document.getElementById("ip-state-2");
    const ipCalculateBtn = document.getElementById("ip-calculate-btn");
    const ipNormalizedBtn = document.getElementById("ip-normalized-btn");
    const ipResultDiv = document.getElementById("ip-result");
    let ipExactEngine = null;
    let ipCalculationToken = 0;
    let ipLastReport = null;
    const designerModeButtons = Array.from(document.querySelectorAll('.designer-mode'));
    const designerExpressionButtons = Array.from(document.querySelectorAll('.designer-expression'));
    const operatorScalarDialog = document.getElementById('operator-scalar-dialog');
    const operatorScalarTitle = document.getElementById('operator-scalar-title');
    const operatorScalarInput = document.getElementById('operator-scalar-input');
    const operatorScalarError = document.getElementById('operator-scalar-error');
    let operatorScalarAction = null;
    const operatorNameInput = document.getElementById('operator-name-input');
    const saveOperatorsBtn = document.getElementById('save-operators-btn');
    const savedOperatorsSelect = document.getElementById('saved-operators-select');
    const definedOperatorsSelect = document.getElementById('defined-operators-select');
    const operatorUndoBtn = document.getElementById('operator-undo-btn');
    const operatorClearBtn = document.getElementById('operator-clear-btn');
    const operatorProduct = document.getElementById('operator-product');
    const operatorDesignerStatus = document.getElementById('operator-designer-status');
    const operatorSavedCount = document.getElementById('operator-saved-count');
    // Independent session-only operator library. Drafts never act on the
    // canvas. Only an explicitly selected SAVED expression is evaluated on
    // temporary symbolic copies by the matrix-element calculator.
    let savedOperators = [];
    let nextSavedOperatorId = 1;
    let operatorDraft = [];
    let operatorDesignMode = null;
    let operatorPendingCZ = null;
    let operatorEditingId = null;
    let operatorDraftBaseline = JSON.stringify({name:'',operators:[]});
    let calculationPointer = null;
    let calculationPointerSerial = 0;
    let calculationConsumedPointer = -1;
    let savedStates = [];
    let selectedSavedId = null;
    let nextSavedStateId = 1;
    let activeWorkspaceTab = "playground";
    let playgroundEditingStateId = null;
    let playgroundBaselineSignature = "";
    let suppressPlaygroundStateChange = false;
    let blankPlaygroundState = null;


    const siteById = new Map(siteData.map(s => [s.id, s]));

    const nearestNeighborKeys = new Set(
      edgePairs.map(([a, b]) => pairKey(a, b))
    );
    
    const mNeighborIds = new Map(
      siteData.map(s => [s.id, new Set()])
    );
    
    for (const [a, b] of edgePairs) {
      mNeighborIds.get(a).add(b);
      mNeighborIds.get(b).add(a);
    }

    let currentMode = "Z";
    let localOps = new Map();   // site_id -> "X" or "Z"
    let czPairs = [];           // array of [a, b]
    let pendingCZ = null;       // first endpoint for CZ selection
    let history = [];           // array of { state, description }
    let zoomMode = false;

    // Guided Anyon mode: electric (Z), magnetic (X + automatic CZ), or
    // three-colour s/sbar ribbons using straight segments and paired acute bends.
    // A single-colour m circuit is recompiled CZ first, then X.
    // A two-colour m2 ribbon instead keeps TWO ordered factor blocks:
    // first-colour CZ -> X, THEN second-colour CZ -> X.
    let anyonKind = null;      // e/e2/e3, m/m2, f/f2, s/sbar, or null
    let anyonColor = null;     // "Red", "Blue", "Green", or null
    let anyonQubits = [];      // selected Z or X physical qubits
    let anyonStarPath = [];    // oriented single-colour e-star path (after 2nd Z)
    // A composite e guide is a product of independently extendable coloured
    // Z strings. Nothing is removed when a second colour or guide is added.
    let eMultiColors = [];
    let eMultiPaths = {};      // e.g. {Red:{qubits:[...],starPath:[...]},Blue:...}
    let mTrianglePath = [];    // oriented monochromatic triangle path
    let mAutoCZ = [];         // automatic CZ pairs in current m ribbon
    let mOptionCache = null;  // computed options for the current m path
    let mGuideId = null;      // unique ID for the current m guide session
    let nextMGuideId = 1;
    // Composite magnetic ribbons: one selected two-colour bond per step.
    // Do not merge their two chronological CZ/X blocks.
    let mPairColors = [];
    let mPairEdges = [];
    let mPairGuideId = null;
    let nextMPairGuideId = 1;
    let mPairBoard = null;
    let mPairOptionCache = null;
    // f = corresponding complete m ribbon, followed chronologically by Z on
    // its selected (first) colour. The f-specific dressing does not change m.
    let fZQubits = [];
    let sBasePath = [];       // directed spine; acute-bend turns insert one automatic site
    let sGuidedX = [];        // all physical X qubits, including triangle tips
    let sAutoCZ = [];         // compiled three-colour magnetic decorations
    let sGuideId = null;
    let nextSGuideId = 1;
    let sCandidateCache = null;
    // The completed s ribbons are kept so the NEXT s ribbon can identify a
    // common endpoint/star and guarantee a P+ at their interface BEFORE its gates.
    // All objects here are small, JSON-serializable descriptions (not quantum states).
    let sFinishedRibbons = [];
    let sInterfaceStatus = ""; // Display-only confirmation of the shared junction P+.

    // A physical qubit carries one colour of e anyon and belongs to zero,
    // one, or two complete stars of that colour in an open-boundary patch.
    const eStarIncidence = new Map();
    for (const star of starData) {
      for (const siteId of star.x_qubits) {
        if (!eStarIncidence.has(siteId)) {
          eStarIncidence.set(siteId, []);
        }
        eStarIncidence.get(siteId).push(star.id);
      }
    }

    // Triangle incidence and the corresponding complete encompassing star.
    // An incomplete star/triangle is not eligible for guided m construction.
    const triangleById = new Map(triangleData.map(t => [t.id, t]));
    const starById = new Map(starData.map(s => [s.id, s]));
    const centerKey = (point) => `${point[0].toFixed(6)}:${point[1].toFixed(6)}`;
    const starByCenter = new Map(starData.map(s => [centerKey(s.center), s.id]));
    const starForTriangle = new Map();
    const mTriangleIncidence = new Map();
    for (const triangle of triangleData) {
      const starId = starByCenter.get(centerKey(triangle.center));
      if (starId === undefined) continue;
      starForTriangle.set(triangle.id, starId);
      for (const id of triangle.qubits) {
        if (!mTriangleIncidence.has(id)) mTriangleIncidence.set(id, []);
        mTriangleIncidence.get(id).push(triangle.id);
      }
    }

    // All complete B_t triangles belonging to the central cell of each star.
    // Do not infer 'containing a triangle' from qubit-set intersection: a D4
    // star has six outer X tips and six inner hexagon vertices, whereas B_t
    // acts on the three same-colour triangle qubits around its center.
    const trianglesInStar = new Map(starData.map(st => [st.id, []]));
    for (const triangle of triangleData) {
      const id = starForTriangle.get(triangle.id);
      if (id !== undefined && trianglesInStar.has(id))
        trianglesInStar.get(id).push(triangle);
    }


    // The two loop templates are the exact chronological gate orders of
    // 'sp1' (down) and 'sp2' (up) in KSS_20261205_115818.json.
    // Each loop encloses three complete, different-colour stars.
    const semionReferenceLoops = {"down":[{"type":"X","qubits":[724]},{"type":"X","qubits":[726]},{"type":"X","qubits":[675]},{"type":"X","qubits":[623]},{"type":"X","qubits":[620]},{"type":"X","qubits":[670]},{"type":"X","qubits":[674]},{"type":"X","qubits":[728]},{"type":"X","qubits":[729]},{"type":"X","qubits":[676]},{"type":"X","qubits":[673]},{"type":"X","qubits":[622]},{"type":"X","qubits":[569]},{"type":"X","qubits":[618]},{"type":"X","qubits":[672]},{"type":"X","qubits":[669]},{"type":"X","qubits":[721]},{"type":"X","qubits":[725]},{"type":"Rdag","qubits":[724]},{"type":"R","qubits":[726]},{"type":"Rdag","qubits":[727]},{"type":"R","qubits":[677]},{"type":"Rdag","qubits":[675]},{"type":"R","qubits":[623]},{"type":"Rdag","qubits":[621]},{"type":"R","qubits":[619]},{"type":"Rdag","qubits":[620]},{"type":"R","qubits":[670]},{"type":"Rdag","qubits":[671]},{"type":"R","qubits":[723]},{"type":"CZ","qubits":[724,726]},{"type":"CZ","qubits":[724,677]},{"type":"CZ","qubits":[724,623]},{"type":"CZ","qubits":[724,621]},{"type":"CZ","qubits":[724,619]},{"type":"CZ","qubits":[724,620]},{"type":"CZ","qubits":[724,671]},{"type":"CZ","qubits":[726,727]},{"type":"CZ","qubits":[726,677]},{"type":"CZ","qubits":[726,675]},{"type":"CZ","qubits":[726,621]},{"type":"CZ","qubits":[726,620]},{"type":"CZ","qubits":[726,670]},{"type":"CZ","qubits":[726,723]},{"type":"CZ","qubits":[727,675]},{"type":"CZ","qubits":[727,623]},{"type":"CZ","qubits":[727,619]},{"type":"CZ","qubits":[727,670]},{"type":"CZ","qubits":[727,671]},{"type":"CZ","qubits":[727,723]},{"type":"CZ","qubits":[677,675]},{"type":"CZ","qubits":[677,621]},{"type":"CZ","qubits":[677,620]},{"type":"CZ","qubits":[677,670]},{"type":"CZ","qubits":[677,723]},{"type":"CZ","qubits":[675,623]},{"type":"CZ","qubits":[675,619]},{"type":"CZ","qubits":[675,670]},{"type":"CZ","qubits":[675,671]},{"type":"CZ","qubits":[675,723]},{"type":"CZ","qubits":[623,621]},{"type":"CZ","qubits":[623,619]},{"type":"CZ","qubits":[623,620]},{"type":"CZ","qubits":[623,671]},{"type":"CZ","qubits":[621,620]},{"type":"CZ","qubits":[621,670]},{"type":"CZ","qubits":[621,723]},{"type":"CZ","qubits":[619,620]},{"type":"CZ","qubits":[619,671]},{"type":"CZ","qubits":[620,670]},{"type":"CZ","qubits":[620,723]},{"type":"CZ","qubits":[670,671]},{"type":"CZ","qubits":[670,723]}],"up":[{"type":"X","qubits":[621]},{"type":"X","qubits":[672]},{"type":"X","qubits":[674]},{"type":"X","qubits":[677]},{"type":"X","qubits":[676]},{"type":"X","qubits":[622]},{"type":"X","qubits":[569]},{"type":"X","qubits":[618]},{"type":"X","qubits":[670]},{"type":"X","qubits":[673]},{"type":"X","qubits":[724]},{"type":"X","qubits":[728]},{"type":"X","qubits":[729]},{"type":"X","qubits":[675]},{"type":"X","qubits":[678]},{"type":"X","qubits":[625]},{"type":"X","qubits":[572]},{"type":"X","qubits":[623]},{"type":"R","qubits":[621]},{"type":"Rdag","qubits":[619]},{"type":"R","qubits":[620]},{"type":"Rdag","qubits":[672]},{"type":"R","qubits":[674]},{"type":"Rdag","qubits":[726]},{"type":"R","qubits":[727]},{"type":"Rdag","qubits":[677]},{"type":"R","qubits":[676]},{"type":"Rdag","qubits":[626]},{"type":"R","qubits":[624]},{"type":"Rdag","qubits":[622]},{"type":"CZ","qubits":[621,620]},{"type":"CZ","qubits":[621,674]},{"type":"CZ","qubits":[621,726]},{"type":"CZ","qubits":[621,727]},{"type":"CZ","qubits":[621,677]},{"type":"CZ","qubits":[621,626]},{"type":"CZ","qubits":[621,622]},{"type":"CZ","qubits":[619,620]},{"type":"CZ","qubits":[619,672]},{"type":"CZ","qubits":[619,726]},{"type":"CZ","qubits":[619,677]},{"type":"CZ","qubits":[619,676]},{"type":"CZ","qubits":[619,624]},{"type":"CZ","qubits":[620,674]},{"type":"CZ","qubits":[620,726]},{"type":"CZ","qubits":[620,727]},{"type":"CZ","qubits":[620,677]},{"type":"CZ","qubits":[620,626]},{"type":"CZ","qubits":[620,622]},{"type":"CZ","qubits":[672,726]},{"type":"CZ","qubits":[672,677]},{"type":"CZ","qubits":[672,676]},{"type":"CZ","qubits":[672,624]},{"type":"CZ","qubits":[674,727]},{"type":"CZ","qubits":[674,676]},{"type":"CZ","qubits":[674,626]},{"type":"CZ","qubits":[674,624]},{"type":"CZ","qubits":[674,622]},{"type":"CZ","qubits":[726,727]},{"type":"CZ","qubits":[726,677]},{"type":"CZ","qubits":[726,626]},{"type":"CZ","qubits":[726,622]},{"type":"CZ","qubits":[727,676]},{"type":"CZ","qubits":[727,626]},{"type":"CZ","qubits":[727,624]},{"type":"CZ","qubits":[727,622]},{"type":"CZ","qubits":[677,626]},{"type":"CZ","qubits":[677,622]},{"type":"CZ","qubits":[676,624]},{"type":"CZ","qubits":[626,624]},{"type":"CZ","qubits":[626,622]}]};
    const semionReferenceCentres = {
      down:[28.5,21.073284832672], up:[29.5,20.495934556613]
    };
    const physicalSiteByCoordinate = new Map(siteData.map(q=>[
      `${q.x.toFixed(6)}:${q.y.toFixed(6)}`,q.id]));
    const physicalStarByCoordinate = new Map(starData.map(st=>[
      `${st.center[0].toFixed(6)}:${st.center[1].toFixed(6)}`,st]));
    function coordinateKey(x,y){return `${x.toFixed(6)}:${y.toFixed(6)}`;}
    function semionLoopAt(triangle) {
      if(!triangle)throw Error('Unknown three-star semion triangle.');
      if(triangle.loopEvents)return triangle.loopEvents;
      const origin=semionReferenceCentres[triangle.orientation];
      const delta=[triangle.center[0]-origin[0],triangle.center[1]-origin[1]];
      const events=semionReferenceLoops[triangle.orientation].map(ev=>({
        type:ev.type,
        qubits:ev.qubits.map(q=>{
          // Source labels refer to the uploaded 18x18 sample's coordinates.
          const src=semionReferenceSiteById.get(q);
          if(!src)throw Error('Missing semion reference qubit '+q);
          const dest=physicalSiteByCoordinate.get(coordinateKey(src[0]+delta[0],src[1]+delta[1]));
          if(dest===undefined)throw Error('Incomplete semion loop near a boundary.');
          return dest;
        })
      }));
      triangle.loopEvents=events;
      return events;
    }
    const semionReferenceSiteById=new Map([[569,[28.5,18.18653347947321]],[572,[30.5,18.18653347947321]],[618,[27,19.05255888325765]],[619,[28,19.05255888325765]],[620,[27.5,19.918584287042087]],[621,[29,19.05255888325765]],[622,[30,19.05255888325765]],[623,[29.5,19.918584287042087]],[624,[31,19.05255888325765]],[625,[32,19.05255888325765]],[626,[31.5,19.918584287042087]],[669,[26,20.784609690826528]],[670,[27,20.784609690826528]],[671,[26.5,21.650635094610966]],[672,[28,20.784609690826528]],[673,[29,20.784609690826528]],[674,[28.5,21.650635094610966]],[675,[30,20.784609690826528]],[676,[31,20.784609690826528]],[677,[30.5,21.650635094610966]],[678,[32,20.784609690826528]],[721,[26,22.516660498395403]],[723,[27,22.516660498395403]],[724,[28,22.516660498395403]],[725,[27.5,23.38268590217984]],[726,[29,22.516660498395403]],[727,[30,22.516660498395403]],[728,[29.5,23.38268590217984]],[729,[31,22.516660498395403]]]);
    const semionBigTriangles=[];
    const semionTriangleById=new Map();
    const dyStar=Math.sqrt(3);
    for(const left of starData) {
      const x=left.center[0],y=left.center[1];
      const right=physicalStarByCoordinate.get(coordinateKey(x+2,y));
      if(!right)continue;
      for(const orientation of ['up','down']) {
        const tip=physicalStarByCoordinate.get(coordinateKey(x+1,y+(orientation==='up'?dyStar:-dyStar)));
        if(!tip || new Set([left.color,right.color,tip.color]).size!==3)continue;
        const triangle={id:semionBigTriangles.length,orientation,
          starIds:[left.id,right.id,tip.id],
          vertices:[left.center,right.center,tip.center],
          center:[x+1,y+(orientation==='up'?dyStar/3:-dyStar/3)]};
        try {semionLoopAt(triangle);}catch(_) {continue;}
        triangle.id=semionBigTriangles.length;
        semionBigTriangles.push(triangle);
        semionTriangleById.set(triangle.id,triangle);
      }
    }
    function validateSemionTriangle(id,starIds) {
      const t=semionTriangleById.get(id);
      if(!t)throw Error('Unknown or incomplete three-star loop region '+id+'.');
      if(starIds && JSON.stringify(starIds)!==JSON.stringify(t.starIds))
        throw Error('The saved semion triangle does not match this lattice.');
      return t;
    }
    function inSemionTriangle(x,y,t) {
      const [[ax,ay],[bx,by],[cx,cy]]=t.vertices;
      const d=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy);
      const a=((by-cy)*(x-cx)+(cx-bx)*(y-cy))/d;
      const b=((cy-ay)*(x-cx)+(ax-cx)*(y-cy))/d;
      return a>=-1e-8&&b>=-1e-8&&a+b<=1+1e-8;
    }
    function semionTrianglePath(t) {
      const pts=t.vertices;return `M ${pts[0][0]},${pts[0][1]} L ${pts[1][0]},${pts[1][1]} L ${pts[2][0]},${pts[2][1]} Z`;
    }
    function isSemionProjectorMode(mode=currentMode){return mode==='S_PLUS'||mode==='S_MINUS';}
    function isStarProjectorMode(mode=currentMode){return mode==='P_PLUS'||mode==='P_MINUS';}
    function isDesignerSemionMode(mode=operatorDesignMode){return mode==='S_PLUS'||mode==='S_MINUS';}
    function semionProjectorEvent(t,sign){return {type:'SP',qubits:[],spTriangleId:t.id,starIds:[...t.starIds],sign,source:'manual'};}

    // Display-only visibility state. Turning one of these off does not
    // remove the operator from the lattice state or tracked-qubit table.
    let operatorVisibility = {
      Z: true,
      X: true,
      R: true,
      CZ: true,
      P: true,
      DISPLAY_OP: false,
    };

    // Violation overlays are display-only.  The physics is always evaluated
    // from the active ordered operationLog.
    let violationVisibility = {
      STAR: true,
      TRIANGLE: true,
    };

    // Inspection is display-only: it never modifies the ordered circuit.
    let expectationMode = null; // "STAR", "TRIANGLE" or null
    let inspectedObject = null; // {kind, id}

    // Projector mode chooses a COMPLETE star by clicking its hexagon or center.
    // Projectors are non-unitary operations in the same chronological log.
    // The existing R workbench's exact phase-polynomial engine is reused for
    // positive-normalized conditional states; never treat P as a Pauli gate.
    let mainExactEngine = null;
    let mainExactKey = null;
    let mainExactState = null;
    let mainStarExpectationCache = new Map();

    function isProjectorMode() {
      return isStarProjectorMode() || isSemionProjectorMode();
    }
    function isHamiltonianMode(mode=currentMode) {return mode==='A'||mode==='B';}
    function isPolygonSelectionMode() {return isProjectorMode()||isHamiltonianMode();}

    function hasMainProjectors(events = operationLog) {
      return events.some(ev => ev.type === "P" || ev.type === "SP");
    }

    function mainEventKey(events) {
      return JSON.stringify(events.map(ev => [ev.type, ev.qubits, ev.starId ?? null, ev.triangleId ?? null, ev.sign ?? 1, ev.spTriangleId ?? null, ev.autoTrivial === true]));
    }

    function getMainExactEngine() {
      if (!mainExactEngine) mainExactEngine = new RSymbolicEngine(siteData, starData, triangleData);
      return mainExactEngine;
    }

    function mainExactStateFor(events = operationLog) {
      const key = mainEventKey(events);
      if (events === operationLog && key === mainExactKey && mainExactState) return mainExactState;
      const state = getMainExactEngine().run(events);
      if (events === operationLog) {
        mainExactKey = key;
        mainExactState = state;
        mainStarExpectationCache.clear();
      }
      return state;
    }

    // Ordered list of currently active operations.
    // Each entry is { id, type, qubits }.
    let operationLog = [];
    let nextOperationId = 1;

    // Qubits chosen by the user for the right-hand table.
    let trackedQubits = [];

    function setStatus(text) {
      statusDiv.textContent = text;
    }

    function initializeQubitSelector() {
      qubitSelect.innerHTML = "";

      // Keep the bulk-add action as the first dropdown option.
      const allActiveOption = document.createElement("option");
      allActiveOption.value = "__ALL_ACTIVE__";
      allActiveOption.textContent = "Generate all available option";
      qubitSelect.appendChild(allActiveOption);

      for (const site of siteData) {
        const option = document.createElement("option");
        option.value = String(site.id);
        option.textContent = `Qubit ${site.id}`;
        qubitSelect.appendChild(option);
      }
    }

    function activeQubitIds() {
      const active = new Set();

      // operationLog contains only operations that are still active after
      // erase / undo / clear, so it is the source of truth for this action.
      for (const event of operationLog) {
        for (const siteId of event.qubits) {
          active.add(siteId);
        }
      }

      return Array.from(active).sort((a, b) => a - b);
    }

    function addAllActiveQubits() {
      const activeIds = activeQubitIds();

      if (activeIds.length === 0) {
        setStatus("No qubits currently have operators applied.");
        return;
      }

      let addedCount = 0;

      for (const siteId of activeIds) {
        if (!trackedQubits.includes(siteId)) {
          trackedQubits.push(siteId);
          addedCount += 1;
        }
      }

      updateTrackedTable();

      if (addedCount === 0) {
        setStatus("All qubits with active operators are already being tracked.");
      } else {
        setStatus(`Added ${addedCount} qubit${addedCount === 1 ? "" : "s"} with active operators to the table.`);
      }
    }

    function addTrackedQubit(siteId) {
      if (!siteById.has(siteId)) {
        return;
      }

      if (!trackedQubits.includes(siteId)) {
        trackedQubits.push(siteId);
      }

      updateTrackedTable();
    }

    function removeTrackedQubit(siteId) {
      trackedQubits = trackedQubits.filter(id => id !== siteId);
      updateTrackedTable();
    }

    function operationsForQubit(siteId) {
      return operationLog.filter(event => event.qubits.includes(siteId));
    }

    function operationTextForQubit(event, siteId) {
      if (event.type === "CZ") {
        const partner = event.qubits.find(id => id !== siteId);
        return `CZ with qubit ${partner}`;
      }

      if (event.type === "X" && event.autoInterfaceCorrection) return "X (s-interface correction)";
      return event.type === "Rdag" ? "R†" : event.type;
    }

    function updateTrackedTable() {
      trackerTableBody.innerHTML = "";
      trackerEmpty.style.display = trackedQubits.length === 0 ? "block" : "none";

      for (const siteId of trackedQubits) {
        const row = document.createElement("tr");

        const qubitCell = document.createElement("td");
        qubitCell.textContent = String(siteId);

        const opsCell = document.createElement("td");
        const events = operationsForQubit(siteId);

        if (events.length === 0) {
          const empty = document.createElement("span");
          empty.className = "empty-ops";
          empty.textContent = "—";
          opsCell.appendChild(empty);
        } else {
          const sequence = document.createElement("div");
          sequence.className = "op-sequence";

          events.forEach((event, index) => {
            const entry = document.createElement("div");
            entry.className = "op-entry";
            entry.textContent = `${index + 1}. ${operationTextForQubit(event, siteId)}`;
            sequence.appendChild(entry);
          });

          opsCell.appendChild(sequence);
        }

        const removeCell = document.createElement("td");
        const removeButton = document.createElement("button");
        removeButton.className = "remove-track";
        removeButton.type = "button";
        removeButton.title = `Remove qubit ${siteId} from table`;
        removeButton.setAttribute("aria-label", `Remove qubit ${siteId} from table`);
        removeButton.textContent = "×";
        removeButton.addEventListener("click", () => removeTrackedQubit(siteId));
        removeCell.appendChild(removeButton);

        row.appendChild(qubitCell);
        row.appendChild(opsCell);
        row.appendChild(removeCell);
        trackerTableBody.appendChild(row);
      }
    }

    function recordOperation(type, qubits, source = "manual", guideId = null) {
      operationLog.push({
        id: nextOperationId++,
        type: type,
        qubits: [...qubits],
        source: source,
        guideId: guideId,
      });
    }

    function syncVisibleLocalOp(siteId) {
      for (let i = operationLog.length - 1; i >= 0; i--) {
        const event = operationLog[i];
        if ((event.type === "X" || event.type === "Z") && event.qubits.length === 1 && event.qubits[0] === siteId) {
          localOps.set(siteId, event.type);
          return;
        }
      }

      localOps.delete(siteId);
    }

    function pairKey(a, b) {
      return a < b ? `${a}-${b}` : `${b}-${a}`;
    }

    function isNearestNeighbor(a, b) {
      return nearestNeighborKeys.has(pairKey(a, b));
    }

    function snapshot() {
      return {
        localOps: Array.from(localOps.entries()),
        czPairs: czPairs.map(([a, b]) => [a, b]),
        pendingCZ: pendingCZ,
        currentMode: currentMode,
        anyonKind: anyonKind,
        anyonColor: anyonColor,
        anyonQubits: [...anyonQubits],
        anyonStarPath: [...anyonStarPath],
        eMultiColors: [...eMultiColors],
        eMultiPaths: JSON.parse(JSON.stringify(eMultiPaths)),
        mTrianglePath: [...mTrianglePath],
        mAutoCZ: mAutoCZ.map(pair => [...pair]),
        mGuideId: mGuideId,
        nextMGuideId: nextMGuideId,
        mPairColors: [...mPairColors],
        mPairEdges: [...mPairEdges],
        mPairGuideId: mPairGuideId,
        nextMPairGuideId: nextMPairGuideId,
        fZQubits: [...fZQubits],
        sBasePath: [...sBasePath],
        sGuidedX: [...sGuidedX],
        sAutoCZ: sAutoCZ.map(pair => [...pair]),
        sGuideId: sGuideId,
        nextSGuideId: nextSGuideId,
        sFinishedRibbons: sFinishedRibbons.map(r => ({...r,startStarIds:[...(r.startStarIds||[])],endStarIds:[...(r.endStarIds||[])]})),
        sInterfaceStatus: sInterfaceStatus,
        operationLog: operationLog.map(event => ({
          id: event.id,
          type: event.type,
          qubits: [...event.qubits],
          source: event.source || "manual",
          guideId: event.guideId ?? null,
          ...(event.type === "P" ? {starId: event.starId, sign: event.sign, autoTrivial: event.autoTrivial === true, autoSemion: event.autoSemion === true, autoInterface: event.autoInterface === true, interfaceOldGuideId: event.interfaceOldGuideId ?? null} : {}),
          ...(event.type === 'A' ? {starId:event.starId} : {}),
          ...(event.type === 'B' ? {triangleId:event.triangleId} : {}),
          ...(event.type === 'SP' ? {spTriangleId:event.spTriangleId,starIds:[...(event.starIds||[])],sign:event.sign}:{}),
          ...(event.autoInterfaceCorrection === true ? {autoInterfaceCorrection:true, autoInterface:true, autoSemion:true, interfaceOldGuideId:event.interfaceOldGuideId ?? null} : {}),
        })),
        nextOperationId: nextOperationId,
      };
    }

    function restoreState(state) {
      localOps = new Map(state.localOps);
      czPairs = state.czPairs.map(([a, b]) => [a, b]);
      pendingCZ = state.pendingCZ;
      currentMode = state.currentMode;
      // Old semion guide IDs cannot resume now that their modes are removed.
      // Their saved operationLog (the actual state preparation) stays intact.
      const restoredKind=state.anyonKind || null;
      anyonKind=isSGuide(restoredKind) || ["e","e2","e3","m","m2","f","f2"].includes(restoredKind)
        ? restoredKind : null;
      anyonColor = state.anyonColor || null;
      anyonQubits = [...(state.anyonQubits || [])];
      anyonStarPath = [...(state.anyonStarPath || [])];
      eMultiColors = [...(state.eMultiColors || [])];
      eMultiPaths = JSON.parse(JSON.stringify(state.eMultiPaths || {}));
      mTrianglePath = [...(state.mTrianglePath || [])];
      mAutoCZ = (state.mAutoCZ || []).map(pair => [...pair]);
      mGuideId = state.mGuideId ?? null;
      nextMGuideId = state.nextMGuideId ?? nextMGuideId;
      mPairColors = [...(state.mPairColors || [])];
      mPairEdges = [...(state.mPairEdges || [])];
      mPairGuideId = state.mPairGuideId ?? null;
      nextMPairGuideId = state.nextMPairGuideId ?? nextMPairGuideId;
      mPairBoard = mPairColors.length === 2 ? buildMPairBoard(mPairColors) : null;
      mPairOptionCache = null;
      fZQubits = [...(state.fZQubits || [])];
      // Historical s1/s2 and legacy states import as immutable gate histories,
      // without reactivating their deleted construction modes.
      sBasePath = isSGuide(anyonKind) ? [...(state.sBasePath || [])] : [];
      sGuidedX = isSGuide(anyonKind) ? [...(state.sGuidedX || [])] : [];
      sAutoCZ = isSGuide(anyonKind) ? (state.sAutoCZ || []).map(pair => [...pair]) : [];
      sGuideId = isSGuide(anyonKind) ? (state.sGuideId ?? null) : null;
      nextSGuideId = state.nextSGuideId ?? nextSGuideId;
      sFinishedRibbons = (state.sFinishedRibbons || []).map(r => ({...r,startStarIds:[...(r.startStarIds||[])],endStarIds:[...(r.endStarIds||[])]}));
      sInterfaceStatus = isSGuide(anyonKind) ? (state.sInterfaceStatus || "") : "";
      sCandidateCache = null;
      mOptionCache = null;
      anyonSelect.value = anyonKind
        ? (isSGuide()
          ? anyonKind : ((anyonKind === "m2" || anyonKind === "f2")
            ? `${anyonKind === "f2" ? "f" : "m"}_${mPairColors.map(c => c[0]).join("")}`
            : ((anyonKind === "e2" || anyonKind === "e3")
              ? `e_${eMultiColors.map(c => c[0]).join("")}`
              : `${anyonKind}_${anyonColor[0]}`)))
        : "";
      operationLog = state.operationLog.map(event => ({
        id: event.id,
        type: event.type,
        qubits: [...event.qubits],
        source: event.source || "manual",
        guideId: event.guideId ?? null,
        ...(event.type === "P" ? {starId: event.starId, sign: event.sign, autoTrivial: event.autoTrivial === true, autoSemion: event.autoSemion === true, autoInterface: event.autoInterface === true, interfaceOldGuideId: event.interfaceOldGuideId ?? null} : {}),
        ...(event.type === 'A' ? {starId:event.starId} : {}),
        ...(event.type === 'B' ? {triangleId:event.triangleId} : {}),
        ...(event.type === 'SP' ? {spTriangleId:event.spTriangleId,starIds:[...(event.starIds||[])],sign:event.sign}:{}),
        ...(event.autoInterfaceCorrection === true ? {autoInterfaceCorrection:true, autoInterface:true, autoSemion:true, interfaceOldGuideId:event.interfaceOldGuideId ?? null} : {}),
      }));
      nextOperationId = state.nextOperationId;
      mOptionCache = null;
      updateAnyonSummary();

      updateActiveModeButtons();
      render();
    }

    function pushHistory(description) {
      history.push({
        state: snapshot(),
        description: description,
      });
    }

    // ---------------------------------------------------------------
    // Electric and magnetic string guidance, with open boundaries.
    // ---------------------------------------------------------------
    // The only semion constructors are s and sbar. Both use C01 cyclic RGB
    // CZ dressing, with mirrored R/R† on the spine and paired 60° acute bends.
    function isCyclicSGuide(kind=anyonKind) {return kind==='s' || kind==='sbar';}
    function isAcuteSGuide(kind=anyonKind) {return isCyclicSGuide(kind);}
    function isSGuide(kind=anyonKind) {return isCyclicSGuide(kind);}
    function isMultiElectricGuide() { return anyonKind === "e2" || anyonKind === "e3"; }
    function isSingleMagneticGuide() { return anyonKind === "m" || anyonKind === "f"; }
    function isPairMagneticGuide() { return anyonKind === "m2" || anyonKind === "f2"; }
    function isFGuide() { return anyonKind === "f" || anyonKind === "f2"; }

    function anyonName() {
      if (!anyonKind) return "anyon";
      if (isPairMagneticGuide())
        return `${anyonKind === "f2" ? "f" : "m"}_${mPairColors.map(c => c[0]).join("")}`;
      if (isMultiElectricGuide()) return `e_${eMultiColors.map(c => c[0]).join("")}`;
      if (isSGuide()) return anyonKind;
      return `${anyonKind}_${anyonColor[0]}`;
    }

    function currentAnyonGate() {
      return isFGuide() ? "X + final Z" :
        (isSingleMagneticGuide() || isPairMagneticGuide()) ? "X" :
        (anyonKind === "e" || isMultiElectricGuide() ? "Z" : "XR/RX");
    }

    function sDirectionLabel() {
      if (sBasePath.length < 2) return "choose horizontal or diagonal";
      if (isAcuteSGuide()) {
        const g=sAcuteBendGeometry(sBasePath);
        return `${g?.corners.length/2||0} acute bend(s)${sBasePath.length>3 && sBasePath.at(-1)===sBasePath[0]?' · closed loop':''}`;
      }
      const [dx,dy]=sStepVector(sBasePath[0],sBasePath[1]);
      if (Math.abs(dy)<1e-5) return "horizontal";
      // Direction is described left-to-right regardless of click order.
      return dx*dy > 0 ? "diagonal rising right" : "diagonal falling right";
    }

    function updateAnyonSummary() {
      // Finishing is explicit, and switching to another tool also finishes.
      finishSBtn.hidden = !isSGuide() || sBasePath.length < 3;
      finishSBtn.textContent = 'Finish: audit + endpoint P+';
      if (!anyonKind) {
        anyonHint.textContent = "Choose an anyon, then click a highlighted qubit.";
        anyonSummary.textContent = "";
        return;
      }
      if (isPairMagneticGuide()) {
        const [first, second] = mPairColors;
        anyonHint.textContent = `Click a gold diamond on a ${first.toLowerCase()}-${second.toLowerCase()} bond. Each step places both Xs on one shared ribbon.${isFGuide() ? " The first-colour Z string is appended automatically." : ""}`;
        const n = mPairEdges.length;
        const countCZ = operationLog.filter(ev => ev.source === "guided-m2" &&
          ev.guideId === mPairGuideId && ev.type === "CZ").length;
        // f2 reports the actual, original m2 chronology: second colour first,
        // then first colour, then the new first-colour Z gates.
        const magneticOrder = isFGuide()
          ? `${second}: CZ → X; then ${first}: CZ → X`
          : `${first}: CZ → X; then ${second}: CZ → X`;
        anyonSummary.textContent = `${n} X per colour · ${countCZ} CZ · ${magneticOrder}${isFGuide() ? `; then ${fZQubits.length} ${first} Z` : ""}`;
      } else if (isSGuide()) {
        anyonHint.textContent =
          "s: R at the left corner of a horizontal upper triangle; sbar: R† there. Both use C01 (same colour / next Red→Blue→Green→Red) CZs, straight segments, paired acute bends, and clean endpoint P+ on Finish.";
        anyonSummary.textContent = sBasePath.length < 2
          ? (sBasePath.length ? "Select direction from the highlighted neighbors" : "Choose an upper/lower triangle spine")
          : `${sBasePath.length} spine · ${sDirectionLabel()} · ${sGuidedX.length} X · ${sBasePath[0]===sBasePath.at(-1)?sBasePath.length-1:sBasePath.length} R/R† · ${sAutoCZ.length} C01 CZ · endpoint P+ on Finish`;
      } else if (isMultiElectricGuide()) {
        anyonHint.textContent = "Build each coloured Z string by clicking highlighted qubits of that colour. Each colour has its own extendable path; previously placed gates may overlap.";
        const lengths=eMultiColors.map(color=>`${color}: ${(eMultiPaths[color]?.qubits || []).length} Z`);
        anyonSummary.textContent=lengths.join(' · ');
      } else if (anyonKind === "e") {
        anyonHint.textContent = "Choose highlighted qubits to extend the Z-string.";
        anyonSummary.textContent = anyonQubits.length
          ? `${anyonQubits.length} Z` : "";
      } else {
        anyonHint.textContent = `Choose only highlighted X qubits; CZ links are automatic.${isFGuide() ? " The matching-colour Z dressing is added last." : ""}`;
        anyonSummary.textContent = anyonQubits.length
          ? `${anyonQubits.length} X + ${mAutoCZ.length} auto CZ${isFGuide() ? ` + ${fZQubits.length} Z` : ""} · gate order: CZ → X${isFGuide() ? " → Z" : ""}`
          : `Gate order: CZ → X${isFGuide() ? " → Z" : ""}`;
      }
    }

    function completeEStarEnds(siteId, color=anyonColor) {
      const site = siteById.get(siteId);
      if (!site || site.colorName !== color) return [];
      return eStarIncidence.get(siteId) || [];
    }

    // The physical geometry is enforced independently for each colour.
    // In particular we do NOT forbid an existing operation on the site:
    // two identical Z operations at different positions in the chronological
    // circuit must remain distinct, even if they eventually cancel.
    function availableEPathQubits(color, qubits, starPath) {
      const chosen=new Set(qubits);
      const candidates=siteData.filter(site =>
        site.colorName === color && !chosen.has(site.id) &&
        completeEStarEnds(site.id,color).length===2);
      if (!qubits.length) return candidates.map(site=>site.id);
      if (qubits.length===1) {
        const starts=new Set(completeEStarEnds(qubits[0],color));
        return candidates.filter(site=>
          completeEStarEnds(site.id,color).filter(id=>starts.has(id)).length===1
        ).map(site=>site.id);
      }
      const moving=starPath[starPath.length-1];
      const visited=new Set(starPath);
      return candidates.filter(site=>{
        const ends=completeEStarEnds(site.id,color);
        if (!ends.includes(moving)) return false;
        const other=ends.find(id=>id!==moving);
        return other!==undefined && !visited.has(other);
      }).map(site=>site.id);
    }

    function availableEAnyonQubits() {
      return availableEPathQubits(anyonColor,anyonQubits,anyonStarPath);
    }

    function availableMultiEAnyonQubits() {
      const result=[];
      for(const color of eMultiColors) {
        const path=eMultiPaths[color] || {qubits:[],starPath:[]};
        result.push(...availableEPathQubits(color,path.qubits,path.starPath));
      }
      return result;
    }

    // Reuse the ordinary e-path star-dual routing, but only update the path
    // corresponding to the clicked qubit's colour. The other constituents
    // and every pre-existing gate remain in their original log positions.
    function handleMultiEAnyonQubit(siteId) {
      const color=siteById.get(siteId)?.colorName;
      if (!eMultiColors.includes(color)) return;
      const path=eMultiPaths[color] || {qubits:[],starPath:[]};
      if (!availableEPathQubits(color,path.qubits,path.starPath).includes(siteId)) return;
      const ends=completeEStarEnds(siteId,color);
      pushHistory(`${path.qubits.length?'extending':'starting'} ${anyonName()} ${color} Z string at qubit ${siteId}`);
      if (path.qubits.length===1) {
        const prev=completeEStarEnds(path.qubits[0],color);
        const shared=prev.find(id=>ends.includes(id));
        path.starPath=[prev.find(id=>id!==shared),shared,ends.find(id=>id!==shared)];
      } else if (path.qubits.length>=2) {
        const moving=path.starPath[path.starPath.length-1];
        path.starPath.push(ends.find(id=>id!==moving));
      }
      path.qubits.push(siteId);
      eMultiPaths[color]=path;
      anyonQubits.push(siteId); // union of constituents for guide highlighting
      recordOperation("Z",[siteId],"guided-e-multi");
      syncVisibleLocalOp(siteId);
    }

    function completeMTriangleEnds(siteId, color = anyonColor) {
      const site = siteById.get(siteId);
      if (!site || site.colorName !== color) return [];
      return (mTriangleIncidence.get(siteId) || []).filter(
        tId => triangleById.get(tId).color === color
      );
    }

    // Canonical GF(2) reduction of Z strings modulo complete Bt triangles.
    // It preserves the residual vector, unlike the boolean membership test.
    function reduceTriangleMask(mask) {
      let value = mask;
      for (let pivot = maxQubitId; pivot >= 0; pivot--) {
        const bit = qubitBit(pivot);
        if ((value & bit) && triangleZBasis[pivot] !== 0n) {
          value ^= triangleZBasis[pivot];
        }
      }
      return value;
    }

    let reducedZSingle = null;

    // For one single-colour X path, conjugation of an As star produces only
    // diagonal Z residues. All selected X qubits have the same colour, so
    // adjacent Xs never appear on the alternating-colour inner ring of one
    // star and no bare-X sign is generated. Cross-colour CZs do not generate
    // a sign either. We solve for CZs that eliminate all bulk Z residues
    // modulo Bt (not by the erroneous literal requirement Z(mask) === I).
    let mSingleXStarChanges = null;  // filled after triangle basis initialization

    function mStarResiduals(xQubits, czEdges) {
      const res = new Map(starData.map(s => [s.id, 0n]));
      for (const q of xQubits) {
        for (const [id, reduced] of mSingleXStarChanges.get(q) || []) {
          res.set(id, res.get(id) ^ reduced);
        }
      }
      for (const [a,b] of czEdges) {
        for (const id of eStarIncidence.get(a) || []) {
          res.set(id, res.get(id) ^ reducedZSingle.get(b));
        }
        for (const id of eStarIncidence.get(b) || []) {
          res.set(id, res.get(id) ^ reducedZSingle.get(a));
        }
      }
      return res;
    }

    // n=1: two terminal stars; n=2: three terminal stars (1+2).
    // n=3: 1+1, n=4: 1+2, etc. This implements the agreed parity
    // convention: the same CZ decoration is retained for n=2m-1 and 2m.
    function mAllowedStarIds(xQubits, trianglePath) {
      const selected = new Set([trianglePath[0], trianglePath[trianglePath.length-1]]);
      if (xQubits.length > 1 && xQubits.length % 2 === 0) {
        selected.add(trianglePath[trianglePath.length-2]);
      }
      return new Set(Array.from(selected, t => starForTriangle.get(t)));
    }

    function validMResidues(residuals, expectedStarIds) {
      for (const star of starData) {
        const nonzero = residuals.get(star.id) !== 0n;
        if (nonzero !== expectedStarIds.has(star.id)) return false;
      }
      return true;
    }

    function mPathConnectors(xs, color = anyonColor) {
      if (!xs.length || new Set(xs).size !== xs.length) return null;

      if (xs.some(q => siteById.get(q)?.colorName !== color)) {
        return null;
      }

      const connectors = [];

      for (let j = 0; j + 1 < xs.length; j++) {
        const left = mNeighborIds.get(xs[j]);
        const right = mNeighborIds.get(xs[j + 1]);

        if (!left || !right) return null;

        // The connector is directly bonded to BOTH consecutive Xs.
        const shared = [...left].filter(q => right.has(q));

        // Require one unambiguous physical connector.
        if (shared.length !== 1) return null;

        const q = shared[0];

        if (siteById.get(q).colorName === color) return null;

        connectors.push(q);
      }

      // Require consistent alternating connector colors:
      // Green, Red, Green, Red, ... in your example.
      if (connectors.length > 1) {
        const firstColor = siteById.get(connectors[0]).colorName;
        const secondColor = siteById.get(connectors[1]).colorName;

        if (firstColor === secondColor) return null;

        for (let j = 0; j < connectors.length; j++) {
          const expectedColor =
            j % 2 === 0 ? firstColor : secondColor;

          if (siteById.get(connectors[j]).colorName !== expectedColor) {
            return null;
          }
        }
      }

      return connectors;
    }

    function mSupportCZPairs(xs, color = anyonColor) {
      const connectors = mPathConnectors(xs, color);

      if (connectors === null) return null;

      const pairCount = Math.floor(connectors.length / 2);
      const pairs = [];

      // Zero-based indexing:
      // A_i = connectors[2*i]
      // B_i = connectors[2*i + 1]
      //
      // Add CZ(A_i, B_j) for i <= j.
      for (let i = 0; i < pairCount; i++) {
        for (let j = i; j < pairCount; j++) {
          pairs.push([
            connectors[2 * i],
            connectors[2 * j + 1]
          ]);
        }
      }

      return pairs;
    }

    function mNewTrianglePath(newQubit, qs = anyonQubits, path = mTrianglePath, color = anyonColor) {
      const ends = completeMTriangleEnds(newQubit, color);
      if (ends.length !== 2 || qs.includes(newQubit)) return null;
      if (!qs.length) return [...ends];
      if (qs.length === 1) {
        const firstEnds = completeMTriangleEnds(qs[0], color);
        const shared = ends.filter(id => firstEnds.includes(id));
        if (shared.length !== 1) return null;
        const stationary = firstEnds.find(id => id !== shared[0]);
        const moving = ends.find(id => id !== shared[0]);
        return [stationary,shared[0],moving];
      }
      const last = path[path.length-1];
      if (!ends.includes(last)) return null;
      const moving = ends.find(id => id !== last);
      if (path.includes(moving)) return null;
      return [...path,moving];
    }

    function findMDecoration(xs, ts) {
      // Construct the exact CZ list from the selected X path.
      const cz = mSupportCZPairs(xs);

      if (cz === null) return null;

      // A previously placed CZ (manual or from another anyon) is NOT an
      // obstacle. This ribbon adds its own chronological CZ gates, even when
      // an identical pair is already in the circuit. The physics check below
      // applies to the new ribbon in isolation, not the accumulated circuit.

      // Validate the required construction using the existing
      // star-residue check.
      const expected = mAllowedStarIds(xs, ts);

      return validMResidues(
        mStarResiduals(xs, cz),
        expected
      ) ? cz : null;
    }

    // ===================================================================
    // Fermionic ribbons: keep the unmodified m builder, and append Z LAST.
    // For f_BG, for example, the first colour (Blue) supplies the Z path.
    // The already-existing m2 factor order remains untouched.
    // ===================================================================
    function fThreeXAreStraight(a, b, c) {
      const p = siteById.get(a), q = siteById.get(b), r = siteById.get(c);
      const ux = q.x-p.x, uy = q.y-p.y, vx = r.x-q.x, vy = r.y-q.y;
      return Math.abs(ux*vy-uy*vx) < 1e-6 && ux*vx+uy*vy > 0;
    }

    function fZFromWindows(xs, seedIndex) {
      // The most recently placed Z is X1 for the NEXT window.
      // Straight (X1,X2,X3): put Z on X2; bent: put Z on X3.
      const positions = [seedIndex];
      let i = seedIndex;
      while (i+2 < xs.length) {
        const next = fThreeXAreStraight(xs[i],xs[i+1],xs[i+2]) ? i+1 : i+2;
        positions.push(next);
        i = next;
      }
      return positions;
    }

    // A cell is the common centre of one complete star and its Bt triangles.
    // Precompute triangles of THREE mutually nearest-neighbour cell centres;
    // three collinear cells will therefore never pass the endpoint check.
    const fCellTriangles = (() => {
      let spacing = Infinity;
      for (let i=0;i<starData.length;i++) for (let j=i+1;j<starData.length;j++) {
        const a=starData[i].center,b=starData[j].center;
        const d=Math.hypot(a[0]-b[0],a[1]-b[1]);
        if (d>1e-6 && d<spacing) spacing=d;
      }
      if (!Number.isFinite(spacing)) return {spacing:0, patches:[]};
      const adjacent=new Map(starData.map(st=>[st.id,new Set()]));
      for(let i=0;i<starData.length;i++)for(let j=i+1;j<starData.length;j++){
        const a=starData[i],b=starData[j];
        if(Math.abs(Math.hypot(a.center[0]-b.center[0],a.center[1]-b.center[1])-spacing)<1e-4){
          adjacent.get(a.id).add(b.id);adjacent.get(b.id).add(a.id);
        }
      }
      const patches=[];
      for(const a of starData)for(const b of adjacent.get(a.id))if(b>a.id)
        for(const c of adjacent.get(a.id))if(c>b && adjacent.get(b).has(c))
          patches.push(new Set([a.id,b,c]));
      return {spacing,patches};
    })();

    function fBuildZPlan(xs, magneticEvents) {
      // Z placement must never reject a valid m-backbone move.
      // magneticEvents is retained for compatibility with existing calls.

      const zs = [];

      // Check every consecutive triple:
      // (X1,X2,X3), (X2,X3,X4), (X3,X4,X5), ...
      //
      // Straight triple: put Z on its middle X.
      // Bent triple: skip it and check the next triple.
      for (let i = 1; i < xs.length - 1; i++) {
        if (fThreeXAreStraight(xs[i - 1], xs[i], xs[i + 1])) {
          zs.push(xs[i]);
        }
      }

      // The first and last X never receive an automatic Z.
      // An empty list is valid: never return null.
      return zs;
    }

    function fSinglePlan(qs,cz){
      const events=[...cz.map(qubits=>({type:'CZ',qubits})),
        ...qs.map(q=>({type:'X',qubits:[q]}))];
      const z=fBuildZPlan(qs,events);
      return z===null?null:{z};
    }

    function availableMPlans() {
      if (mOptionCache !== null) return mOptionCache;
      const options = new Map();
      for (const site of siteData) {
        // Existing X/Z/R/CZ/P gates do not block a new m/f ribbon.
        // mNewTrianglePath still prohibits revisiting this ribbon's own X path.
        if (site.colorName !== anyonColor) continue;
        const ts = mNewTrianglePath(site.id);
        if (!ts) continue;
        const qs = [...anyonQubits,site.id];
        const plan = findMDecoration(qs,ts);
        if (plan) {
          const f = anyonKind === "f" ? fSinglePlan(qs,plan) : null;
          if (anyonKind !== "f" || f) options.set(site.id,{triangles:ts,cz:plan,z:f?.z||[]});
        }
      }
      mOptionCache=options;
      return options;
    }


    // ===================================================================
    // Two-colour m ribbons. A "rung" is a physical bond joining the selected
    // two colours. Consecutive rungs either cross one remaining-colour
    // hexagon, or the two triangles sharing one remaining-colour site.
    // The former has precisely the user's 111100 / 110110 X support.
    // ===================================================================
    function mPairHexPattern(ring, ids, colors) {
      const chosen = new Set(ids);
      if (ring.length !== 6 || chosen.size !== 4 ||
          [...chosen].some(q => !ring.includes(q))) return null;
      if (colors.some(c => [...chosen].filter(q =>
          siteById.get(q)?.colorName === c).length !== 2)) return null;
      const bits = ring.map(q => chosen.has(q) ? "1" : "0").join("");
      for (let shift = 0; shift < 6; shift++) {
        const rotated = bits.slice(shift) + bits.slice(0, shift);
        if (rotated === "111100") return "four-consecutive";
        if (rotated === "110110") return "opposite-pairs";
      }
      return null;
    }

    function buildMPairBoard(colors) {
      const rungs = new Map(), adjacency = new Map();
      const third = ["Red", "Green", "Blue"].find(c => !colors.includes(c));
      if (colors.length !== 2 || colors[0] === colors[1] || !third) {
        return {rungs, adjacency};
      }
      const hexByEdge = new Map();
      for (const star of starData) {
        if (star.color !== third) continue;
        const ring = star.inner_qubits;
        for (let i = 0; i < 6; i++)
          hexByEdge.set(pairKey(ring[i], ring[(i+1)%6]), star.id);
      }
      const byHex = new Map(), byApex = new Map();
      const group = (map, id, key) => {
        if (!map.has(id)) map.set(id, []);
        map.get(id).push(key);
      };
      for (const edge of edgePairs) {
        const qs = colors.map(c => edge.find(q => siteById.get(q).colorName === c));
        if (qs.some(q => q === undefined)) continue;
        if (qs.some((q, i) => completeMTriangleEnds(q, colors[i]).length !== 2)) continue;
        const key = pairKey(...qs), hex = hexByEdge.get(key);
        if (hex === undefined) continue; // existing complete-open-star rule
        const common = [...mNeighborIds.get(qs[0])].filter(q =>
          mNeighborIds.get(qs[1]).has(q) && siteById.get(q).colorName === third);
        if (common.length !== 1) continue;
        const a = siteById.get(qs[0]), b = siteById.get(qs[1]);
        const rung = {key, qs, hex, apex: common[0], x: (a.x+b.x)/2, y: (a.y+b.y)/2};
        rungs.set(key, rung); adjacency.set(key, new Map());
        group(byHex, hex, key); group(byApex, rung.apex, key);
      }
      function connect(groups, kind) {
        for (const [id, keys] of groups) {
          for (let i = 0; i < keys.length; i++) for (let j = i+1; j < keys.length; j++) {
            const a = rungs.get(keys[i]), b = rungs.get(keys[j]);
            const ids = [...a.qs, ...b.qs];
            if (new Set(ids).size !== 4) continue;
            const pattern = kind === "hex"
              ? mPairHexPattern(starById.get(id).inner_qubits, ids, colors)
              : "shared-apex";
            if (!pattern) continue;
            const step = {kind, id, junction: `${kind}:${id}`, pattern};
            adjacency.get(a.key).set(b.key, step);
            adjacency.get(b.key).set(a.key, step);
          }
        }
      }
      connect(byHex, "hex"); connect(byApex, "apex");
      return {rungs, adjacency};
    }

    function compileMPairRibbon(keys, colors = mPairColors, board = mPairBoard) {
      if (!board || colors.length !== 2 || !keys.length || new Set(keys).size !== keys.length) return null;
      const rungs = keys.map(key => board.rungs.get(key));
      if (rungs.some(r => !r)) return null;
      const allQubits = rungs.flatMap(r => r.qs);
      if (new Set(allQubits).size !== allQubits.length) return null;
      const junctions = new Set(), steps = [];
      for (let i = 1; i < rungs.length; i++) {
        const step = board.adjacency.get(keys[i-1]).get(keys[i]);
        // No revisiting a face/apex: otherwise a hexagon could acquire six Xs.
        if (!step || junctions.has(step.junction)) return null;
        junctions.add(step.junction); steps.push(step);
      }
      const factors = [];
      for (let side = 0; side < 2; side++) {
        const color = colors[side], xs = rungs.map(r => r.qs[side]);
        let triangles = [];
        const prefix = [];
        for (const q of xs) {
          const next = mNewTrianglePath(q, prefix, triangles, color);
          if (!next) return null;
          triangles = next; prefix.push(q);
        }
        const cz = mSupportCZPairs(xs, color);
        if (cz === null || !validMResidues(mStarResiduals(xs, cz),
            mAllowedStarIds(xs, triangles))) return null;
        factors.push({color, xs, triangles, cz});
      }
      
      // This is chronological order, not a commuting/canonicalized gate set.
      // Complete second factor, THEN complete first factor. For two colours c1 c2, U_c1c2 = X_c1 CZ_c1 X_c2 CZ_c2
      const events = [];
      for (const factor of [...factors].reverse()) {
        for (const pair of factor.cz)
          events.push({type: "CZ", qubits: [...pair], factorColor: factor.color});
        for (const q of factor.xs)
          events.push({type: "X", qubits: [q], factorColor: factor.color});
      }
      return {keys: [...keys], factors, events, steps, allQubits};
    }

    function availableMPairPlans() {
      if (mPairOptionCache !== null) return mPairOptionCache;
      const options = new Map();
      if (!mPairBoard) return options;
      const candidateKeys = mPairEdges.length
        ? [...mPairBoard.adjacency.get(mPairEdges.at(-1)).keys()]
        : [...mPairBoard.rungs.keys()];
      for (const key of candidateKeys) {
        const rung = mPairBoard.rungs.get(key);
        // Other ribbons may use either/both qubits. Only the current
        // composite ribbon must not revisit one of its own support sites.
        if (rung.qs.some(q => anyonQubits.includes(q))) continue;
        const plan = compileMPairRibbon([...mPairEdges, key]);
        if (plan) {
          if (anyonKind === "f2") {
            // Reuse the first colour's ordered X support; m factors are exact.
            const z=fBuildZPlan(plan.factors[0].xs,plan.events);
            if (z===null) continue;
            plan.fZ=z;
          }
          options.set(key, plan);
        }
      }
      mPairOptionCache = options;
      return options;
    }

    function handleMPairBond(key) {
      const plan = availableMPairPlans().get(key);
      if (!plan) {setStatus(`${anyonName()}: choose a highlighted bond midpoint.`); return false;}
      pushHistory(`extending ${anyonName()} to paired bond ${key}`);
      const affected = new Set([...anyonQubits, ...plan.allQubits]);
      // Replace only THIS composite session. Keep other strings' exact gates,
      // including repeated CZs and their original chronological positions.
      operationLog = operationLog.filter(ev => !(ev.source === "guided-m2" && ev.guideId === mPairGuideId));
      for (const ev of plan.events)
        recordOperation(ev.type, ev.qubits, "guided-m2", mPairGuideId);
      // This is the ONLY f2 addition: append the first-colour Z string AFTER
      // the entire pre-existing m2 circuit, without reordering either factor.
      fZQubits = isFGuide() ? [...plan.fZ] : [];
      for(const q of fZQubits)recordOperation("Z",[q],"guided-m2",mPairGuideId);
      czPairs = operationLog.filter(ev => ev.type === "CZ").map(ev => [...ev.qubits]);
      for (const q of affected) syncVisibleLocalOp(q);
      mPairEdges = [...plan.keys];
      anyonQubits = [...plan.allQubits];
      mPairOptionCache = null;
      render();
      const n = mPairEdges.length, next = availableMPairPlans().size;
      const shownFactors = isFGuide() ? [...plan.factors].reverse() : plan.factors;
      const order = shownFactors.map(f => `${f.color}: ${f.cz.length} CZ → ${f.xs.length} X`).join("; then ");
      setStatus(`${anyonName()}: ${n} paired steps. ${order}${isFGuide() ? `; then ${fZQubits.length} ${mPairColors[0]} Z` : ""}. ${next} next bond(s). ` +
        (n % 2 === 0 ? "Even prefix: each factor keeps its preceding odd-prefix CZ decoration." :
          "Odd-length factors complete. Use the violation tools to inspect the ordered product."));
      return true;
    }

    function buildMPairGuideTraces() {
      if (!isPairMagneticGuide() || !mPairBoard) return [];
      const candidates = [...availableMPairPlans().keys()].map(key => mPairBoard.rungs.get(key));
      const chosen = mPairEdges.map(key => mPairBoard.rungs.get(key));
      function bonds(rungs, name, color, width) {
        const x = [], y = [];
        for (const rung of rungs) {
          for (const q of rung.qs) {const p = siteById.get(q); x.push(p.x); y.push(p.y);}
          x.push(null); y.push(null);
        }
        return {name, type: "scatter", mode: "lines", x, y,
          line: {color, width}, hoverinfo: "skip", showlegend: false};
      }
      return [
        bonds(chosen, "m2-chosen-bonds", "rgba(13,148,136,0.55)", 3),
        bonds(candidates, "m2-candidate-bonds", "rgba(217,119,6,0.65)", 3),
        {name: "m2-options", type: "scatter", mode: "markers",
          x: candidates.map(r => r.x), y: candidates.map(r => r.y),
          customdata: candidates.map(r => r.key),
          text: candidates.map(r => `${mPairColors[0]} q${r.qs[0]} + ${mPairColors[1]} q${r.qs[1]}`),
          marker: {symbol: "diamond", size: 11, color: "#fbbf24", line: {color: "#92400e", width: 1}},
          hovertemplate: "<b>%{text}</b><br>Click to place both Xs<extra></extra>", showlegend: false}
      ];
    }

    // ------------------------------------------------------------------
    // Canonical s/sbar convention: for a horizontal right-going spine, an
    // UP triangle has R on its left base vertex for s, R† there for sbar.
    // Reverse for a DOWN triangle. The C01 CZ rule is shared by both.
    // Physical rotations: R = exp(+i*pi*Z/4), Rdag = exp(-i*pi*Z/4).
    const sStraightNeighbors = new Map();
    const sSiteNeighbors = new Map(siteData.map(s => [s.id, []]));
    for (const [a,b] of edgePairs) {
      sSiteNeighbors.get(a).push(b);
      sSiteNeighbors.get(b).push(a);
    }

    // The 2D cross product is positive when the triangle's third vertex is
    // to the LEFT of the directed edge a -> b, negative on its RIGHT.
    // This is the ribbon-relative UP/DOWN convention, valid for all slopes.
    function sDirectedTriangleUp(a, b, apex) {
      const p=siteById.get(a),q=siteById.get(b),t=siteById.get(apex);
      const cross=(q.x-p.x)*(t.y-p.y)-(q.y-p.y)*(t.x-p.x);
      if (Math.abs(cross)<1e-7) return null;
      return cross>0;
    }
    for (const [a,b] of edgePairs) {
      const sa=siteById.get(a),sb=siteById.get(b);
      // Every Kagome nearest-neighbor bond has a nonzero x displacement,
      // so 'left/right' is well-defined also for the two diagonal slopes.
      if (Math.abs(sa.x-sb.x)<1e-5) continue;
      const common=sSiteNeighbors.get(a).filter(id=>sSiteNeighbors.get(b).includes(id));
      if (common.length!==1) continue;
      const apex=common[0];
      if (![a,b,apex].every(id=>(mTriangleIncidence.get(id)||[]).length===2)) continue;
      if (sDirectedTriangleUp(a,b,apex)===null) continue;
      const l=sa.x<sb.x?a:b,r=sa.x<sb.x?b:a;
      sStraightNeighbors.set(pairKey(a,b),{left:l,right:r,apex});
    }

    function sStepVector(a,b) {
      const u=siteById.get(a),v=siteById.get(b);
      return [v.x-u.x,v.y-u.y];
    }
    function sSameVector(a,b) {
      const u=sStepVector(a[0],a[1]),v=sStepVector(b[0],b[1]);
      return Math.abs(u[0]-v[0])<1e-5 && Math.abs(u[1]-v[1])<1e-5;
    }
    // A bend is a pair of consecutive 60-degree direction changes of the
    // SAME handedness.  The two intermediate spine vertices are R-only:
    // q342 -> q343 -> q311 -> q309 has corner sites 343 and 311.
    // A lone 60-degree turn or a 120-degree direction change is forbidden.
    function sTurnSign(a,b,c) {
      const [ux,uy]=sStepVector(a,b),[vx,vy]=sStepVector(b,c);
      const dot=ux*vx+uy*vy, cross=ux*vy-uy*vx;
      if (Math.abs(cross)<1e-6 && dot>0.999) return 0;
      if (Math.abs(dot-0.5)<1e-6 && Math.abs(Math.abs(cross)-Math.sqrt(3)/2)<1e-6)
        return cross>0?1:-1;
      return null;
    }
    function sAcuteBendGeometry(path) {
      const corners=[];
      for(let i=1;i<path.length-1;) {
        const turn=sTurnSign(path[i-1],path[i],path[i+1]);
        if(turn===null)return null;
        if(turn===0){i++;continue;}
        if(i+2>=path.length)return null;
        if(sTurnSign(path[i],path[i+1],path[i+2])!==turn)return null;
        corners.push(i,i+1);i+=2;
      }
      return {corners};
    }
    function sAcuteExtension(path,next) {
      if(!sStraightNeighbors.has(pairKey(path.at(-1),next)))return null;
      const closing=path.length>=6 && next===path[0];
      if(path.includes(next)&&!closing)return null;
      if(path.length<2)return {path:[...path,next],auto:null};
      const turn=sTurnSign(path.at(-2),path.at(-1),next);
      if(turn===null)return null;
      if(turn===0){
        const proposed=[...path,next];
        return sAcuteBendGeometry(proposed)?{path:proposed,auto:null}:null;
      }
      // At an acute turn, automatically append the unique adjacent qubit
      // giving a second 60-degree turn with the SAME orientation.
      const possibilities=(sSiteNeighbors.get(next)||[]).filter(q=>
        sStraightNeighbors.has(pairKey(next,q)) &&
        sTurnSign(path.at(-1),next,q)===turn &&
        (!path.includes(q) || (q===path[0] && path.length>=6)) &&
        canPlaceSOnQubit(q));
      if(possibilities.length!==1)return null;
      const auto=possibilities[0],proposed=[...path,next,auto];
      if(new Set(proposed.slice(0,-1)).size!==proposed.length-1 &&
         !(auto===path[0] && new Set(proposed.slice(0,-1)).size===proposed.length-1))return null;
      return sAcuteBendGeometry(proposed)?{path:proposed,auto}:null;
    }
    function buildBentSSpine(base) {
      if(base.length<2)return {xIds:[],pairs:[],gateOrder:new Map(),corners:[],closed:false};
      const geom=sAcuteBendGeometry(base);
      if(!geom)return null;
      const closed=base.length>=6 && base[0]===base.at(-1);
      const uniqueBase=closed?base.slice(0,-1):base;
      if(new Set(uniqueBase).size!==uniqueBase.length)return null;
      const corners=new Set(geom.corners.map(i=>base[i]));
      const xSet=new Set(uniqueBase.filter(q=>!corners.has(q)));
      const pairs=[];
      for(let i=0;i<base.length-1;i++) {
        const tri=sStraightNeighbors.get(pairKey(base[i],base[i+1]));
        if(!tri)return null;
        if(xSet.has(tri.apex))xSet.delete(tri.apex);
        else xSet.add(tri.apex);
        pairs.push(tri);
      }
      // Use the first triangle to anchor chirality; then alternate along the
      // spine, INCLUDING the two R-only corner vertices. This exactly
      // reproduces the R/Rdag assignments in the uploaded bent example.
      const firstUp=sDirectedTriangleUp(base[0],base[1],pairs[0].apex);
      const sFirst=firstUp?'RX':'XR';
      const first=(anyonKind==='s')?sFirst:(sFirst==='RX'?'XR':'RX');
      const gateOrder=new Map(uniqueBase.map((q,i)=>[q,i%2===0?first:(first==='XR'?'RX':'XR')]));
      return {xIds:[...xSet],pairs,gateOrder,corners:[...corners],closed};
    }

    // Three-colour s/sbar ribbons may also cross any existing X/Z/R/CZ
    // construction. Restrict new paths by their geometry and the current
    // spine, not by gates that were placed by earlier anyon constructions.
    // The projector/flux checks on Finish still reject impossible branches.
    function canPlaceSOnQubit(id) {
      return siteById.has(id);
    }

    function availableSAnyonQubits() {
      if (!sBasePath.length) {
        const all=new Set();
        for (const edge of sStraightNeighbors.values()) {all.add(edge.left);all.add(edge.right);}
        return [...all].filter(id=>canPlaceSOnQubit(id));
      }
      const last=sBasePath.at(-1);
      if(sBasePath.length>=6 && sBasePath[0]===last)return [];
      return (sSiteNeighbors.get(last)||[]).filter(id=>canPlaceSOnQubit(id) &&
        !!sAcuteExtension(sBasePath,id));
    }

    function buildSSpine(base) {return buildBentSSpine(base);}

    // The only semion CZ rule: fixed C01 cyclic dressing (no GF(2) search).
    // Read the entire directed spine, including X-free acute-corner vertices.
    // Use the qubits' ACTUAL lattice colours; this need not remain a simple
    // RGB cycle across a bend (q343 Blue -> q311 Red in the reference path).
    // For each site, connect CZ to EVERY LATER spine site of the same colour
    // or the NEXT colour in the fixed cycle Red -> Blue -> Green -> Red.
    // It is important to include all later matches, not only the closest:
    // nearest-only connections leave bulk A_s=0 at multiple interior stars.
    function cyclicSDecorations(built) {
      const spine=[...built.gateOrder.keys()];
      const nextColor={Red:'Blue', Blue:'Green', Green:'Red'};
      const result=[];
      for(let i=0;i<spine.length;i++) {
        const c=siteById.get(spine[i])?.colorName;
        if(!c||!nextColor[c])throw Error('Missing spine colour at q'+spine[i]);
        for(let j=i+1;j<spine.length;j++) {
          const d=siteById.get(spine[j])?.colorName;
          if(d===c||d===nextColor[c])result.push([spine[i],spine[j]]);
        }
      }
      return result;
    }

    function compileSDecorations(built) {
      return cyclicSDecorations(built);
    }

    // Return the complete stars with no violated B_t in their own cell.
    // Projectors commute with B_t, so the syndrome from X parity is still
    // the relevant syndrome after any earlier +/- star postselections.
    function sCleanStarIds(events) {
      const oddX = new Set();
      for (const ev of events) {
        if (ev.type !== "X" || ev.qubits.length !== 1) continue;
        const q = ev.qubits[0];
        if (oddX.has(q)) oddX.delete(q); else oddX.add(q);
      }
      return starData.filter(st => {
        const triangles = trianglesInStar.get(st.id) || [];
        // Only decide for cells with known, complete monochromatic B_t's.
        return triangles.length > 0 && triangles.every(tri =>
          tri.qubits.filter(q => oddX.has(q)).length % 2 === 0);
      }).map(st => st.id);
    }

    // Sufficient (not necessary) test that P+ = I on the state at THIS
    // point in the circuit, since the reference obeys A_s|Ω>=|Ω>.
    // It is safe to skip the expensive symbolic sum while keeping a real
    // P+ event and its p=1 measurement in the chronological operation log.
    function sProvablyTrivialPlus(st, previousEvents) {
      const tips = new Set(st.x_qubits), inner = new Set(st.inner_qubits);
      for (const ev of previousEvents) {
        if (ev.type === "P") {
          // All stars commute with one another; P- on this same star
          // could make the requested P+ outcome impossible.
          if (ev.starId === st.id && ev.sign === -1) return false;
          continue;
        }
        if (ev.type === "A") continue;
        if (ev.qubits.length === 1) {
          const q=ev.qubits[0];
          if ((ev.type === "Z" || ev.type === "R" || ev.type === "Rdag") && tips.has(q)) return false;
          if (ev.type === "X" && inner.has(q)) return false;
        } else if (ev.type === "CZ" && ev.qubits.some(q => tips.has(q))) return false;
      }
      return true;
    }

    function sCompiledEvents(built,cz,source="guided-s") {
      const events=[];
      const origin=source==="guided-s" ? {source,guideId:sGuideId} : {source};
      const add=(type,qubits)=>events.push({type,qubits:[...qubits],...origin});
      // The single canonical convention is chronological X -> R/R† -> CZ:
      // written unitary C01 * (R/R† layer) * X layer (rightmost first).
      // XR shorthand maps to R† after X because X R = R† X.
      for(const q of built.xIds)add('X',[q]);
      for(const [q,order] of built.gateOrder)add(order==='XR'?'Rdag':'R',[q]);
      for(const pair of cz)add('CZ',pair);
      return events;
    }

    // The new s ribbon has a geometric START and END.  A new START can
    // coincide with (or locally touch) an old completed ribbon endpoint.
    // Only endpoint NEIGHBORHOODS are postselected; never all bulk stars.
    // B_t lives at the same cell centre as A_s, not on the hexagon X-tips.
    const sEndpointStarRadius = 2.10;
    const sJunctionTriangleRadius = 1.85;
    const sCorrectionSearchRadius = 2.45;

    function sStarsNearSite(q, radius = sEndpointStarRadius) {
      const p=siteById.get(q);
      if (!p) return [];
      return starData.filter(st => Math.hypot(st.center[0]-p.x,st.center[1]-p.y) <= radius+1e-7);
    }

    function sCleanEndpointStars(events, anchorIds) {
      const clean=new Set(sCleanStarIds(events)), distinct=new Map();
      for (const q of anchorIds)
        for (const st of sStarsNearSite(q))
          if (clean.has(st.id)) distinct.set(st.id,st);
      // Stable candidate order. The finish step projects ONLY nontrivial A_s.
      return [...distinct.values()].sort((a,b)=>a.id-b.id);
    }

    // Compatibility helper for existing calls that only want a terminal star.
    function sEndpointCleanStar(events,initial,path=sBasePath) {
      if (path.length<2) return null;
      return sCleanEndpointStars(events,[initial?path[0]:path.at(-1)])[0]||null;
    }
    function sTerminalCleanStar(events) {return sEndpointCleanStar(events,false);}

    // The START of the new string is the ONLY possible old/new interface.
    // Detect it from completed s-ribbon endpoints, not from P+ labels (a
    // clean star's centre does not necessarily touch the endpoint X-tip).
    function sJoinedInterface(path=sBasePath) {
      if(path.length<2)return null;
      const start=path[0],p=siteById.get(start);
      if(!p)return null;
      for(const prior of [...sFinishedRibbons].reverse()) {
        if(!operationLog.some(ev=>ev.source==='guided-s'&&ev.guideId===prior.guideId&&ev.type==='X'))continue;
        const ends=[
          {q:prior.end,other:prior.start,which:'final'},
          {q:prior.start,other:prior.end,which:'initial'}
        ];
        const joined=ends.map(e=>{
          const old=siteById.get(e.q);
          if(!old)return null;
          const d=Math.hypot(p.x-old.x,p.y-old.y);
          const sameLocalCell=starData.some(st=>st.x_qubits.includes(start)&&st.x_qubits.includes(e.q));
          return (d<1.01 || (d<=2.01 && sameLocalCell)) ? {...e,d}:null;
        }).filter(Boolean).sort((a,b)=>a.d-b.d||Number(a.which!=='final')-Number(b.which!=='final'));
        if(joined.length) {
          const match=joined[0];
          return {ok:true,prior,old:match.q,oldOther:match.other,start,which:match.which};
        }
      }
      return null;
    }

    function sTriangleSyndrome(events) {
      const odd=new Set();
      for(const ev of events)if(ev.type==='X'&&ev.qubits.length===1) {
        const q=ev.qubits[0];if(odd.has(q))odd.delete(q);else odd.add(q);
      }
      return new Set(triangleData.filter(t=>
        t.qubits.filter(q=>odd.has(q)).length%2===1).map(t=>t.id));
    }

    // Triangle cells assigned to the junction start, not the distant old/new
    // endpoints. This avoids accidentally erasing a spectator or the newly
    // created endpoint. For very short ribbons there may be too little room
    // to distinguish the clusters; do not invent a correction in that case.
    function sJunctionTriangles(join,path=sBasePath) {
      const start=siteById.get(join.start),old=siteById.get(join.old);
      const far=[siteById.get(path.at(-1)),siteById.get(join.oldOther)].filter(Boolean);
      if(!start||!old)return [];
      return triangleData.filter(t=>{
        const d=Math.min(Math.hypot(t.center[0]-start.x,t.center[1]-start.y),
          Math.hypot(t.center[0]-old.x,t.center[1]-old.y));
        if(d>sJunctionTriangleRadius+1e-7)return false;
        // Exclude a remote endpoint's closer flux, even if the geometric
        // sampling disks overlap in a short or bent two-ribbon configuration.
        return far.every(p=>d<=Math.hypot(t.center[0]-p.x,t.center[1]-p.y)+1e-7);
      });
    }

    // Search a LOCAL multi-X correction whose entire B_t syndrome equals
    // exactly the remaining violations assigned to the interface. A candidate
    // X can temporarily flip B_t outside the junction: another X in the SAME
    // correction may cancel that flip. Verify the XOR of the whole set,
    // rather than rejecting individual X sites prematurely.
    function sInterfaceXPlan(events,join,path=sBasePath) {
      const p=siteById.get(join.start),oldSite=siteById.get(join.old);
      if(!p||!oldSite)return {ok:false,note:'Interface endpoint geometry is unavailable.'};
      const all=sTriangleSyndrome(events);
      const inside=sJunctionTriangles(join,path);
      const region=new Set(inside.map(t=>t.id));
      const need=inside.filter(t=>all.has(t.id)).map(t=>t.id);
      if(!need.length)return {ok:true,qubits:[],changedTriangles:[],
        note:'No violated B_t assigned to the old/new interface; no correction X needed.'};
      const pos=new Map(triangleData.map((t,i)=>[t.id,i]));
      const bit=id=>1n<<BigInt(pos.get(id));
      const target=need.reduce((m,id)=>m^bit(id),0n);
      const distance=q=>Math.min(Math.hypot(q.x-p.x,q.y-p.y),Math.hypot(q.x-oldSite.x,q.y-oldSite.y));
      const options=siteData.map(q=>{
        const touched=triangleData.filter(t=>t.qubits.includes(q.id));
        return {id:q.id,dist:distance(q),mask:touched.reduce((m,t)=>m^bit(t.id),0n),
          intersects:touched.some(t=>region.has(t.id)&&all.has(t.id))};
      }).filter(c=>c.dist<=sCorrectionSearchRadius+1e-7&&c.mask!==0n)
        .sort((a,b)=>a.dist-b.dist||a.id-b.id);
      if(!options.length)return {ok:false,note:
        `No nearby X touches the interface syndrome B${need.join(', B')}. Nothing was committed.`};
      // Minimum number of Xs first; among those, least total distance to
      // interface. All solutions must cancel their non-interface flips.
      const MAX_X=5;
      let best=null,bestDistance=Infinity,tie=false,bestSize=0;
      function findCount(count) {
        let found=false;
        function recurse(index,remaining,mask,distanceSum,chosen) {
          if(!remaining) {
            if(mask!==target)return;
            found=true;
            if(distanceSum<bestDistance-1e-7) {
              best=[...chosen];bestDistance=distanceSum;tie=false;bestSize=count;
            } else if(Math.abs(distanceSum-bestDistance)<1e-7)tie=true;
            return;
          }
          if(options.length-index<remaining)return;
          for(let i=index;i<=options.length-remaining;i++) {
            chosen.push(options[i].id);
            recurse(i+1,remaining-1,mask^options[i].mask,
              distanceSum+options[i].dist,chosen);
            chosen.pop();
          }
        }
        recurse(0,count,0n,0,[]);
        return found;
      }
      for(let count=1;count<=Math.min(MAX_X,options.length);count++)
        if(findCount(count))break;
      if(!best)return {ok:false,note:
        `No local X correction of up to ${MAX_X} qubits cancels interface B${need.join(', B')} while preserving every B_t outside the interface. Nothing was committed.`};
      if(tie)return {ok:false,note:
        `There are multiple equally local minimum-${bestSize}-X corrections for interface B${need.join(', B')}. No arbitrary correction was chosen; adjust the junction or use the manual operator tools before starting a new s string.`};
      const proposed=events.concat(best.map(q=>({type:'X',qubits:[q]})));
      const post=sTriangleSyndrome(proposed);
      if(inside.some(t=>post.has(t.id)) || triangleData.some(t=>
        !region.has(t.id)&&all.has(t.id)!==post.has(t.id)))
        return {ok:false,note:'Internal correction verification failed: interface remains excited or an outside B_t changed.'};
      return {ok:true,qubits:best,changedTriangles:need,note:
        `Interface X(${best.map(q=>'q'+q).join(', ')}) clears B${need.join(', B')} with no change to outside triangles.`};
    }

    // Finish is the ONLY place where automatic X corrections or endpoint P+
    // projectors are added. Build the entire new s ribbon first. When the
    // starting point joins an older ribbon, correct its B_t syndrome and
    // then project any nontrivial clean star in the LOCAL junction region.
    // At the NEW final endpoint, skip clean stars already in A_s=+1.
    // The whole finish operation is committed together in one Undo snapshot.
    function finishSString() {
      if(!isSGuide())return {ok:true,message:''};
      const label=anyonName();
      if(sBasePath.length<2)return {ok:true,message:`${label}: no finished ribbon to project.`};
      if(isCyclicSGuide()&&sBasePath.length<3)return {ok:false,message:`${label}: extend to at least three spine vertices before finishing. The two-site prefix cannot satisfy both endpoint projections.`};
      // Canonical s/sbar: verify the fixed C01 pattern, NOT a post-hoc CZ solve.
      // On a closed loop all stars must already be +1 and all Bt unexcited;
      // there are no endpoints to project. An invalid loop is reported as
      // invalid, never silently repaired with hidden CZs or projectors.
      if(isCyclicSGuide()) {
        const completed=buildBentSSpine(sBasePath);
        const isolatedEvents=sCompiledEvents(completed,sAutoCZ);
        const isolatedFlux=sTriangleSyndrome(isolatedEvents);
        const isolatedClean=new Set(sCleanStarIds(isolatedEvents));
        const exact=getMainExactEngine(),state=exact.run(isolatedEvents);
        if(state.dead)return {ok:false,message:`${label}: zero-norm cyclic preparation.`};
        const near=new Set([
          ...sStarsNearSite(sBasePath[0]),
          ...sStarsNearSite(sBasePath.at(-1))
        ].map(st=>st.id));
        const failing=starData.filter(st=>isolatedClean.has(st.id) &&
          exact.starExpectation(state,st.id)<1-1e-7);
        const bulk=failing.filter(st=>!near.has(st.id));
        if(bulk.length)return {ok:false,message:
          `${label}: fixed RGB cyclic CZ pattern leaves nontrivial middle stars `+
          `${bulk.map(st=>'A'+st.id).join(', ')}; no projector added. `+
          `Use another path or revise the decoration explicitly.`};
        if(completed.closed) {
          if(isolatedFlux.size||failing.length)return {ok:false,message:
            `${label}: closed-loop audit FAILED: ${isolatedFlux.size} B_t=-1 triangles and `+
            `${failing.length} nontrivial A_s stars `+
            `(${failing.map(st=>'A'+st.id).join(', ')}). No P+ was added; `+
            `closing a loop is not automatically a valid semion operator.`};
          pushHistory(`finishing clean cyclic ${label} loop`);
          sFinishedRibbons.push({guideId:sGuideId,kind:anyonKind,
            start:sBasePath[0],end:sBasePath.at(-1),
            startNext:sBasePath[1],endPrev:sBasePath.at(-2),
            startStarId:null,endStarId:null,startStarIds:[],endStarIds:[],closed:true});
          return {ok:true,message:`${label}: closed loop validated with `+
            `${sAutoCZ.length} fixed cyclic CZs, all A_s=+1, all B_t=+1; no projectors needed.`};
        }
      }
      const join=sJoinedInterface();
      if(join&&!join.ok)return {ok:false,message:join.note};
      const additions=[],previewEvents=[...operationLog];
      let correctionText='';
      if(join){
        const plan=sInterfaceXPlan(previewEvents,join);
        if(!plan.ok)return {ok:false,message:`${label}: ${plan.note}`};
        for(const q of plan.qubits){
          const ev={type:'X',qubits:[q],source:'guided-s-interface',guideId:sGuideId,
            autoSemion:true,autoInterface:true,autoInterfaceCorrection:true,
            interfaceOldGuideId:join.prior.guideId};
          previewEvents.push(ev);additions.push(ev);
        }
        correctionText=plan.note;
        if(sJunctionTriangles(join).some(t=>sTriangleSyndrome(previewEvents).has(t.id)))
          return {ok:false,message:`${label}: interface B_t violations remain after correction; no change committed.`};
      }
      const initialAnchors=join?[join.start,join.old]:[sBasePath[0]];
      const first=sCleanEndpointStars(previewEvents,initialAnchors);
      const last=sCleanEndpointStars(previewEvents,[sBasePath.at(-1)]);
      // Deduplicate overlap between close start/end regions.
      const unique=new Set();
      const selected=[];
      for(const st of first){unique.add(st.id);selected.push({star:st,position:join?'interface':'initial'});}
      for(const st of last)if(!unique.has(st.id)){
        unique.add(st.id);selected.push({star:st,position:'final'});
      }
      if(join&&!first.length)return {ok:false,message:
        `${label}: no complete, triangle-clean star exists at the interface after correction. No gates were committed.`};
      const results=[];
      const actuallyProjected=[];
      try{
        for(const {star,position} of selected){
          // Do not project a star which ALREADY has A_s=+1.  Being clean
          // of B_t flux is necessary, but does not mean it needs a projector.
          // This removes the extra p=1 projector at the terminal endpoint.
          if(sProvablyTrivialPlus(star,previewEvents))continue;
          const current=mainExactStateFor(previewEvents);
          if(current.dead)return {ok:false,message:
            `${label}: the pre-projection state has zero norm; no change committed.`};
          const before=getMainExactEngine().starExpectation(current,star.id);
          if(!Number.isFinite(before))throw Error(`A${star.id} expectation is undefined`);
          if(before>1-1e-9)continue;
          const ev={type:'P',qubits:[],starId:star.id,sign:1,
            source:position==='interface'?'guided-s-interface':'guided-s',
            guideId:sGuideId,autoSemion:true,autoInterface:position==='interface',
            interfaceOldGuideId:position==='interface'?join.prior.guideId:null,
            autoTrivial:false};
          previewEvents.push(ev);
          const outcome=mainExactStateFor(previewEvents);
          const probability=outcome.projectionLog.at(-1)?.p??0;
          if(outcome.dead||!(probability>1e-12))return {ok:false,message:
            `${label}: P+(A${star.id}) at ${position} has zero probability. No X or projectors were committed.`};
          additions.push(ev);actuallyProjected.push({star,position});
          results.push(`${position} A${star.id} (p=${probability.toPrecision(5)})`);
        }
        // Keep a snapshot even if no projector was eligible: finishing
        // changes the completed-ribbon registry used to identify later joins.
        pushHistory(`finishing ${label}: local interface correction and endpoint P+`);
        for(const ev of additions)operationLog.push({id:nextOperationId++,...ev});
        mainExactKey=null;mainExactState=null;mainStarExpectationCache.clear();
        for(const ev of additions)if(ev.type==='X')syncVisibleLocalOp(ev.qubits[0]);
        sFinishedRibbons.push({guideId:sGuideId,kind:anyonKind,
          start:sBasePath[0],end:sBasePath.at(-1),
          startNext:sBasePath[1],endPrev:sBasePath.at(-2),
          startStarId:actuallyProjected.find(p=>p.position!=='final')?.star.id??null,
          endStarId:actuallyProjected.find(p=>p.position==='final')?.star.id??null,
          startStarIds:actuallyProjected.filter(p=>p.position!=='final').map(p=>p.star.id),
          endStarIds:actuallyProjected.filter(p=>p.position==='final').map(p=>p.star.id)});
        const nx=additions.filter(ev=>ev.autoInterfaceCorrection).length;
        const firstCount=actuallyProjected.filter(p=>p.position!=='final').length;
        const finalCount=actuallyProjected.filter(p=>p.position==='final').length;
        return {ok:true,message:`${label} completed: ${nx} interface X correction${nx===1?'':'s'}; `+
          `${firstCount} ${join?'interface':'initial'} P+, ${finalCount} final P+ `+
          `(${actuallyProjected.length} necessary projections; clean A_s=+1 stars skipped). `+
          `${results.join('; ')||'No nontrivial local projectors needed.'} ${correctionText}`};
      }catch(err){return {ok:false,message:
        `${label}: endpoint postselection failed (${err.message}); no correction or projection was committed.`};}
    }

    function handleSAnyonQubit(siteId) {
      const plan=sBasePath.length ? sAcuteExtension(sBasePath,siteId):null;
      const nextBase=plan?plan.path:[...sBasePath,siteId];
      const built=buildSSpine(nextBase);
      if(!built){setStatus(`${anyonName()}: invalid step; bent ribbons require paired 60° turns, no obtuse bends, and alternating rotations.`);return false;}
      let cz=built.xIds.length?compileSDecorations(built):[];
      // C01 provides a deterministic CZ layer for every valid spine.
      if(cz===null){setStatus(`${anyonName()}: no CZ dressing can satisfy the bulk-star constraints with the current X/rotation support. This turn was not applied.`);return false;}
      // Recompile only the current unprojected semion prefix.
      // Any previous s ribbons and their completed projectors remain.
      const previous=operationLog.filter(ev=>!(ev.source==="guided-s" && ev.guideId===sGuideId));
      const nextEvents=sCompiledEvents(built,cz);
      pushHistory(nextBase.length===1?`choosing ${anyonName()} start ${siteId}`:`extending ${anyonName()} to ${siteId}`);
      sBasePath=nextBase;anyonQubits=[...nextBase];sGuidedX=built.xIds;sAutoCZ=cz;
      for(const ev of nextEvents)ev.id=nextOperationId++;
      operationLog=[...previous,...nextEvents];
      const join=sJoinedInterface();
      sInterfaceStatus=plan?.auto!==null&&plan?.auto!==undefined
        ? `Acute turn: q${siteId} automatically continued to q${plan.auto}; both corner sites are R-only. C01 cyclic CZ pattern; endpoint P+ on Finish.`
        : (built.closed ? 'Closed path: audit without endpoint projectors.'
          : (join ? (join.ok ? `Connected to ${join.prior.kind} at q${join.old}; interface check on Finish.` : join.note) : ''));
      czPairs=operationLog.filter(ev=>ev.type==="CZ").map(ev=>[...ev.qubits]);
      for(const q of sGuidedX)syncVisibleLocalOp(q);
      sCandidateCache=null;
      return true;
    }

    function availableAnyonQubits() {
      if (!anyonKind) return [];
      if (isPairMagneticGuide()) return [...new Set([...availableMPairPlans().keys()]
        .flatMap(key => mPairBoard.rungs.get(key).qs))];
      if (isMultiElectricGuide()) return availableMultiEAnyonQubits();
      if (isSGuide()) return availableSAnyonQubits();
      if (!anyonColor) return [];
      return isSingleMagneticGuide()
        ? [...availableMPlans().keys()]
        : availableEAnyonQubits();
    }

    function clearAnyonGuidance() {
      anyonKind=null;anyonColor=null;anyonQubits=[];
      eMultiColors=[];eMultiPaths={};
      anyonStarPath=[];mTrianglePath=[];mAutoCZ=[];fZQubits=[];
      sBasePath=[];sGuidedX=[];sAutoCZ=[];sGuideId=null;sCandidateCache=null;
      sInterfaceStatus = "";
      mOptionCache=null;mGuideId=null;
      mPairColors=[];mPairEdges=[];mPairGuideId=null;mPairBoard=null;mPairOptionCache=null;
      anyonSelect.value="";
      updateAnyonSummary();
    }

    function setAnyon(value) {
      let finishNote="";
      if (isSGuide() && value!==anyonKind) {
        const finished=finishSString();
        if (!finished.ok) {
          anyonSelect.value=anyonKind;
          setStatus(finished.message);
          return;
        }
        finishNote=finished.message;
      }
      const match = /^(e|m|f)_([RGB])$/.exec(value);
      const pairMatch = /^(m|f)_([RGB])([RGB])$/.exec(value);
      const multiEMatch = /^e_([RGB]{2,3})$/.exec(value);
      const validPair = pairMatch && pairMatch[2] !== pairMatch[3];
      const validMultiE = multiEMatch && new Set([...multiEMatch[1]]).size===multiEMatch[1].length;
      const names = {R:"Red",G:"Green",B:"Blue"};
      anyonKind = validMultiE ? (multiEMatch[1].length===3?'e3':'e2') :
        (validPair ? (pairMatch[1]==="f" ? "f2" : "m2") :
          (isSGuide(value) ? value : (match ? match[1] : null)));
      anyonColor=match ? names[match[2]]:null;
      eMultiColors=validMultiE ? [...multiEMatch[1]].map(c=>names[c]):[];
      eMultiPaths=Object.fromEntries(eMultiColors.map(c=>[c,{qubits:[],starPath:[]}]));
      mPairColors=validPair ? [names[pairMatch[2]],names[pairMatch[3]]] : [];
      mPairEdges=[];mPairOptionCache=null;
      mPairGuideId=validPair ? nextMPairGuideId++ : null;
      mPairBoard=validPair ? buildMPairBoard(mPairColors) : null;
      anyonQubits=[];anyonStarPath=[];fZQubits=[];
      mTrianglePath=[];mAutoCZ=[];mOptionCache=null;
      sBasePath=[];sGuidedX=[];sAutoCZ=[];sCandidateCache=null;
      sGuideId = isSGuide() ? nextSGuideId++ : null;
      sInterfaceStatus = "";
      mGuideId = isSingleMagneticGuide() ? nextMGuideId++ : null;
      pendingCZ=null;
      if (zoomMode) setZoomMode(false);
      currentMode=anyonKind ? "ANYON":"Z";
      updateActiveModeButtons();
      updateAnyonSummary();
      render();
      const options=availableAnyonQubits();
      if (isPairMagneticGuide()) {
        setStatus(options.length ? `${anyonName()}: click a gold diamond between paired qubits. Choose the shared ribbon, not two independent paths.${isFGuide() ? " The first-colour Z string is appended last." : ""}`
          : `${anyonName()}: no complete interior paired bonds are available for this path. Increase the lattice size or choose another location.`);
      } else if (isSGuide()) {
        setStatus(options.length
          ? `${anyonName()}: select a highlighted start. Straight segments and paired acute turns use the C01 RGB cyclic CZ dressing, R-only corners, and endpoint P+ on Finish.`
          : `${anyonName()}: no interior straight Kagome line is available.`);
      } else if (isSingleMagneticGuide()) {
        setStatus(options.length
          ? `${anyonName()}: click a highlighted ${anyonColor.toLowerCase()} qubit to start the X-string. The app automatically builds the CZ-first circuit${isFGuide() ? ", then attaches the Z string last" : ""}.`
          : `${anyonName()}: no available start qubits with two complete triangles and stars.`);
      } else if (isMultiElectricGuide()) {
        setStatus(options.length
          ? `${anyonName()}: select highlighted qubits to build independent Z paths for ${eMultiColors.join(', ')}. Existing gates and strings do not block placement. To realize a fused endpoint, route the constituent strings to the desired common region.`
          : `${anyonName()}: no interior coloured Z-path starts are available.`);
      } else if (anyonKind==="e") {
        setStatus(options.length
          ? `${anyonName()}: click any highlighted ${anyonColor.toLowerCase()} qubit to place the starting Z. Only complete interior stars are used.`
          : `${anyonName()}: no available start qubits connecting two complete ${anyonColor.toLowerCase()} stars.`);
      } else {
        setStatus("Anyon guide off. Mode: Z.");
      }
      if (finishNote) setStatus(finishNote + " " + statusDiv.textContent);
    }

    function handleEAnyonQubit(siteId) {
      const newEnds=completeEStarEnds(siteId);
      const isStart=anyonQubits.length===0;
      const oldTail=anyonQubits[anyonQubits.length-1];
      pushHistory(isStart
        ? `starting ${anyonName()} at qubit ${siteId}`
        : `extending ${anyonName()} to qubit ${siteId}`);
      if (anyonQubits.length===1) {
        const prevEnds=completeEStarEnds(oldTail);
        const shared=prevEnds.find(id=>newEnds.includes(id));
        anyonStarPath=[prevEnds.find(id=>id!==shared),shared,newEnds.find(id=>id!==shared)];
      } else if (anyonQubits.length>=2) {
        const moving=anyonStarPath[anyonStarPath.length-1];
        anyonStarPath.push(newEnds.find(id=>id!==moving));
      }
      anyonQubits.push(siteId);
      localOps.set(siteId,"Z");
      recordOperation("Z",[siteId],"guided-e");
    }

    function handleMAnyonQubit(siteId) {
      const plan=availableMPlans().get(siteId);
      if (!plan) return;
      pushHistory(anyonQubits.length===0
        ? `starting ${anyonName()} at qubit ${siteId}`
        : `extending ${anyonName()} to qubit ${siteId}`);

      // Recompile ONLY this guide's current prefix. Never remove a CZ
      // because its endpoints match: other guides/manual gates may have
      // identical CZs, and those separate chronological gates must survive.
      const affected = new Set([...anyonQubits, ...fZQubits, siteId]);
      operationLog = operationLog.filter(ev =>
        !(ev.source === "guided-m" && ev.guideId === mGuideId));
      for (const [a,b] of plan.cz)
        recordOperation("CZ",[a,b],"guided-m",mGuideId);
      anyonQubits.push(siteId);
      mTrianglePath=[...plan.triangles];
      mAutoCZ=plan.cz.map(pair=>[...pair]);
      // The X operations follow all CZs in this ribbon's gate block.
      // U = X_n ... X_1 CZ_k ... CZ_1 (rightmost acts first).
      for (const q of anyonQubits)
        recordOperation("X",[q],"guided-m",mGuideId);
      // f dressing follows the completed m backbone, not earlier circuits.
      fZQubits = isFGuide() ? [...plan.z] : [];
      for (const q of fZQubits) recordOperation("Z",[q],"guided-m",mGuideId);
      // Rebuild display mirrors from the actual chronological log. Pair-key
      // deletion would incorrectly erase earlier matching CZ gates.
      czPairs = operationLog.filter(ev => ev.type === "CZ")
        .map(ev => [...ev.qubits]);
      for (const q of affected) syncVisibleLocalOp(q);
      mOptionCache=null;
    }

    function handleAnyonQubit(siteId) {
      if (isPairMagneticGuide()) {
        const choices = [...availableMPairPlans().keys()].filter(key => mPairBoard.rungs.get(key).qs.includes(siteId));
        if (choices.length === 1) handleMPairBond(choices[0]);
        else setStatus(`${anyonName()}: click a gold bond-midpoint diamond to choose both qubits unambiguously.`);
        return;
      }
      const options=new Set(availableAnyonQubits());
      if (!options.has(siteId)) {
        setStatus(`${anyonName()}: qubit ${siteId} is not a valid next step. Choose a highlighted qubit.`);
        return;
      }
      if (isSingleMagneticGuide()) handleMAnyonQubit(siteId);
      else if (isMultiElectricGuide()) handleMultiEAnyonQubit(siteId);
      else if (isSGuide()) {
        if (!handleSAnyonQubit(siteId)) return;
      } else handleEAnyonQubit(siteId);
      updateAnyonSummary();
      render();
      const next=availableAnyonQubits();
      const pathText=anyonQubits.join(" → ");
      if (isSGuide()) {
        const connection=sInterfaceStatus ? ` ${sInterfaceStatus}` : "";
        setStatus(`${anyonName()}: ${sBasePath.length} spine points, ${sGuidedX.length} X, ${sAutoCZ.length} C01 cyclic CZ. Finish audits the bulk and projects nontrivial clean endpoints. ${connection} ${next.length} valid extensions.`);
      } else if (isMultiElectricGuide()) {
        const components=eMultiColors.map(color=>`${color}: ${eMultiPaths[color].qubits.length} Z`).join(' · ');
        setStatus(`${anyonName()} composite e paths: ${components}. All Z gates remain chronological, including overlaps with earlier operations. ${next.length} highlighted extensions available.`);
      } else if (isSingleMagneticGuide()) {
        const n=anyonQubits.length;
        const starCount= n%2===0 && n>1 ? 3:2;
        setStatus(`${anyonName()} X-string: ${pathText}. ${n} X + ${mAutoCZ.length} automatic CZ${isFGuide() ? ` + ${fZQubits.length} Z` : ""}. Circuit is rebuilt CZ first, then X${isFGuide() ? ", then Z" : ""}. Expected ${starCount} m endpoint-region star violations. ${next.length} valid next X qubit${next.length===1?"":"s"}.`);
      } else {
        setStatus(`${anyonName()} Z-string: ${pathText}. ${next.length} highlighted next qubit${next.length===1?"":"s"}. ${next.length?"Click one to extend the path.":"No further interior extensions; use Undo, Clear, or choose an anyon to restart."}`);
      }
    }

    function updateActiveModeButtons() {
      for (const btn of modeButtons) {
        const mode = btn.dataset.mode;
        if (mode === currentMode) {
          btn.classList.add("active");
        } else {
          btn.classList.remove("active");
        }
      }
    }
    
    function updateVisibilityButtons() {
      for (const btn of visibilityButtons) {
        const key = btn.dataset.visibility;
        const isVisible = operatorVisibility[key];

        if (isVisible) {
          btn.classList.add("active");
          btn.setAttribute("aria-pressed", "true");
        } else {
          btn.classList.remove("active");
          btn.setAttribute("aria-pressed", "false");
        }
      }
    }


    // ================================================================
    // Local D4 Hamiltonian checks
    //
    // Bt = Z⊗Z⊗Z.
    //
    // As = (Π CZ around the six INNER hexagon vertices)
    //      × (X on the six OUTWARD same-colour tips).
    //
    // The reference ground state obeys As = Bt = +1.  For a conjugated
    // star, U† As U can always be written as
    //
    //      sign × As × Z(mask)
    //
    // for the allowed X/Z/CZ gates.  Its expectation is:
    //      sign, if Z(mask) is generated by the complete Bt constraints;
    //      0,    otherwise.
    //
    // This gives the characteristic As = 0 after a local X excitation,
    // while a local Z on a star qubit gives As = -1.
    // ================================================================

    const maxQubitId = Math.max(...siteData.map(site => site.id));

    function qubitBit(siteId) {
      return 1n << BigInt(siteId);
    }

    function qubitMask(qubits) {
      let mask = 0n;

      for (const siteId of qubits) {
        mask ^= qubitBit(siteId);
      }

      return mask;
    }

    function buildTriangleZBasis() {
      const basis = Array(maxQubitId + 1).fill(0n);

      for (const triangle of triangleData) {
        let value = qubitMask(triangle.qubits);

        for (let pivot = maxQubitId; pivot >= 0; pivot--) {
          const bit = qubitBit(pivot);

          if ((value & bit) === 0n) {
            continue;
          }

          if (basis[pivot] !== 0n) {
            value ^= basis[pivot];
          } else {
            basis[pivot] = value;
            break;
          }
        }
      }

      return basis;
    }

    const triangleZBasis = buildTriangleZBasis();
    reducedZSingle = new Map(
      siteData.map(s => [s.id, reduceTriangleMask(qubitBit(s.id))])
    );
    mSingleXStarChanges = new Map(siteData.map(s => [s.id, []]));
    for (const star of starData) {
      const ring = star.inner_qubits;
      for (let i = 0; i < ring.length; i++) {
        const mask = qubitBit(ring[(i+5)%6]) ^ qubitBit(ring[(i+1)%6]);
        mSingleXStarChanges.get(ring[i]).push([star.id,reduceTriangleMask(mask)]);
      }
    }

    function isTriangleStabilizerMask(mask) {
      let value = mask;

      for (let pivot = maxQubitId; pivot >= 0; pivot--) {
        const bit = qubitBit(pivot);

        if ((value & bit) === 0n) {
          continue;
        }

        if (triangleZBasis[pivot] !== 0n) {
          value ^= triangleZBasis[pivot];
        } else {
          return false;
        }
      }

      return value === 0n;
    }

    // Trace the same conjugation rules used by starExpectation(). The additional
    // certificate tracks which complete Bt triangles were used for the Z reduction.
    function maskSiteIds(mask) {
      return siteData.filter(site => (mask & qubitBit(site.id)) !== 0n).map(site => site.id);
    }

    function zExpression(mask) {
      const ids = maskSiteIds(mask);
      return ids.length ? ids.map(q => `Z<sub>${q}</sub>`).join(" · ") : "I";
    }

    function triangleDecomposition(mask) {
      const rows = Array(maxQubitId + 1).fill(0n);
      const combos = Array(maxQubitId + 1).fill(0n);
      for (let i=0; i<triangleData.length; i++) {
        let v = qubitMask(triangleData[i].qubits);
        let combination = 1n << BigInt(i);
        for (let pivot=maxQubitId; pivot>=0; pivot--) {
          const bit=qubitBit(pivot);
          if ((v & bit) === 0n) continue;
          if (rows[pivot]) {
            v ^= rows[pivot];
            combination ^= combos[pivot];
          } else {
            rows[pivot]=v;
            combos[pivot]=combination;
            break;
          }
        }
      }
      let remainder=mask, combination=0n;
      for (let pivot=maxQubitId; pivot>=0; pivot--) {
        const bit=qubitBit(pivot);
        if ((remainder & bit) && rows[pivot]) {
          remainder ^= rows[pivot];
          combination ^= combos[pivot];
        }
      }
      const indices=[];
      for (let i=0; i<triangleData.length; i++) {
        if (combination & (1n<<BigInt(i))) indices.push(triangleData[i].id);
      }
      return {remainder, triangles:indices};
    }

    function formatPhase(p) {
      return ["+1", "+i", "−1", "−i"][((p%4)+4)%4];
    }

    function traceStarExpectation(star) {
      const inner=star.inner_qubits, xTips=star.x_qubits;
      const innerSet=new Set(inner), tipSet=new Set(xTips);
      const ringIndex=new Map(inner.map((q,i)=>[q,i]));
      const steps=[];
      let phasePower=0, mask=0n, unaffected=0;
      for (let index=operationLog.length-1; index>=0; index--) {
        const ev=operationLog[index];
        const beforeMask=mask, beforePhase=phasePower;
        let explanation="";
        if (ev.qubits.length===1) {
          const q=ev.qubits[0];
          if (ev.type==="Z" && tipSet.has(q)) {
            phasePower+=2;
            explanation=`Z<sub>${q}</sub> anticommutes with the outer X<sub>${q}</sub> → phase × (−1).`;
          } else if (ev.type==="X") {
            if (mask & qubitBit(q)) {
              phasePower+=2;
              explanation=`X<sub>${q}</sub> flips the sign of a residual Z<sub>${q}</sub>. `;
            }
            if (innerSet.has(q)) {
              const i=ringIndex.get(q), a=inner[(i+5)%6], b=inner[(i+1)%6];
              mask ^= qubitBit(a)^qubitBit(b);
              explanation+=`X<sub>${q}</sub> conjugates adjacent ring CZ gates → Z<sub>${a}</sub>Z<sub>${b}</sub>.`;
            }
          } else if ((ev.type==="R" || ev.type==="Rdag") && tipSet.has(q)) {
            const dagger=ev.type==="Rdag";
            phasePower+=dagger?-1:1;
            mask ^= qubitBit(q);
            explanation=dagger
              ? `R<sub>${q}</sub> X<sub>${q}</sub> R<sub>${q}</sub>† = −iX<sub>${q}</sub>Z<sub>${q}</sub>.`
              : `R<sub>${q}</sub>† X<sub>${q}</sub> R<sub>${q}</sub> = iX<sub>${q}</sub>Z<sub>${q}</sub>.`;
          }
        } else if (ev.type==="CZ" && ev.qubits.length===2) {
          const [a,b]=ev.qubits;
          const aTip=tipSet.has(a),bTip=tipSet.has(b);
          if (aTip && bTip) phasePower+=2;
          if (aTip) mask ^= qubitBit(b);
          if (bTip) mask ^= qubitBit(a);
          if (aTip || bTip) {
            explanation=`CZ<sub>${a},${b}</sub> adds ${aTip?`Z<sub>${b}</sub>`:""}${aTip&&bTip?" · ":""}${bTip?`Z<sub>${a}</sub>`:""}${aTip&&bTip?" and phase (−1)":""}.`;
          }
        }
        if (beforeMask!==mask || beforePhase!==phasePower) {
          steps.push({number:index+1, operator:ev.type==="Rdag"?"R†":ev.type, qubits:ev.qubits, explanation,
            phase:formatPhase(phasePower), mask:zExpression(mask)});
        } else { unaffected++; }
      }
      const decomposition=triangleDecomposition(mask);
      const inSpan=decomposition.remainder===0n;
      const p=((phasePower%4)+4)%4;
      const value=!inSpan ? 0 : (p===0?1:(p===2?-1:0));
      // If a residual is not generated by complete Bt's, a star with odd
      // overlap gives an explicit orthogonality/zero-expectation witness.
      let witness=null;
      if (!inSpan) {
        witness=starData.find(other=>
          other.x_qubits.reduce((k,q)=>k+Number((decomposition.remainder&qubitBit(q))!==0n),0)%2===1
        ) || null;
      }
      return {value, mask, phasePower:p, phase:formatPhase(p), steps, unaffected,
        decomposition, inSpan, witness};
    }

    function traceTriangleExpectation(triangle) {
      const support=new Set(triangle.qubits), hits=[];
      for (let i=0; i<operationLog.length; i++) {
        const ev=operationLog[i];
        if (ev.type==="X" && ev.qubits.length===1 && support.has(ev.qubits[0])) {
          hits.push({number:i+1,q:ev.qubits[0]});
        }
      }
      return {hits, value:hits.length%2?-1:1, ignored:operationLog.length-hits.length};
    }

    function formatMainValue(value) {
      if (!Number.isFinite(value)) return "undefined";
      if (Math.abs(value) < 1e-10) return "0";
      if (Math.abs(value-1) < 1e-10) return "+1";
      if (Math.abs(value+1) < 1e-10) return "−1";
      return value.toFixed(6);
    }

    function updateProjectorPanel() {
      const projectors = operationLog.filter(ev => ev.type === "P" || ev.type === "SP");
      if (!projectors.length) {
        projectorContent.innerHTML = '<span class="expectation-intro">No projectors have been applied. Choose P± for a star, or s± for a three-star triangle.</span>';
        return;
      }
      try {
        const state = mainExactStateFor();
        const entries = state.projectionLog;
        const failedBranch = state.dead
          ? '<p class="r-error">Warning: the current edited gate sequence contains a zero-probability projection. This postselected state cannot be normalized. Undo the conflicting edit or clear the circuit.</p>'
          : '';
        const autoCount=projectors.filter(ev=>ev.autoSemion===true).length;
        const deterministicCount=projectors.filter(ev=>ev.autoSemion===true&&ev.autoTrivial===true).length;
        const interfaceCount=projectors.filter(ev=>ev.autoInterface===true).length;
      const summary=autoCount ? `<p><strong>${autoCount} automatic P+ projection${autoCount===1?"":"s"}</strong> (${interfaceCount} inter-string; ${autoCount-interfaceCount} completed-string endpoints; ${deterministicCount} certified p=1).</p>` : "";
        const showDetails=projectors.length>24;
        const html = projectors.map((ev,i) => {
          const p = entries[i]?.p;
          const sign = ev.sign === 1 ? "+" : "−";
          const value = ev.sign === 1 ? "+1" : "−1";
          const prob = p === undefined ? "unavailable" : (p < 1e-6 ? p.toExponential(4) : p.toFixed(6));
          const weight = p > 0 ? (1/Math.sqrt(p)).toPrecision(6) : "undefined";
          const label=ev.type==='SP'?`s${sign} on ${semionTriangleById.get(ev.spTriangleId)?.orientation||'?'} three-star triangle ${ev.spTriangleId}`:
            `P${sign} on A${ev.starId}${ev.autoInterface?' (s interface)':ev.autoSemion?' (s endpoint)':''}`;
          return `<div class="projection-entry"><span class="projection-${ev.sign===1?'plus':'minus'}">#${i+1}: ${label}</span> (outcome ${value})<div>Conditional probability p = ${prob}; normalization 1/√p = ${weight}</div></div>`;
        }).join("");
        projectorContent.innerHTML = failedBranch + summary + (showDetails ? '<details><summary>All individual projections</summary>' + html + '</details>' : html) + '<p class="expectation-note">Each successful projection is normalized before subsequent gates. Probabilities are conditional on earlier postselections. The reference state is the same finite open-patch state used in the R calculation workbench.</p>';
      } catch (error) {
        projectorContent.textContent = `Projector calculation unavailable: ${error.message}`;
      }
    }

    function expectationResultHTML(value) {
      return `<p class="expectation-result ${value===1?"good":"bad"}">⟨${expectationMode==="STAR"?"Aₛ":"Bₜ"}⟩ = ${value===1?"+1":(value===-1?"−1":"0")}</p>`;
    }

    function updateExpectationPanel() {
      if (!inspectedObject) {
        expectationContent.innerHTML=expectationMode
          ? `<span class="expectation-intro">Click inside a complete ${expectationMode==="STAR"?"hexagonal star":"triangle"} on the plot to see the calculation. You can click another to compare.</span>`
          : `<span class="expectation-intro">Press <b>Star exp.</b> or <b>Triangle exp.</b>, then click a complete star or triangle.</span>`;
        return;
      }
      const isStar=inspectedObject.kind==="STAR";
      const obj=isStar?starById.get(inspectedObject.id):triangleById.get(inspectedObject.id);
      if (!obj) {
        inspectedObject=null;
        expectationContent.textContent="That star/triangle is outside the complete open-boundary set.";
        return;
      }
      const postselected=hasMainProjectors();
      if (postselected) {
        try {
          const state=mainExactStateFor();
          if(state.dead) {
            expectationContent.innerHTML=`<strong>${obj.color} ${isStar?'star A':'triangle B'}<sub>${obj.id}</sub></strong>
              <p class="expectation-result">Expectation undefined: the postselected state has zero norm.</p>
              <details open class="calculation-working"><summary>Working</summary>
              <p>K is the complete ordered circuit, including P± = (I ± Aₛ)/2.</p>
              <div class="expectation-equation">⟨Ω|K† K|Ω⟩ = 0. The numerator is also 0; the normalized expectation is 0/0 and is undefined.</div>
              ${ipProjectorDetails(state.projectionLog,'Current state')}</details>`;
            return;
          }
        } catch(error) {
          expectationContent.textContent=`Postselected expectation unavailable: ${error.message}`;
          return;
        }
      }
      if (isStar && postselected) {
        // U† A U is NOT sufficient after a non-unitary projector; use the
        // exact sandwich on COPIES of the state and restore its raw weight.
        try {
          const engine=getMainExactEngine(),state=mainExactStateFor();
          const raw=engine.copy(state);
          engine.scale(raw,state.logSuccess/2);
          const acted=engine.copy(raw);
          if(acted.composite)for(const part of acted.parts)engine.applyStar(part,obj.id);
          else engine.applyStar(acted,obj.id);
          const numerator=engine.innerExact(acted,raw,true);
          const denominator={zero:false,power:state.logSuccess,phase8:0};
          if(numerator.aggregate){
            const value=rSymComplex(numerator).re/(2**state.logSuccess);
            expectationContent.innerHTML=`<strong>${obj.color} star A<sub>${obj.id}</sub></strong>
              <p class="expectation-result">⟨A<sub>${obj.id}</sub>⟩ = ${formatMainValue(value)}</p>
              <p>Exact coherent spectral-projector contraction: numerator ${ipExactHTML(numerator)}; raw state norm² ${ipExactHTML({zero:false,power:state.logSuccess,phase8:0})}.</p>`;
            return;
          }
          const normalized=numerator.zero?{zero:true,power:-Infinity,phase8:0}
            :{zero:false,power:numerator.power-denominator.power,phase8:numerator.phase8};
          const complex=rSymComplex(normalized);
          if(Math.abs(complex.im)>1e-8)throw Error('Star expectation is not real.');
          const value=complex.re;
          expectationContent.innerHTML = `<strong>${obj.color} star A<sub>${obj.id}</sub></strong>
            <p class="expectation-result">⟨A<sub>${obj.id}</sub>⟩ = ${formatMainValue(value)}</p>
            <details open class="calculation-working"><summary>Working</summary>
            <p>Let |φ⟩ = K|Ω⟩, where K includes every gate and P± = (I ± Aₛ)/2 in its original order.</p>
            <div class="expectation-equation">⟨A<sub>${obj.id}</sub>⟩ = ⟨Ω|K† A<sub>${obj.id}</sub> K|Ω⟩ / ⟨Ω|K† K|Ω⟩</div>
            <p>K, chronological application (first applied → last applied):</p><pre>${rEscape(ipCircuitText(operationLog))}</pre>
            <p>Numerator = ${ipExactHTML(numerator)}; norm squared = ${ipExactHTML(denominator)}.</p>
            <div class="expectation-equation">⟨A<sub>${obj.id}</sub>⟩ = (${ipExactHTML(numerator)}) / (${ipExactHTML(denominator)}) = <strong>${ipExactHTML(normalized)}</strong></div>
            <h4>Numerator calculation</h4>
            ${ipContractionWorkingHTML(numerator,`⟨Ω|K† A${obj.id} K|Ω⟩`)}
            <h4>Normalization</h4>
            ${ipProjectorDetails(state.projectionLog,'Current state')}
            <p>The conditional probabilities multiply to ⟨Ω|K† K|Ω⟩ = ${ipExactHTML(denominator)}. Every projector’s 1/2 is retained in the numerator and norm.</p>
            </details>`;
        } catch (error) {
          expectationContent.textContent = `Postselected star expectation unavailable: ${error.message}`;
        }
        return;
      }
      if (isStar) {
        const calc=traceStarExpectation(obj);
        const triangleNames=calc.decomposition.triangles.map(id=>`B<sub>${id}</sub>`);
        const steps=calc.steps.map(st=>`<li><strong>#${st.number} ${st.operator==='Rdag'?'R†':st.operator}(${st.qubits.join(", ")})</strong>: ${st.explanation}<div class="expectation-qubits">After: phase ${st.phase}; residual ${st.mask}</div></li>`).join("");
        const reduction=calc.inSpan
          ? `Q = ${triangleNames.length?triangleNames.join(" · "):"I"} (product of complete B<sub>t</sub>), hence ⟨Ω|Q|Ω⟩ = +1.`
          : `Q = ${triangleNames.length?triangleNames.join(" · ")+" · ":""}${zExpression(calc.decomposition.remainder)}. The remaining Z-string is not generated by the complete B<sub>t</sub> constraints. ${calc.witness?`It intersects the outer X-support of A<sub>${calc.witness.id}</sub> on an odd number of qubits, so {A<sub>${calc.witness.id}</sub>, Z(remainder)} = 0 and ⟨Ω|Q|Ω⟩ = 0.`:"The current open-boundary checker assigns ⟨Ω|Q|Ω⟩ = 0; no complete-star anticommutation witness was found, so this is a checker assumption rather than a proof."}`;
        expectationContent.innerHTML=`<strong>${obj.color} star A<sub>${obj.id}</sub></strong> · center (${obj.center.map(x=>x.toFixed(2)).join(", ")})
          ${expectationResultHTML(calc.value)}
          <div class="expectation-qubits">Outer X tips: ${obj.x_qubits.join(", ")}<br>Inner CZ ring: ${obj.inner_qubits.join(" → ")} → ${obj.inner_qubits[0]}</div>
          <p>U is the ordered gate sequence (${operationLog.length} gates). Conjugate in <b>reverse chronological order</b>:</p>
          <div class="expectation-equation">U† A<sub>${obj.id}</sub> U = ${calc.phase} · A<sub>${obj.id}</sub> · Q<br>Q = ${zExpression(calc.mask)}</div>
          <details open class="calculation-working"><summary>Working: gate-by-gate conjugation (${calc.steps.length} contributing; ${calc.unaffected} commuting)</summary>
          <ol class="expectation-steps">${steps||"<li>All applied gates commute with this star.</li>"}</ol></details>
          <p><strong>Triangle reduction:</strong> ${reduction}</p>
          <div class="expectation-equation">⟨Ω|U† A<sub>${obj.id}</sub> U|Ω⟩ = ${calc.phase} × ⟨Ω|Q|Ω⟩ = <b>${calc.value===1?"+1":(calc.value===-1?"−1":"0")}</b></div>
          ${calc.inSpan&&calc.phasePower%2!==0?'<p class="expectation-note">Consistency warning: an odd imaginary phase survived the B reduction. Check the reference state/boundary assumptions.</p>':''}
          <p class="expectation-note">Uses all complete triangle constraints on the open patch, matching the existing violation checker. Star IDs are internal to this lattice size.</p>`;
      } else {
        if(postselected){
          const value=triangleExpectation(obj);
          expectationContent.innerHTML=`<strong>${obj.color} B<sub>${obj.id}</sub></strong>
            <p class="expectation-result">⟨B<sub>${obj.id}</sub>⟩ = ${formatMainValue(value)}</p>
            <p>Computed by exact coherent contraction of the postselected state (including every s± projector), not by counting X gates alone.</p>`;
          return;
        }
        const calc=traceTriangleExpectation(obj);
        const items=calc.hits.map(hit=>`<li>Gate #${hit.number}: X<sub>${hit.q}</sub> anticommutes with B<sub>${obj.id}</sub> → sign flips.</li>`).join("");
        const sign=calc.value===1?'+':'−';
        const norm=postselected?{zero:false,power:mainExactStateFor().logSuccess,phase8:0}:null;
        const numerator=norm?{...norm,phase8:calc.value===1?0:4}:null;
        expectationContent.innerHTML=`<strong>${obj.color} triangle B<sub>${obj.id}</sub></strong> · center (${obj.center.map(x=>x.toFixed(2)).join(", ")})
          ${expectationResultHTML(calc.value)}
          <div class="expectation-qubits">B<sub>${obj.id}</sub> = ${obj.qubits.map(q=>`Z<sub>${q}</sub>`).join(" · ")}</div>
          <div class="expectation-equation">${postselected
            ? `K† B<sub>${obj.id}</sub> K = (−1)<sup>${calc.hits.length}</sup> K† K B<sub>${obj.id}</sub>`
            : `U† B<sub>${obj.id}</sub> U = (−1)<sup>${calc.hits.length}</sup> B<sub>${obj.id}</sub> = ${sign}B<sub>${obj.id}</sub>`}</div>
          <details open class="calculation-working"><summary>Working: contributing gates (${calc.hits.length})</summary><ol class="expectation-steps">${items||"<li>No X gates on this triangle.</li>"}</ol></details>
          <p>${calc.ignored} other gate${calc.ignored===1?"":"s"} commute with this B<sub>t</sub> (Z, R, CZ, star projectors, or X on other qubits).</p>
          <div class="expectation-equation">${postselected
            ? `⟨B<sub>${obj.id}</sub>⟩ = ⟨Ω|K† B<sub>${obj.id}</sub> K|Ω⟩ / ⟨Ω|K† K|Ω⟩ = (${ipExactHTML(numerator)}) / (${ipExactHTML(norm)}) = <b>${sign}1</b>`
            : `⟨Ω|U† B<sub>${obj.id}</sub> U|Ω⟩ = (−1)<sup>${calc.hits.length}</sup> = <b>${sign}1</b>`}</div>`;
      }
    }

    function polygonContains(x,y,ids) {
      const vertices=ids.map(q=>siteById.get(q));
      let inside=false;
      for(let i=0,j=vertices.length-1;i<vertices.length;j=i++){
        const a=vertices[i],b=vertices[j];
        if ((a.y>y)!==(b.y>y) && x < (b.x-a.x)*(y-a.y)/(b.y-a.y)+a.x) inside=!inside;
      }
      return inside;
    }

    function selectExpectationPoint(x,y) {
      if (!expectationMode) return false;
      const objects=expectationMode==="STAR"?starData:triangleData;
      const eligible=objects.filter(obj=>polygonContains(x,y,
        expectationMode==="STAR"?obj.inner_qubits:obj.qubits));
      if (!eligible.length) return false;
      eligible.sort((a,b)=>Math.hypot(a.center[0]-x,a.center[1]-y)-Math.hypot(b.center[0]-x,b.center[1]-y));
      const obj=eligible[0];
      inspectedObject={kind:expectationMode,id:obj.id};
      updateExpectationPanel();
      render();
      setStatus(`Inspecting ${expectationMode==="STAR"?"star A":"triangle B"}${obj.id}: expectation ${expectationMode==="STAR"?starExpectation(obj):triangleExpectation(obj)}.`);
      // The right panel may already have a tall tracking table.
      const panel=expectationPanel.closest(".qubit-panel");
      if (panel) panel.scrollTop=Math.max(0,expectationPanel.offsetTop-panel.offsetTop-10);
      return true;
    }

    function selectHamiltonianPoint(x,y) {
      if (!isHamiltonianMode()) return false;
      const isStar=currentMode==='A', objects=isStar?starData:triangleData;
      const eligible=objects.filter(obj=>polygonContains(x,y,isStar?obj.inner_qubits:obj.qubits));
      if(!eligible.length){setStatus(`Click inside a complete ${isStar?'star hexagon':'small triangle'} to apply ${isStar?'Aₛ':'Bₜ'}.`);return false;}
      eligible.sort((a,b)=>Math.hypot(a.center[0]-x,a.center[1]-y)-Math.hypot(b.center[0]-x,b.center[1]-y));
      const obj=eligible[0], ev=isStar
        ? {type:'A',qubits:[],starId:obj.id,source:'manual'}
        : {type:'B',qubits:[],triangleId:obj.id,source:'manual'};
      pushHistory(`applying ${isStar?'Aₛ':'Bₜ'} at ${isStar?'star':'triangle'} ${obj.id}`);
      operationLog.push({id:nextOperationId++,...ev});
      mainExactKey=null;mainExactState=null;mainStarExpectationCache.clear();
      render();
      setStatus(`Applied ${isStar?'Aₛ':'Bₜ'} at ${isStar?'star A':'triangle B'}${obj.id}. This is a unitary operator, not a postselection.`);
      return true;
    }

    function selectProjectorPoint(x,y) {
      if (!isProjectorMode()) return false;
      if (isSemionProjectorMode()) {
        const candidates=semionBigTriangles.filter(t=>inSemionTriangle(x,y,t))
          .sort((a,b)=>Math.hypot(a.center[0]-x,a.center[1]-y)-Math.hypot(b.center[0]-x,b.center[1]-y));
        if(!candidates.length){setStatus('Click within a highlighted three-star up/down triangle.');return false;}
        const t=candidates[0],sign=currentMode==='S_PLUS'?1:-1;
        const projected=semionProjectorEvent(t,sign);
        try {
          const preview=mainExactStateFor([...operationLog,projected]);
          const p=preview.projectionLog.at(-1)?.p??0;
          if(preview.dead||!(p>1e-12)){
            setStatus(`Impossible s${sign===1?'+':'−'} outcome on ${t.orientation} three-star triangle ${t.id}: probability 0. No operation added.`);
            return false;
          }
          pushHistory(`postselect s${sign===1?'+':'−'} on ${t.orientation} triangle ${t.id}`);
          operationLog.push({id:nextOperationId++,...projected});
          mainExactKey=mainEventKey(operationLog);mainExactState=preview;mainStarExpectationCache.clear();
          render();setStatus(`Applied s${sign===1?'+':'−'}=(I${sign===1?'+':'−'}O+O²${sign===1?'+':'−'}O³)/4 on the ${t.orientation} three-star triangle (A${t.starIds.join(', A')}); p=${p.toPrecision(6)}.`);
          return true;
        }catch(error){setStatus(`Semion projector was not applied: ${error.message}`);return false;}
      }
      const eligible = starData.filter(star => polygonContains(x,y,star.inner_qubits));
      if (!eligible.length) {
        setStatus("Click inside a complete star hexagon, or its marked center, to project that star.");
        return false;
      }
      eligible.sort((a,b) =>
        Math.hypot(a.center[0]-x,a.center[1]-y) - Math.hypot(b.center[0]-x,b.center[1]-y));
      const star = eligible[0];
      const sign = currentMode === "P_PLUS" ? 1 : -1;
      const projected = {type:"P",qubits:[],starId:star.id,sign,source:"manual"};
      try {
        // Preview the COMPLETE circuit with the proposed measurement before
        // adding anything to the state or Undo history.
        const preview = mainExactStateFor([...operationLog, projected]);
        const p = preview.projectionLog.at(-1)?.p ?? 0;
        if (preview.dead || !(p > 1e-12)) {
          setStatus(`Impossible outcome: A${star.id} = ${sign===1?"+1":"−1"} has zero postselection probability. No projector was applied.`);
          return false;
        }
        pushHistory(`postselecting A${star.id} = ${sign===1?"+1":"−1"}`);
        operationLog.push({id:nextOperationId++, ...projected});
        // Populate the cache with the already-evaluated normalized state.
        mainExactKey=mainEventKey(operationLog);
        mainExactState=preview;
        mainStarExpectationCache.clear();
        render();
        setStatus(`Applied P${sign===1?"+":"-"}=(I${sign===1?"+":"−"}A${star.id})/2. Outcome A${star.id}=${sign===1?"+1":"−1"}; conditional probability ${p.toPrecision(6)}; normalized successfully.`);
        return true;
      } catch (error) {
        setStatus(`Projector could not be evaluated: ${error.message}. No operation was added.`);
        return false;
      }
    }

    function updateExpectationButtons() {
      for (const btn of expectationButtons) {
        const on=expectationMode===btn.dataset.expectation;
        btn.classList.toggle("active",on);
        btn.setAttribute("aria-pressed",String(on));
      }
    }

    function updateInspectionShapes(shapes) {
      if (!expectationMode) return;
      const objects=expectationMode==="STAR"?starData:triangleData;
      for(const obj of objects){
        const selected=inspectedObject&&inspectedObject.kind===expectationMode&&inspectedObject.id===obj.id;
        shapes.push({type:"path",path:polygonPath(expectationMode==="STAR"?obj.inner_qubits:obj.qubits),
          xref:"x",yref:"y",layer:"above",
          fillcolor: selected?"rgba(37,99,235,0.17)":"rgba(14,165,233,0.025)",
          line:{color:selected?"#1d4ed8":"rgba(14,116,144,0.45)",width:selected?3:1.25,dash:selected?"solid":"dot"}});
      }
    }

    function triangleExpectation(triangle) {
      if(hasMainProjectors()){
        // All individual non-X gates and star projectors commute with B_t.
        // A spectral loop projector commutes with B_t precisely when its loop
        // flips an even number of B_t's three physical qubits. In that case
        // B_t remains a definite eigenvalue and no costly contraction is needed.
        const onTriangle=new Set(triangle.qubits);
        let eigenvalue=1,definite=true;
        for(const ev of operationLog) {
          if(ev.type==='X' && onTriangle.has(ev.qubits[0]))eigenvalue=-eigenvalue;
          else if(ev.type==='SP') {
            const loop=semionLoopAt(validateSemionTriangle(ev.spTriangleId,ev.starIds));
            let parity=0;
            for(const g of loop)if(g.type==='X' && onTriangle.has(g.qubits[0]))parity^=1;
            if(parity){definite=false;break;}
          }
        }
        if(definite)return eigenvalue;
        const engine=getMainExactEngine(),state=mainExactStateFor();
        if(state.dead)return NaN;
        const acted=engine.copy(state);
        for(const q of triangle.qubits){
          if(acted.composite)for(const part of acted.parts)engine.gate(part,{type:'Z',qubits:[q]});
          else engine.gate(acted,{type:'Z',qubits:[q]});
        }
        const z=engine.overlap(acted,state);
        return Math.abs(z.re)<1e-11?0:z.re/engine.normSquared(state);
      }
      const triangleSet = new Set(triangle.qubits);
      let sign = 1;

      // Z and CZ commute with Bt.  Each active X on one of the triangle's
      // three qubits anticommutes with Bt and flips its eigenvalue.
      for (const event of operationLog) {
        if (event.type !== "X" || event.qubits.length !== 1) {
          continue;
        }

        if (triangleSet.has(event.qubits[0])) {
          sign *= -1;
        }
      }

      return sign;
    }

    let starTouchSignature=null,starTouchedSites=null;
    function starUntouchedByGates(star) {
      const signature=mainEventKey(operationLog);
      if(starTouchSignature!==signature) {
        const touched=new Set();
        for(const ev of operationLog) {
          // All complete A_s commute, so an A_s projector cannot alter a
          // different star already fixed at +1 by the reference state.
          if(ev.type==='P')continue;
          const gates=ev.type==='SP'?semionLoopAt(validateSemionTriangle(ev.spTriangleId,ev.starIds)):[ev];
          for(const g of gates)for(const q of (g.qubits||[]))touched.add(q);
        }
        starTouchSignature=signature;starTouchedSites=touched;
      }
      return [...star.x_qubits,...star.inner_qubits].every(q=>!starTouchedSites.has(q));
    }
    function starExpectation(star, events = operationLog) {
      if (hasMainProjectors(events) || events.some(ev=>ev.type==='A'||ev.type==='B')) {
        const state = events===operationLog?mainExactStateFor():getMainExactEngine().run(events);
        if (state.dead) return NaN;
        if (events!==operationLog) return getMainExactEngine().starExpectation(state,star.id);
        if (!mainStarExpectationCache.has(star.id)) {
          // If every unitary gate and every spectral projector acts on
          // disjoint physical qubits, this complete star commutes with the
          // whole circuit and is still exactly +1. This remains true even
          // if remote projectors postselect an entangled state.
          let result=starUntouchedByGates(star)?1:getMainExactEngine().starExpectation(state,star.id);
          if (Math.abs(result-1)<1e-10) result=1;
          if (Math.abs(result+1)<1e-10) result=-1;
          if (Math.abs(result)<1e-10) result=0;
          mainStarExpectationCache.set(star.id,result);
        }
        return mainStarExpectationCache.get(star.id);
      }
      /*
       * Correct 12-body star operator from Fig. 2:
       *
       *   As = [ product of six CZ gates around the INNER hexagon ]
       *        [ product of X on the six OUTWARD tips ].
       *
       * The inner and X-support qubits are disjoint.
       *
       * After conjugating by the user's ordered Clifford circuit U,
       *
       *   U† As U = sign × As × Z(residualMask).
       *
       * Conjugation alone is NOT the final expectation-value test.  Because
       * Bt = +1 in the ground state, a residual Z string that is a product of
       * complete Bt triangle operators is equivalent to +1.  We therefore
       * reduce residualMask modulo the Bt stabilizer span below.
       */

      const inner = star.inner_qubits;
      const xTips = star.x_qubits;

      const innerSet = new Set(inner);
      const xTipSet = new Set(xTips);
      const innerIndex = new Map(
        inner.map((q, index) => [q, index])
      );

      let phasePower = 0;  // i^phasePower, needed for R = exp(+i pi Z/4)
      let zMask = 0n;

      // For U = G_n ... G_2 G_1, evaluate U† As U by conjugating in
      // reverse chronological order through the active operation log.
      for (let opIndex = events.length - 1; opIndex >= 0; opIndex--) {
        const event = events[opIndex];

        // --------------------------------------------------------------
        // User Z_q
        //
        // Z anticommutes only with an X factor of As.  Therefore a Z on
        // one of the six outward tips flips this star's sign.
        // --------------------------------------------------------------
        if (event.type === "Z" && event.qubits.length === 1) {
          const q = event.qubits[0];

          if (xTipSet.has(q)) {
            phasePower += 2;
          }

          continue;
        }

        // --------------------------------------------------------------
        // User X_q
        //
        // If q lies on the INNER CZ ring:
        //
        //   X_q CZ_(p,q) CZ_(q,r) X_q
        //       = CZ_(p,q) CZ_(q,r) Z_p Z_r.
        //
        // Hence X on an inner-hexagon vertex adds Z on its two neighbours
        // around that hexagon.
        //
        // X also flips the sign of any already-existing residual Z_q.
        // --------------------------------------------------------------
        if (event.type === "X" && event.qubits.length === 1) {
          const q = event.qubits[0];

          if ((zMask & qubitBit(q)) !== 0n) {
            phasePower += 2;
          }

          if (innerSet.has(q)) {
            const idx = innerIndex.get(q);
            const previous = inner[
              (idx + inner.length - 1) % inner.length
            ];
            const next = inner[
              (idx + 1) % inner.length
            ];

            zMask ^= qubitBit(previous);
            zMask ^= qubitBit(next);
          }

          continue;
        }

        // --------------------------------------------------------------
        // User CZ_(a,b)
        //
        // CZ commutes with the inner CZ ring.  It only decorates the
        // OUTWARD X support:
        //
        //   CZ_ab X_a CZ_ab = X_a Z_b.
        //
        // If both a and b are X-support tips, both Z factors appear and
        // there is the usual minus sign when put into X...Z normal order.
        // --------------------------------------------------------------
        if ((event.type === "R" || event.type === "Rdag") && event.qubits.length === 1) {
          const q = event.qubits[0];
          if (xTipSet.has(q)) {
            // R† X R = i X Z; R X R† = -i X Z.
            // Both commute with every diagonal Z/CZ.
            phasePower += event.type === "Rdag" ? -1 : 1;
            zMask ^= qubitBit(q);
          }
          continue;
        }
        if (event.type === "CZ" && event.qubits.length === 2) {
          const a = event.qubits[0];
          const b = event.qubits[1];

          const aHasX = xTipSet.has(a);
          const bHasX = xTipSet.has(b);

          if (aHasX && bHasX) {
            phasePower += 2;
          }

          if (aHasX) {
            zMask ^= qubitBit(b);
          }

          if (bHasX) {
            zMask ^= qubitBit(a);
          }
        }
      }

      /*
       * Since As |psi0> = |psi0>,
       *
       *   <psi0| U† As U |psi0>
       *     = sign × <psi0| Z(residualMask) |psi0>.
       *
       * For our open-boundary implementation we keep only complete Bt
       * triangles.  If residualMask is a GF(2) sum/product of those Bt
       * operators, its expectation is +1.  Otherwise the corresponding
       * diagonal Z string is outside the retained local Bt stabilizer group
       * and its expectation is taken to be 0.
       */
      if (!isTriangleStabilizerMask(zMask)) {
        return 0;
      }

      const p=((phasePower % 4)+4)%4;
      // All physical star expectations are real; an imaginary result here
      // indicates an inconsistent stabilizer/boundary reduction.
      return p===0?1:(p===2?-1:0);
    }

    function violatedStars() {
      return starData
        .map(star => ({
          star: star,
          expectation: starExpectation(star),
        }))
        .filter(item => !Number.isFinite(item.expectation) || Math.abs(item.expectation-1)>1e-9);
    }

    function violatedTriangles() {
      return triangleData
        .map(triangle => ({
          triangle: triangle,
          expectation: triangleExpectation(triangle),
        }))
        .filter(item => item.expectation !== 1);
    }

    function polygonPath(qubits) {
      const points = qubits.map(siteId => siteById.get(siteId));

      if (points.some(point => !point)) {
        return "";
      }

      const first = points[0];
      let path = `M ${first.x},${first.y}`;

      for (let i = 1; i < points.length; i++) {
        path += ` L ${points[i].x},${points[i].y}`;
      }

      path += " Z";
      return path;
    }

    function buildViolationShapes() {
      const shapes = [];

      // Selection outlines only: clicking one of these hexagons triggers
      // the active +/- projector. Previous projections remain visible.
      if (isStarProjectorMode()||currentMode==='A') {
        for (const star of starData) {
          shapes.push({type:"path",path:polygonPath(star.inner_qubits),
            xref:"x",yref:"y",layer:"above",
            fillcolor:"rgba(37,99,235,0.018)",
            line:{color:"rgba(37,99,235,0.32)",width:1,dash:"dot"}});
        }
      }
      if (currentMode==='B') for(const t of triangleData)shapes.push({
        type:'path',path:polygonPath(t.qubits),xref:'x',yref:'y',layer:'above',
        fillcolor:'rgba(13,148,136,.015)',line:{color:'rgba(13,148,136,.46)',width:1.2,dash:'dot'}});
      if (isSemionProjectorMode()) for(const t of semionBigTriangles)shapes.push({
        type:'path',path:semionTrianglePath(t),xref:'x',yref:'y',layer:'above',
        fillcolor:'rgba(13,148,136,.014)',line:{color:'rgba(13,148,136,.40)',width:1.4,dash:'dot'}});
      if (operatorVisibility.P) for(const ev of operationLog) if(ev.type==='SP') {
        const t=semionTriangleById.get(ev.spTriangleId);
        if(t)shapes.push({type:'path',path:semionTrianglePath(t),xref:'x',yref:'y',layer:'above',
          fillcolor:'rgba(13,148,136,.06)',line:{color:ev.sign===1?'#0d9488':'#db2777',width:2.4}});
      }
      if (operatorVisibility.P) {
        const last=new Map();
        for (const ev of operationLog) if (ev.type === "P") last.set(ev.starId,ev.sign);
        for (const [id,sign] of last) {
          const st=starById.get(id);
          if(!st)continue;
          const color=sign===1?"#2563eb":"#d97706";
          shapes.push({type:"path",path:polygonPath(st.inner_qubits),
            xref:"x",yref:"y",layer:"above",
            fillcolor:sign===1?"rgba(37,99,235,0.075)":"rgba(217,119,6,0.09)",
            line:{color,width:3,dash:"solid"}});
        }
      }

      if (violationVisibility.STAR) {
        for (const item of violatedStars()) {
          const path = polygonPath(item.star.inner_qubits);

          if (!path) {
            continue;
          }

          shapes.push({
            type: "path",
            path: path,
            xref: "x",
            yref: "y",
            layer: "below",
            fillcolor: "rgba(239, 68, 68, 0.11)",
            line: {
              color: "rgba(239, 68, 68, 0.30)",
              width: 2,
            },
          });
        }
      }

      if (violationVisibility.TRIANGLE) {
        for (const item of violatedTriangles()) {
          const path = polygonPath(item.triangle.qubits);

          if (!path) {
            continue;
          }

          shapes.push({
            type: "path",
            path: path,
            xref: "x",
            yref: "y",
            layer: "above",
            fillcolor: "rgba(0, 0, 0, 0)",
            line: {
              color: "rgba(220, 38, 38, 0.72)",
              width: 2,
              dash: "dot",
            },
          });
        }
      }

      updateInspectionShapes(shapes);
      return shapes;
    }

    function updateViolationButtons() {
      for (const btn of violationButtons) {
        const key = btn.dataset.violation;
        const isVisible = violationVisibility[key];

        if (isVisible) {
          btn.classList.add("active");
          btn.setAttribute("aria-pressed", "true");
        } else {
          btn.classList.remove("active");
          btn.setAttribute("aria-pressed", "false");
        }
      }
    }

    function setZoomMode(enabled) {
      zoomMode = enabled;

      if (zoomMode) {
        zoomBtn.classList.add("active");

        Plotly.relayout(plotDiv, {
          dragmode: "zoom"
        });

        setStatus(
          "Zoom mode: click and drag the lattice over area to zoom into."
        );
      } else {
        zoomBtn.classList.remove("active");

        Plotly.relayout(plotDiv, {
          dragmode: "pan"
        });
      }
    }

    function quadraticBezierPoints(x0, y0, x1, y1, cx, cy, n = 32) {
      const xs = [];
      const ys = [];

      for (let k = 0; k < n; k++) {
        const t = k / (n - 1);
        const omt = 1 - t;

        const x =
          omt * omt * x0 +
          2 * omt * t * cx +
          t * t * x1;

        const y =
          omt * omt * y0 +
          2 * omt * t * cy +
          t * t * y1;

        xs.push(x);
        ys.push(y);
      }

      return { xs, ys };
    }

    function buildCZGeometry(pairs = czPairs) {
      const lineX = [];
      const lineY = [];
      const labelX = [];
      const labelY = [];
      const labelText = [];

      // Display repeated CZ pairs once with a multiplicity label. Their
      // distinct chronological entries remain untouched in operationLog.
      const pairCounts = new Map();
      for (const [a, b] of pairs) {
        const key = pairKey(a, b);
        const existing = pairCounts.get(key);
        if (existing) existing.count++;
        else pairCounts.set(key, {a, b, count:1});
      }
      for (const {a, b, count} of pairCounts.values()) {
        const label = count === 1 ? "CZ" : `CZ×${count}`;
        const sa = siteById.get(a);
        const sb = siteById.get(b);

        if (!sa || !sb) continue;

        const x0 = sa.x;
        const y0 = sa.y;
        const x1 = sb.x;
        const y1 = sb.y;

        if (isNearestNeighbor(a, b)) {
          lineX.push(x0, x1, null);
          lineY.push(y0, y1, null);

          const midX = 0.5 * (x0 + x1);
          const midY = 0.5 * (y0 + y1);

          labelX.push(midX);
          labelY.push(midY + 0.18);
          labelText.push(label);
        } else {
          const midX = 0.5 * (x0 + x1);
          const midY = 0.5 * (y0 + y1);
          const dist = Math.hypot(x1 - x0, y1 - y0);

          // "curve up" in +y direction
          const lift = Math.max(0.75, 0.20 * dist);
          const controlX = midX;
          const controlY = midY + lift;

          const curve = quadraticBezierPoints(
            x0, y0,
            x1, y1,
            controlX, controlY,
            36
          );

          lineX.push(...curve.xs, null);
          lineY.push(...curve.ys, null);

          // place label at the top of the arc
          let apexIndex = 0;
          for (let i = 1; i < curve.ys.length; i++) {
            if (curve.ys[i] > curve.ys[apexIndex]) {
              apexIndex = i;
            }
          }

          labelX.push(curve.xs[apexIndex]);
          labelY.push(curve.ys[apexIndex] + 0.18);
          labelText.push(label);
        }
      }

      return { lineX, lineY, labelX, labelY, labelText };
    }

    function buildOpLabels() {
      const xs = [],ys = [],texts = [],customdata = [];
      const bySite = new Map();
      for (const ev of operationLog) {
        if (!["X","Z","R","Rdag"].includes(ev.type) || ev.qubits.length!==1) continue;
        const id=ev.qubits[0];
        if (!bySite.has(id)) bySite.set(id,[]);
        bySite.get(id).push(ev.type);
      }
      for (const [siteId,gates] of bySite) {
        const site=siteById.get(siteId);if(!site)continue;
        const visible=gates.filter(type=>operatorVisibility[type==="Rdag"?"R":type]);
        if(!visible.length)continue;
        xs.push(site.x+0.18);ys.push(site.y+0.25);
        texts.push([...visible].reverse().map(type=>type==="Rdag"?"R†":type).join(""));
        customdata.push(siteId);
      }
      return {xs,ys,texts,customdata};
    }

    function render() {
      const xs = siteData.map(s => s.x);
      const ys = siteData.map(s => s.y);

      const minX = Math.min(...xs) - 1.2;
      const maxX = Math.max(...xs) + 1.2;
      const minY = Math.min(...ys) - 1.2;
      const maxY = Math.max(...ys) + 1.2;

      const cz = buildCZGeometry();
      const opLabels = buildOpLabels();
      const nextAnyonQubits = availableAnyonQubits();
      updateAnyonSummary();
      const nextAnyonSet = new Set(nextAnyonQubits);
      const usedAnyonSet = new Set(isSGuide() ? [...sGuidedX,...sBasePath] : anyonQubits);

      const edgeTrace = {
        type: "scatter",
        mode: "lines",
        x: baseEdgeX,
        y: baseEdgeY,
        line: {
          color: "rgba(100, 116, 139, 0.65)",
          width: 1.6,
        },
        hoverinfo: "skip",
        showlegend: false,
      };

      const czLineTrace = {
        type: "scatter",
        mode: "lines",
        x: cz.lineX,
        y: cz.lineY,
        line: {
          color: "#7c3aed",
          width: 3.0,
        },
        hoverinfo: "skip",
        showlegend: false,
        visible: operatorVisibility.CZ,
      };

      const czLabelTrace = {
        type: "scatter",
        mode: "text",
        x: cz.labelX,
        y: cz.labelY,
        text: cz.labelText,
        textfont: {
          size: 14,
          color: "#6d28d9",
          family: "Arial, sans-serif",
        },
        hoverinfo: "skip",
        showlegend: false,
        visible: operatorVisibility.CZ,
      };

      const nodeTrace = {
        name: "qubit-nodes",
        type: "scatter",
        mode: "markers",
        x: siteData.map(s => s.x),
        y: siteData.map(s => s.y),
        customdata: siteData.map(s => s.id),
        marker: {
          size: 14,
          color: siteData.map(s => s.color),
          opacity: siteData.map(s => (
            !anyonKind || nextAnyonSet.has(s.id) || usedAnyonSet.has(s.id) ? 1 : 0.3
          )),
          line: {
            width: 1.1,
            color: "#111827",
          },
        },
        hovertemplate: "<b>Qubit %{customdata}</b><extra></extra>",
        showlegend: false,
      };

      const opLabelTrace = {
          name: "operator-labels",
          type: "scatter",
          mode: "text",

          x: opLabels.xs,
          y: opLabels.ys,

          text: opLabels.texts,
          customdata: opLabels.customdata,

          textposition: "middle center",

          textfont: {
            size: 16,
            color: "#111827",
            family: "Arial, sans-serif",
          },

          hoverinfo: "skip",
          showlegend: false,
    };

      const pendingTrace = pendingCZ === null ? null : {
        name: "pending-cz",
        type: "scatter",
        mode: "markers",
        x: [siteById.get(pendingCZ).x],
        y: [siteById.get(pendingCZ).y],
        customdata: [pendingCZ],
        marker: {
          size: 24,
          color: "rgba(0,0,0,0)",
          line: {
            width: 3,
            color: "#7c3aed",
          },
        },
        hovertemplate: "<b>Qubit %{customdata}</b><extra></extra>",
        showlegend: false,
      };

      // Completed guided Z/X string qubits are outlined teal. Valid next
      // qubits receive gold halos; non-options are dimmed.
      const anyonPathTrace = !anyonKind || anyonQubits.length === 0 ? null : {
        name: "anyon-path",
        type: "scatter",
        mode: "markers",
        x: [...usedAnyonSet].map(id => siteById.get(id).x),
        y: [...usedAnyonSet].map(id => siteById.get(id).y),
        customdata: [...usedAnyonSet],
        marker: {
          size: 25,
          color: "rgba(13,148,136,0.10)",
          line: { color: "#0f766e", width: 3 },
        },
        hovertemplate: `<b>Qubit %{customdata}</b><br>${currentAnyonGate()}-string (already selected)<extra></extra>`,
        showlegend: false,
      };

      const anyonNextTrace = !anyonKind ? null : {
        name: "anyon-next",
        type: "scatter",
        mode: "markers",
        x: nextAnyonQubits.map(id => siteById.get(id).x),
        y: nextAnyonQubits.map(id => siteById.get(id).y),
        customdata: [...nextAnyonQubits],
        marker: {
          size: 27,
          color: "rgba(251,191,36,0.18)",
          line: { color: "#d97706", width: 3 },
        },
        hovertemplate: `<b>Qubit %{customdata}</b><br>Available next ${anyonName()} step<extra></extra>`,
        showlegend: false,
      };

      const traces = [
        edgeTrace,
        czLineTrace,
        czLabelTrace,
        nodeTrace,
        opLabelTrace,
      ];

      if (pendingTrace !== null) {
        traces.push(pendingTrace);
      }
      if (anyonPathTrace !== null) {
        traces.push(anyonPathTrace);
      }
      if (anyonNextTrace !== null) {
        traces.push(anyonNextTrace);
      }
      if (expectationMode) {
        const objects=expectationMode==="STAR"?starData:triangleData;
        traces.push({
          name:"inspect-centers", type:"scatter", mode:"markers", showlegend:false,
          x:objects.map(obj=>obj.center[0]), y:objects.map(obj=>obj.center[1]),
          customdata:objects.map(obj=>obj.id),
          marker:{size:12,color:"rgba(14,116,144,0.32)",line:{color:"#0e7490",width:1}},
          hovertemplate:`<b>Click ${expectationMode==="STAR"?"star A":"triangle B"}%{customdata} to calculate expectation</b><extra></extra>`,
        });
      }

      traces.push(...buildMPairGuideTraces());

      if (isStarProjectorMode()) {
        traces.push({name:"projection-centers",type:"scatter",mode:"markers",
          x:starData.map(s=>s.center[0]),y:starData.map(s=>s.center[1]),
          customdata:starData.map(s=>s.id),
          marker:{size:13,symbol:"diamond",color:"rgba(37,99,235,0.4)",
            line:{width:1,color:"#1d4ed8"}},
          hovertemplate:"<b>Project complete star A%{customdata}</b><extra></extra>",
          showlegend:false});
      }
      if (isHamiltonianMode()) {
        const isStar=currentMode==='A', objects=isStar?starData:triangleData;
        const point=obj=>isStar?obj.center:operatorTriangleTarget(obj);
        traces.push({name:isStar?'hamiltonian-star-targets':'hamiltonian-triangle-targets',type:'scatter',mode:'markers',
          x:objects.map(obj=>point(obj)[0]),y:objects.map(obj=>point(obj)[1]),
          customdata:objects.map(obj=>obj.id),marker:{size:12,symbol:isStar?'diamond':'triangle-up',
            color:'rgba(13,148,136,.54)',line:{width:1,color:'#0f766e'}},
          hovertemplate:(isStar?'Apply Aₛ on star A':'Apply Bₜ on triangle B')+'%{customdata}<extra></extra>',
          showlegend:false});
      }
      if (isSemionProjectorMode())traces.push({name:'semion-projection-centers',type:'scatter',mode:'markers',
        x:semionBigTriangles.map(t=>t.center[0]),y:semionBigTriangles.map(t=>t.center[1]),
        customdata:semionBigTriangles.map(t=>t.id),marker:{size:12,symbol:'triangle-up',color:'rgba(13,148,136,.45)'},
        hovertemplate:'Three-star %{customdata}: click inside to postselect s±<extra></extra>',showlegend:false});
      if (operatorVisibility.P) {
        const latest = new Map();
        for (const ev of operationLog) if (ev.type === "P") latest.set(ev.starId,ev.sign);
        const used=[...latest].map(([id,sign])=>({star:starById.get(id),sign})).filter(x=>x.star);
        const erasingProjectors = currentMode === "ERASE";
        const spectral=operationLog.filter(ev=>ev.type==='SP').map(ev=>({t:semionTriangleById.get(ev.spTriangleId),sign:ev.sign})).filter(x=>x.t);
        if(spectral.length)traces.push({name:'applied-semion-projectors',type:'scatter',
          mode:erasingProjectors?'markers+text':'text',
          x:spectral.map(x=>x.t.center[0]),y:spectral.map(x=>x.t.center[1]),
          customdata:spectral.map(x=>x.t.id),
          marker:{size:30,color:'rgba(13,148,136,.09)',line:{width:1,color:'#0f766e'}},
          text:spectral.map(x=>'s'+(x.sign===1?'+':'−')),textfont:{size:17,color:'#0f766e'},
          textposition:'middle center',showlegend:false,
          hoverinfo:erasingProjectors?'all':'skip',
          hovertemplate:erasingProjectors?'Erase semion projectors on triangle △%{customdata}<extra></extra>':undefined});
        if (used.length) traces.push({name:"applied-projectors",type:"scatter",
          mode:erasingProjectors?"markers+text":"text",
          x:used.map(x=>x.star.center[0]),y:used.map(x=>x.star.center[1]),
          customdata:used.map(x=>x.star.id),
          marker:{size:26,color:"rgba(37,99,235,0.12)",
            line:{width:1,color:"#2563eb"}},
          text:used.map(x=>x.sign===1?"P+":"P-"),
          textfont:{size:14,color:"#0f172a",family:"Arial, sans-serif"},
          textposition:"middle center",hoverinfo:erasingProjectors?"all":"skip",
          hovertemplate:erasingProjectors
            ?"<b>Erase all projectors on star A%{customdata}</b><extra></extra>"
            :undefined,
          showlegend:false});
      }

      // Show acting Aₛ/Bₜ operators as distinct labels, separate from violation overlays.
      // The exact chronological multiplicities remain in operationLog and Display Op.
      for(const type of ['A','B']) {
        const found=new Map();
        for(const ev of operationLog)if(ev.type===type){
          const id=type==='A'?ev.starId:ev.triangleId;
          found.set(id,(found.get(id)||0)+1);
        }
        const hits=[...found].map(([id,count])=>({id,count,obj:(type==='A'?starById:triangleById).get(id)})).filter(x=>x.obj);
        if(!hits.length)continue;
        const point=h=>type==='A'?h.obj.center:operatorTriangleTarget(h.obj);
        const erase=currentMode==='ERASE';
        traces.push({name:type==='A'?'applied-hamiltonian-stars':'applied-hamiltonian-triangles',
          type:'scatter',mode:erase?'markers+text':'text',
          x:hits.map(h=>point(h)[0]),y:hits.map(h=>point(h)[1]),
          customdata:hits.map(h=>h.id),marker:{size:28,color:'rgba(13,148,136,.11)',line:{width:1,color:'#0f766e'}},
          text:hits.map(h=>(type==='A'?'Aₛ':'Bₜ')+(h.count>1?'×'+h.count:'')),
          textfont:{size:15,color:'#0f766e'},textposition:'middle center',
          hoverinfo:erase?'all':'skip',hovertemplate:erase?'Erase '+type+' on '+(type==='A'?'star':'triangle')+' %{customdata}<extra></extra>':undefined,
          showlegend:false});
      }

      const layout = {
          // Keep the user's current zoom/pan whenever Plotly.react()
          // is called after X, Z, CZ, Erase, Undo, etc.
          uirevision: "keep-kagome-view",

          // Set click-and-drag to pan by default
          dragmode: zoomMode ? "zoom" : "pan",

          paper_bgcolor: "white",
          plot_bgcolor: "white",

          // Star glows and dotted Bt triangles are display overlays only.
          shapes: buildViolationShapes(),

          margin: {
            l: 10,
            r: 10,
            t: 10,
            b: 10
          },

          xaxis: {
            visible: false,
            range: [minX, maxX],
            scaleanchor: "y",
            scaleratio: 1,
            fixedrange: false,
          },

          yaxis: {
            visible: false,
            range: [minY, maxY],
            fixedrange: false,
          },
        };

      const config = {
        responsive: true,
        displayModeBar: false,
        scrollZoom: true,
      };

      Plotly.react(plotDiv, traces, layout, config);
      updateTrackedTable();
      updateExpectationPanel();
      updateProjectorPanel();
      updatePlaygroundOperatorEquation();
    }

    function describeConnectedCZs(siteId, pairs) {
      if (pairs.length === 0) return "";

      const parts = pairs.map(([a, b]) => {
        const u = Math.min(a, b);
        const v = Math.max(a, b);
        return `CZ between qubits ${u} and ${v}`;
      });

      if (parts.length === 1) {
        return parts[0];
      }

      return parts.join(", ");
    }

    // Manual gate clicks always APPEND a gate to the chronological circuit.
    // A previous same-site X cannot be toggled off: X(q), CZ(q,r), X(q)
    // is generally not equal to CZ(q,r). Repeated Z and R gates are also
    // retained, so all saved states and expectations use the actual order.
    // Undo removes the most recent edit; Erase removes gates at a site.
    function handleLocalOp(siteId, newOp) {
      pushHistory(`applying ${newOp} to qubit ${siteId}`);
      recordOperation(newOp, [siteId]);
      localOps.set(siteId, newOp); // latest visible local gate, not the circuit
      render();
      setStatus(`Applied ${newOp} to qubit ${siteId}.`);
    }

    function handleR(siteId, dagger=false) {
      const type=dagger?"Rdag":"R", label=dagger?"R†":"R";
      pushHistory(`applying ${label} on qubit ${siteId}`);
      recordOperation(type, [siteId]);
      render();
      setStatus(`Applied ${label} to qubit ${siteId}. ${label} = exp(${dagger?"−":"+"}iπZ/4).`);
    }

    function handleCZ(siteId) {
      if (pendingCZ === null) {
        pushHistory(`selecting qubit ${siteId} as the first CZ qubit`);
        pendingCZ = siteId;
        render();
        setStatus(`CZ: first qubit ${siteId} selected.`);
        return;
      }

      if (pendingCZ === siteId) {
        pushHistory(`cancelling pending CZ selection on qubit ${siteId}`);
        pendingCZ = null;
        render();
        setStatus(`Cancelled pending CZ selection on qubit ${siteId}.`);
        return;
      }

      const a = Math.min(pendingCZ, siteId);
      const b = Math.max(pendingCZ, siteId);

      // A second CZ is another gate, even if the same pair was used earlier.
      // In particular CZ(a,b), X(a), CZ(a,b) must keep both CZ operations.
      pushHistory(`applying CZ to qubits ${a} and ${b}`);
      czPairs.push([a, b]);
      recordOperation("CZ", [a, b]);
      pendingCZ = null;
      render();
      setStatus(`Applied CZ to qubits ${a} and ${b}.`);
    }

    function handleEraseHamiltonian(type,id) {
      if(!['A','B'].includes(type))return;
      const count=operationLog.filter(ev=>ev.type===type&&(type==='A'?ev.starId===id:ev.triangleId===id)).length;
      if(!count)return;
      pushHistory(`erasing ${count} ${type==='A'?'Aₛ':'Bₜ'} operator${count===1?'':'s'} on ${id}`);
      operationLog=operationLog.filter(ev=>!(ev.type===type&&(type==='A'?ev.starId===id:ev.triangleId===id)));
      mainExactKey=null;mainExactState=null;mainStarExpectationCache.clear();
      render();setStatus(`Erased ${count} ${type==='A'?'Aₛ':'Bₜ'} operator${count===1?'':'s'} on ${type==='A'?'star':'triangle'} ${id}.`);
    }

    function handleEraseProjector(starId) {
      if (!starById.has(starId)) return;
      const count = operationLog.filter(ev => ev.type === "P" && ev.starId === starId).length;
      if (!count) {
        setStatus(`Star A${starId} has no projectors to erase.`);
        return;
      }

      pushHistory(`erasing ${count} projector${count===1?"":"s"} on A${starId}`);

      // Like qubit Erase, remove every operation of this kind at the target.
      // P events have qubits:[], so they must be selected by starId.
      operationLog = operationLog
        .filter(ev => !(ev.type === "P" && ev.starId === starId))
        // A former p=1 shortcut may be invalid after an earlier P is removed.
        .map(ev => ev.type === "P" && ev.autoTrivial === true
          ? {...ev, autoTrivial:false} : ev);

      if (anyonKind) {
        clearAnyonGuidance();
        currentMode = "ERASE";
        updateActiveModeButtons();
      }
      mainExactKey = null;
      mainExactState = null;
      mainStarExpectationCache.clear();
      render();
      setStatus(`Erased ${count} projector${count===1?"":"s"} on A${starId}.`);
    }

    function handleEraseSemionProjector(triangleId) {
      const count=operationLog.filter(ev=>ev.type==='SP' && ev.spTriangleId===triangleId).length;
      if(!count)return;
      pushHistory('erasing s projectors on three-star triangle '+triangleId);
      operationLog=operationLog.filter(ev=>!(ev.type==='SP' && ev.spTriangleId===triangleId));
      mainExactKey=null;mainExactState=null;mainStarExpectationCache.clear();
      render();
      setStatus(`Erased ${count} s-projector${count===1?'':'s'} on three-star triangle ${triangleId}.`);
    }
    function handleErase(siteId) {
      const existingOp = localOps.get(siteId) || null;
      const hasR = operationLog.some(ev=>(ev.type==="R"||ev.type==="Rdag") && ev.qubits.length===1 && ev.qubits[0]===siteId);
      const connectedPairs = czPairs.filter(([a, b]) => a === siteId || b === siteId);
      const wasPending = pendingCZ === siteId;

      if (!existingOp && !hasR && connectedPairs.length === 0 && !wasPending) {
        setStatus(`Qubit ${siteId} has no operations to erase.`);
        return;
      }

      const descriptionParts = [];

      if (existingOp) {
        descriptionParts.push(`${existingOp} on qubit ${siteId}`);
      }

      if (hasR) descriptionParts.push(`R/R† on qubit ${siteId}`);
      if (connectedPairs.length > 0) {
        descriptionParts.push(describeConnectedCZs(siteId, connectedPairs));
      }

      if (wasPending) {
        descriptionParts.push(`pending CZ selection on qubit ${siteId}`);
      }

      pushHistory(`erasing ${descriptionParts.join(" and ")}`);

      if (existingOp) {
        localOps.delete(siteId);
      }

      if (connectedPairs.length > 0) {
        const keysToRemove = new Set(connectedPairs.map(([a, b]) => pairKey(a, b)));
        czPairs = czPairs.filter(([a, b]) => !keysToRemove.has(pairKey(a, b)));
      }

      if (wasPending) {
        pendingCZ = null;
      }

      // Erase invalidates any actively guided path; the old m-specific
      // block must not be rebuilt after some of its gates have been erased.
      if (anyonKind) {
        clearAnyonGuidance();
        currentMode = "ERASE";
        updateActiveModeButtons();
      }

      // Erasing a qubit removes every tracked operation involving it.
      // For CZ this removes the same two-qubit gate from both endpoints' rows.
      operationLog = operationLog.filter(event => !event.qubits.includes(siteId));

      render();
      setStatus(`Erased ${descriptionParts.join(" and ")}.`);
    }

    function handleUndo() {
      if (history.length === 0) {
        setStatus("Nothing to undo.");
        return;
      }

      const last = history.pop();
      restoreState(last.state);
      setStatus(`Undone ${last.description}.`);
    }

    function handleClear() {
      // Clear affects only the editable Playground. Saved records are kept
      // unchanged, and the cleared canvas becomes a fresh, unnamed state.
      const hasOperations = operationLog.length !== 0 || czPairs.length !== 0 ||
        pendingCZ !== null || anyonQubits.length !== 0 || sFinishedRibbons.length !== 0;
      if (!hasOperations) {
        playgroundEditingStateId = null;
        stateNameInput.value = '';
        markPlaygroundBaseline();
        updatePlaygroundStateDropdown(null);
        setStatus("Playground is already clear. Previously saved states remain available.");
        return;
      }

      pushHistory("clearing all operations");

      localOps.clear();
      czPairs = [];
      pendingCZ = null;
      operationLog = [];
      sFinishedRibbons = [];
      sInterfaceStatus = "";
      nextOperationId = 1;
      anyonQubits = [];
      anyonStarPath = [];
      eMultiPaths=Object.fromEntries(eMultiColors.map(c=>[c,{qubits:[],starPath:[]}]));
      mTrianglePath = [];
      mAutoCZ = [];
      mOptionCache = null;
      mGuideId = isSingleMagneticGuide() ? nextMGuideId++ : null;
      mPairEdges=[];mPairOptionCache=null;fZQubits=[];
      mPairGuideId = isPairMagneticGuide() ? nextMPairGuideId++ : null;
      sBasePath=[];sGuidedX=[];sAutoCZ=[];sCandidateCache=null;
      sGuideId = isSGuide() ? nextSGuideId++ : null;

      // Do not keep editing the previously selected saved record. Otherwise
      // Save state could overwrite the original with this blank canvas.
      playgroundEditingStateId = null;
      stateNameInput.value = '';
      markPlaygroundBaseline();
      updatePlaygroundStateDropdown(null);
      render();
      setStatus("Cleared Playground. Previously saved states remain available for editing or export.");
    }

    // ====================================================================
    // Saved-state library and Calculation workspace.
    // All state data stays within this browser component until downloaded.
    // A state JSON preserves the chronological circuit, not just plot labels.
    // ====================================================================
    const savedStateFormat = 'kagome-saved-state';
    const savedCollectionFormat = 'kagome-saved-states';
    const savedStateVersion = 1;
    const latticeDescriptor = {
      sites: siteData.map(s => [s.id,s.x,s.y,s.colorName]),
      starCount: starData.length,
      triangleCount: triangleData.length
    };
    const latticeDescriptorText = JSON.stringify(latticeDescriptor);
    const storageKey = 'kagome-library-v1-' + siteData.length + '-' +
      latticeDescriptorText.length + '-' +
      Array.from(latticeDescriptorText).reduce((h,c) => Math.imul(h ^ c.charCodeAt(0),16777619)>>>0,2166136261).toString(16);

    function deepClone(value) { return JSON.parse(JSON.stringify(value)); }
    function stateSignature(state) { return JSON.stringify(state); }
    function markPlaygroundBaseline() { playgroundBaselineSignature = stateSignature(snapshot()); }
    function playgroundHasUnsavedChanges() { return stateSignature(snapshot()) !== playgroundBaselineSignature; }

    function downloadStateJSON(data, filename) {
      const blob = new Blob([JSON.stringify(data,null,2)], {type:'application/json'});
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a'); a.href=url; a.download=filename;
      document.body.appendChild(a); a.click(); a.remove();
      setTimeout(() => URL.revokeObjectURL(url),500);
    }
    function safeStateFilename(name) {
      return (name.normalize('NFKC').replace(/[^a-zA-Z0-9._-]+/g,'_')
        .replace(/^[_ .]+|[_ .]+$/g,'').slice(0,70) || 'kagome_state');
    }
    function libraryRecordName(record) {return typeof record?.name==='string' ? record.name.trim() : '';}
    function stateNamesInclude(name) {
      return savedStates.some(rec => rec.name.toLocaleLowerCase()===name.toLocaleLowerCase());
    }
    function uniqueImportedName(name) {
      const base = name.slice(0,90); let candidate=base, n=2;
      while(stateNamesInclude(candidate))candidate=`${base} (import ${n++})`;
      return candidate;
    }
    function newSavedId() {return 'state-' + Date.now() + '-' + nextSavedStateId++;}
    function validateSavedRecord(record,outerLattice) {
      if(!record || typeof record!=='object' || Array.isArray(record))throw Error('Invalid state record.');
      if(JSON.stringify(outerLattice)!==latticeDescriptorText)
        throw Error('This state belongs to a different Kagome lattice size, site numbering or geometry. Match the Playground lattice before importing.');
      const name=libraryRecordName(record);
      if(!name || name.length>100)throw Error('Every state must have a name (maximum 100 characters).');
      const state=record.state;
      if(!state || !Array.isArray(state.operationLog) || state.operationLog.length>60000)
        throw Error('Invalid or oversized operation list in saved state.');
      const validGates=new Set(['X','Z','R','Rdag','CZ','P','SP','A','B']);
      for(const ev of state.operationLog) {
        if(!ev || !validGates.has(ev.type) || !Array.isArray(ev.qubits))throw Error(`Invalid gate in state ${name}.`);
        const arity=ev.type==='CZ'?2:(['P','SP','A','B'].includes(ev.type)?0:1);
        if(ev.qubits.length!==arity || ev.qubits.some(q=>!Number.isInteger(q)||!siteById.has(q)))
          throw Error(`Invalid physical qubits in state ${name}.`);
        if(ev.type==='CZ' && ev.qubits[0]===ev.qubits[1])throw Error('CZ cannot connect a qubit to itself.');
        if(ev.type==='P' && (!starById.has(ev.starId) || ![1,-1].includes(ev.sign)))
          throw Error(`Invalid star postselection in state ${name}.`);
        if(ev.type==='A' && !starById.has(ev.starId))throw Error(`Invalid Aₛ star in state ${name}.`);
        if(ev.type==='B' && !triangleById.has(ev.triangleId))throw Error(`Invalid Bₜ triangle in state ${name}.`);
        if (ev.type==='SP') {
          validateSemionTriangle(ev.spTriangleId,ev.starIds);
          if(![1,-1].includes(ev.sign))throw Error('Invalid semion-projector sign.');
        }
      }
      return {id:record.id||newSavedId(),name,savedAt:typeof record.savedAt==='string'?record.savedAt:new Date().toISOString(),
        state:deepClone(state)};
    }
    // Session-only state library. JSON Export is the only durable backup.
    // Never write user states to browser localStorage or sessionStorage.
    function persistSavedLibrary() {
      // Intentionally no-op: savedStates lives only in this page's memory.
    }
    function restoreSavedLibrary() {
      // Remove any state library persisted by a previous version of the app.
      try { window.localStorage?.removeItem(storageKey); } catch (_) {}
      savedStates = [];
      savedOperators = [];
    }
    function updatePlaygroundStateDropdown(preferredId=playgroundEditingStateId) {
      suppressPlaygroundStateChange = true;
      playgroundStateSelect.innerHTML = '';
      const newOption = document.createElement('option');
      newOption.value = '__NEW__';
      newOption.textContent = 'Create a new state…';
      playgroundStateSelect.appendChild(newOption);
      for (const saved of savedStates) {
        const option = document.createElement('option');
        option.value = saved.id;
        option.textContent = saved.name;
        playgroundStateSelect.appendChild(option);
      }
      const chosen = savedStates.some(rec => rec.id === preferredId) ? preferredId : '__NEW__';
      playgroundStateSelect.value = chosen;
      suppressPlaygroundStateChange = false;
    }
    function updateSavedStateDropdown(preferredId=selectedSavedId) {
      calculationSelect.innerHTML='';
      const placeholder=document.createElement('option');
      placeholder.value='';placeholder.textContent=savedStates.length?'Choose a saved state…':'No saved states yet';
      calculationSelect.appendChild(placeholder);
      for(const saved of savedStates) {
        const option=document.createElement('option');option.value=saved.id;option.textContent=saved.name;
        calculationSelect.appendChild(option);
      }
      selectedSavedId=savedStates.some(rec=>rec.id===preferredId)?preferredId:null;
      calculationSelect.value=selectedSavedId||'';
      savedCount.textContent=`${savedStates.length} saved state${savedStates.length===1?'':'s'}`;
      exportStatesBtn.disabled=!(savedStates.length || savedOperators.length);
      document.getElementById('calculation-export-btn').disabled=!(savedStates.length || savedOperators.length);
      updatePlaygroundStateDropdown(playgroundEditingStateId);
      refreshIPStateDropdowns();
      refreshSavedOperators();
      if(activeWorkspaceTab==='calculation')renderSavedCalculation();
    }
    function resetPlaygroundEditingSession() {
      history = [];
      trackedQubits = [];
      updateTrackedTable();
      expectationMode = null;
      inspectedObject = null;
      pendingCZ = null;
    }
    function loadStateIntoPlayground(stateRecord) {
      resetPlaygroundEditingSession();
      restoreState(deepClone(stateRecord.state));
      playgroundEditingStateId = stateRecord.id;
      stateNameInput.value = stateRecord.name;
      markPlaygroundBaseline();
      updatePlaygroundStateDropdown(playgroundEditingStateId);
      setStatus(`Loaded “${stateRecord.name}” into Playground for editing.`);
    }
    function createNewPlaygroundState() {
      if (!blankPlaygroundState) blankPlaygroundState = deepClone(snapshot());
      resetPlaygroundEditingSession();
      restoreState(deepClone(blankPlaygroundState));
      playgroundEditingStateId = null;
      stateNameInput.value = '';
      markPlaygroundBaseline();
      updatePlaygroundStateDropdown(null);
      setStatus('Created a new blank Playground state.');
    }
    function saveBeforePlaygroundSwitchIfNeeded() {
      if (!playgroundHasUnsavedChanges()) return true;
      const switchWithoutSaving = window.confirm('You have unsaved changes in Playground. Click OK to switch without saving, or Cancel to save the current state first.');
      if (switchWithoutSaving) return true;
      return saveNamedState();
    }
    function handlePlaygroundStateSelectionChange() {
      if (suppressPlaygroundStateChange) return;
      const targetId = playgroundStateSelect.value || '__NEW__';
      const currentValue = playgroundEditingStateId || '__NEW__';
      if (targetId === currentValue) return;
      if (!saveBeforePlaygroundSwitchIfNeeded()) {
        updatePlaygroundStateDropdown(playgroundEditingStateId);
        return;
      }
      if (targetId === '__NEW__') {
        createNewPlaygroundState();
        return;
      }
      const record = savedStates.find(rec => rec.id === targetId);
      if (!record) {
        updatePlaygroundStateDropdown(playgroundEditingStateId);
        setStatus('That saved state is no longer available.');
        return;
      }
      loadStateIntoPlayground(record);
    }

    function changeWorkspaceTab(which) {
      activeWorkspaceTab=which;
      const playground=which==='playground';
      playgroundTab.hidden=!playground;
      calculationTab.hidden=playground;
      playgroundTabBtn.classList.toggle('active',playground);
      calculationTabBtn.classList.toggle('active',!playground);
      playgroundTabBtn.setAttribute('aria-selected',String(playground));
      calculationTabBtn.setAttribute('aria-selected',String(!playground));
      if(!playground)requestAnimationFrame(renderSavedCalculation);
      else requestAnimationFrame(()=>Plotly.Plots?.resize?.(plotDiv));
    }
    function formatSavedEvent(ev) {
      const ids=(ev.qubits||[]).map(q=>'q'+q).join(', ');
      if(ev.type==='P')return `P${ev.sign===1?'+':'−'} on star A${ev.starId}${ev.autoSemion?' (automatic s)':''}`;
      if(ev.type==='SP')return `s${ev.sign===1?'+':'−'} on ${validateSemionTriangle(ev.spTriangleId,ev.starIds).orientation} triangle (stars ${ev.starIds.join(',')})`;
      if(ev.type==='A')return `Aₛ on star A${ev.starId}`;
      if(ev.type==='B')return `Bₜ on triangle B${ev.triangleId}`;
      if(ev.type==='CZ')return `CZ(${ids})`;
      return `${ev.type==='Rdag'?'R†':ev.type}(${ids})${ev.autoInterfaceCorrection?' (interface correction)':''}`;
    }
    // ====================================================================
    // Calculation operator designer: a symbolic expression ONLY.
    // All NEW drafts are entered in mathematical left-to-right order.
    // Legacy chronological saved products are reversed once when imported,
    // preserving their original operator, including noncommuting factors.
    // No commuting, cancellation, postselection or normalization occurs here.
    // ====================================================================
    function newOperatorId() { return 'operator-' + Date.now() + '-' + nextSavedOperatorId++; }
    function operatorDraftSignature() {
      return JSON.stringify({name:operatorNameInput.value.trim(),operators:operatorDraft});
    }
    function operatorDraftIsDirty() { return operatorDraftSignature() !== operatorDraftBaseline; }
    function operatorCanvasReady() {
      return activeWorkspaceTab === 'calculation' && savedStates.some(rec => rec.id === selectedSavedId);
    }
    function validateDesignedOperator(ev) {
      if (!ev || typeof ev !== 'object' || Array.isArray(ev)) throw Error('Invalid proposed operator.');
      const kind=ev.type, qubits=ev.qubits;
      if (!['X','Y','Z','R','Rdag','CZ','P','SP','A','B','I','PLUS','MINUS','SCALAR','DIVIDE','LPAREN','RPAREN','REF'].includes(kind) || !Array.isArray(qubits))
        throw Error('Unknown proposed operator type.');
      const arity=kind==='CZ'?2:(['X','Y','Z','R','Rdag'].includes(kind)?1:0);
      if (qubits.length!==arity || qubits.some(q=>!Number.isInteger(q)||!siteById.has(q)))
        throw Error('Invalid operator qubit IDs.');
      const result={type:kind,qubits:[...qubits]};
      if (kind==='REF') {
        if (typeof ev.operatorId !== 'string' || !ev.operatorId.trim() || ev.operatorId.length>256)
          throw Error('Defined-operator reference requires a valid saved operator ID.');
        result.operatorId=ev.operatorId;
      }
      if (kind==='SCALAR'||kind==='DIVIDE') {
        result.value=canonicalOperatorScalar(ev.value);
        if(kind==='DIVIDE'&&operatorScalarIsZero(result.value)) throw Error('Division by zero is not allowed.');
      }
      if (kind==='CZ' && qubits[0]===qubits[1]) throw Error('CZ requires two distinct qubits.');
      if (kind==='P' || kind==='A') {
        if (!Number.isInteger(ev.starId) || !starById.has(ev.starId)) throw Error('Invalid complete star ID.');
        result.starId=ev.starId;
      }
      if (kind==='P') {
        if (![1,-1].includes(ev.sign)) throw Error('Projector sign must be +1 or −1.');
        result.sign=ev.sign;
      }
      if (kind==='SP') {
        const t=validateSemionTriangle(ev.spTriangleId,ev.starIds);
        if (![1,-1].includes(ev.sign))throw Error('s projector requires sign ±1.');
        result.spTriangleId=t.id;result.starIds=[...t.starIds];result.sign=ev.sign;
      }
      if (kind==='B') {
        if (!Number.isInteger(ev.triangleId) || !triangleById.has(ev.triangleId)) throw Error('Invalid complete triangle ID.');
        result.triangleId=ev.triangleId;
      }
      return result;
    }
    function validateOperatorRecord(rec) {
      if (!rec || typeof rec !== 'object' || Array.isArray(rec)) throw Error('Invalid operator combination record.');
      const name=typeof rec.name==='string'?rec.name.trim():'';
      if (!name || name.length>100) throw Error('Operator combinations need a name of 1–100 characters.');
      if (!Array.isArray(rec.operators) || !rec.operators.length || rec.operators.length>2000)
        throw Error('An operator expression must contain 1–2,000 tokens.');
      if (rec.order!==undefined && !['chronological','expression'].includes(rec.order))
        throw Error('Unsupported operator ordering.');
      if (rec.expressionVersion!==undefined && rec.expressionVersion!==1)
        throw Error('Unsupported operator-expression version.');
      let operators=rec.operators.map(validateDesignedOperator);
      if(rec.order!=='expression') {
        // Older JSON files store the first-acting gate first. Do not reverse
        // expression tokens or reinterpret old noncommuting products.
        if(operators.some(ev=>!['X','Y','Z','R','Rdag','CZ','P','SP','A','B'].includes(ev.type)))
          throw Error('Algebraic tokens require order="expression".');
        operators.reverse();
      }
      const check=inspectOperatorExpression(operators);
      if(!check.valid||!check.complete) throw Error('Invalid operator expression: '+check.message);
      return {id:typeof rec.id==='string'?rec.id:newOperatorId(),name,
        savedAt:typeof rec.savedAt==='string'?rec.savedAt:new Date().toISOString(),
        order:'expression',expressionVersion:1,operators};
    }
    // References use stable IDs, not names. Validate the WHOLE library before
    // saving/importing so missing references and cycles never become permanent.
    function validateOperatorLibraryLinks(library) {
      const records=new Map();
      for(const rec of library) {
        if(typeof rec.id!=='string' || !rec.id || records.has(rec.id))
          throw Error('Saved operator IDs must be unique and nonempty.');
        records.set(rec.id,rec);
      }
      const done=new Set(),visiting=new Set();
      function visit(id,trail=[]) {
        const rec=records.get(id);
        if(!rec)throw Error(`Undefined saved operator: ${id}. Import its definition before using it.`);
        if(visiting.has(id))throw Error('Circular operator definition: '+[...trail,rec.name].join(' → '));
        if(done.has(id))return;
        if(trail.length>=64)throw Error('Defined operators may nest at most 64 levels.');
        visiting.add(id);
        for(const token of rec.operators)if(token.type==='REF')visit(token.operatorId,[...trail,rec.name]);
        visiting.delete(id);done.add(id);
      }
      for(const id of records.keys())visit(id);
      return records;
    }
    function definedOperatorName(id) {
      return savedOperators.find(rec=>rec.id===id)?.name || `missing operator ${id}`;
    }
    function definedOperatorTextTeX(name) {
      // Names are data, never raw LaTeX commands.
      return name.replace(/[\\{}$%&#_^~]/g,c=>({
        '\\':'\\textbackslash{}','{':'\\{','}':'\\}',
        '$':'\\$','%':'\\%','&':'\\&','#':'\\#',
        '_':'\\_','^':'\\textasciicircum{}','~':'\\textasciitilde{}'
      }[c]||c));
    }
    function uniqueImportedOperatorName(name) {
      const base=name.slice(0,85);let result=base,n=2;
      while(savedOperators.some(rec=>rec.name.toLocaleLowerCase()===result.toLocaleLowerCase()))
        result=`${base} (import ${n++})`;
      return result;
    }
    function formatDesignedOperator(ev) {
      if(ev.type==='I') return 'I';
      if(ev.type==='REF') return `O_{${definedOperatorName(ev.operatorId)}}`;
      if(ev.type==='SCALAR') return ev.value;
      if(ev.type==='DIVIDE') return '/ '+ev.value;
      const punctuation={PLUS:'+',MINUS:'−',LPAREN:'(',RPAREN:')'};
      if(punctuation[ev.type]) return punctuation[ev.type];
      if (ev.type==='P') return `P${ev.sign===1?'+':'−'}(A${ev.starId})`;
      if (ev.type==='SP') return `s${ev.sign===1?'+':'−'}(${validateSemionTriangle(ev.spTriangleId,ev.starIds).orientation} △${ev.spTriangleId})`;
      if (ev.type==='A') return `Aₛ(${ev.starId})`;
      if (ev.type==='B') return `Bₜ(${ev.triangleId})`;
      return `${ev.type==='Rdag'?'R†':ev.type}(${ev.qubits.map(q=>'q'+q).join(', ')})`;
    }
    function showOperatorDesignerMessage(message) {
      operatorDesignerStatus.textContent=message;
      operatorDesignerStatus.hidden=false;
    }
    function designedOperatorTeX(ev) {
      if(ev.type==='I') return 'I';
      if(ev.type==='REF') return `O_{\\text{${definedOperatorTextTeX(definedOperatorName(ev.operatorId))}}}`;
      if(ev.type==='SCALAR') return operatorScalarTeX(ev.value);
      if(ev.type==='DIVIDE') return '/ '+operatorScalarTeX(ev.value);
      const punctuation={PLUS:'+',MINUS:'-',LPAREN:'(',RPAREN:')'};
      if(punctuation[ev.type]) return punctuation[ev.type];
      if (ev.type==='P') return `P^{${ev.sign===1?'+':'-'}}_{s${ev.starId}}`;
      if (ev.type==='SP') return `\\Pi^{${ev.sign===1?'+':'-'}}_{s,\\triangle ${ev.spTriangleId}}`;
      if (ev.type==='A') return `A_{s${ev.starId}}`;
      if (ev.type==='B') return `B_{t${ev.triangleId}}`;
      const symbol=ev.type==='CZ'?'\\mathrm{CZ}':ev.type==='Rdag'?'R^{\\dagger}':ev.type;
      return `${symbol}_{${ev.qubits.map(q=>'q'+q).join(',')}}`;
    }
    // Expression tokens are written LEFT TO RIGHT.  This is a mathematical
    // expression, not a chronological preparation circuit.  No token acts on
    // a saved state; keep this subsystem separate from RSymbolicEngine.
    // Scalar fields are stored as canonical strings so old JSON remains valid.
    // Complex numbers use exact decimal real/imaginary components; never eval.
    function canonicalRealOperatorScalar(value) {
      if (typeof value !== 'string' && typeof value !== 'number')
        throw Error('Enter a number, such as 3, 4i or 5+6i.');
      let text=String(value).trim().replace(/\u2212/g,'-');
      if (!text || text.length>40 || !/^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$/.test(text))
        throw Error('Enter a number, such as 3, 4i or 5+6i.');
      const number=Number(text);
      if (!Number.isFinite(number)) throw Error('Each scalar component must be finite.');
      const mantissa=text.split(/[eE]/)[0];
      if (number===0 && /[1-9]/.test(mantissa))
        throw Error('A scalar component is too small to represent. Use a larger magnitude.');
      if (number===0) return '0';
      // Preserve entered decimal digits; don't round through Number.toString().
      text=text.replace(/^\+/,'').replace(/^(-?)\./,(_,sign)=>sign+'0.').replace('E','e');
      let [m,e]=text.split('e');
      if (m.endsWith('.')) m=m.slice(0,-1);
      m=m.replace(/^(-?)0+(?=\d)/,'$1');
      if (e!==undefined) e=String(Number(e));
      return m+(e!==undefined?'e'+e:'');
    }
    function operatorScalarComponents(value) {
      if (typeof value !== 'string' && typeof value !== 'number')
        throw Error('Enter a scalar such as 3, 4i, 5+6i or 1e-3.');
      // Allow spaces around +/- and the imaginary unit, but not code/JS.
      const text=String(value).trim().replace(/\u2212/g,'-').replace(/\s+/g,'');
      if (!text || text.length>90)
        throw Error('Enter a scalar such as 3, 4i, 5+6i or 1e-3.');
      const num='(?:\\d+(?:\\.\\d*)?|\\.\\d+)(?:[eE][+-]?\\d+)?';
      const mixed=new RegExp(`^([+-]?${num})([+-])(${num})?i$`,'i').exec(text);
      const pureImag=new RegExp(`^([+-]?)(${num})?i$`,'i').exec(text);
      let real,imag;
      if (mixed) {
        real=canonicalRealOperatorScalar(mixed[1]);
        imag=canonicalRealOperatorScalar(mixed[2]+(mixed[3]||'1'));
      } else if(pureImag) {
        real='0';imag=canonicalRealOperatorScalar(pureImag[1]+(pureImag[2]||'1'));
      } else if(!/[iI]/.test(text)) {
        real=canonicalRealOperatorScalar(text);imag='0';
      } else throw Error('Use a scalar such as 4i, 5+6i, -i, or 1e-3-2i.');
      let canonical;
      if (imag==='0') canonical=real;
      else if (real==='0') canonical=(imag==='1'?'':imag==='-1'?'-':imag)+'i';
      else {
        const negative=imag.startsWith('-'),absolute=negative?imag.slice(1):imag;
        canonical=real+(negative?'-':'+')+(absolute==='1'?'':absolute)+'i';
      }
      return {real,imag,canonical};
    }
    function canonicalOperatorScalar(value) {return operatorScalarComponents(value).canonical;}
    function operatorScalarIsZero(value) {
      const parts=operatorScalarComponents(value);
      return parts.real==='0' && parts.imag==='0';
    }
    function operatorTokenIsFactor(type) {
      return ['X','Y','Z','R','Rdag','CZ','P','SP','A','B','I','REF','SCALAR','LPAREN'].includes(type);
    }
    function inspectOperatorExpression(tokens) {
      if (!Array.isArray(tokens) || tokens.length>2000)
        return {valid:false,complete:false,message:'An expression may contain at most 2,000 tokens.'};
      if (!tokens.length) return {valid:true,complete:false,message:'Add I, a scalar, or an operator first.'};
      let depth=0,expectFactor=true;
      for (const token of tokens) {
        const type=token.type;
        if (type==='LPAREN') {
          if (++depth>64) return {valid:false,complete:false,message:'At most 64 nested bracket pairs are supported.'};
          expectFactor=true;
        } else if (type==='RPAREN') {
          if (!depth) return {valid:false,complete:false,message:'There is no opening bracket to close.'};
          if (expectFactor) return {valid:false,complete:false,message:'Complete the term before closing its bracket.'};
          depth--;expectFactor=false;
        } else if (type==='PLUS'||type==='MINUS') {
          // At the beginning of a term + and - are unary signs; otherwise
          // they separate terms. Preserve them, without simplifying signs.
          expectFactor=true;
        } else if (type==='DIVIDE') {
          if (expectFactor) return {valid:false,complete:false,message:'Add an operator, scalar, or closed bracket before dividing.'};
          if (operatorScalarIsZero(token.value)) return {valid:false,complete:false,message:'Division by zero is not allowed.'};
        } else if (operatorTokenIsFactor(type)) {
          expectFactor=false;
        } else return {valid:false,complete:false,message:'Unknown expression token.'};
      }
      if (expectFactor) return {valid:true,complete:false,message:'Complete the unfinished term before saving.'};
      if (depth) return {valid:true,complete:false,message:`Close ${depth} remaining bracket${depth===1?'':'s'} before saving.`};
      try {return {valid:true,complete:true,ast:parseOperatorExpression(tokens),message:''};}
      catch(error) {return {valid:false,complete:false,message:error.message};}
    }
    function parseOperatorExpression(tokens) {
      let pos=0;
      function node(kind,fields={},children=[]) {
        const depth=1+children.reduce((m,c)=>Math.max(m,c.depth||1),0);
        if(depth>64) throw Error('Expression nesting is too deep (64 levels maximum).');
        return {kind,...fields,depth};
      }
      function product(factors) {
        return factors.length===1?factors[0]:node('product',{factors},factors);
      }
      function atom() {
        const ev=tokens[pos++];
        if(!ev) throw Error('An operator or scalar is missing.');
        if(ev.type==='LPAREN') {
          const child=sum();
          if(tokens[pos]?.type!=='RPAREN') throw Error('A closing bracket is missing.');
          pos++;return node('group',{child},[child]);
        }
        if(ev.type==='SCALAR') return node('scalar',{value:ev.value});
        if(operatorTokenIsFactor(ev.type)) return node('atom',{event:ev});
        throw Error('Expected an operator, scalar, or opening bracket.');
      }
      function signedFactor() {
        const signs=[];
        while(['PLUS','MINUS'].includes(tokens[pos]?.type)) signs.push(tokens[pos++].type==='PLUS'?'+':'-');
        const child=atom();
        return signs.length?node('signed',{signs,child},[child]):child;
      }
      function term() {
        let factors=[signedFactor()];
        for(;;) {
          if(tokens[pos]?.type==='DIVIDE') {
            const numerator=product(factors),value=tokens[pos++].value;
            factors=[node('divide',{numerator,value},[numerator])];
          } else if(operatorTokenIsFactor(tokens[pos]?.type)) factors.push(signedFactor());
          else break;
        }
        return product(factors);
      }
      function sum() {
        const terms=[term()],signs=[];
        while(['PLUS','MINUS'].includes(tokens[pos]?.type)) {
          signs.push(tokens[pos++].type==='PLUS'?'+':'-');terms.push(term());
        }
        return terms.length===1?terms[0]:node('sum',{terms,signs},terms);
      }
      const ast=sum();
      if(pos!==tokens.length) throw Error('Unexpected closing bracket or incomplete expression.');
      return ast;
    }
    function operatorRealScalarTeX(value) {
      const [mantissa,exponent]=value.split('e');
      return exponent===undefined?mantissa:`${mantissa}\\times 10^{${exponent}}`;
    }
    function operatorScalarTeX(value) {
      const {real,imag}=operatorScalarComponents(value);
      if(imag==='0')return operatorRealScalarTeX(real);
      const negative=imag.startsWith('-'),magnitude=negative?imag.slice(1):imag;
      const coefficient=magnitude==='1'?'':operatorRealScalarTeX(magnitude);
      const imaginary=coefficient+'i';
      if(real==='0')return (negative?'-':'')+imaginary;
      return `\\left(${operatorRealScalarTeX(real)}${negative?'-':'+'}${imaginary}\\right)`;
    }
    function operatorExpressionTeX(ast) {
      if(ast.kind==='atom') return designedOperatorTeX(ast.event);
      if(ast.kind==='scalar') return operatorScalarTeX(ast.value);
      if(ast.kind==='group') return `\\left(${operatorExpressionTeX(ast.child)}\\right)`;
      if(ast.kind==='signed') return ast.signs.join('')+operatorExpressionTeX(ast.child);
      if(ast.kind==='sum') return ast.terms.map((t,i)=>(i?' '+ast.signs[i-1]+' ':'')+operatorExpressionTeX(t)).join('');
      if(ast.kind==='divide') {
        // The fraction bar already groups the numerator; do not show a
        // redundant outer bracket, but retain all grouping in the tokens.
        const numerator=ast.numerator.kind==='group'?ast.numerator.child:ast.numerator;
        return `\\frac{${operatorExpressionTeX(numerator)}}{${operatorScalarTeX(ast.value)}}`;
      }
      if(ast.kind==='product') return ast.factors.map((f,i)=>{
        let text=operatorExpressionTeX(f);
        if(f.kind==='scalar'&&(f.value.startsWith('-')||f.value.includes('e'))&&!text.startsWith('\\left('))
          text=`\\left(${text}\\right)`;
        return (i?(f.kind==='scalar'?'\\cdot ':'\\, '):'')+text;
      }).join('');
      throw Error('Unknown expression node.');
    }
    function appendOperatorExpressionToken(ev) {
      if (activeWorkspaceTab!=='calculation') return false;
      if (operatorPendingCZ!==null) {
        showOperatorDesignerMessage('Finish or cancel the pending CZ before adding expression symbols.');return false;
      }
      if (operatorDraft.length>=2000) {
        showOperatorDesignerMessage('This expression has reached the 2,000-token limit.');return false;
      }
      let token;
      try {token=validateDesignedOperator(ev);}
      catch(error) {showOperatorDesignerMessage(error.message);return false;}
      const next=[...operatorDraft,token],check=inspectOperatorExpression(next);
      if(!check.valid) {showOperatorDesignerMessage(check.message);return false;}
      operatorDraft=next;
      // Algebra symbols are one-shot entries, not placement modes.
      if (['I','PLUS','MINUS','LPAREN','RPAREN','SCALAR','DIVIDE','REF'].includes(token.type)) operatorDesignMode=null;
      renderSavedCalculation();return true;
    }
    function chooseExpressionSymbol(symbol) {
      if(activeWorkspaceTab!=='calculation') return;
      if(operatorPendingCZ!==null) {
        showOperatorDesignerMessage('Finish or cancel the pending CZ before adding expression symbols.');return;
      }
      if(symbol==='TIMES'||symbol==='DIVIDE') {
        if(symbol==='DIVIDE') {
          const check=inspectOperatorExpression([...operatorDraft,{type:'DIVIDE',qubits:[],value:'1'}]);
          if(!check.valid) {showOperatorDesignerMessage(check.message);return;}
        }
        operatorScalarAction=symbol;
        operatorScalarTitle.textContent=symbol==='TIMES'?'Multiply by a scalar':'Divide by a scalar';
        operatorScalarInput.value='';operatorScalarInput.placeholder=symbol==='TIMES'?'e.g. 4i or 5+6i':'e.g. 2 or 5+6i';
        operatorScalarError.textContent='';
        operatorScalarDialog.showModal();operatorScalarInput.focus();
        return;
      }
      appendOperatorExpressionToken({type:symbol,qubits:[]});
    }
    function submitOperatorScalar(event) {
      event.preventDefault();
      if(!operatorScalarAction) return;
      let value;
      try {
        value=canonicalOperatorScalar(operatorScalarInput.value);
        if(operatorScalarAction==='DIVIDE'&&operatorScalarIsZero(value)) throw Error('Division by zero is not allowed.');
      } catch(error) {operatorScalarError.textContent=error.message;operatorScalarInput.focus();return;}
      const token={type:operatorScalarAction==='TIMES'?'SCALAR':'DIVIDE',qubits:[],value};
      if(appendOperatorExpressionToken(token)) operatorScalarDialog.close();
      else operatorScalarError.textContent=operatorDesignerStatus.textContent;
    }
    function renderDesignedOperatorEquation(tokens=operatorDraft, target=operatorProduct) {
      const check=target===playgroundOpEquation && tokens.length>2000
        ? {valid:true,complete:true,ast:{kind:'product',factors:tokens.map(event=>({kind:'atom',event}))}}
        : inspectOperatorExpression(tokens);
      const tex='O = '+(!tokens.length?'I':check.complete
        ?operatorExpressionTeX(check.ast):tokens.map(designedOperatorTeX).join(' '));
      if (target.dataset.tex===tex && target.firstElementChild) return;
      const ns='http://www.w3.org/1998/Math/MathML';
      function element(tag,text=null,attributes={}) {
        const node=document.createElementNS(ns,tag);
        if (text!==null) node.textContent=String(text);
        for (const [key,value] of Object.entries(attributes)) node.setAttribute(key,String(value));
        return node;
      }
      function index(prefix,id) {
        const row=element('mrow');row.append(element('mi',prefix),element('mn',id));return row;
      }
      function realScalar(value) {
        const row=element('mrow');
        let [mantissa,exponent]=value.split('e');
        if(mantissa.startsWith('-')) {row.append(element('mo','−'));mantissa=mantissa.slice(1);}
        row.append(element('mn',mantissa));
        if(exponent!==undefined) {
          const power=element('msup');power.append(element('mn','10'),realScalar(exponent));
          row.append(element('mo','×'),power);
        }
        return row;
      }
      function scalar(value) {
        const {real,imag}=operatorScalarComponents(value);
        if(imag==='0')return realScalar(real);
        const negative=imag.startsWith('-'),magnitude=negative?imag.slice(1):imag;
        const imaginary=element('mrow');
        if(magnitude!=='1') imaginary.append(realScalar(magnitude));
        imaginary.append(element('mi','i'));
        const row=element('mrow');
        if(real!=='0') {
          row.append(realScalar(real),element('mo',negative?'−':'+'),imaginary);
          const grouped=element('mrow');
          grouped.append(element('mo','(',{stretchy:'true'}),row,element('mo',')',{stretchy:'true'}));
          return grouped;
        }
        if(negative)row.append(element('mo','−'));
        row.append(imaginary);
        return row;
      }
      function bracket(child) {
        const row=element('mrow');row.append(element('mo','(',{stretchy:'true'}),child,element('mo',')',{stretchy:'true'}));return row;
      }
      function factor(ev) {
        if(ev.type==='I') return element('mi','I',{mathvariant:'normal'});
        if(ev.type==='REF') {
          const node=element('msub');node.append(element('mi','O'),element('mtext',definedOperatorName(ev.operatorId)));return node;
        }
        if(ev.type==='SCALAR') return scalar(ev.value);
        if(ev.type==='DIVIDE') {
          const row=element('mrow');row.append(element('mo','/'),scalar(ev.value));return row;
        }
        const punctuation={PLUS:'+',MINUS:'−',LPAREN:'(',RPAREN:')'};
        if(punctuation[ev.type]) return element('mo',punctuation[ev.type]);
        let sub;
        if (ev.type==='SP') sub=index('△',ev.spTriangleId);
        else if (ev.type==='P'||ev.type==='A') sub=index('s',ev.starId);
        else if (ev.type==='B') sub=index('t',ev.triangleId);
        else {
          sub=element('mrow');
          ev.qubits.forEach((q,i)=>{
            if (i) sub.append(element('mo',','));
            sub.append(index('q',q));
          });
        }
        const symbol=element('mi',ev.type==='SP'?'s':ev.type==='Rdag'?'R':ev.type,ev.type==='CZ'?{mathvariant:'normal'}:{});
        const result=element(ev.type==='P'||ev.type==='SP'||ev.type==='Rdag'?'msubsup':'msub');
        result.append(symbol,sub);
        if (ev.type==='P'||ev.type==='SP') result.append(element('mo',ev.sign===1?'+':'−'));
        else if(ev.type==='Rdag') result.append(element('mo','†'));
        return result;
      }
      function expression(ast) {
        if(ast.kind==='atom') return factor(ast.event);
        if(ast.kind==='scalar') return scalar(ast.value);
        if(ast.kind==='group') return bracket(expression(ast.child));
        if(ast.kind==='signed') {
          const row=element('mrow');
          for(const sign of ast.signs)row.append(element('mo',sign==='-'?'−':'+'));
          row.append(expression(ast.child));return row;
        }
        if(ast.kind==='sum') {
          const row=element('mrow');
          ast.terms.forEach((t,i)=>{if(i)row.append(element('mo',ast.signs[i-1]==='-'?'−':'+'));row.append(expression(t));});
          return row;
        }
        if(ast.kind==='divide') {
          const frac=element('mfrac');
          const numerator=ast.numerator.kind==='group'?ast.numerator.child:ast.numerator;
          frac.append(expression(numerator),scalar(ast.value));return frac;
        }
        const row=element('mrow');
        ast.factors.forEach((f,i)=>{
          if(i)row.append(f.kind==='scalar'?element('mo','·'):element('mspace',null,{width:'0.22em'}));
          let child=expression(f);
          if(f.kind==='scalar'&&(f.value.startsWith('-')||f.value.includes('e')))child=bracket(child);
          row.append(child);
        });
        return row;
      }
      const math=element('math',null,{display:'inline',displaystyle:'true'});
      const semantics=element('semantics');
      const row=element('mrow');row.append(element('mi','O'),element('mo','='));
      if (!tokens.length) row.append(element('mi','I',{mathvariant:'normal'}));
      else if(check.complete)row.append(expression(check.ast));
      else tokens.forEach((ev,i)=>{
        if (i && operatorTokenIsFactor(ev.type)) row.append(element('mspace',null,{width:'0.22em'}));
        row.append(factor(ev));
      });
      semantics.append(row,element('annotation',tex,{encoding:'application/x-tex'}));
      math.append(semantics);
      target.replaceChildren(math);
      target.dataset.tex=tex;
    }
    function updatePlaygroundOperatorEquation() {
      const showing=operatorVisibility.DISPLAY_OP;
      playgroundOpPanel.hidden=!showing;
      if(!showing)return;
      // Use chronological state history, reversed ONCE to mathematical
      // left-to-right notation. No commuting or simplification is allowed.
      // Each projector keeps its factor (including the SP spectral operator).
      const factors=operationLog.slice().reverse();
      const hasProjector=operationLog.some(ev=>ev.type==='P'||ev.type==='SP');
      const ns='http://www.w3.org/1998/Math/MathML';
      const math=document.createElementNS(ns,'math');
      math.setAttribute('display','inline');
      const semantics=document.createElementNS(ns,'semantics'),row=document.createElementNS(ns,'mrow');
      const tex=hasProjector?'|\\psi\\rangle \\propto O|\\Omega\\rangle':'|\\psi\\rangle = O|\\Omega\\rangle';
      for(const [tag,value] of [['mo','|'],['mi','ψ'],['mo','⟩'],['mo',hasProjector?'∝':'='],['mi','O'],['mo','|'],['mi','Ω'],['mo','⟩']]){
        const item=document.createElementNS(ns,tag);item.textContent=value;row.appendChild(item);
      }
      const annotation=document.createElementNS(ns,'annotation');
      annotation.setAttribute('encoding','application/x-tex');annotation.textContent=tex;
      semantics.append(row,annotation);math.appendChild(semantics);
      playgroundOpEquivalence.replaceChildren(math);
      playgroundOpEquivalence.dataset.tex=tex;
      playgroundOpCount.textContent=operationLog.length+' applied operator'+(operationLog.length===1?'':'s');
      // The same MathML and LaTeX annotation used for the Calculation draft.
      renderDesignedOperatorEquation(factors,playgroundOpEquation);
    }

    function updateOperatorDesignerUI() {
      const ready=savedStates.some(rec=>rec.id===selectedSavedId);
      for (const btn of designerModeButtons) {
        const on=btn.dataset.designerMode===operatorDesignMode;
        btn.classList.toggle('active',on);btn.setAttribute('aria-pressed',String(on));
        const mode=btn.dataset.designerMode;
        btn.disabled=!ready || (['A','P_PLUS','P_MINUS'].includes(mode)&&!starData.length) || (mode==='B'&&!triangleData.length) || (isDesignerSemionMode(mode)&&!semionBigTriangles.length);
      }
      const expressionCheck=inspectOperatorExpression(operatorDraft);
      for(const btn of designerExpressionButtons) btn.disabled=operatorPendingCZ!==null;
      definedOperatorsSelect.disabled=!savedOperators.length || operatorPendingCZ!==null;
      saveOperatorsBtn.disabled=!expressionCheck.valid || !expressionCheck.complete || operatorPendingCZ!==null;
      saveOperatorsBtn.title=operatorPendingCZ!==null?'Finish or cancel the pending CZ first.':expressionCheck.complete?'Save this mathematical expression.':expressionCheck.message;
      operatorUndoBtn.disabled=!operatorDraft.length && operatorPendingCZ===null;
      operatorClearBtn.disabled=!operatorDraft.length && operatorPendingCZ===null && !operatorNameInput.value && !operatorEditingId;
      operatorDesignerStatus.hidden=true;
      renderDesignedOperatorEquation();
    }
    function refreshSavedOperators() {
      definedOperatorsSelect.replaceChildren();
      const definedPlaceholder=document.createElement('option');
      definedPlaceholder.value='';definedPlaceholder.textContent='Insert saved operator…';
      definedOperatorsSelect.appendChild(definedPlaceholder);
      for(const rec of savedOperators) {
        const option=document.createElement('option');
        option.value=rec.id;option.textContent=`O₍${rec.name}₎`;
        definedOperatorsSelect.appendChild(option);
      }
      definedOperatorsSelect.value='';
      savedOperatorsSelect.textContent='';
      const empty=document.createElement('option');empty.value='';empty.textContent='New combination…';
      savedOperatorsSelect.appendChild(empty);
      for(const rec of savedOperators) {
        const option=document.createElement('option');option.value=rec.id;option.textContent=rec.name;
        savedOperatorsSelect.appendChild(option);
      }
      savedOperatorsSelect.value=savedOperators.some(rec=>rec.id===operatorEditingId)?operatorEditingId:'';
      operatorSavedCount.textContent=`${savedOperators.length} operator combination${savedOperators.length===1?'':'s'} saved`;
      exportStatesBtn.disabled=!(savedStates.length||savedOperators.length);
      document.getElementById('calculation-export-btn').disabled=exportStatesBtn.disabled;
      updateOperatorDesignerUI();
      refreshIPOperatorDropdown();
    }
    function insertDefinedOperator() {
      const id=definedOperatorsSelect.value;
      definedOperatorsSelect.value=''; // allow the same definition to be inserted repeatedly
      if(!id)return;
      if(!savedOperators.some(rec=>rec.id===id)) {
        showOperatorDesignerMessage('The selected defined operator no longer exists.');return;
      }
      appendOperatorExpressionToken({type:'REF',qubits:[],operatorId:id});
    }
    function chooseOperatorMode(mode) {
      if (!operatorCanvasReady()) return;
      operatorDesignMode=operatorDesignMode===mode?null:mode;
      operatorPendingCZ=null;
      renderSavedCalculation();
    }
    function appendDesignedOperator(ev) {
      return appendOperatorExpressionToken(ev);
    }
    function designOperatorOnQubit(id) {
      if (!operatorCanvasReady() || !siteById.has(id)) return false;
      if (['X','Y','Z','R','Rdag'].includes(operatorDesignMode))
        return appendDesignedOperator({type:operatorDesignMode,qubits:[id]});
      if (operatorDesignMode!=='CZ') return false;
      if (operatorPendingCZ===null) {
        operatorPendingCZ=id;
      } else if (operatorPendingCZ===id) {
        operatorPendingCZ=null;
      } else {
        const a=operatorPendingCZ;operatorPendingCZ=null;
        return appendDesignedOperator({type:'CZ',qubits:[a,id]});
      }
      renderSavedCalculation();return true;
    }
    function designOperatorOnStar(id) {
      if (!operatorCanvasReady() || !starById.has(id)) return false;
      if (operatorDesignMode==='A') return appendDesignedOperator({type:'A',qubits:[],starId:id});
      if (operatorDesignMode==='P_PLUS'||operatorDesignMode==='P_MINUS')
        return appendDesignedOperator({type:'P',qubits:[],starId:id,sign:operatorDesignMode==='P_PLUS'?1:-1});
      return false;
    }
    function designOperatorOnSemionTriangle(id) {
      if(!operatorCanvasReady()||!isDesignerSemionMode()||!semionTriangleById.has(id))return false;
      const t=semionTriangleById.get(id);
      return appendDesignedOperator(semionProjectorEvent(t,operatorDesignMode==='S_PLUS'?1:-1));
    }
    function designOperatorOnTriangle(id) {
      return operatorDesignMode==='B' && triangleById.has(id)
        ? appendDesignedOperator({type:'B',qubits:[],triangleId:id}) : false;
    }
    function undoDesignedOperator() {
      if (operatorPendingCZ!==null) operatorPendingCZ=null;
      else if (operatorDraft.length) operatorDraft.pop();
      updateOperatorDesignerUI();renderSavedCalculation();
    }
    function resetOperatorDraft() {
      operatorDraft=[];operatorPendingCZ=null;operatorDesignMode=null;operatorEditingId=null;operatorNameInput.value='';
      operatorDraftBaseline=operatorDraftSignature();
      refreshSavedOperators();renderSavedCalculation();
    }
    function clearOperatorDraft() {
      if (operatorDraftIsDirty() && !window.confirm('Discard this unsaved operator draft? Saved combinations and quantum states will not be changed.')) return;
      resetOperatorDraft();
    }
    function loadDesignedOperators() {
      const target=savedOperatorsSelect.value;
      if (target===operatorEditingId) return;
      if (operatorDraftIsDirty() && !window.confirm('Discard unsaved operator edits and load this combination? Cancel to keep editing.')) {
        savedOperatorsSelect.value=operatorEditingId||'';return;
      }
      if (!target) {resetOperatorDraft();return;}
      const rec=savedOperators.find(r=>r.id===target);
      if (!rec) {refreshSavedOperators();return;}
      operatorDraft=validateOperatorRecord(rec).operators;
      operatorPendingCZ=null;operatorEditingId=rec.id;operatorNameInput.value=rec.name;
      operatorDraftBaseline=operatorDraftSignature();
      refreshSavedOperators();renderSavedCalculation();
    }
    function saveDesignedOperators() {
      const name=operatorNameInput.value.trim();
      if (!name || name.length>100) {operatorNameInput.focus();showOperatorDesignerMessage('Enter an operator name (1–100 characters).');return false;}
      if (!operatorDraft.length) {showOperatorDesignerMessage('Add I, a scalar, or an operator first.');return false;}
      if (operatorPendingCZ!==null) {showOperatorDesignerMessage('Finish or cancel the pending CZ before saving.');return false;}
      const expressionCheck=inspectOperatorExpression(operatorDraft);
      if(!expressionCheck.valid||!expressionCheck.complete) {showOperatorDesignerMessage(expressionCheck.message);return false;}
      const editing=savedOperators.find(rec=>rec.id===operatorEditingId);
      const overwrite=editing && editing.name.toLocaleLowerCase()===name.toLocaleLowerCase();
      if (savedOperators.some(rec=>rec.name.toLocaleLowerCase()===name.toLocaleLowerCase() && (!overwrite || rec.id!==editing.id))) {
        operatorNameInput.focus();showOperatorDesignerMessage('That operator name is already saved. Load it to edit, or use a different name.');return false;
      }
      const rec=validateOperatorRecord({id:overwrite?editing.id:newOperatorId(),name,savedAt:new Date().toISOString(),order:'expression',expressionVersion:1,operators:operatorDraft});
      try {
        const updated=overwrite?savedOperators.map(old=>old.id===rec.id?rec:old):[...savedOperators,rec];
        validateOperatorLibraryLinks(updated);
      } catch(error) {showOperatorDesignerMessage(error.message);return false;}
      if (overwrite) savedOperators[savedOperators.indexOf(editing)]=rec;
      else savedOperators.push(rec);
      operatorEditingId=rec.id;operatorNameInput.value=rec.name;
      operatorDraftBaseline=operatorDraftSignature();refreshSavedOperators();
      return true;
    }
    // The two B_t triangles in a cell may have exactly the same centroid.
    // Put their click targets inside different triangle lobes, not on top of
    // one another, so a B_t selection always has an unambiguous triangle ID.
    function operatorTriangleTarget(t) {
      const v=siteById.get(t.qubits[0]);
      return [t.center[0]+.65*(v.x-t.center[0]),t.center[1]+.65*(v.y-t.center[1])];
    }
    function buildOperatorDesignerOverlay() {
      const traces=[],shapes=[],ink='#0f766e';
      const sites=new Map(),stars=new Map(),triangles=new Map(),semionTriangles=new Map();
      function add(map,id,text) {if(!map.has(id))map.set(id,[]);map.get(id).push(text);}
      operatorDraft.filter(ev=>['X','Y','Z','R','Rdag','CZ','P','SP','A','B'].includes(ev.type)).forEach((ev,i)=>{
        const label=`#${i+1} ${ev.type==='SP'?(ev.sign===1?'s+':'s−'):ev.type==='P'?(ev.sign===1?'P+':'P−'):ev.type==='A'?'Aₛ':ev.type==='B'?'Bₜ':ev.type==='Rdag'?'R†':ev.type}`;
        if (['X','Y','Z','R','Rdag'].includes(ev.type)) add(sites,ev.qubits[0],label);
        else if (ev.type==='A'||ev.type==='P') add(stars,ev.starId,label);
        else if (ev.type==='B') add(triangles,ev.triangleId,label);
        else if (ev.type==='SP')add(semionTriangles,ev.spTriangleId,label);
        else if (ev.type==='CZ') {
          const a=siteById.get(ev.qubits[0]),b=siteById.get(ev.qubits[1]);
          const cx=(a.x+b.x)/2,cy=(a.y+b.y)/2-Math.max(.5,.15*Math.hypot(a.x-b.x,a.y-b.y))-.10*(i%3);
          const curve=quadraticBezierPoints(a.x,a.y,b.x,b.y,cx,cy,33);
          traces.push({name:'operator-design-cz',type:'scatter',mode:'lines',x:curve.xs,y:curve.ys,
            line:{color:ink,width:3,dash:'dash'},text:`${label} (${ev.qubits.map(q=>'q'+q).join(', ')})`,hoverinfo:'text',showlegend:false});
          traces.push({name:'operator-design-cz-label',type:'scatter',mode:'text',x:[curve.xs[16]],y:[curve.ys[16]-.15],
            text:[label],textfont:{size:13,color:ink},hoverinfo:'skip',showlegend:false});
        }
      });
      const selectedSites=[...sites].map(([id,text])=>({id,p:siteById.get(id),text:text.join(' · ')}));
      traces.push({name:'operator-design-qubits',type:'scatter',mode:'markers+text',
        x:selectedSites.map(v=>v.p.x),y:selectedSites.map(v=>v.p.y),customdata:selectedSites.map(v=>v.id),
        text:selectedSites.map(v=>v.text),textposition:'bottom left',textfont:{size:13,color:ink},
        marker:{size:24,symbol:'circle-open',color:ink,line:{width:2}},hovertemplate:'Operator draft on q%{customdata}<br>%{text}<extra></extra>',showlegend:false});
      for(const [kind,collection,byId] of [['star',stars,starById],['triangle',triangles,triangleById]]) {
        const objects=[...collection].map(([id,labels])=>({obj:byId.get(id),labels:labels.join(' · ')}));
        for(const v of objects) shapes.push({type:'path',path:polygonPath(kind==='star'?v.obj.inner_qubits:v.obj.qubits),
          xref:'x',yref:'y',layer:'below',fillcolor:'rgba(13,148,136,.07)',line:{color:ink,width:2,dash:'dash'}});
        const point=v=>kind==='star'?[v.obj.center[0],v.obj.center[1]-.30]:operatorTriangleTarget(v.obj);
        traces.push({name:'operator-design-'+kind+'-labels',type:'scatter',mode:'text',
          x:objects.map(v=>point(v)[0]),y:objects.map(v=>point(v)[1]),customdata:objects.map(v=>v.obj.id),
          text:objects.map(v=>v.labels),textfont:{color:ink,size:13},hovertemplate:'%{text}<extra></extra>',showlegend:false});
      }
      for(const [id,text] of semionTriangles) {
        const t=semionTriangleById.get(id);if(!t)continue;
        shapes.push({type:'path',path:semionTrianglePath(t),xref:'x',yref:'y',layer:'above',
          fillcolor:'rgba(13,148,136,.055)',line:{color:ink,width:2.5,dash:'dash'}});
        traces.push({name:'operator-design-semion-labels',type:'scatter',mode:'text',
          x:[t.center[0]],y:[t.center[1]],customdata:[id],text:[text.join(' · ')],
          textfont:{size:14,color:ink},showlegend:false,hoverinfo:'skip'});
      }
      if (operatorPendingCZ!==null) {
        const q=siteById.get(operatorPendingCZ);
        traces.push({name:'operator-design-pending-cz',type:'scatter',mode:'markers',x:[q.x],y:[q.y],customdata:[q.id],
          marker:{size:29,symbol:'circle-open',color:ink,line:{width:3}},hovertemplate:'Pending CZ: q%{customdata}<extra></extra>',showlegend:false});
      }
      const isStar=['A','P_PLUS','P_MINUS'].includes(operatorDesignMode),isTriangle=operatorDesignMode==='B';
      if (isDesignerSemionMode()) {
        for(const t of semionBigTriangles)shapes.push({type:'path',path:semionTrianglePath(t),xref:'x',yref:'y',layer:'below',fillcolor:'rgba(0,0,0,0)',line:{color:'rgba(13,148,136,.35)',width:1,dash:'dot'}});
        traces.push({name:'operator-semion-targets',type:'scatter',mode:'markers',
          x:semionBigTriangles.map(t=>t.center[0]),y:semionBigTriangles.map(t=>t.center[1]),
          customdata:semionBigTriangles.map(t=>t.id),marker:{size:14,symbol:'triangle-up',color:'rgba(13,148,136,.55)'},
          hovertemplate:'Three-star △%{customdata}: click to add s±<extra></extra>',showlegend:false});
      }
      if (isStar||isTriangle) {
        const all=isStar?starData:triangleData;
        const point=obj=>isStar?obj.center:operatorTriangleTarget(obj);
        for(const obj of all) shapes.push({type:'path',path:polygonPath(isStar?obj.inner_qubits:obj.qubits),
          xref:'x',yref:'y',layer:'below',fillcolor:'rgba(0,0,0,0)',line:{color:'rgba(13,148,136,.40)',width:1,dash:'dot'}});
        traces.push({name:isStar?'operator-star-targets':'operator-triangle-targets',type:'scatter',mode:'markers',
          x:all.map(obj=>point(obj)[0]),y:all.map(obj=>point(obj)[1]),customdata:all.map(obj=>obj.id),
          marker:{size:13,symbol:isStar?'diamond':'triangle-up',color:'rgba(13,148,136,.6)',line:{color:ink,width:1}},
          hovertemplate:(isStar?'Star Aₛ %{customdata}':'Triangle Bₜ %{customdata}')+'<br>Click to append to the operator draft<extra></extra>',showlegend:false});
      }
      return {traces,shapes};
    }
    function handleCalculationOperatorPoint(event) {
      if (!operatorCanvasReady() || !operatorDesignMode || !event?.points?.length || calculationPointer?.moved) return;
      const p=event.points[0],name=p.data?.name||p.fullData?.name||'',id=Number(p.customdata);
      if (!Number.isInteger(id)) return;
      let handled=false;
      if (['calculation-qubit-nodes','calculation-state-labels','operator-design-qubits','operator-design-pending-cz'].includes(name))
        handled=designOperatorOnQubit(id);
      else if (['operator-star-targets','operator-design-star-labels'].includes(name)) handled=designOperatorOnStar(id);
      else if (['operator-triangle-targets','operator-design-triangle-labels'].includes(name)) handled=designOperatorOnTriangle(id);
      else if(['operator-semion-targets','operator-design-semion-labels'].includes(name))handled=designOperatorOnSemionTriangle(id);
      if (handled) calculationConsumedPointer=calculationPointerSerial;
    }
    // Polygon-interior clicks also work. Defer the geometric fallback until
    // Plotly has handled point targets; use the pointer token to avoid adding
    // twice and ignore drags/pans. Never borrow Playground's click handlers.
    calculationPlot.addEventListener('pointerdown',ev=>{
      if(ev.button!==0)return;
      calculationPointerSerial++;
      calculationPointer={x:ev.clientX,y:ev.clientY,moved:false};
    },true);
    calculationPlot.addEventListener('pointermove',ev=>{
      if(calculationPointer && Math.hypot(ev.clientX-calculationPointer.x,ev.clientY-calculationPointer.y)>5)
        calculationPointer.moved=true;
    },true);
    calculationPlot.addEventListener('pointercancel',()=>{if(calculationPointer)calculationPointer.moved=true;},true);
    calculationPlot.addEventListener('click',ev=>{
      if(!operatorCanvasReady() || !operatorDesignMode || calculationPointer?.moved)return;
      const token=calculationPointerSerial,mode=operatorDesignMode,stateId=selectedSavedId;
      const rect=calculationPlot.getBoundingClientRect(),fl=calculationPlot._fullLayout;
      if(!fl?.xaxis || !fl?.yaxis)return;
      const px=ev.clientX-rect.left-fl.xaxis._offset,py=ev.clientY-rect.top-fl.yaxis._offset;
      if(px<0||py<0||px>fl.xaxis._length||py>fl.yaxis._length)return;
      const x=fl.xaxis.p2d(px),y=fl.yaxis.p2d(py);
      setTimeout(()=>{
        if(token!==calculationPointerSerial || calculationConsumedPointer===token || mode!==operatorDesignMode || stateId!==selectedSavedId)return;
        // CZ curves (including saved-state curves) may be the top Plotly
        // hit at a qubit endpoint. Use the actual click position, not the
        // nearest point on that curve, to recover the intended qubit.
        if (['X','Y','Z','R','Rdag','CZ'].includes(mode)) {
          let nearest=null,distance=12;
          for (const q of siteData) {
            const d=Math.hypot(fl.xaxis.d2p(q.x)-px,fl.yaxis.d2p(q.y)-py);
            if(d<distance){nearest=q.id;distance=d;}
          }
          if(nearest!==null) {
            calculationConsumedPointer=token;designOperatorOnQubit(nearest);
          }
          return;
        }
        const isSemion=isDesignerSemionMode(mode),isTriangle=mode==='B';
        if(isSemion){
          const hits=semionBigTriangles.filter(t=>inSemionTriangle(x,y,t));
          if(hits.length===1){calculationConsumedPointer=token;designOperatorOnSemionTriangle(hits[0].id);}
          else if(hits.length>1)showOperatorDesignerMessage('Overlapping three-star triangles: click the center marker.');
          return;
        }
        const hits=(isTriangle?triangleData:starData).filter(obj=>polygonContains(x,y,isTriangle?obj.qubits:obj.inner_qubits));
        if(hits.length===1) {
          calculationConsumedPointer=token;
          if(isTriangle)designOperatorOnTriangle(hits[0].id);else designOperatorOnStar(hits[0].id);
        } else if(hits.length>1) showOperatorDesignerMessage('Overlapping polygons: click the target marker for the exact star or triangle you want.');
      },0);
    });
    for(const btn of designerModeButtons)btn.addEventListener('click',()=>chooseOperatorMode(btn.dataset.designerMode));
    for(const btn of designerExpressionButtons)btn.addEventListener('click',()=>chooseExpressionSymbol(btn.dataset.designerExpression));
    document.getElementById('operator-scalar-form').addEventListener('submit',submitOperatorScalar);
    document.getElementById('operator-scalar-cancel').addEventListener('click',()=>operatorScalarDialog.close());
    operatorScalarDialog.addEventListener('close',()=>{operatorScalarAction=null;});
    operatorScalarInput.addEventListener('input',()=>{operatorScalarError.textContent='';});
    operatorUndoBtn.addEventListener('click',undoDesignedOperator);
    operatorClearBtn.addEventListener('click',clearOperatorDraft);
    saveOperatorsBtn.addEventListener('click',saveDesignedOperators);
    savedOperatorsSelect.addEventListener('change',loadDesignedOperators);
    definedOperatorsSelect.addEventListener('change',insertDefinedOperator);
    operatorNameInput.addEventListener('input',updateOperatorDesignerUI);
    operatorNameInput.addEventListener('keydown',ev=>{if(ev.key==='Enter'){ev.preventDefault();saveDesignedOperators();}});

    function renderSavedCalculation() {
      if(activeWorkspaceTab!=='calculation')return;
      const saved=savedStates.find(rec=>rec.id===selectedSavedId);
      updateOperatorDesignerUI();
      if(!saved) {
        calculationStatus.textContent='Select a saved state. Save one in Playground or import an existing JSON file.';
        calculationStateInfo.textContent='No saved state selected.';
        calculationOperationList.textContent='No state selected.';
        Plotly.purge(calculationPlot);
        calculationPlot._operatorDesignerBound = false;
        return;
      }
      const events=saved.state.operationLog;
      calculationStatus.textContent=`Viewing “${saved.name}” · ${events.length} saved preparation operations (read-only). Operator designs are a separate overlay.`;
      calculationStateInfo.textContent='';
      const lines=[`Name: ${saved.name}`,`Saved: ${saved.savedAt}`,`Qubits: ${siteData.length}`,
        `X: ${events.filter(e=>e.type==='X').length} · Z: ${events.filter(e=>e.type==='Z').length} · R: ${events.filter(e=>e.type==='R').length} · R†: ${events.filter(e=>e.type==='Rdag').length}`,
        `CZ: ${events.filter(e=>e.type==='CZ').length} · Aₛ: ${events.filter(e=>e.type==='A').length} · Bₜ: ${events.filter(e=>e.type==='B').length} · P+: ${events.filter(e=>e.type==='P'&&e.sign===1).length} · P−: ${events.filter(e=>e.type==='P'&&e.sign===-1).length} · s+: ${events.filter(e=>e.type==='SP'&&e.sign===1).length} · s−: ${events.filter(e=>e.type==='SP'&&e.sign===-1).length}`];
      for(const line of lines){const p=document.createElement('p');p.textContent=line;calculationStateInfo.appendChild(p);}
      calculationOperationList.textContent='';
      if(!events.length)calculationOperationList.textContent='The saved circuit is empty (reference state).';
      else {
        const list=document.createElement('ol');list.className='state-event-list';
        for(const ev of events.slice(0,1500)){
          const li=document.createElement('li');li.textContent=formatSavedEvent(ev);list.appendChild(li);
        }
        calculationOperationList.appendChild(list);
        if(events.length>1500){const p=document.createElement('p');p.textContent=`Showing first 1,500 of ${events.length} operations.`;calculationOperationList.appendChild(p);}
      }
      const czPairsHere=events.filter(e=>e.type==='CZ').map(e=>e.qubits);
      const cz=buildCZGeometry(czPairsHere);
      const siteGates=new Map();
      for(const ev of events)if(['X','Z','R','Rdag'].includes(ev.type)){
        const id=ev.qubits[0];if(!siteGates.has(id))siteGates.set(id,[]);
        siteGates.get(id).push(ev.type==='Rdag'?'R†':ev.type);
      }
      const visibleGates=[...siteGates].map(([id,gates])=>({site:siteById.get(id),
        text:gates.slice().reverse().join('')})).filter(x=>x.site);
      const latestP=new Map();for(const ev of events)if(ev.type==='P')latestP.set(ev.starId,ev.sign);
      const labelsP=[...latestP].map(([id,sign])=>({star:starById.get(id),sign})).filter(x=>x.star);
      const labelsSP=events.filter(e=>e.type==='SP').map(e=>({tri:semionTriangleById.get(e.spTriangleId),sign:e.sign})).filter(x=>x.tri);
      const xs=siteData.map(s=>s.x),ys=siteData.map(s=>s.y);
      const traces=[
        {type:'scatter',mode:'lines',x:baseEdgeX,y:baseEdgeY,line:{color:'rgba(100,116,139,.65)',width:1.6},showlegend:false,hoverinfo:'skip'},
        {type:'scatter',mode:'lines',x:cz.lineX,y:cz.lineY,line:{color:'#7c3aed',width:3},showlegend:false,hoverinfo:'skip'},
        {type:'scatter',mode:'text',x:cz.labelX,y:cz.labelY,text:cz.labelText,textfont:{size:13,color:'#6d28d9'},showlegend:false,hoverinfo:'skip'},
        {name:'calculation-qubit-nodes',type:'scatter',mode:'markers',x:xs,y:ys,customdata:siteData.map(s=>s.id),marker:{size:14,color:siteData.map(s=>s.color),line:{width:1,color:'#111827'}},hovertemplate:'Qubit %{customdata}<extra></extra>',showlegend:false},
        {name:'calculation-state-labels',customdata:visibleGates.map(x=>x.site.id),type:'scatter',mode:'text',x:visibleGates.map(x=>x.site.x+.18),y:visibleGates.map(x=>x.site.y+.25),text:visibleGates.map(x=>x.text),textfont:{size:16,color:'#111827'},hoverinfo:'skip',showlegend:false},
        {type:'scatter',mode:'text',x:labelsP.map(x=>x.star.center[0]),y:labelsP.map(x=>x.star.center[1]),text:labelsP.map(x=>x.sign===1?'P+':'P−'),textfont:{size:14,color:'#0f172a'},hoverinfo:'skip',showlegend:false},
        {type:'scatter',mode:'text',x:labelsSP.map(x=>x.tri.center[0]),y:labelsSP.map(x=>x.tri.center[1]),text:labelsSP.map(x=>'s'+(x.sign===1?'+':'−')),textfont:{size:16,color:'#0f766e'},hoverinfo:'skip',showlegend:false}
      ];
      // Saved Playground Aₛ/Bₜ gates remain visible in Calculation as
      // read-only preparation marks (distinct from the teal operator draft).
      for(const type of ['A','B']) {
        const counts=new Map();
        for(const ev of events)if(ev.type===type){
          const id=type==='A'?ev.starId:ev.triangleId;
          counts.set(id,(counts.get(id)||0)+1);
        }
        const items=[...counts].map(([id,count])=>({obj:(type==='A'?starById:triangleById).get(id),count})).filter(x=>x.obj);
        const coords=items.map(x=>type==='A'?x.obj.center:operatorTriangleTarget(x.obj));
        if(items.length)traces.push({name:'calculation-state-'+(type==='A'?'stars':'triangles'),type:'scatter',mode:'text',
          x:coords.map(q=>q[0]),y:coords.map(q=>q[1]),
          text:items.map(x=>(type==='A'?'Aₛ':'Bₜ')+(x.count>1?'×'+x.count:'')),
          textfont:{size:14,color:'#475569'},hoverinfo:'skip',showlegend:false});
      }
      const design = buildOperatorDesignerOverlay();
      traces.push(...design.traces);
      const layout={shapes:design.shapes,uirevision:'kagome-calculation-'+saved.id,dragmode:'pan',paper_bgcolor:'white',plot_bgcolor:'white',margin:{l:10,r:10,t:10,b:10},
        xaxis:{visible:false,range:[Math.min(...xs)-1.2,Math.max(...xs)+1.2],scaleanchor:'y',scaleratio:1},
        yaxis:{visible:false,range:[Math.min(...ys)-1.2,Math.max(...ys)+1.2]}};
      Promise.resolve(Plotly.react(calculationPlot,traces,layout,{responsive:true,displayModeBar:false,scrollZoom:true,doubleClick:false}))
        .then(() => {
          if (!calculationPlot._operatorDesignerBound && typeof calculationPlot.on === 'function') {
            calculationPlot.on('plotly_click', handleCalculationOperatorPoint);
            calculationPlot._operatorDesignerBound = true;
          }
          requestAnimationFrame(rResize);
        }).catch(error => { showOperatorDesignerMessage(`Canvas rendering failed: ${error.message}`); });
    }
    function savePlaygroundOperator() {
      const name=stateNameInput.value.trim();
      if (!name) {
        stateNameInput.focus();
        setStatus('Enter a name, then click Save as operator.');
        return;
      }
      if (savedOperators.some(rec=>rec.name.toLocaleLowerCase()===name.toLocaleLowerCase())) {
        stateNameInput.focus();
        setStatus(`An operator named “${name}” already exists. Choose a different operator name.`);
        return;
      }
      // The validator converts a chronological log into a rightmost-first product.
      // Read committed gates only. Finishing a live ribbon could add extra projectors.
      const product=operationLog.length
        ? {order:'chronological',operators:operationLog}
        : {order:'expression',operators:[{type:'I',qubits:[]}]};
      try {
        const record=validateOperatorRecord({name,...product});
        validateOperatorLibraryLinks([...savedOperators,record]);
        savedOperators.push(record);
      } catch (error) {
        setStatus(`Could not save the operator. ${error.message}`);
        return;
      }
      refreshSavedOperators();
      let note='';
      if (pendingCZ!==null) note=' The unfinished CZ still needs a second qubit.';
      else if (isSGuide() && sBasePath.length>=2)
        note=' This captures the open ribbon before the Finish step.';
      setStatus(`Saved “${name}” as an operator. Select it in Calculation under Inner Product or Defined operators.${note}`);
    }
    function saveNamedState() {
      const proposedName = stateNameInput.value.trim();
      const existingRecord = playgroundEditingStateId
        ? savedStates.find(rec => rec.id === playgroundEditingStateId)
        : null;
      const name = proposedName || existingRecord?.name || '';
      if(!name){stateNameInput.focus();setStatus('Enter a name for your state first.');return false;}
      const conflicting = savedStates.find(rec => rec.id !== playgroundEditingStateId && rec.name.toLocaleLowerCase()===name.toLocaleLowerCase());
      if(conflicting){stateNameInput.focus();setStatus(`“${name}” is already saved. Choose a different name.`);return false;}
      // Saving an active s ribbon is a finish action, exactly as switching tools.
      if(isSGuide()){
        const finished=finishSString();
        if(!finished.ok){setStatus(finished.message);return false;}
        clearAnyonGuidance();currentMode='Z';updateActiveModeButtons();render();
      }
      const currentState = snapshot();
      if (existingRecord) {
        existingRecord.name = name;
        existingRecord.savedAt = new Date().toISOString();
        existingRecord.state = deepClone(currentState);
        selectedSavedId = existingRecord.id;
        playgroundEditingStateId = existingRecord.id;
        persistSavedLibrary();
        updateSavedStateDropdown(existingRecord.id);
        stateNameInput.value = name;
        markPlaygroundBaseline();
        setStatus(`Updated “${name}” (${existingRecord.state.operationLog.length} ordered gates) in the library.`);
        return true;
      }
      const record={id:newSavedId(),name,savedAt:new Date().toISOString(),state:deepClone(currentState)};
      savedStates.push(record);selectedSavedId=record.id;playgroundEditingStateId=record.id;
      persistSavedLibrary();updateSavedStateDropdown(record.id);
      setStatus(`Saved “${name}” (${record.state.operationLog.length} ordered gates) to the library. Open Calculation to view it; use Export to download JSON.`);
      stateNameInput.value=name;
      markPlaygroundBaseline();
      return true;
    }
    function exportSavedStates() {
      if(!savedStates.length && !savedOperators.length){setStatus('No states or operator combinations have been saved yet.');return;}
      // Generate the filename at the moment Export is clicked, using the
      // user's browser-local date and time: KSS_YYYYMMDD_HHMMSS.json.
      const now = new Date();
      const pad2 = n => String(n).padStart(2, '0');
      const datePart = `${now.getFullYear()}${pad2(now.getMonth()+1)}${pad2(now.getDate())}`;
      const timePart = `${pad2(now.getHours())}${pad2(now.getMinutes())}${pad2(now.getSeconds())}`;
      const filename = `KSS_${datePart}_${timePart}.json`;
      downloadStateJSON({format:savedCollectionFormat,version:savedStateVersion,lattice:latticeDescriptor,states:savedStates,operators:savedOperators}, filename);
      setStatus(`Exported ${savedStates.length} states and ${savedOperators.length} operator combinations to ${filename}.`);
      calculationStatus.textContent=`Exported ${savedStates.length} states and ${savedOperators.length} operator combinations as ${filename}. Your selections are unchanged.`;
    }
    async function importSavedStatesFile(file) {
      if(!file)return;
      try {
        if(file.size>8*1024*1024)throw Error('File is too large (8 MB maximum).');
        const obj=JSON.parse(await file.text());
        if(obj?.version!==savedStateVersion)throw Error('Unsupported state JSON version.');
        let incoming;
        if(obj.format===savedStateFormat)incoming=[obj.state];
        else if(obj.format===savedCollectionFormat && Array.isArray(obj.states))incoming=obj.states;
        else throw Error('Unrecognized file format. Import a Kagome saved-state JSON file.');
        if(incoming.length>250)throw Error('A file may contain at most 250 saved states.');
        // Validate ALL records before mutating the library (atomic import).
        const validated=incoming.map(record=>validateSavedRecord(record,obj.lattice));
        const incomingOperators = obj.operators === undefined ? [] : obj.operators;
        if (!Array.isArray(incomingOperators) || incomingOperators.length > 250)
          throw Error('Invalid operator library (maximum 250 combinations per file).');
        if (incomingOperators.length && JSON.stringify(obj.lattice) !== latticeDescriptorText)
          throw Error('Operator combinations belong to a different lattice.');
        const validatedOperators = incomingOperators.map(validateOperatorRecord);
        // Two-pass import: allocate fresh IDs, then rewrite intra-file
        // references. This protects existing definitions when IDs collide.
        const importedIds=new Map();
        for(const rec of validatedOperators) {
          if(importedIds.has(rec.id))throw Error('Duplicate operator ID in imported JSON: '+rec.id);
          importedIds.set(rec.id,newOperatorId());
        }
        const occupiedNames=new Set(savedOperators.map(r=>r.name.toLocaleLowerCase()));
        for(const rec of validatedOperators) {
          const oldId=rec.id;rec.id=importedIds.get(oldId);
          let unique=rec.name,counter=2,base=rec.name.slice(0,85);
          while(occupiedNames.has(unique.toLocaleLowerCase()))unique=`${base} (import ${counter++})`;
          rec.name=unique;occupiedNames.add(unique.toLocaleLowerCase());
          for(const ev of rec.operators)if(ev.type==='REF') {
            const translated=importedIds.get(ev.operatorId);
            if(!translated)throw Error(`Imported operator “${rec.name}” refers to missing ID ${ev.operatorId}. Export the complete operator library.`);
            ev.operatorId=translated;
          }
        }
        validateOperatorLibraryLinks([...savedOperators,...validatedOperators]);
        let selected=null;
        for(const rec of validated){
          rec.name=uniqueImportedName(rec.name);rec.id=newSavedId();savedStates.push(rec);selected=rec.id;
        }
        for (const rec of validatedOperators) savedOperators.push(rec);
        selectedSavedId=selected||selectedSavedId;
        persistSavedLibrary();updateSavedStateDropdown(selectedSavedId);
        const message=`Imported ${validated.length} state${validated.length===1?'':'s'} and ${validatedOperators.length} operator combination${validatedOperators.length===1?'':'s'}. Select them in Calculation.`;
        setStatus(message);calculationStatus.textContent=message;
      }catch(error){
        const message=`Import failed: ${error.message}`;
        setStatus(message);calculationStatus.textContent=message;
      }finally {importStatesFile.value='';}
    }
    // ====================================================================
    // Inner Product. Uses the SAME phase-sensitive algebra as the R
    // workbench, but undoes its positive per-projector normalization.
    // Does not mutate Playground, saved snapshots, or R-workbench state.
    // ====================================================================
    function refreshIPStateDropdowns() {
      for (const select of [ipState1Select, ipState2Select]) {
        const previous = select.value;
        select.textContent = '';
        const empty = document.createElement('option');
        empty.value = '';
        empty.textContent = savedStates.length
          ? (select === ipState1Select ? 'Choose |1⟩…' : 'Choose |2⟩…') : 'No saved states yet';
        select.appendChild(empty);
        for (const rec of savedStates) {
          const option = document.createElement('option');
          option.value = rec.id; option.textContent = rec.name;
          select.appendChild(option);
        }
        select.value = savedStates.some(rec => rec.id === previous) ? previous : '';
      }
      invalidateIPResult();
    }
    function ipCurrentOperatorSignature() {
      const rec=savedOperators.find(r=>r.id===ipOperatorSelect.value);
      return rec?JSON.stringify([rec.id,savedOperators.map(r=>[r.id,r.name,r.order,r.operators])]):'I';
    }
    function setIPCalculationButtons(disabled, busyMode=null) {
      ipCalculateBtn.disabled=disabled;
      ipNormalizedBtn.disabled=disabled;
      ipCalculateBtn.textContent=busyMode==='raw'?'Calculating…':'Calculate ⟨2|O|1⟩';
      ipNormalizedBtn.textContent=busyMode==='normalized'?'Calculating…':'Normalized ⟨2|O|1⟩';
    }
    function invalidateIPResult() {
      ipCalculationToken++;
      ipLastReport = null;
      setIPCalculationButtons(!(ipState1Select.value && ipState2Select.value));
      ipResultDiv.removeAttribute('aria-busy');
      ipSelectedOperatorSignature=ipCurrentOperatorSignature();
      const rec=savedOperators.find(r=>r.id===ipOperatorSelect.value);
      try {
        const tokens=rec?validateOperatorRecord(rec).operators:[{type:'I',qubits:[]}];
        renderDesignedOperatorEquation(tokens,ipOperatorEquation);
      } catch(error) {
        setIPCalculationButtons(true);
        ipOperatorEquation.textContent='Invalid saved operator';
        ipResultDiv.textContent=error.message;return;
      }
      ipResultDiv.textContent = !savedStates.length
        ? 'Save or import states, then choose both inputs.'
        : ipCalculateBtn.disabled ? 'Choose two saved states (the same state is allowed).'
        : 'Ready. Choose Calculate ⟨2|O|1⟩ or Normalized ⟨2|O|1⟩. Any previous result has been cleared.';
    }
    function ipCircuitEvents(engine, events) {
      if (!Array.isArray(events)) throw Error('The saved state has no chronological operation list.');
      return events.map((ev, i) => {
        if (!ev || !['X','Z','R','Rdag','CZ','P','SP'].includes(ev.type) || !Array.isArray(ev.qubits))
          throw Error(`Unsupported or malformed operation at position ${i + 1}.`);
        const arity = ev.type === 'CZ' ? 2 : (ev.type === 'P'||ev.type==='SP') ? 0 : 1;
        if (ev.qubits.length !== arity || ev.qubits.some(q => !Number.isInteger(q)))
          throw Error(`Invalid qubit list at operation ${i + 1}.`);
        ev.qubits.forEach(q => engine.index(q));
        if (ev.type === 'CZ' && ev.qubits[0] === ev.qubits[1]) throw Error('CZ needs two different qubits.');
        if (ev.type === 'P') {
          engine.sid(ev.starId);
          if (ev.sign !== 1 && ev.sign !== -1) throw Error('P requires an explicit +1 or −1 outcome.');
        }
        if(ev.type==='SP'){validateSemionTriangle(ev.spTriangleId,ev.starIds);if(![1,-1].includes(ev.sign))throw Error('Invalid s± projector.');}
        // Old JSON may flag a projector as autoTrivial. Re-evaluate it rather
        // than trusting historical display metadata as a physical identity.
        return {type:ev.type,qubits:ev.qubits.slice(),
          ...(ev.type === 'P' ? {starId:ev.starId,sign:ev.sign,autoTrivial:false} : {}),
          ...(ev.type === 'SP' ? {spTriangleId:ev.spTriangleId,starIds:[...ev.starIds],sign:ev.sign}: {})};
      });
    }
    function ipAdjointEvents(events) {
      return events.slice().reverse().map(ev => ({...ev,qubits:ev.qubits.slice(),
        type:ev.type === 'R' ? 'Rdag' : ev.type === 'Rdag' ? 'R' : ev.type}));
    }
    function ipUnitaryResidual(engine, ketEvents, braEvents) {
      // This is an optional certificate, not a guess about an unmatched gate.
      // For the unitary gate set commute X through diagonal phases exactly:
      // O2† O1 = exp(iπ phase8/4) X(offset) i^{q(z)}, q quadratic mod 4.
      const word = [...ketEvents, ...ipAdjointEvents(braEvents)];
      if (word.some(ev => ev.type === 'P'||ev.type==='SP')) return {kind:'projected',
        message:'Projectors are sums, not invertible gates. Their coherent branches and 1/2 factors are contracted symbolically; P†P = P, not I.'};
      const q = new RPhasePolynomial(engine.sites.length);
      let offset = 0n, phase8 = 0;
      for (const ev of word) {
        const a = engine.index(ev.qubits[0]), bit = 1n << BigInt(a);
        const ca = Number((offset >> BigInt(a)) & 1n);
        if (ev.type === 'X') offset ^= bit;
        else if (ev.type === 'Z') q.parity(2, bit, ca);
        else if (ev.type === 'R' || ev.type === 'Rdag') {
          const sign = ev.type === 'R' ? 1 : -1;
          phase8 += sign; q.parity(-sign, bit, ca);
        } else if (ev.type === 'CZ') {
          const b = engine.index(ev.qubits[1]);
          q.product(bit, ca, 1n << BigInt(b), Number((offset >> BigInt(b)) & 1n));
        }
      }
      phase8 = rSymMod8(phase8 + 2 * q.c); q.c = 0;
      const siteID = i => Number(engine.sites[i].id ?? engine.sites[i].site_id);
      const xQubits = rSymIndices(offset).map(siteID);
      if (!offset && !q.adj.some(v => v !== 0n) && q.lin.every(v => !(v & 1))) {
        const zQubits = q.lin.flatMap((v,i) => v === 2 ? [siteID(i)] : []);
        const check = engine.zStringReference(zQubits);
        return {kind:'z-string',phase8,zQubits,...check};
      }
      // X support overlapping an odd number of any B_t sites is an explicit
      // zero-expectation witness. All remaining diagonal factors commute with B_t.
      const witness = engine.triangles.find(t => t.qubits.reduce((p,id) =>
        p ^ Number((offset >> BigInt(engine.index(id))) & 1n), 0));
      const terms = [];
      let termCount = 0;
      for (let i=0;i<q.n;i++) {
        if (q.lin[i]) {termCount++; if (terms.length < 60) terms.push(`${q.lin[i]} z${siteID(i)}`);}
        for (const j of rSymIndices(q.adj[i])) if (j>i) {
          termCount++; if (terms.length < 60) terms.push(`2 z${siteID(i)} z${siteID(j)}`);
        }
      }
      return {kind:'phase-polynomial',phase8,xQubits,triangleWitness:witness?.id ?? null,
        polynomial:terms.join(' + ') || '0',termCount,omittedTerms:Math.max(0,termCount-60)};
    }
    function computeUnnormalizedIP(engine, events1, events2) {
      const ketEvents = ipCircuitEvents(engine, events1);
      const braEvents = ipCircuitEvents(engine, events2);
      const first = engine.run(ketEvents), second = engine.run(braEvents);
      // engine.run uses normalized successful branches internally. Restore
      // |j> = O_j |Omega> by multiplying by sqrt(total success probability).
      // Work in log2 scale to avoid underflow. The P=(I±A)/2 itself is unchanged.
      const rawFirst = engine.copy(first), rawSecond = engine.copy(second);
      if (!rawFirst.dead) engine.scale(rawFirst,first.logSuccess / 2);
      if (!rawSecond.dead) engine.scale(rawSecond,second.logSuccess / 2);
      const exact = engine.innerExact(rawFirst, rawSecond, true); // <second|first>
      if (first.dead || second.dead) exact.reason = 'At least one input is the zero vector (zero-probability projector branch).';
      const normSquared = state => state.dead
        ? {zero:true,power:-Infinity,phase8:0}
        : {zero:false,power:state.logSuccess,phase8:0};
      const norm1 = normSquared(first), norm2 = normSquared(second);
      // Exact Cauchy-Schwarz bound in log-space; no numerical underflow here.
      if (!exact.zero && !exact.aggregate && exact.power > (norm1.power + norm2.power)/2 + 1e-9)
        throw Error('Internal consistency check failed: overlap exceeds the product of input norms.');
      const residual = ipUnitaryResidual(engine, ketEvents, braEvents);
      if (residual.kind === 'z-string') {
        if ((residual.value === 0) !== exact.zero || (!exact.zero &&
            (Math.abs(exact.power)>1e-9 || exact.phase8 !== residual.phase8)))
          throw Error('Residual-Z certificate disagrees with the symbolic contraction.');
      }
      if (residual.triangleWitness != null && !exact.zero)
        throw Error('Triangle anticommutation witness disagrees with the symbolic contraction.');
      return {exact,value:rSymComplex(exact),norm1,norm2,
        zeroInput1:first.dead,zeroInput2:second.dead,
        projectors1:first.projectionLog,projectors2:second.projectionLog,
        ketEvents,braEvents,residual,reference:engine.metadata()};
    }
    function ipExactHTML(result) {
      if (result.zero) return '0';
      if(result.aggregate)return result.text||ipComplexText(result.value)+' (numeric sum)';
      const p = result.power, k = rSymMod8(result.phase8);
      if (p === 0) return ['1','exp(iπ/4)','i','exp(3iπ/4)','−1','exp(5iπ/4)','−i','exp(7iπ/4)'][k];
      const magnitude = `2<sup>${p}</sup>`;
      return k === 0 ? magnitude : `${magnitude} × exp(iπ × ${k}/4)`;
    }
    function ipNumber(value) {
      if (value === 0) return '0';
      if (!Number.isFinite(value)) return String(value);
      return (Math.abs(value) < 1e-6 || Math.abs(value) >= 1e6)
        ? value.toExponential(8) : Number(value.toPrecision(10)).toString();
    }
    function ipComplexText(value) {
      return `${ipNumber(value.re)} ${value.im < 0 ? '−' : '+'} ${ipNumber(Math.abs(value.im))} i`;
    }
    function ipEventText(ev) {
      if (ev.type === 'P') return `P${ev.sign===1?'+':'−'}(A${ev.starId})`;
      if (ev.type === 'SP') return `s${ev.sign===1?'+':'−'}(△${ev.spTriangleId})`;
      return `${ev.type==='Rdag'?'R†':ev.type}(${ev.qubits.map(q=>'q'+q).join(',')})`;
    }
    function ipCircuitText(events) {
      const shown = events.slice(0,160).map(ipEventText);
      return (shown.join(' → ') || 'I') + (events.length > 160 ? ` → … (${events.length} gates total)` : '');
    }
    function ipResidualHTML(residual) {
      if (residual.kind === 'projected') return `<p>${residual.message}</p>`;
      const phase = ipExactHTML({zero:false,power:0,phase8:residual.phase8});
      if (residual.kind === 'z-string') {
        const support = residual.zQubits.map(q=>'Z'+q).join(' · ') || 'I';
        let reason;
        if (!residual.zQubits.length) reason = 'All non-scalar factors cancel: ⟨Ω|I|Ω⟩ = 1. The remaining global phase is retained.';
        else if (residual.triangleProduct) {
          const mask = residual.zQubits.reduce((m,id)=>m ^ qubitBit(id),0n);
          const cert = triangleDecomposition(mask);
          reason = `Z(residual) = ${cert.triangles.map(id=>'B'+id).join(' · ')}; each Bₜ has eigenvalue +1, so the residual expectation is 1.`;
        } else if (residual.witnessStar !== null) reason = `Z(residual) anticommutes with complete star A${residual.witnessStar}. Since A${residual.witnessStar}|Ω⟩ = |Ω⟩, its expectation is exactly 0.`;
        else reason = 'Outside the Bₜ span but equal to +1 in the existing star-generated open-boundary reference sector. This is a boundary-sector choice, not a consequence of Bₜ alone.';
        return `<p>After exact reordering: <strong>O₂† O₁ = ${phase} × ${support}</strong></p><p>${reason}</p>`;
      }
      const support = residual.xQubits.map(q=>'X'+q).join(' · ') || 'I';
      const witness = residual.triangleWitness !== null
        ? `<p>The X support overlaps B${residual.triangleWitness} oddly. This proves the sandwich is zero, even with the diagonal phase factors.</p>`
        : '<p>This residual is evaluated by the full phase-sensitive contraction. Unmatched X, Z, R or CZ factors are not assumed to vanish.</p>';
      return `<p>Exact normal form: O₂† O₁ = ${phase} × (${support}) × i<sup>q(z)</sup>, with z the physical computational-basis bits.</p>
        <pre>q(z) = ${residual.polynomial}${residual.omittedTerms ? ' + … ('+residual.termCount+' terms total)' : ''} (mod 4)</pre>${witness}`;
    }
    function ipProjectorDetails(log, label) {
      if (!log.length) return `<p>${label}: no projectors; norm squared = 1.</p>`;
      const rows = log.slice(0,200).map((p,i) => `${i+1}. ${p.type==='SP'?'s'+(p.sign===1?'+':'−')+' (△'+p.spTriangleId+')':'A'+p.starId}: conditional p = ${ipNumber(p.p)}${p.unreachable?' (unreachable after an earlier zero branch)':''}`);
      if (log.length>200) rows.push(`… ${log.length} projectors total`);
      return `<p>${label}: success probabilities (their product is the unnormalized norm squared).</p><pre>${rows.join('\n')}</pre>`;
    }
    function ipPolynomialWorkingText(poly) {
      const terms = [];
      if (poly.constantMod4) terms.push(String(poly.constantMod4));
      poly.linearMod4.forEach((coefficient, i) => {
        if (coefficient) terms.push(`${coefficient === 1 ? '' : coefficient + '·'}x${i}`);
      });
      for (const [i, j] of poly.quadraticCoefficient2) terms.push(`2·x${i}·x${j}`);
      if (!terms.length) return '0';
      const lines = [];
      for (let i = 0; i < terms.length; i += 8) lines.push(terms.slice(i, i + 8).join(' + '));
      return lines.join('\n  + ');
    }

    function ipContractionWorkingHTML(exact, label) {
      const title = rEscape(label || 'Contraction');
      const red = exact.reduction;
      if (!red) {
        const reason = exact.reason || (exact.zero
          ? 'An input is the zero vector (a zero-probability projector branch), so the contraction is zero before a phase sum is formed.'
          : 'Detailed contraction data were not requested for this result.');
        return `<section class="ip-contraction-working"><p><strong>${title} = ${ipExactHTML(exact)}</strong></p><p>${rEscape(reason)}</p></section>`;
      }
      const free = red.freeVariables;
      const prefactor = ipExactHTML({zero:false, power:red.prefactorPower, phase8:red.prefactorPhase8});
      const gauss = ipExactHTML(red.gaussSum);
      const variables = free === 0 ? 'There are no free variables; the sum contains one constant term.'
        : `${free === 1 ? 'x0 is an independent binary summation variable' : `x0, …, x${free - 1} are independent binary summation variables`} with values in {0,1}. These are summation labels, not physical qubit IDs.`;
      const sum = `∑<sub>x ∈ {0,1}<sup>${rEscape(free)}</sup></sub> i<sup>q(x)</sup>`;
      const alignment = red.groundSignAlignmentStars.length;
      const counts = `${red.originalVariables} binary variables before matching; ${red.affineConstraintRank} independent matching constraints; ${free} free variables remain. Ground-state signs aligned using ${alignment} star factor${alignment === 1 ? '' : 's'}.`;
      let html = `<section class="ip-contraction-working"><p><strong>${title}</strong></p>
        <p>${rEscape(counts)}</p><p>${rEscape(variables)}</p>
        <pre style="max-height:20rem;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere">q(x) = ${rEscape(ipPolynomialWorkingText(red.reducedPolynomial))} (mod 4)</pre>
        <p>Exact phase sum: ${sum} = ${gauss}.</p>
        <p>${title} = (${prefactor}) × ${sum}<br>
        = (${prefactor}) × (${gauss}) = <strong>${ipExactHTML(exact)}</strong>.</p>`;
      if (red.gaussSum.zero) html += '<p>The phases in this binary sum cancel exactly, giving a zero contraction.</p>';
      return html + '</section>';
    }

    function ipReportHTML(report, name1, name2) {
      const ex = report.exact;
      const red = ex.reduction;
      const meta = report.reference;
      const underflow = !ex.zero && report.value.re===0 && report.value.im===0;
      let html = `<p>|1⟩: <strong>${rEscape(name1)}</strong> &nbsp; |2⟩: <strong>${rEscape(name2)}</strong></p>
        <div class="ip-value">⟨2|1⟩ = ${ipExactHTML(ex)}</div>
        <p>Complex value ≈ <strong>${ipComplexText(report.value)}</strong>${underflow?' (numeric underflow; the exact expression above is nonzero)':''}</p>
        <div class="ip-norms"><span>⟨1|1⟩ = ${ipExactHTML(report.norm1)}</span><span>⟨2|2⟩ = ${ipExactHTML(report.norm2)}</span></div>
        <p class="ip-note">No division by either norm. Saved Playground projections use normalized branches; this calculation removes those extra positive normalization factors, while retaining every projector’s 1/2.</p>`;
      if (report.zeroInput1 || report.zeroInput2) html += '<p class="ip-note">A zero input gives inner product 0. A normalized overlap for that input would be undefined.</p>';
      html += `<details open><summary>Operator order and residual</summary>
        <p>For chronological gates G₁ → … → Gₙ, O = Gₙ … G₁. The bra reverses the order and adjoints every gate. R† = exp(−iπZ/4); X, Z, CZ and P± are Hermitian.</p>
        <p>O₁, applied to |Ω⟩:</p><pre>${ipCircuitText(report.ketEvents)}</pre>
        <p>Then O₂† (rightmost factor acts first):</p><pre>${ipCircuitText(ipAdjointEvents(report.braEvents))}</pre>
        ${ipResidualHTML(report.residual)}</details>`;
      html += '<details open><summary>Symbolic contraction and reference state</summary>';
      if (red) html += `<p>Ground-state signs aligned using ${red.groundSignAlignmentStars.length} star factor(s). ${ex.variables} binary variables, ${ex.rank} matching constraints, ${ex.freeVariables} free variables; the quadratic Gauss sum is evaluated algebraically, not by enumerating state amplitudes.</p>
        <p>Prefactor: ${ipExactHTML({zero:false,power:red.prefactorPower,phase8:red.prefactorPhase8})}; Gauss sum: ${ipExactHTML(red.gaussSum)}.</p>`;
      else html += `<p>${rEscape(ex.reason || 'Exact orthogonality detected before the phase sum.')}</p>`;
      html += `<p>Reference: normalized ∏ₛ(I + Aₛ)|0…0⟩ using ${meta.completeStars} independent complete stars on ${meta.physicalQubits} qubits—the same reference as the R workbench.</p>
        <p>The reference fixes ${meta.extraDiagonalConstraints} additional diagonal constraints beyond the ${meta.triangleRank} independent Bₜ constraints. A residual outside the Bₜ span is not automatically zero.</p>
        <p>For R = exp(+iπZ/4), ⟨R⟩ = (1 + i⟨Z⟩)/√2. In particular, ⟨Z⟩ = 0 gives ⟨R⟩ = 1/√2, not 0.</p></details>`;
      if (report.projectors1.length || report.projectors2.length) html += `<details open><summary>Projector weights</summary>${ipProjectorDetails(report.projectors1,'State 1')}${ipProjectorDetails(report.projectors2,'State 2')}</details>`;
      return html;
    }
    // ====================================================================
    // Saved-expression matrix elements. The existing RSymbolicEngine stays
    // unchanged. We expand SUMS of operator words, never physical amplitudes
    // or projector branches. Each word uses the same exact quadratic engine.
    // Scalars are exact Gaussian rationals; results lie in Q(sqrt(2), i).
    // ====================================================================
    function ipRational(n, d=1n) {
      if (d===0n) throw Error('Division by zero in the saved operator.');
      if (n===0n) return {n:0n,d:1n};
      if (d<0n) {n=-n;d=-d;}
      let a=n<0n?-n:n,b=d;
      while (b) {const r=a%b;a=b;b=r;}
      n/=a;d/=a;
      if ((n<0n?-n:n).toString(2).length+d.toString(2).length>131072)
        throw Error('Exact coefficients are too large. Simplify the saved expression.');
      return {n,d};
    }
    function ipRatAdd(a,b) {return ipRational(a.n*b.d+b.n*a.d,a.d*b.d);}
    function ipRatMultiply(a,b) {return ipRational(a.n*b.n,a.d*b.d);}
    function ipRatNegate(a) {return {n:-a.n,d:a.d};}
    function ipCRational(re=ipRational(0n),im=ipRational(0n)) {return {re,im};}
    function ipCRZero(a) {return !a.re.n && !a.im.n;}
    function ipCRAdd(a,b) {return ipCRational(ipRatAdd(a.re,b.re),ipRatAdd(a.im,b.im));}
    function ipCRNegate(a) {return ipCRational(ipRatNegate(a.re),ipRatNegate(a.im));}
    function ipCRMultiply(a,b) {
      return ipCRational(
        ipRatAdd(ipRatMultiply(a.re,b.re),ipRatNegate(ipRatMultiply(a.im,b.im))),
        ipRatAdd(ipRatMultiply(a.re,b.im),ipRatMultiply(a.im,b.re)));
    }
    function ipCRInverse(a) {
      const d=ipRatAdd(ipRatMultiply(a.re,a.re),ipRatMultiply(a.im,a.im));
      if(!d.n) throw Error('Division by zero is not allowed.');
      const inverse=ipRational(d.d,d.n);
      return ipCRational(ipRatMultiply(a.re,inverse),ipRatNegate(ipRatMultiply(a.im,inverse)));
    }
    function ipCRScalar(value) {
      const {real,imag}=operatorScalarComponents(value);
      return ipCRational(ipRatScalar(real),ipRatScalar(imag));
    }
    function ipCRText(a) {
      const real=ipRatText(a.re),imag=ipRatText(a.im);
      if(!a.im.n)return real;
      if(!a.re.n)return imag==='1'?'i':imag==='-1'?'-i':imag+'i';
      const negative=a.im.n<0n,abs={n:negative?-a.im.n:a.im.n,d:a.im.d};
      return `${real} ${negative?'−':'+'} ${abs.n===abs.d?'':ipRatText(abs)}i`;
    }
    function ipRatScalar(value) {
      const text=canonicalRealOperatorScalar(value);
      let [mantissa,exponent='0']=text.split('e');
      const negative=mantissa.startsWith('-');
      if (negative) mantissa=mantissa.slice(1);
      const [whole,frac='']=mantissa.split('.');
      let n=BigInt(whole+frac);if (negative)n=-n;
      const scale=Number(exponent)-frac.length;
      return scale>=0?ipRational(n*10n**BigInt(scale)):ipRational(n,10n**BigInt(-scale));
    }
    function ipRatText(a) {return a.d===1n?String(a.n):`${a.n}/${a.d}`;}
    function ipRatJSON(a) {return {numerator:String(a.n),denominator:String(a.d)};}
    function ipRatNumber(a) {
      if (!a.n) return 0;
      const negative=a.n<0n,n=negative?-a.n:a.n;
      const ns=Math.max(0,n.toString(2).length-54),ds=Math.max(0,a.d.toString(2).length-54);
      const mantissa=Number(n>>BigInt(ns))/Number(a.d>>BigInt(ds));
      // Split large exponents to avoid premature overflow/underflow where
      // the mantissa would otherwise bring the final result back in range.
      const e=ns-ds;
      const value=e>1023?(mantissa*2**(e-1023))*2**1023:
        e< -1022?(mantissa*2**(e+1022))*2**-1022:mantissa*2**e;
      return negative?-value:value;
    }
    function ipExactSumZero() {return Array.from({length:4},()=>ipRational(0n));}
    function ipAddExactTerm(sum, coefficient, exact) {
      if (ipCRZero(coefficient) || exact.zero) return;
      if(exact.aggregate){for(const part of exact.terms)ipAddExactTerm(sum,coefficient,part);return;}
      const h=Math.round(2*exact.power),phase=rSymMod8(exact.phase8);
      if (!Number.isSafeInteger(h) || Math.abs(h-2*exact.power)>1e-8 || Math.abs(h)>131000)
        throw Error('Unsupported exact power in the symbolic result.');
      const odd=phase%2,exponent=h-odd,power=Math.floor(exponent/2);
      const root=exponent-2*power; // 0: rational; 1: sqrt(2) coefficient
      const dyadic=power>=0?ipRational(1n<<BigInt(power)):ipRational(1n,1n<<BigInt(-power));
      const signs=[[1,0],[1,1],[0,1],[-1,1],[-1,0],[-1,-1],[0,-1],[1,-1]][phase];
      const rotated=ipCRMultiply(coefficient,ipCRational(ipRational(BigInt(signs[0])),ipRational(BigInt(signs[1]))));
      sum[root]=ipRatAdd(sum[root],ipRatMultiply(rotated.re,dyadic));
      sum[2+root]=ipRatAdd(sum[2+root],ipRatMultiply(rotated.im,dyadic));
    }
    function ipRealExactText(a,b) {
      const parts=[];
      for(const [r,radical] of [[a,false],[b,true]]) {
        if(!r.n)continue;
        const negative=r.n<0n,abs={n:negative?-r.n:r.n,d:r.d};
        let body=radical?(abs.n===abs.d?'√2':`${ipRatText(abs)} × √2`):ipRatText(abs);
        parts.push((parts.length?(negative?' − ':' + '):(negative?'−':''))+body);
      }
      return parts.join('')||'0';
    }
    function ipExactSumResult(sum) {
      const real=ipRealExactText(sum[0],sum[1]),imag=ipRealExactText(sum[2],sum[3]);
      const realZero=!sum[0].n&&!sum[1].n,imagZero=!sum[2].n&&!sum[3].n;
      const text=imagZero?real:realZero?(imag==='1'?'i':imag==='−1'?'−i':`(${imag}) i`):`${real} + (${imag}) i`;
      return {kind:'rational-radical',zero:realZero&&imagZero,text,
        // a + b sqrt(2) + i (c + d sqrt(2)); all coefficients exact rationals.
        coefficients:{a:ipRatJSON(sum[0]),b:ipRatJSON(sum[1]),c:ipRatJSON(sum[2]),d:ipRatJSON(sum[3])},
        value:{re:ipRatNumber(sum[0])+Math.SQRT2*ipRatNumber(sum[1]),
          im:ipRatNumber(sum[2])+Math.SQRT2*ipRatNumber(sum[3])}};
    }
    function ipCompileOperatorExpression(ast, maxTerms=256, library=savedOperators) {
      const references=validateOperatorLibraryLinks(library);
      const parsed=new Map();
      let products=0;
      const one=()=>ipCRational(ipRational(1n));
      const singleton=(coefficient,factors=[])=>new Map(!ipCRZero(coefficient)?[[JSON.stringify(factors),{coefficient,factors}]]:[]);
      function add(out,term,negative=false) {
        const key=JSON.stringify(term.factors),coefficient=negative?ipCRNegate(term.coefficient):term.coefficient;
        const combined=out.has(key)?ipCRAdd(out.get(key).coefficient,coefficient):coefficient;
        if(!ipCRZero(combined))out.set(key,{coefficient:combined,factors:term.factors});else out.delete(key);
        if(out.size>maxTerms)throw Error(`This expression expands beyond ${maxTerms} distinct ordered terms. Split it into smaller saved operators; no partial result is returned.`);
      }
      function compile(node,trail=[]) {
        if(node.kind==='atom') {
          if(node.event.type==='REF') {
            const id=node.event.operatorId,record=references.get(id);
            if(!record)throw Error('Missing defined operator: '+id);
            if(trail.includes(id))throw Error('Circular operator reference: '+record.name);
            if(trail.length>=64)throw Error('Operator references are nested too deeply.');
            let nested=parsed.get(id);
            if(!nested){nested=parseOperatorExpression(validateOperatorRecord(record).operators);parsed.set(id,nested);}
            return compile(nested,[...trail,id]);
          }
          if(node.event.type==='SP') {
            const loop=semionLoopAt(validateSemionTriangle(node.event.spTriangleId,node.event.starIds));
            const out=new Map();
            for(let power=0;power<4;power++) {
              const coeff=ipCRational(ipRational(BigInt(node.event.sign===-1&&(power%2)?-1:1),4n));
              const factors=Array.from({length:power},()=>loop.slice().reverse()).flat();
              add(out,{coefficient:coeff,factors});
            }
            return out;
          }
          return singleton(one(),node.event.type==='I'?[]:[node.event]);
        }
        if(node.kind==='scalar')return singleton(ipCRScalar(node.value));
        if(node.kind==='group')return compile(node.child,trail);
        if(node.kind==='signed'||node.kind==='divide') {
          const out=compile(node.kind==='signed'?node.child:node.numerator,trail);
          let factor=one();
          if(node.kind==='signed') {if(node.signs.filter(s=>s==='-').length%2)factor=ipCRational(ipRational(-1n));}
          else factor=ipCRInverse(ipCRScalar(node.value));
          for(const term of out.values())term.coefficient=ipCRMultiply(term.coefficient,factor);
          return out;
        }
        if(node.kind==='sum') {
          const out=new Map();
          node.terms.forEach((child,i)=>{for(const term of compile(child,trail).values())add(out,term,i>0&&node.signs[i-1]==='-');});
          return out;
        }
        if(node.kind==='product') {
          let out=singleton(one());
          for(const child of node.factors) {
            const right=compile(child,trail),next=new Map();
            for(const leftTerm of out.values())for(const rightTerm of right.values()) {
              if(++products>100000)throw Error('Operator expansion is too large. Split the expression into smaller saved operators.');
              add(next,{coefficient:ipCRMultiply(leftTerm.coefficient,rightTerm.coefficient),
                factors:[...leftTerm.factors,...rightTerm.factors]});
            }
            out=next;
          }
          return out;
        }
        throw Error('Unsupported saved-operator expression.');
      }
      return [...compile(ast).values()];
    }
    function ipApplyRawOperator(engine,state,ev) {
      if(state.dead)return;
      if(state.composite && (ev.type==='P'||ev.type==='Y')) {
        for(const part of state.parts)ipApplyRawOperator(engine,part,ev);
        return;
      }
      // Only this temporary copy is modified. No normalize/project call is
      // made for O: P=(I +/- A)/2 must act linearly, including a zero branch.
      if(ev.type==='P') {
        const sid=engine.sid(ev.starId),f=engine.residual(state,sid);
        const h=state.poly.grow(),bit=1n<<BigInt(h);
        state.poly.product(bit,0,f.mask,f.c^(ev.sign===-1?1:0));
        state.t[sid]^=bit;state.logScale-=1;
        state.history.push({...ev,qubits:[]});
      } else if(ev.type==='Y') {
        // Y=i X Z: Z acts first, then X, with the indispensable global i.
        engine.gate(state,{type:'Z',qubits:[...ev.qubits]});
        engine.gate(state,{type:'X',qubits:[...ev.qubits]});
        state.phase8=rSymMod8(state.phase8+2);
      } else if(ev.type==='B') {
        const triangle=engine.triangles.find(t=>t.id===ev.triangleId);
        if(!triangle)throw Error('Unknown triangle '+ev.triangleId);
        for(const q of triangle.qubits)engine.gate(state,{type:'Z',qubits:[q]});
      } else if(ev.type!=='I') engine.gate(state,{...ev,qubits:[...ev.qubits]});
    }
    function* ipMatrixElementSteps(engine,events1,events2,operatorRecord=null,operatorLibrary=savedOperators) {
      // Default I retains the original independent residual certificate.
      if(operatorRecord===null) {
        const report=computeUnnormalizedIP(engine,events1,events2),sum=ipExactSumZero();
        ipAddExactTerm(sum,ipCRational(ipRational(1n)),report.exact);
        const exact=ipExactSumResult(sum);
        return {...report,identityReport:report,operatorName:'I',operatorTeX:'I',operatorTokens:[{type:'I',qubits:[]}],
          exactSum:exact,value:exact.value,termCount:1,terms:[{coefficient:'1',word:'I',exact:report.exact,weightedExact:exact}],
          method:'Identity operator: original unnormalized inner product'};
      }
      const rec=validateOperatorRecord(operatorRecord),ast=parseOperatorExpression(rec.operators);
      const terms=ipCompileOperatorExpression(ast,256,operatorLibrary);
      const ketEvents=ipCircuitEvents(engine,events1),braEvents=ipCircuitEvents(engine,events2);
      const first=engine.run(ketEvents),second=engine.run(braEvents);
      const rawFirst=engine.copy(first),rawSecond=engine.copy(second);
      if(!first.dead)engine.scale(rawFirst,first.logSuccess/2);
      if(!second.dead)engine.scale(rawSecond,second.logSuccess/2);
      const norm=state=>state.dead?{zero:true,power:-Infinity,phase8:0}:{zero:false,power:state.logSuccess,phase8:0};
      const norm1=norm(first),norm2=norm(second),sum=ipExactSumZero(),termResults=[];
      yield {completed:0,total:terms.length};
      for(let i=0;i<terms.length;i++) {
        const term=terms[i];
        const acted=engine.copy(rawFirst);
        for(let j=term.factors.length-1;j>=0;j--)ipApplyRawOperator(engine,acted,term.factors[j]);
        const exact=engine.innerExact(acted,rawSecond,true); // retain working for every <2|word|1>
        // Every individual primitive is unitary or a norm <= 1 projector.
        // The SUM can exceed this bound (e.g. O=3I), and is not constrained.
        if(!exact.zero && !exact.aggregate && exact.power>(norm1.power+norm2.power)/2+1e-9)
          throw Error('Internal consistency check failed for one operator word.');
        ipAddExactTerm(sum,term.coefficient,exact);
        const contribution=ipExactSumZero();
        ipAddExactTerm(contribution,term.coefficient,exact);
        termResults.push({coefficient:ipCRText(term.coefficient),
          word:term.factors.map(formatDesignedOperator).join(' ')||'I',
          factors:term.factors.map(ev=>({...ev,qubits:[...ev.qubits]})),exact,
          weightedExact:ipExactSumResult(contribution)});
        yield {completed:i+1,total:terms.length};
      }
      const exactSum=ipExactSumResult(sum);
      return {operatorName:rec.name,operatorTeX:operatorExpressionTeX(ast),operatorTokens:rec.operators,
        exactSum,value:exactSum.value,norm1,norm2,zeroInput1:first.dead,zeroInput2:second.dead,
        projectors1:first.projectionLog,projectors2:second.projectionLog,ketEvents,braEvents,
        termCount:terms.length,terms:termResults,reference:engine.metadata(),
        method:'Ordered expression expansion with exact complex rational coefficients and phase-polynomial contractions'};
    }
    function computeUnnormalizedMatrixElement(engine,events1,events2,operatorRecord=null,operatorLibrary=savedOperators) {
      const steps=ipMatrixElementSteps(engine,events1,events2,operatorRecord,operatorLibrary);
      for(;;){const next=steps.next();if(next.done)return next.value;}
    }
    function normalizeMatrixElementReport(report) {
      // Only normalize the two ORIGINAL inputs, never O|1> or individual
      // operator terms. Keep the raw numerator and raw norms for inspection.
      // The symbolic engine stores squared norms as exact powers of two.
      // Rescale the rational/radical coefficients before numeric conversion:
      // directly multiplying tiny floating-point norms can underflow to 0.
      const base={...report,normalized:true,
        unnormalizedExactSum:report.exactSum,unnormalizedValue:report.value};
      if(report.norm1.zero || report.norm2.zero) {
        return {...base,normalizationUndefined:true,
          normalizationDenominator:{zero:true,power:-Infinity,phase8:0},
          exactSum:null,value:null};
      }
      for(const norm of [report.norm1,report.norm2]) {
        if(!Number.isFinite(norm.power) || rSymMod8(norm.phase8)!==0)
          throw Error('Input norm squared must be a finite positive-real symbolic value.');
      }
      const denominatorPower=(report.norm1.power+report.norm2.power)/2;
      const sum=ipExactSumZero();
      for(const [i,key] of ['a','b','c','d'].entries()) {
        const coefficient=report.exactSum.coefficients[key];
        ipAddExactTerm(sum,
          ipCRational(ipRational(BigInt(coefficient.numerator),BigInt(coefficient.denominator))),
          {zero:false,power:-denominatorPower+(i%2?0.5:0),phase8:i>=2?2:0});
      }
      const exactSum=ipExactSumResult(sum);
      return {...base,normalizationUndefined:false,
        normalizationDenominator:{zero:false,power:denominatorPower,phase8:0},
        exactSum,value:exactSum.value};
    }
    function refreshIPOperatorDropdown() {
      const previous=ipOperatorSelect.value;
      ipOperatorSelect.textContent='';
      const identity=document.createElement('option');identity.value='';identity.textContent='I (identity)';
      ipOperatorSelect.appendChild(identity);
      for(const rec of savedOperators) {
        const option=document.createElement('option');option.value=rec.id;option.textContent=rec.name;
        ipOperatorSelect.appendChild(option);
      }
      ipOperatorSelect.value=savedOperators.some(r=>r.id===previous)?previous:'';
      if(ipSelectedOperatorSignature!==ipCurrentOperatorSignature())invalidateIPResult();
    }
    function ipMatrixReportHTML(report,name1,name2) {
      const meta=report.reference;
      let html=`<p>|1⟩: <strong>${rEscape(name1)}</strong> &nbsp; |2⟩: <strong>${rEscape(name2)}</strong> &nbsp; O: <strong>${rEscape(report.operatorName)}</strong></p>`;
      const normHTML=`<div class="ip-norms"><span>⟨1|1⟩ = ${ipExactHTML(report.norm1)}</span><span>⟨2|2⟩ = ${ipExactHTML(report.norm2)}</span></div>`;
      if(report.normalizationUndefined) {
        html+='<div class="ip-error">Normalized ⟨2|O|1⟩ is undefined: at least one input state has zero norm.</div>'+normHTML;
        html+='<details open class="calculation-working"><summary>Working</summary><p>At least one input is the zero vector, so ⟨2|O|1⟩ = 0.</p><div class="expectation-equation">√(⟨2|2⟩ ⟨1|1⟩) = 0; normalized result = 0/0, which is undefined.</div>';
        if(report.projectors1.length||report.projectors2.length)html+=ipProjectorDetails(report.projectors1,'State 1')+ipProjectorDetails(report.projectors2,'State 2');
        html+='</details>';
        return html;
      }
      const ex=report.exactSum;
      const underflow=!ex.zero&&report.value.re===0&&report.value.im===0;
      const overflow=!Number.isFinite(report.value.re)||!Number.isFinite(report.value.im);
      const label=report.normalized?'Normalized ⟨2|O|1⟩':'⟨2|O|1⟩';
      html+=`<div class="ip-value">${label} = ${rEscape(ex.text)}</div>
        <p>${overflow?'The value exceeds floating-point display range; use the exact expression above.':`Complex value ≈ <strong>${ipComplexText(report.value)}</strong>${underflow?' (numeric underflow; the exact result above is nonzero)':''}`}</p>`+normHTML;
      if(report.normalized) {
        html+=`<p>⟨2|O|1⟩ / √(⟨2|2⟩ ⟨1|1⟩): numerator = ${rEscape(report.unnormalizedExactSum.text)}; denominator = ${ipExactHTML(report.normalizationDenominator)}.</p>
          <p class="ip-note">Divides only by the original input norms. O is not normalized: its scalar coefficients and every projector’s 1/2 are retained. With identical inputs this is ⟨ψ|O|ψ⟩ / ⟨ψ|ψ⟩. Saved states and the operator draft are unchanged.</p>`;
      } else {
        html+='<p class="ip-note">Evaluates ⟨Ω|O₂† O O₁|Ω⟩. No division by either input norm. Every P± in the states or in O keeps its 1/2; O is not postselected or renormalized. Saved states and the operator draft are unchanged.</p>';
      }
      if(report.zeroInput1||report.zeroInput2)html+='<p class="ip-note">An input is the zero vector, so this matrix element is exactly zero.</p>';
      html+=`<details open class="calculation-working"><summary>Working</summary>
        <div class="expectation-equation">|1⟩ = O₁|Ω⟩, |2⟩ = O₂|Ω⟩<br>O = ∑ₜ cₜ Wₜ<br>⟨2|O|1⟩ = ∑ₜ cₜ ⟨Ω|O₂† Wₜ O₁|Ω⟩</div>
        <p>Each Wₜ is an ordered operator product; its rightmost factor acts first. The bra reverses the preparation order and adjoints each gate. Complex coefficients multiply the term results before summing.</p>
        ${report.normalized?'<p>The terms below form the unnormalized numerator; their exact sum is divided once by the common input-norm denominator shown above.</p>':''}`;
      if(!report.termCount)html+='<p>The expression cancels exactly to the zero operator before contraction.</p>';
      for(const [i,term] of report.terms.entries()) {
        const contribution=term.weightedExact?.text || `${term.coefficient} × (${ipComplexText(rSymComplex(term.exact))})`;
        html+=`<details ${i===0?'open':''} class="ip-term-working"><summary>Term ${i+1}: (${rEscape(term.coefficient)}) × ⟨2|${rEscape(term.word)}|1⟩ = ${rEscape(contribution)}</summary>`;
        if(report.identityReport && i===0)html+=ipResidualHTML(report.identityReport.residual);
        if(term.factors?.length)html+=`<p>W${i+1}, chronological application:</p><pre>${rEscape(term.factors.slice().reverse().map(formatDesignedOperator).join(' → '))}</pre>`;
        html+=ipContractionWorkingHTML(term.exact,`⟨2|W${i+1}|1⟩`);
        html+=`<p>Weighted contribution = (${rEscape(term.coefficient)}) × (${ipExactHTML(term.exact)}) = <strong>${rEscape(contribution)}</strong>.</p></details>`;
      }
      const rawSum=report.normalized?report.unnormalizedExactSum:report.exactSum;
      html+=`<p><strong>Sum of all ${report.termCount} weighted contribution${report.termCount===1?'':'s'}: ⟨2|O|1⟩ = ${rEscape(rawSum.text)}.</strong></p>`;
      if(report.normalized)html+=`<div class="expectation-equation">Normalized ⟨2|O|1⟩ = (${rEscape(rawSum.text)}) / (${ipExactHTML(report.normalizationDenominator)}) = <strong>${rEscape(report.exactSum.text)}</strong></div>`;
      html+=`<p>O₁, chronological preparation:</p><pre>${ipCircuitText(report.ketEvents)}</pre>
        <p>O₂†, chronological application after O:</p><pre>${ipCircuitText(ipAdjointEvents(report.braEvents))}</pre></details>`;
      html+=`<details open><summary>Smart expectation method and reference state</summary>
        <p>Each ordered term uses the existing R-symbol engine: affine-support matching and an exact quadratic phase-polynomial Gauss sum, without enumerating physical state amplitudes. Projector branches stay symbolic, not expanded into separate vectors. Real and imaginary scalar components are retained as exact fractions, and term results are summed exactly in Q(√2, i).</p>
        <p>Y = iXZ, including its global i; Bₜ is the product of the triangle’s three Z operators; Aₛ uses the complete X/CZ star. P†P = P, not I. A zero projector contribution is kept as zero, not treated as an error.</p>
        <p>Reference: normalized ∏ₛ(I + Aₛ)|0…0⟩, with ${meta.completeStars} independent complete stars on ${meta.physicalQubits} qubits, identical to the R workbench. Products of Bₜ are +1 on this reference; unmatched factors are not automatically set to zero.</p>
        <p>Up to 256 distinct ordered terms after expanding sums are supported. Larger expressions produce an explicit error, never a partial answer.</p></details>`;
      if(report.projectors1.length||report.projectors2.length)html+=`<details open><summary>Input-state projector weights</summary>${ipProjectorDetails(report.projectors1,'State 1')}${ipProjectorDetails(report.projectors2,'State 2')}</details>`;
      return html;
    }
    function calculateSavedIP(normalized=false) {
      normalized=normalized===true;
      const one=savedStates.find(r=>r.id===ipState1Select.value);
      const two=savedStates.find(r=>r.id===ipState2Select.value);
      const selected=savedOperators.find(r=>r.id===ipOperatorSelect.value);
      if(!one||!two){invalidateIPResult();return;}
      if(ipOperatorSelect.value&&!selected){refreshIPOperatorDropdown();return;}
      const token=++ipCalculationToken;
      const events1=deepClone(one.state.operationLog),events2=deepClone(two.state.operationLog);
      const record=selected?deepClone(selected):null,operatorLibrary=deepClone(savedOperators),name1=one.name,name2=two.name;
      setIPCalculationButtons(true,normalized?'normalized':'raw');
      ipResultDiv.setAttribute('aria-busy','true');
      ipResultDiv.textContent=normalized?'Contracting ⟨2|O|1⟩ and computing the original input-norm denominator…':'Contracting ⟨2|O|1⟩ with exact phases and unnormalized projector weights…';
      let steps=null;
      // Yield between ordered terms so selection changes can cancel old work.
      // Only copied records and temporary symbolic states are touched.
      function batch() {
        if(token!==ipCalculationToken){steps?.return();return;}
        try {
          if(!ipExactEngine)ipExactEngine=new RSymbolicEngine(siteData,starData,triangleData);
          if(!steps)steps=ipMatrixElementSteps(ipExactEngine,events1,events2,record,operatorLibrary);
          const start=performance.now();
          for(;;) {
            const next=steps.next();
            if(next.done) {
              if(token!==ipCalculationToken)return;
              ipLastReport=normalized?normalizeMatrixElementReport(next.value):next.value;
              ipResultDiv.innerHTML=ipMatrixReportHTML(ipLastReport,name1,name2);
              setIPCalculationButtons(false);
              ipResultDiv.removeAttribute('aria-busy');requestAnimationFrame(rResize);return;
            }
            ipResultDiv.textContent=`Contracting ordered terms: ${next.value.completed} / ${next.value.total}…`;
            if(performance.now()-start>20){setTimeout(batch,0);return;}
          }
        } catch(error) {
          if(token!==ipCalculationToken)return;
          steps?.return();ipLastReport=null;
          ipResultDiv.innerHTML=`<p class="ip-error">Matrix element could not be evaluated: ${rEscape(error.message)}</p>`;
          setIPCalculationButtons(false);
          ipResultDiv.removeAttribute('aria-busy');requestAnimationFrame(rResize);
        }
      }
      setTimeout(batch,20);
    }
    ipOperatorSelect.addEventListener('change',invalidateIPResult);
    ipState1Select.addEventListener('change',invalidateIPResult);
    ipState2Select.addEventListener('change',invalidateIPResult);
    ipCalculateBtn.addEventListener('click',()=>calculateSavedIP(false));
    ipNormalizedBtn.addEventListener('click',()=>calculateSavedIP(true));
    ipResultDiv.addEventListener('toggle',()=>requestAnimationFrame(rResize),true);

    playgroundTabBtn.addEventListener('click',()=>changeWorkspaceTab('playground'));
    calculationTabBtn.addEventListener('click',()=>changeWorkspaceTab('calculation'));
    calculationSelect.addEventListener('change',()=>{
      selectedSavedId=calculationSelect.value||null;
      operatorPendingCZ=null;
      renderSavedCalculation();
    });
    saveStateBtn.addEventListener('click',saveNamedState);
    document.getElementById('save-as-operator-btn').addEventListener('click',savePlaygroundOperator);
    playgroundStateSelect.addEventListener('change', handlePlaygroundStateSelectionChange);
    stateNameInput.addEventListener('keydown',ev=>{
      if(ev.key==='Enter'){ev.preventDefault();saveNamedState();}
    });
    exportStatesBtn.addEventListener('click',exportSavedStates);
    importStatesBtn.addEventListener('click',()=>importStatesFile.click());
    document.getElementById('calculation-import-btn').addEventListener('click',()=>importStatesFile.click());
    document.getElementById('calculation-export-btn').addEventListener('click',exportSavedStates);
    importStatesFile.addEventListener('change',()=>importSavedStatesFile(importStatesFile.files?.[0]));
    restoreSavedLibrary();
    blankPlaygroundState = deepClone(snapshot());
    markPlaygroundBaseline();
    updateSavedStateDropdown();
    updatePlaygroundStateDropdown();

    function handleSave() {
      const now = new Date();
      const filename =
        "kagome_lattice_" +
        now.getFullYear() +
        String(now.getMonth() + 1).padStart(2, "0") +
        String(now.getDate()).padStart(2, "0") +
        "_" +
        String(now.getHours()).padStart(2, "0") +
        String(now.getMinutes()).padStart(2, "0") +
        String(now.getSeconds()).padStart(2, "0");

      Plotly.downloadImage(plotDiv, {
        format: "png",
        filename: filename,
        scale: 2,
        width: 1800,
        height: 1200,
      });

      setStatus(`Saved current Kagome lattice as ${filename}.png`);
    }

    function handleSiteClick(siteId) {
      if (anyonKind) {
        handleAnyonQubit(siteId);
        return;
      }
      // P+ and P- act on complete star polygons, not individual qubits.
      // They are handled by the star-selection hit test below.
      if (isPolygonSelectionMode()) return;
      if (currentMode === "R" || currentMode === "Rdag") {
        handleR(siteId,currentMode === "Rdag");
      } else if (currentMode === "Z") {
        handleLocalOp(siteId, "Z");
      } else if (currentMode === "X") {
        handleLocalOp(siteId, "X");
      } else if (currentMode === "CZ") {
        handleCZ(siteId);
      } else if (currentMode === "ERASE") {
        handleErase(siteId);
      }
    }

    anyonSelect.addEventListener("change", () => {
      setAnyon(anyonSelect.value);
    });

    // Mode button events
    for (const btn of modeButtons) {
      btn.addEventListener("click", () => {

        // Return from navigation mode to operator mode.
        if (zoomMode) {
          setZoomMode(false);
        }

        // Ordinary tools exit Anyon mode, without changing any Z, X, or
        // automatically generated CZ gates already placed by the guide.
        let finishNote="";
        if (isSGuide()) {
          const finished=finishSString();
          if (!finished.ok) {setStatus(finished.message);return;}
          finishNote=finished.message;
        }
        if (anyonKind) {
          clearAnyonGuidance();
        }
        currentMode = btn.dataset.mode;
        if (expectationMode || isPolygonSelectionMode() || currentMode === "ERASE") {
          expectationMode = null;
          inspectedObject = null;
          updateExpectationButtons();
        }

        updateActiveModeButtons();
        render();

        if (isStarProjectorMode()) {
          setStatus(currentMode === "P_PLUS"
            ? "Pₛ⁺=(I+Aₛ)/2: click inside a complete hexagonal star to postselect Aₛ=+1."
            : "Pₛ⁻=(I−Aₛ)/2: click inside a complete hexagonal star to postselect Aₛ=−1.");
        } else if (isSemionProjectorMode()) {
          setStatus(`Mode s${currentMode==='S_PLUS'?'+':'−'}: click inside a highlighted up/down three-star triangle to apply the C01 loop spectral projector.`);
        } else if (isHamiltonianMode()) {
          setStatus(`Mode: ${currentMode==='A'?'Aₛ':'Bₜ'}. Click inside a complete ${currentMode==='A'?'star hexagon':'Kagome small triangle'} to append the actual unitary operator.`);
        } else if (currentMode === "CZ") {
          setStatus(
            "Mode: CZ. Click two qubits to connect them."
          );
        } else if (currentMode === "ERASE") {
          setStatus(
            "Mode: Erase. Click a qubit to remove local gates/CZs, or click an Aₛ, Bₜ, P± or s± label to erase that operator at its star/triangle."
          );
        } else {
          setStatus(`Mode: ${currentMode==="Rdag"?"R†":currentMode}`);
        }
        if (finishNote) setStatus(finishNote + " " + statusDiv.textContent);
      });
    }

    // Explicitly finish s/sbar without selecting a different tool.
    finishSBtn.addEventListener("click", () => {
      const finished=finishSString();
      if (!finished.ok) {setStatus(finished.message);return;}
      clearAnyonGuidance();
      currentMode="Z";
      updateActiveModeButtons();
      render();
      setStatus(finished.message);
    });
    
    // Visibility controls only affect drawing.
    // Operators remain active and continue to appear in the tracked table.
    for (const btn of visibilityButtons) {
      btn.addEventListener("click", () => {
        const key = btn.dataset.visibility;
        operatorVisibility[key] = !operatorVisibility[key];

        updateVisibilityButtons();
        render();

        const stateText = operatorVisibility[key] ? "shown" : "hidden";

        if (key === 'DISPLAY_OP') {
          setStatus(`State-preparation operator display ${operatorVisibility.DISPLAY_OP?'on':'off'}. All preparation gates remain unchanged.`);
        } else if (key === "CZ") {
          setStatus(`CZ connections and labels are now ${stateText}.`);
        } else if (key === "P") {
          setStatus(`Postselected star projector marks are now ${stateText}.`);
        } else {
          setStatus(`${key} labels are now ${stateText}.`);
        }
      });
    }


    // Violation display controls.  Toggling these buttons does not modify the
    // active gate sequence; it only turns the Hamiltonian diagnostics on/off.
    for (const btn of violationButtons) {
      btn.addEventListener("click", () => {
        const key = btn.dataset.violation;
        violationVisibility[key] = !violationVisibility[key];

        updateViolationButtons();
        render();

        if (violationVisibility[key]) {
          if (key === "STAR") {
            const count = violatedStars().length;
            setStatus(
              `Star violation display on: ${count} violated complete star${count === 1 ? "" : "s"}.`
            );
          } else {
            const count = violatedTriangles().length;
            setStatus(
              `Triangle violation display on: ${count} violated complete triangle${count === 1 ? "" : "s"}.`
            );
          }
        } else {
          setStatus(
            key === "STAR"
              ? "Star violation display off."
              : "Triangle violation display off."
          );
        }
      });
    }

    // Calculation tools do not change any operations. Clicking a second time
    // closes selection mode but leaves the last calculation visible.
    for (const btn of expectationButtons) {
      btn.addEventListener("click", () => {
        const next=btn.dataset.expectation;
        expectationMode=expectationMode===next?null:next;
        if (expectationMode && inspectedObject && inspectedObject.kind!==expectationMode) {
          inspectedObject=null;
        }
        if (zoomMode && expectationMode) setZoomMode(false);
        if (expectationMode && isProjectorMode()) {
          // Expectation inspection and projector placement are mutually exclusive.
          currentMode = "Z";
          updateActiveModeButtons();
        }
        updateExpectationButtons();
        render();
        setStatus(expectationMode
          ? `Click inside any complete ${expectationMode==="STAR"?"hexagonal star":"triangle"} to calculate its expectation.`
          : "Expectation selection off; the last calculation remains in the right panel.");
      });
    }

    // Unlike Plotly point-click, this also catches empty polygon interiors.
    plotDiv.addEventListener("click", (evt) => {
      if ((!expectationMode && !isPolygonSelectionMode()) || zoomMode) return;
      const drag=plotDiv.querySelector(".nsewdrag");
      const fl=plotDiv._fullLayout;
      if (!drag || !fl || !fl.xaxis || !fl.yaxis) return;
      const rect=drag.getBoundingClientRect();
      const px=evt.clientX-rect.left,py=evt.clientY-rect.top;
      if (px<0 || py<0 || px>rect.width || py>rect.height) return;
      const xr=fl.xaxis.range,yr=fl.yaxis.range;
      const x=xr[0]+px/rect.width*(xr[1]-xr[0]);
      const y=yr[1]-py/rect.height*(yr[1]-yr[0]);
      if (isProjectorMode()) selectProjectorPoint(x,y);
      else if(isHamiltonianMode())selectHamiltonianPoint(x,y);
      else selectExpectationPoint(x,y);
    });

    zoomBtn.addEventListener("click", () => {
      setZoomMode(!zoomMode);
    });
    saveBtn.addEventListener("click", handleSave);
    undoBtn.addEventListener("click", handleUndo);
    clearBtn.addEventListener("click", handleClear);

    addQubitBtn.addEventListener("click", () => {
      if (qubitSelect.value === "__ALL_ACTIVE__") {
        addAllActiveQubits();
        return;
      }

      const siteId = Number(qubitSelect.value);
      if (!Number.isNaN(siteId)) {
        addTrackedQubit(siteId);
      }
    });

    qubitSelect.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        addQubitBtn.click();
      }
    });

    // ====================================================================
    // Microscopic R workbench — independent of the editable lattice.
    // This is a diagnostic protocol, NOT an assumed semion phase.
    // ====================================================================
    const rSelect=document.getElementById('r-select');
    const rArmStepsSelect=document.getElementById('r-arm-steps');
    const rSourceProjectionsSelect=document.getElementById('r-source-projections');
    const rStudio=document.getElementById('r-studio');
    const rPlot=document.getElementById('r-plot');
    const rCalc=document.getElementById('r-calc');
    const rCheckpointSelect=document.getElementById('r-checkpoint');
    const rValidationContent=document.getElementById('r-validation-content');
    const rOverview=document.getElementById('r-overview');
    const rEditX=document.getElementById('r-edit-x');
    const rEditStars=document.getElementById('r-edit-stars');
    const rFixedXNote=document.getElementById('r-fixed-x-note');
    const rSaveAdjust=document.getElementById('r-save-adjust');
    const rStepButtons=Array.from(document.querySelectorAll('.r-step'));
    const rSequences={A:['S','Y','M21','M0'],B:['S','M0','M21','Y']};
    const rDescriptions={S:'Vacuum-pair splitting S(1,2)',Y:'Move 1 → Y',M21:'Move 2 → 1',M0:'Move 1 → 0'};
    let rSelectedKind=null,rGeom=null,rSegments=null;
    let rActiveProcess='A',rActiveStep=0;
    let rAdjust={Y:{x:[],stars:[]},M21:{x:[],stars:[]},M0:{x:[],stars:[]}};
    let rCompleted={A:0,B:0};
    let rExactCache=null,rCalcToken=0,rValidationToken=0;
    let rCheckpoint='projected';
    let rCompiling=false;
    let rM21SyndromeSuggestion=null;
    // Charge-aware microscope transport: compiled independently for both
    // orders, using the same local endpoint, star, and shortest-Z-path rules.
    let rChargeEvents=null, rChargePlan=null;
    // Fixed DESTINATION-local projectors are separate from the four editable
    // SOURCE-interface projectors.  Both process orders use the same mapping.
    let rEndpointFix={Y:null,M0:null};
    // Fixed splitting-state preparation, calibrated ONLY for the present
    // 12x12 / six-step q223-q232-q241-q133 geometry.  Never silently reuse
    // these numerical star IDs in a lattice with a different numbering.
    let rInitialSplittingStars=[];
    let rExtraM21Star=null;
    function rSplittingCalibration(geom){
      const matches=starData.length===100 && geom &&
        geom.q0===223 && geom.q1===232 && geom.q2===241 && geom.qY===133 &&
        starById.has(53) && starById.has(48);
      return matches?{split:[53,48],extraM21:53}:{split:[],extraM21:null};
    }

    function rResize() {
      // Streamlit HTML components accept the standard component height message.
      if(window.parent && window.parent!==window) {
        const h=Math.max(810,document.documentElement.scrollHeight+24);
        window.parent.postMessage({isStreamlitMessage:true,type:'streamlit:setFrameHeight',height:h},'*');
      }
    }
    function rEscape(t) {return String(t).replace(/[&<>"']/g, c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
    function rPoint(id) {return siteById.get(id);}
    function rNearSite(x,y) {return siteData.find(s=>Math.hypot(s.x-x,s.y-y)<1e-5)?.id;}
    function rWalk(start,dx,dy,n) {
      let path=[start];const startSite=rPoint(start);
      for(let k=1;k<n;k++) {
        const next=rNearSite(startSite.x+k*dx,startSite.y+k*dy);
        if(next===undefined||!sStraightNeighbors.has(pairKey(path[path.length-1],next)))return null;
        path.push(next);
      }
      return path;
    }
    function rMakeRibbon(path,kind) {
      const was=anyonKind; const saved= rCompiling;
      // Construct T-junction ribbons using the SAME s/sbar C01 prescription
      // as the Playground. This is a candidate exchange protocol, not a
      // separately validated topological R-symbol measurement.
      if(kind!=='s'&&kind!=='sbar') return null;
      anyonKind=kind;rCompiling=true;
      try {
        const built=buildSSpine(path);
        if(!built||!built.xIds.length)return null;
        const cz=compileSDecorations(built);
        if(cz===null)return null;
        const events=sCompiledEvents(built,cz,'r-ribbon');
        return {base:path,events,cz,ordered:[...built.gateOrder.entries()],xSites:built.xIds};
      } finally {anyonKind=was;rCompiling=saved;}
    }
    // Complete stars must separate every pair of possible endpoints.
    // The inward acute bend requires two extra edges beyond the straight run.
    const rMinBufferStars=2;
    // User-selectable test lengths; never shorten silently when no junction fits.
    function rPreferredArmSteps(){return [Number(rArmStepsSelect.value)];}
    function rSourceProjectorCount(){return rSourceProjectionsSelect.value==='charge'?4:Number(rSourceProjectionsSelect.value);}
    function rInitialFourSourceStars(move,geom){
      const source=rPoint(move==='M21'?geom.q2:geom.q1);
      return starData.slice().sort((a,b)=>
        Math.hypot(a.center[0]-source.x,a.center[1]-source.y)-
        Math.hypot(b.center[0]-source.x,b.center[1]-source.y)||a.id-b.id)
        .slice(0,4).map(s=>s.id);
    }
    const rRequiredBoundaryStars=1;
    // Geometric boundary of the physical OPEN Kagome patch, not an axis-
    // aligned bounding box (the latter badly misidentifies slanted edges).
    const rBoundaryHull=(()=>{
      const pts=siteData.map(p=>[p.x,p.y]).sort((a,b)=>a[0]-b[0]||a[1]-b[1]);
      const cross=(a,b,c)=>(b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]);
      const lower=[],upper=[];
      for(const p of pts){while(lower.length>1&&cross(lower[lower.length-2],lower.at(-1),p)<=0)lower.pop();lower.push(p);}
      for(let k=pts.length-1;k>=0;k--){const p=pts[k];while(upper.length>1&&cross(upper[upper.length-2],upper.at(-1),p)<=0)upper.pop();upper.push(p);}
      return lower.slice(0,-1).concat(upper.slice(0,-1));
    })();
    function rClosestBoundaryPoint(id){
      const pt=rPoint(id);if(!pt)return null;
      let best=null;
      for(let i=0;i<rBoundaryHull.length;i++){
        const a=rBoundaryHull[i],b=rBoundaryHull[(i+1)%rBoundaryHull.length];
        const dx=b[0]-a[0],dy=b[1]-a[1];
        const frac=Math.max(0,Math.min(1,((pt.x-a[0])*dx+(pt.y-a[1])*dy)/(dx*dx+dy*dy)));
        const x=a[0]+frac*dx,y=a[1]+frac*dy,d=Math.hypot(x-pt.x,y-pt.y);
        if(!best||d<best.distance)best={x,y,distance:d};
      }
      return best;
    }
    function rBoundaryStarsForEndpoint(id){
      const pt=rPoint(id),edge=rClosestBoundaryPoint(id);
      if(!pt||!edge||edge.distance<1e-6)return [];
      const ux=(edge.x-pt.x)/edge.distance,uy=(edge.y-pt.y)/edge.distance;
      // A qualifying star is COMPLETE, sits between the RGB endpoint and
      // the closest physical boundary, and is on the outward radial strip.
      return starData.map(st=>{
        const dx=st.center[0]-pt.x,dy=st.center[1]-pt.y;
        return {star:st,along:dx*ux+dy*uy,across:Math.abs(dx*uy-dy*ux)};
      }).filter(o=>o.along>=1.25-1e-6&&o.along<=edge.distance-.4+1e-6&&o.across<=1.3+1e-6)
        .sort((a,b)=>a.along-b.along||a.across-b.across)
        .map(o=>o.star);
    }
    function rBoundaryReport(events,endpoints,engine=null,state=null){
      const flux=new Set(rFluxIds(rUnitaryOnly(events)).map(t=>t.id));
      const perEndpoint=endpoints.map(q=>{
        const stars=rBoundaryStarsForEndpoint(q);
        const evaluated=stars.map(st=>{
          const tips=new Set(st.x_qubits);
          const fluxFree=triangleData.filter(t=>t.qubits.some(id=>tips.has(id)))
            .every(t=>!flux.has(t.id));
          const value=engine&&state&&!state.dead?engine.starExpectation(state,st.id):null;
          const restored=value===null?null:Number.isFinite(value)&&Math.abs(value-1)<1e-7;
          return {id:st.id,fluxFree,expectation:value,clean:fluxFree&&restored===true};
        });
        return {endpoint:q,starIDs:stars.map(s=>s.id),geometricCount:stars.length,
          fluxFreeCount:evaluated.filter(x=>x.fluxFree).length,
          quantumCleanCount:evaluated.filter(x=>x.clean).length,
          geometryOK:stars.length>=rRequiredBoundaryStars,
          quantumOK:engine&&state&&!state.dead?evaluated.some(x=>x.clean):null,
          evaluations:evaluated};
      });
      return {perEndpoint,geometryOK:perEndpoint.every(x=>x.geometryOK),
        quantumOK:engine&&state&&!state.dead?perEndpoint.every(x=>x.quantumOK):null};
    }
    function rBufferStarsBetween(a,b) {
      const p=rPoint(a),q=rPoint(b);
      if(!p||!q)return [];
      const vx=q.x-p.x,vy=q.y-p.y,L=Math.hypot(vx,vy);
      if(L<5.0)return [];
      const ux=vx/L,uy=vy/L;
      return starData.map(st=>{
        const dx=st.center[0]-p.x,dy=st.center[1]-p.y;
        return {star:st,along:dx*ux+dy*uy,across:Math.abs(dx*uy-dy*ux)};
      }).filter(x=>x.along>=2.5-1e-6&&x.along<=L-2.5+1e-6&&x.across<=1.3+1e-6)
        .sort((x,y)=>x.along-y.along||x.across-y.across)
        .map(x=>x.star);
    }
    function rGapPairs(q0,q1,q2,qY){
      // All pairs that occur after splitting or after any intermediate move.
      return [[q1,q2],[qY,q2],[qY,q1],[q0,q2],[q0,q1],[q0,qY]];
    }
    // Build the inward 120-degree net ACUTE bend at the end of the Y arm.
    // Two consecutive 60-degree turns of the SAME handedness are required:
    // (southeast -> southwest -> west), or its left/right mirror.
    // These are exactly the paired acute turns accepted by the Playground's
    // sAcuteBendGeometry; a single 120-degree turn is NOT valid.
    function rBentYPaths(q1,armSteps){
      const rt=Math.sqrt(3)/2,results=[];
      // A terminal acute bend consumes two additional spine edges. When eight
      // straight steps do not maintain the full two-star gap, allow one extra
      // straight edge BEFORE the bend; never shorten the other three arms.
      for(const straightSteps of [armSteps,armSteps+1,armSteps+2,armSteps+3,armSteps+4]){
        for(const dx of [.5,-.5]){
          const diag=rWalk(q1,dx,-rt,straightSteps+1);
          if(!diag)continue;
          const last=rPoint(diag.at(-1));
          const a=rNearSite(last.x-dx,last.y-rt);
          if(a===undefined||!sStraightNeighbors.has(pairKey(diag.at(-1),a)))continue;
          const pt=rPoint(a),b=rNearSite(pt.x-(dx>0?1:-1),pt.y);
          if(b===undefined||!sStraightNeighbors.has(pairKey(a,b)))continue;
          const path=[...diag,a,b];
          const first=sTurnSign(diag.at(-2),diag.at(-1),a),
                second=sTurnSign(diag.at(-1),a,b);
          if(first===null||first===0||second!==first||
             new Set(path).size!==path.length||!sAcuteBendGeometry(path))continue;
          results.push({path,straightSteps,totalSteps:path.length-1,
            bendQubits:[a,b],direction:[dx,-rt]});
        }
      }
      return results;
    }
    function rFindGeometry(kind) {
      const xs=siteData.map(s=>s.x),ys=siteData.map(s=>s.y);
      const xmin=Math.min(...xs),xmax=Math.max(...xs),
            ymin=Math.min(...ys),ymax=Math.max(...ys);
      const xmid=(xmin+xmax)/2,ymid=(ymin+ymax)/2;
      for(const armSteps of rPreferredArmSteps()){
        const candidates=[];
        for(const site of siteData){
          const q1=site.id;
          const initial=rWalk(q1,1,0,armSteps+1);
          const left=rWalk(q1,-1,0,armSteps+1);
          if(!initial||!left)continue;
          const q0=left.at(-1),q2=initial.at(-1);
          const move21=rWalk(q2,-1,0,armSteps+1);
          if(!move21)continue;
          for(const yPlan of rBentYPaths(q1,armSteps)){
            const qY=yPlan.path.at(-1);
            const gapCounts=rGapPairs(q0,q1,q2,qY)
              .map(([a,b])=>rBufferStarsBetween(a,b).length);
            if(gapCounts.some(n=>n<rMinBufferStars)||
              (armSteps===8 && rSourceProjectionsSelect.value==='charge' && gapCounts[2]<4))continue;
            const boundaryStars=[q0,q1,q2,qY]
              .map(q=>rBoundaryStarsForEndpoint(q));
            if(boundaryStars.some(stars=>stars.length<rRequiredBoundaryStars))continue;
            const pids=[q0,q1,q2,qY];
            const boundaryPenalty=pids.reduce((sum,id)=>{
              const p=rPoint(id),d=Math.min(p.x-xmin,xmax-p.x,p.y-ymin,ymax-p.y);
              return sum+Math.max(0,3-d)**2;
            },0);
            const centerCost=Math.hypot(site.x-xmid,site.y-ymid);
            // Prefer the shortest compatible Y arm (one extra straight step
            // is used only if the geometrical buffer forces it).
            const cost=centerCost+2*boundaryPenalty+
              (yPlan.straightSteps-armSteps)*0.01;
            const arr={S:initial,Y:yPlan.path.slice(1),
              M21:move21.slice(1),M0:left.slice(1)};
            candidates.push({cost,geom:{q0,q1,q2,qY,paths:arr,
              diagnosticDirection:yPlan.direction,
              armSteps,yStraightSteps:yPlan.straightSteps,
              yTotalSteps:yPlan.totalSteps,
              yBendQubits:yPlan.bendQubits,
              gapCounts,minGeometricBuffer:Math.min(...gapCounts),
              boundaryStarIds:boundaryStars.map(xs=>xs.map(st=>st.id))}});
          }
        }
        candidates.sort((a,b)=>a.cost-b.cost||a.geom.q1-b.geom.q1);
        for(const cand of candidates.slice(0,30)){
          const built={};let valid=true;
          for(const [name,path] of Object.entries(cand.geom.paths)){
            const result=rMakeRibbon(path,kind);
            if(!result){valid=false;break;}
            built[name]=result;
          }
          if(!valid)continue;
          return {geom:cand.geom,segments:built};
        }
      }
      return null;
    }
    function rGapStarReport(events,a,b,engine=null,state=null){
      const stars=rBufferStarsBetween(a,b);
      const flux=new Set(rFluxIds(rUnitaryOnly(events)).map(t=>t.id));
      const evaluated=stars.map(st=>{
        const tips=new Set(st.x_qubits);
        const touching=triangleData.filter(t=>t.qubits.some(q=>tips.has(q)));
        const fluxFree=touching.every(t=>!flux.has(t.id));
        const expectation=(engine&&state&&!state.dead)?engine.starExpectation(state,st.id):null;
        const starClear=expectation===null?null:Number.isFinite(expectation)&&Math.abs(expectation-1)<1e-7;
        return {id:st.id,fluxFree,expectation,starClear,
          clean:fluxFree&&(starClear===true),geometric:fluxFree};
      });
      const geometricClean=evaluated.filter(s=>s.geometric).length;
      const quantumClean=evaluated.filter(s=>s.clean).length;
      return {stars:evaluated,geometricCount:stars.length,geometricClean,
        quantumClean,geometryOK:stars.length>=rMinBufferStars,
        fluxOK:geometricClean>=rMinBufferStars,
        quantumOK:engine&&state&&!state.dead?quantumClean>=rMinBufferStars:null};
    }
    function rFluxIds(events) {
      const xcounts=new Set();for(const ev of events)if(ev.type==='X'&&ev.qubits.length===1){const q=ev.qubits[0];if(xcounts.has(q))xcounts.delete(q);else xcounts.add(q);}
      return triangleData.filter(t=>t.qubits.filter(q=>xcounts.has(q)).length%2===1);
    }
    function rCorrectionAuto(move,geom,segments) {
      // M(2→1) has one mandatory interface X at the original position 2.
      // It is inserted separately by rStepEvents, not guessed as an optional correction.
      // Never place q2 in rAdjust.M21.x: that would apply X twice and cancel it.
      if(move==='M21')return [];
      const srcId=geom.q1, src=rPoint(srcId);
      const flux=new Set(rFluxIds([...segments.S.events,...segments[move].events]).map(t=>t.id));
      const matching=[];
      for(const q of siteData) {
        if(Math.hypot(q.x-src.x,q.y-src.y)>2.3)continue;
        const touched=triangleData.filter(t=>t.qubits.includes(q.id));
        const gain=touched.filter(t=>flux.has(t.id)).length*2-touched.length;
        if(gain<=0)continue;
        matching.push({q:q.id,gain,distance:Math.hypot(q.x-src.x,q.y-src.y)});
      }
      matching.sort((a,b)=>b.gain-a.gain||a.distance-b.distance||a.q-b.q);
      return matching.length?[matching[0].q]:[];
    }
    function rStarsAuto(move,geom) {
      // The four nearest source stars can have product eigenvalue -1 in the
      // incoming state. Then four simultaneous P+ projectors annihilate it.
      // The explicitly marked two-star protocol is an exploratory alternative
      // that leaves the other two stars subject to the full local audit.
      return rInitialFourSourceStars(move,geom).slice(0,rSourceProjectorCount());
    }
    // An outward destination-local star must have the new endpoint on its
    // X-support, and its center must lie beyond that endpoint in the directed
    // movement. This gives A50 (1->0) and A18 (1->Y) in the default 12x12
    // junction, without hardcoding star IDs on other lattice sizes.
    // Require uniqueness rather than guessing if the endpoint is near a boundary.
    function rOutwardDestinationStar(move,geom) {
      if(move!=='M0'&&move!=='Y')return null;
      const src=rPoint(geom.q1),q=move==='M0'?geom.q0:geom.qY,dest=rPoint(q);
      if(!src||!dest)return null;
      const dx=dest.x-src.x,dy=dest.y-src.y;
      const candidates=starData.filter(st=>st.x_qubits.includes(q)&&
        (st.center[0]-dest.x)*dx+(st.center[1]-dest.y)*dy>1e-7);
      return candidates.length===1?candidates[0].id:null;
    }
    function rUserXForSixCellJunction(geom) {
      // Qubit IDs are lattice-specific.  These two experimentally identified
      // additional corrections apply ONLY to the matching 6 x 6 junction.
      // In this geometry the existing mandatory 2→1 X is at q67, so q68
      // is a SECOND, distinct interface X and must not replace q67.
      const matches=starData.length===16 &&
        geom.q0===58 && geom.q1===63 && geom.q2===67 && geom.qY===29 &&
        siteById.has(61) && siteById.has(68);
      return matches?{Y:[61],M21:[68],M0:[]}:null;
    }
    // Calibrate only the source-interface X correction for M(2 -> 1), using
    // the triangle syndrome.  This never inspects the exchange phase.
    // The old q2 cluster is replaced by the *actual* q1 cluster obtained from
    // the splitting S; the spectator's triangle IDs are kept exactly as they
    // were before the move.  Both Kawagoe-Levin spectator contexts must give
    // the same, uniquely localized additional X operator.
    function rM21FindOneLocalX() {
      const fail=(reason,more={})=>({ok:false,reason,...more});
      const split=rEndpointFluxReport(rStepEvents('A',1),[rGeom.q1,rGeom.q2]);
      if(!split.ok)return fail('Splitting has no unambiguous two-RGB endpoint syndrome.');
      const targetOne=split.groups[0].items.map(t=>t.id);
      const tests=[];
      for(const which of ['A','B']){
        const spectator=which==='A'?rGeom.qY:rGeom.q0;
        const before=rEndpointFluxReport(rStepEvents(which,2),[spectator,rGeom.q2]);
        if(!before.ok)return fail(`Process (${which==='A'?'1':'2'}) lacks a clean spectator/source syndrome before 2→1.`);
        const wanted=new Set([...targetOne,...before.groups[0].items.map(t=>t.id)]);
        const measured=new Set(rFluxIds(rUnitaryOnly(rStepEvents(which,3))).map(t=>t.id));
        const mismatch=triangleData.filter(t=>wanted.has(t.id)!==measured.has(t.id)).map(t=>t.id).sort((a,b)=>a-b);
        tests.push({which,spectator,expected:[...wanted].sort((a,b)=>a-b),measured:[...measured].sort((a,b)=>a-b),mismatch});
      }
      const delta=tests[0].mismatch;
      if(!rSameIds(delta,tests[1].mismatch))return fail('Spectator contexts require different triangle flips; no shared correction inferred.',{tests});
      if(!delta.length)return {ok:true,qubits:[],reason:'No residual interface triangle mismatch.',tests};
      const p=rPoint(rGeom.q2);
      // The local radius is a strict locality constraint, not a search for
      // an overlap phase.  Candidate support must match the complete delta:
      // no unplanned flips on any other triangle are permitted.
      const matches=siteData.filter(q=>q.id!==rGeom.q2 &&
          Math.hypot(q.x-p.x,q.y-p.y)<=2.1+1e-6 &&
          rSameIds(triangleData.filter(t=>t.qubits.includes(q.id)).map(t=>t.id).sort((a,b)=>a-b),delta))
        .map(q=>q.id);
      if(matches.length!==1)return fail(`Found ${matches.length} local single-X solutions for the required syndrome; no automatic correction applied.`,{tests,candidates:matches});
      return {ok:true,qubits:matches,reason:`One local X(q${matches[0]}) flips precisely B${delta.join(' and B')} in both contexts.`,tests,candidates:matches};
    }
    function rFourSourceParity(move,which){
      // Exact algebraic obstruction to four simultaneous P+ source projections.
      // Evaluate BEFORE the source projectors, using the present X corrections.
      try{
        const stars=rInitialFourSourceStars(move,rGeom);
        const engine=new RSymbolicEngine(siteData,starData,triangleData);
        const before=engine.run(rStageEvents(which,2,'x'));
        if(before.dead)return {stars,value:null};
        const acted=engine.copy(before);
        for(const id of stars)engine.applyStar(acted,id);
        const z=engine.overlap(acted,before);
        return {stars,value:Math.abs(z.im)<1e-9?z.re:null};
      }catch(e){return {stars:rInitialFourSourceStars(move,rGeom),value:null,error:e.message};}
    }
    // Jointly compatible clean-endpoint projections and electric-charge transport.
    // A Z_q anticommutes with the two same-color A_s whose X-support contains q,
    // and commutes with all B_t. A Z path therefore shifts an electric excitation
    // from the old endpoint to the new endpoint without creating bulk charge.
    // The two processes are compiled separately, but by the SAME local rule:
    // no overlap/phase target is consulted during path selection.
    function rBuildChargeTransportPlan(){
      const fail=(reason,stages={},events={})=>({ok:false,reason,stages,events});
      if(!rGeom||!rSegments)return fail('No T-junction geometry was found.');
      const engine=new RSymbolicEngine(siteData,starData,triangleData);
      const starsAtQ=new Map(),graph=new Map(starData.map(st=>[st.id,[]]));
      for(const st of starData)for(const q of st.x_qubits){
        if(!starsAtQ.has(q))starsAtQ.set(q,[]);
        starsAtQ.get(q).push(st);
      }
      for(const [q,ls] of starsAtQ){
        if(ls.length!==2||ls[0].color!==ls[1].color)continue;
        graph.get(ls[0].id).push({to:ls[1].id,q});
        graph.get(ls[1].id).push({to:ls[0].id,q});
      }
      for(const ls of graph.values())ls.sort((a,b)=>a.q-b.q||a.to-b.to);
      const path=(start,end)=>{
        const visited=new Set([start]),queue=[start],prev=new Map();let pos=0;
        while(pos<queue.length){const curr=queue[pos++];
          if(curr===end){const out=[];let v=end;
            while(v!==start){const vprev=prev.get(v);out.push(vprev.q);v=vprev.from;}
            return out.reverse();
          }
          for(const adj of graph.get(curr)||[])if(!visited.has(adj.to)){
            visited.add(adj.to);prev.set(adj.to,{from:curr,q:adj.q});queue.push(adj.to);
          }
        }
        return null;
      };
      const near=(qid)=>{
        const pt=rPoint(qid);return starData.filter(st=>
          Math.hypot(st.center[0]-pt.x,st.center[1]-pt.y)<1.8);
      };
      const atFlux=(st,flux)=>flux.some(t=>
        Math.hypot(st.center[0]-t.center[0],st.center[1]-t.center[1])<1e-5);
      const staged={A:{},B:{}},audit={A:[],B:[]};
      const split=rSegments.S.events.map(ev=>({...ev,step:1,move:'S'}));
      const splitState=engine.run(split),splitFlux=rFluxIds(rUnitaryOnly(split));
      const initial=[];
      for(const endpoint of [rGeom.q1,rGeom.q2]){
        const candidates=near(endpoint).filter(st=>!atFlux(st,splitFlux)&&
          Math.abs(engine.starExpectation(splitState,st.id))<1e-8);
        if(candidates.length!==1)return fail(
          `Splitting endpoint q${endpoint}: ${candidates.length} unique flux-free violated star candidates; expected one.`);
        initial.push(candidates[0].id);
      }
      const splitP=initial.map(starId=>({type:'P',starId,source:'charge-clean-split',step:1,move:'S'}));
      const afterSplit=engine.copy(splitState);
      for(const ev of splitP)engine.gate(afterSplit,ev);
      const splitRecords=afterSplit.projectionLog.map(p=>({star:p.starId,p:p.p}));
      const first=[...split,...splitP];
      staged.A[1]=first;staged.B[1]=first;
      audit.A.push({stage:1,move:'S',cleanStars:initial,projectors:splitRecords});
      audit.B.push({stage:1,move:'S',cleanStars:initial,projectors:splitRecords});
      if(afterSplit.dead){
        const reason=`Splitting P+ at A${initial.join(' then A')} has zero probability: the two clean endpoint stars are not jointly +1. A different splitting/fusion-sector preparation is required; no R value can be assigned.`;
        return fail(reason,audit,staged);
      }
      for(const which of ['A','B']){
        let current=engine.copy(afterSplit),log=first.slice();
        for(let step=2;step<=4;step++){
          const move=rSequences[which][step-1],source=move==='M21'?rGeom.q2:rGeom.q1,
            target=move==='M21'?rGeom.q1:move==='Y'?rGeom.qY:rGeom.q0;
          const newRibbon=rSegments[move].events.map(ev=>({...ev,step,move}));
          const fixes=[];
          if(move==='M21')fixes.push({type:'X',qubits:[rGeom.q2],source:'interface-fixed',step,move});
          for(const q of rAdjust[move].x)fixes.push({type:'X',qubits:[q],source:'interface',step,move});
          for(const ev of [...newRibbon,...fixes])engine.gate(current,ev);
          log.push(...newRibbon,...fixes);
          const flux=rFluxIds(rUnitaryOnly(log));
          const sourceStars=near(source),targetStars=near(target),sourceFour=rInitialFourSourceStars(move,rGeom);
          const candidates=[];
          for(const a of sourceStars)for(const b of targetStars){
            if(a.color!==b.color)continue;
            const qs=path(a.id,b.id);if(!qs||!qs.length)continue;
            const test=engine.copy(current);
            const zEvents=qs.map(q=>({type:'Z',qubits:[q],source:'charge-transport',fromStar:a.id,toStar:b.id,step,move}));
            for(const ev of zEvents)engine.gate(test,ev);
            const pEvents=sourceFour.map(starId=>({type:'P',starId,source:'charge-source',step,move}));
            const probs=[];
            for(const ev of pEvents){engine.gate(test,ev);probs.push(test.projectionLog.at(-1).p);if(test.dead)break;}
            if(test.dead)continue;
            const clean=targetStars.filter(st=>!atFlux(st,flux));
            if(clean.some(st=>engine.starExpectation(test,st.id)<-1+1e-7))continue;
            const unresolved=clean.filter(st=>Math.abs(engine.starExpectation(test,st.id))<1e-7);
            if(unresolved.length>1)continue;
            let endP=null;
            if(unresolved.length===1){
              endP={type:'P',starId:unresolved[0].id,source:'charge-clean-destination',step,move};
              engine.gate(test,endP);
              probs.push(test.projectionLog.at(-1).p);
              if(test.dead)continue;
            }
            if(sourceFour.some(id=>Math.abs(engine.starExpectation(test,id)-1)>1e-7))continue;
            candidates.push({path:qs,from:a.id,to:b.id,color:a.color,
              targetExcited:atFlux(b,flux),events:[...zEvents,...pEvents,...(endP?[endP]:[])],
              state:test,probs,endpointCleanProjector:endP?.starId??null});
          }
          candidates.sort((a,b)=>a.path.length-b.path.length||
            Number(b.targetExcited)-Number(a.targetExcited)||a.from-b.from||a.to-b.to);
          if(!candidates.length){
            audit[which].push({stage:step,move,source,target,failure:'No local-charge Z transport path gives a nonzero, fully restored source and a compatible clean destination projector.'});
            return fail(`Process ${which}, move ${move}: cannot restore all source stars by a single connected colour-preserving Z string.`,audit,staged);
          }
          const chosen=candidates[0];current=engine.copy(chosen.state);
          log.push(...chosen.events);staged[which][step]=log.slice();
          audit[which].push({stage:step,move,source,target,fromStar:chosen.from,toStar:chosen.to,
            colour:chosen.color,zQubits:chosen.path,cleanDestinationProjector:chosen.endpointCleanProjector,
            projectedSourceStars:sourceFour,probabilities:chosen.probs,viableAlternatives:candidates.length});
        }
      }
      const flat=audit.A.concat(audit.B).filter(x=>x.zQubits);
      const perMove={};const disagreement=[];
      for(const x of flat){
        if(!perMove[x.move])perMove[x.move]=x.zQubits;
        else if(JSON.stringify(perMove[x.move])!==JSON.stringify(x.zQubits))disagreement.push(x.move);
      }
      return {ok:disagreement.length===0,
        reason:disagreement.length?`The two spectator contexts require different Z repairs in ${disagreement.join(', ')}; this is not a consistent transport prescription.`:'Same Z repair for each movement in both process orders.',
        initialProjectors:initial,stages:audit,events:staged,perMove};
    }
    function rSetup(kind) {
      rSelectedKind=kind;rExactCache=null;rLastSymbolicReport=null;rM21SyndromeSuggestion=null;
      rChargeEvents=null;rChargePlan=null;
      rCalcToken++;rValidationToken++;rCheckpoint='projected';rCheckpointSelect.value=rCheckpoint;
      rValidationContent.textContent='Choose one of the movement buttons to inspect its checkpoints.';
      const model=rFindGeometry(kind);
      rGeom=model?.geom||null;rSegments=model?.segments||null;
      rEndpointFix=rGeom?{Y:rOutwardDestinationStar('Y',rGeom),M0:rOutwardDestinationStar('M0',rGeom)}:{Y:null,M0:null};
      const splitCalibration=rSplittingCalibration(rGeom);
      rInitialSplittingStars=splitCalibration.split;
      rExtraM21Star=splitCalibration.extraM21;
      rAdjust={Y:{x:[],stars:[]},M21:{x:[],stars:[]},M0:{x:[],stars:[]}};
      rCompleted={A:0,B:0};rActiveProcess='A';rActiveStep=0;
      rStudio.hidden=!kind;setTimeout(rResize,120);
      if(!kind)return;
      if(!model){rOverview.textContent=`No T-junction with ${rArmStepsSelect.value}-step horizontal arms and an inward paired-acute Y bend satisfies the required complete-star and boundary clearance on this lattice. Select 20 × 20 or larger in the Streamlit sidebar; arms will not be shortened automatically.`;rCalc.textContent='No R result: a complete junction could not be constructed.';rUpdateButtons();return;}
      const userX=rUserXForSixCellJunction(rGeom);
      // Initialize both possible first movements before checking M(2→1) in
      // its TWO spectator contexts. This ensures we don't fit only one order.
      for(const move of ['Y','M0','M21']){
        const automatic=rCorrectionAuto(move,rGeom,rSegments);
        const userAdditions=userX?userX[move]:[];
        rAdjust[move]={
          x:[...new Set([...automatic,...userAdditions])].filter(q=>!(move==='M21'&&q===rGeom.q2)),
          stars:rStarsAuto(move,rGeom)
        };
      }
      // Preserve the manually calibrated 6x6 correction unchanged.  On
      // other admissible geometries, add a uniquely syndrome-verified local X.
      if(!userX){
        rM21SyndromeSuggestion=rM21FindOneLocalX();
        if(rM21SyndromeSuggestion.ok)
          rAdjust.M21.x=[...new Set([...rAdjust.M21.x,...rM21SyndromeSuggestion.qubits])];
      }
      if(rSourceProjectionsSelect.value==='charge'){
        try{rChargePlan=rBuildChargeTransportPlan();rChargeEvents=rChargePlan.events||null;}
        catch(err){rChargeEvents=null;rChargePlan={ok:false,reason:err.message};}
      }
      const userInfo=userX
        ? '<strong>6×6 corrections from user inspection:</strong> 1→Y also applies X(q61); 2→1 also applies X(q68), in addition to mandatory X(q67). These are applied in BOTH braid-order comparisons for s and sbar. '
        : '6×6-specific extra X locations have not been established for this geometry; no q61/q68 overrides applied. ';
      const sourceNote=rM21SyndromeSuggestion?
        `<br><strong>2→1 triangle-only calibration:</strong> ${rEscape(rM21SyndromeSuggestion.reason)} ${rM21SyndromeSuggestion.ok?'Verified against both spectator contexts; this is not a fusion-state validation.':'No correction automatically inserted.'}`:'';
      const splitProjInfo=rSourceProjectionsSelect.value==='charge'
        ? `<strong>Charge-aware splitting:</strong> ${rChargePlan?.initialProjectors?.map(id=>'P+'+id).join(' then ')||rChargePlan?.stages?.A?.[0]?.cleanStars?.map(id=>'P+'+id).join(' then ')||'unresolved'} on uniquely flux-free violated endpoint stars (in that order). `
        :rInitialSplittingStars.length
        ? `<strong>Splitting preparation:</strong> after the fresh S(1,2) ribbon, apply ${rInitialSplittingStars.map(id=>'P'+id).join(' then ')} (each successful branch normalized). `
        : '<strong>Splitting preparation:</strong> the P53/P48 star IDs are calibrated only for the matching default 12×12 T-junction; none are inserted for this geometry. ';
      const extraMoveInfo=rExtraM21Star===null?'':`<strong>2→1 additional local projection:</strong> fixed P${rExtraM21Star} after its ${rSourceProjectorCount()} source-interface projectors, in both processes. `;
      const endProjInfo=rSourceProjectionsSelect.value==='charge'
        ? `${splitProjInfo}<strong>Moving charge:</strong> a shortest connected single-colour Z string carries the source electric excitation to the new endpoint, before projecting all four clean source stars. A unique violated destination star with local Bₜ=+1 is then projected if necessary. The previous fixed destination projectors are not used. `
        :`${splitProjInfo}${extraMoveInfo}<strong>Fixed destination-local +1 projections:</strong> M(1→0): ${rEndpointFix.M0===null?'unavailable':'P'+rEndpointFix.M0}; M(1→Y): ${rEndpointFix.Y===null?'unavailable':'P'+rEndpointFix.Y}. These occur AFTER the selected source-interface stars and are identical in both process orders. They define chosen endpoint representatives, not a proven anyon transport isometry. `;
      const sourceParity=[rFourSourceParity('Y','A'),rFourSourceParity('M0','B')];
      const obstruction=sourceParity.map((item,j)=>item.value===-1?
        `M(${j?'1→0':'1→Y'}): ${item.stars.map(id=>'A'+id).join('·')} = −1`:
        `M(${j?'1→0':'1→Y'}): quartet product ${item.value===null?'unavailable':rNumber(item.value)}`);
      const projectionCaveat=rSourceProjectionsSelect.value==='charge'
        ? `<strong>Charge-aware R protocol:</strong> ${rChargePlan?.ok?'All prepared steps have nonzero projector probabilities and the same movement-specific Z correction in both spectator contexts.':`Transport plan blocked: ${rEscape(rChargePlan?.reason||'unknown reason')}`} This is still a finite-patch, postselected exchange overlap rather than a general proof of topological braiding. `
        :rSourceProjectorCount()===2?
        '<strong>Exploratory two-P+ protocol:</strong> the two remaining source stars are NOT assumed restored; an apparent ±i overlap is not a certified R symbol. The four-star obstruction and complete source-star audit are shown explicitly. ':
        '<strong>Strict four-P+ diagnostic:</strong> a −1 eigenvalue of the four-star product makes the all-positive projector branch exactly zero, regardless of arm length. ';
      rOverview.innerHTML=`${projectionCaveat}<strong>Source-star product checks (before step-2 projections):</strong> ${obstruction.map(rEscape).join(' ; ')}. ${endProjInfo}T-junction: ${rGeom.armSteps} straight steps on each horizontal arm, and an inward acute Y arm with ${rGeom.yStraightSteps} diagonal steps plus two 60° turns (${rGeom.yTotalSteps} total steps, turning through q${rGeom.yBendQubits.join(' and q')}); at least ${rGeom.minGeometricBuffer} complete stars between each possible pair of endpoints, plus at least one COMPLETE outward star between each endpoint and the physical open boundary (q0/q1/q2/qY: ${rGeom.boundaryStarIds.map(xs=>xs.map(id=>'A'+id).join(',')).join(' / ')}). Geometric clearance alone does not guarantee Bₜ=+1 or Aₛ=+1; all finished stages are audited below. Fixed junction: 0=q${rGeom.q0}, 1=q${rGeom.q1}, 2=q${rGeom.q2}, Y=q${rGeom.qY}. Each fresh segment begins at the next qubit. <strong>M(2→1) always applies exactly one X at position 2 (q${rGeom.q2}), after the fresh ribbon and before the projectors.</strong> ${userInfo}${sourceNote} Each movement projects ${rSourceProjectorCount()} selected source stars near its old endpoint. The complete four-star source neighborhood remains part of the diagnostic audit. Other suggested X corrections and the selected star projectors remain editable hypotheses, not independently certified.`;
      const rSummary=rSourceProjectionsSelect.value==='charge' && rChargePlan?.ok
        ? '<p><strong>Verified charge-transport paths:</strong> '+Object.entries(rChargePlan.perMove).map(([m,qs])=>`${rEscape(m)}: ${qs.map(q=>'Z'+q).join(' ')}`).join(' ; ')+'</p>'
        : rSourceProjectionsSelect.value==='charge'?`<p class="r-error">${rEscape(rChargePlan?.reason||'Charge transport unavailable.')}</p>`:'';
      rCalc.innerHTML=rSummary+'<p>Complete both four-step processes to compare their final quantum states. The interface corrections must be validated first.</p>';
      rUpdateButtons();rRenderStep();setTimeout(rResize,350);
    }
    function rStepEvents(which,step) {
      if(rSourceProjectionsSelect.value==='charge'&&rChargeEvents){
        const compiled=rChargeEvents[which];
        if(compiled){
          const available=compiled[step]||compiled[Math.max(...Object.keys(compiled).map(Number))];
          if(available)return available.map(ev=>({...ev,qubits:ev.qubits?.slice()}));
        }
      }
      const events=[];
      for(let j=0;j<step;j++){
        const move=rSequences[which][j],seg=rSegments[move];
        for(const ev of seg.events)events.push({...ev,step:j+1,move});
        if(move==='S'){
          // Chronological splitting preparation: S -> P53 -> P48 for the
          // default calibrated 12x12 junction.  The same S is shared by both.
          for(const starId of rInitialSplittingStars)
            events.push({type:'P',starId,source:'splitting-local',step:j+1,move});
        }
        if(move!=='S') {
          // User-specified microscopic rule for M(2→1): the interface is at
          // the OLD position 2. Exactly one X there, AFTER the fresh s string
          // and BEFORE any interface star projection (no duplicate X).
          if(move==='M21')events.push({type:'X',qubits:[rGeom.q2],source:'interface-fixed',step:j+1,move});
          for(const q of rAdjust[move].x)events.push({type:'X',qubits:[q],source:'interface',step:j+1,move});
          for(const starId of rAdjust[move].stars)events.push({type:'P',starId,source:'interface',step:j+1,move});
          // The separately requested P53 at M(2→1) follows the selected source
          // projectors; it does not replace P48 and it must not be duplicated.
          if(move==='M21'&&rExtraM21Star!==null)
            events.push({type:'P',starId:rExtraM21Star,source:'m21-local',step:j+1,move});
          // Select the same local endpoint representative regardless of
          // whether this movement happens first or last in the T-junction.
          const targetStar=rEndpointFix[move];
          if(targetStar!==null&&targetStar!==undefined)
            events.push({type:'P',starId:targetStar,source:'endpoint-local',step:j+1,move});
        }
      }
      return events;
    }
    function rUnitaryOnly(events){return events.filter(e=>e.type!=='P');}
    function rStageEvents(which,step,checkpoint='projected'){
      if(step<1)return [];
      if(checkpoint==='projected')return rStepEvents(which,step);
      const previous=rStepEvents(which,step-1);
      const current=rStepEvents(which,step).slice(previous.length);
      if(checkpoint==='before')return previous;
      if(checkpoint==='ribbon')return [...previous,...current.filter(e=>e.source==='r-ribbon')];
      if(checkpoint==='x')return [...previous,...current.filter(e=>e.type!=='P')];
      return [...previous,...current];
    }
    function rExpectedPair(which,step){
      const endpoints=[rGeom.q1,rGeom.q2];
      for(let k=1;k<step-1;k++){
        const move=rSequences[which][k];
        const old=move==='M21'?rGeom.q2:rGeom.q1;
        const dest=move==='M21'?rGeom.q1:move==='Y'?rGeom.qY:rGeom.q0;
        const index=endpoints.indexOf(old);
        if(index>=0)endpoints[index]=dest;
      }
      return endpoints;
    }
    function rMoveEndpoints(which,step){
      const before=rExpectedPair(which,step),move=rSequences[which][step-1];
      const source=move==='M21'?rGeom.q2:rGeom.q1;
      const destination=move==='M21'?rGeom.q1:move==='Y'?rGeom.qY:rGeom.q0;
      const after=before.slice(),i=after.indexOf(source);
      if(i>=0)after[i]=destination;
      const spectator=before.find(q=>q!==source);
      return {source,destination,spectator,before,after};
    }
    // The RGB endpoint-locality radius is a GEOMETRIC diagnostic, not a
    // microscopic projector or a proof that the anyon charge is semionic.
    function rEndpointFluxReport(events,endpoints){
      const flux=rFluxIds(rUnitaryOnly(events));
      const groups=endpoints.map(q=>({q,items:[],maxDist:0}));
      for(const t of flux){
        const dd=endpoints.map(q=>Math.hypot(t.center[0]-rPoint(q).x,t.center[1]-rPoint(q).y));
        const j=dd[0]<=dd[1]?0:1;groups[j].items.push(t);groups[j].maxDist=Math.max(groups[j].maxDist,dd[j]);
      }
      const countRGB=groups.every(g=>g.items.length===3&&new Set(g.items.map(t=>t.color)).size===3);
      const withinRadius=groups.every(g=>g.maxDist<=1.85);
      return {flux,groups,countRGB,withinRadius,ok:flux.length===6&&countRGB&&withinRadius};
    }
    function rNearInterfaceTriangles(events,site,radius=1.15){
      const p=rPoint(site);return rFluxIds(rUnitaryOnly(events)).filter(t=>Math.hypot(t.center[0]-p.x,t.center[1]-p.y)<radius);
    }
    function rSpectatorFlux(events,site,radius=1.85){
      const p=rPoint(site);return rFluxIds(rUnitaryOnly(events)).filter(t=>Math.hypot(t.center[0]-p.x,t.center[1]-p.y)<=radius).map(t=>t.id).sort((a,b)=>a-b);
    }
    function rSameIds(a,b){return a.length===b.length&&a.every((v,i)=>v===b[i]);}

    function rTriangleShapes(events) {
      const triangles=rFluxIds(events),shapes=[];
      for(const t of triangles){const path=polygonPath(t.qubits);if(!path)continue;shapes.push({type:'path',path,fillcolor:'rgba(248,113,113,.14)',line:{color:'#ef4444',width:1.7,dash:'dot'},layer:'below'});}
      return shapes;
    }
    function rRenderStep() {
      if(!rSelectedKind||!rGeom)return;
      const active=rSequences[rActiveProcess][Math.max(0,rActiveStep-1)];
      const events=rStageEvents(rActiveProcess,rActiveStep,rCheckpoint),visibleEvents=rUnitaryOnly(events);
      const outlines=rTriangleShapes(visibleEvents);
      const pp=rGeom;
      const points=[['0',pp.q0],['1',pp.q1],['2',pp.q2],['Y',pp.qY]];
      const traceEdges={type:'scatter',mode:'lines',x:baseEdgeX,y:baseEdgeY,line:{width:1,color:'#94a3b8'},hoverinfo:'skip',name:'lattice',showlegend:false};
      // Show the full, non-straight Y spine even before the first movement.
      // The two orange corner markers make the paired 60° acute bend explicit.
      const yPath=[pp.q1,...pp.paths.Y].map(id=>rPoint(id));
      const ySpineTrace={type:'scatter',mode:'lines+markers',
        x:yPath.map(p=>p.x),y:yPath.map(p=>p.y),
        line:{width:3,color:'#0d9488',dash:'dash'},
        marker:{size:6,color:'#0d9488'},
        opacity:rActiveStep>1&&active==='Y'?0.92:0.48,
        hovertext:[pp.q1,...pp.paths.Y].map(id=>'Y spine q'+id),
        hoverinfo:'text',showlegend:false,name:'inward acute Y spine'};
      const yBendTrace={type:'scatter',mode:'markers',
        x:pp.yBendQubits.map(q=>rPoint(q).x),
        y:pp.yBendQubits.map(q=>rPoint(q).y),
        customdata:pp.yBendQubits,
        marker:{size:15,symbol:'diamond-open',color:'#d97706',
          line:{width:2,color:'#d97706'}},
        hovertemplate:'Acute Y bend corner q%{customdata}<extra></extra>',
        name:'two acute bend corners',showlegend:false};

      const traceSites={type:'scatter',mode:'markers',x:siteData.map(s=>s.x),y:siteData.map(s=>s.y),marker:{size:7,color:siteData.map(s=>s.color),line:{width:.5,color:'#334155'}},customdata:siteData.map(s=>s.id),text:siteData.map(s=>'Qubit '+s.id),hovertemplate:'%{text}<extra></extra>',name:'qubits',showlegend:false};
      const xTrace={type:'scatter',mode:'markers+text',x:[],y:[],text:[],marker:{size:12,symbol:'circle-open',line:{width:2,color:'#047857'}},textposition:'top center',textfont:{size:12,color:'#0f172a'},hovertext:[],hoverinfo:'text',name:'applied single-qubit gates',showlegend:false};
      const flags=new Map();
      for(const ev of visibleEvents)if(ev.qubits.length===1){const q=ev.qubits[0];if(!flags.has(q))flags.set(q,[]);flags.get(q).push(ev.type==='Rdag'?'R†':ev.type);}
      for(const [q,ops] of flags){const s=rPoint(q);xTrace.x.push(s.x);xTrace.y.push(s.y);xTrace.text.push(ops.length>3?ops.at(-2)+ops.at(-1)+'×'+Math.floor(ops.length/2):ops.join(''));xTrace.hovertext.push('Q'+q+': '+ops.join(' → '));}
      const czTraces=[];let ci=0;
      for(const ev of visibleEvents)if(ev.type==='CZ'){
        const [a,b]=ev.qubits,s1=rPoint(a),s2=rPoint(b),cx=(s1.x+s2.x)/2,cy=(s1.y+s2.y)/2+.22+.07*(ci%5);ci++;
        const x=[],y=[];for(let k=0;k<=15;k++){let t=k/15;x.push((1-t)**2*s1.x+2*(1-t)*t*cx+t*t*s2.x);y.push((1-t)**2*s1.y+2*(1-t)*t*cy+t*t*s2.y);}
        czTraces.push({type:'scatter',mode:'lines',x,y,line:{color:'#7c3aed',width:1.5},hoverinfo:'text',text:`CZ(Q${a},Q${b})`,showlegend:false});
      }
      const projectorShapes=[],projectorTrace={type:'scatter',mode:'markers+text',x:[],y:[],text:[],textposition:'middle center',textfont:{size:10,color:'#0369a1'},marker:{size:26,color:'rgba(56,189,248,.15)',line:{width:1,color:'#0284c7'}},hovertext:[],hoverinfo:'text',showlegend:false};
      for(const ev of events)if(ev.type==='P'){
        const st=starById.get(ev.starId);if(!st)continue;
        const path=polygonPath(st.inner_qubits);if(path)projectorShapes.push({type:'path',path,fillcolor:'rgba(14,165,233,.10)',line:{width:1.5,color:'#0284c7',dash:'dot'},layer:'below'});
        projectorTrace.x.push(st.center[0]);projectorTrace.y.push(st.center[1]);
        projectorTrace.text.push('P'+st.id+(['endpoint-local','splitting-local','m21-local'].includes(ev.source)?'*':''));
        const meaning=ev.source==='charge-clean-split'?'Clean splitting endpoint ':ev.source==='charge-clean-destination'?'Clean destination ':ev.source==='charge-source'?'Restored source ':ev.source==='endpoint-local'?'Fixed destination-local ':ev.source==='splitting-local'?'Fixed splitting-state ':ev.source==='m21-local'?'Fixed added M(2→1) ': 'Source-interface ';
        projectorTrace.hovertext.push(meaning+'projector (I+A_'+st.id+')/2');
      }
      const allStarCenters={type:'scatter',mode:'markers',x:starData.map(s=>s.center[0]),y:starData.map(s=>s.center[1]),marker:{size:10,color:'#0284c7',opacity:.28,symbol:'diamond'},customdata:starData.map(s=>s.id),hovertemplate:'Star A%{customdata}<extra></extra>',name:'r-star-centers',showlegend:false};
      const shownEndpoints=rActiveStep===1?[rGeom.q1,rGeom.q2]:rMoveEndpoints(rActiveProcess,rActiveStep).after;
      const gapStars=rBufferStarsBetween(shownEndpoints[0],shownEndpoints[1]);
      const gapTrace={type:'scatter',mode:'markers',x:gapStars.map(s=>s.center[0]),y:gapStars.map(s=>s.center[1]),
        marker:{size:17,color:'#16a34a',opacity:.6,symbol:'diamond-open',line:{width:2,color:'#15803d'}},
        customdata:gapStars.map(s=>s.id),hovertemplate:'Buffer star A%{customdata}: inspect excitation validation<extra></extra>',
        name:'geometric-buffer-stars',showlegend:false};
      const boundaryShown=shownEndpoints.flatMap(q=>rBoundaryStarsForEndpoint(q));
      const boundaryUnique=[...new Map(boundaryShown.map(st=>[st.id,st])).values()];
      const boundaryTrace={type:'scatter',mode:'markers',x:boundaryUnique.map(s=>s.center[0]),y:boundaryUnique.map(s=>s.center[1]),
        marker:{size:19,color:'#f59e0b',symbol:'square-open',line:{width:2,color:'#b45309'}},
        customdata:boundaryUnique.map(s=>s.id),hovertemplate:'Outward boundary-buffer star A%{customdata}<extra></extra>',
        name:'geometric-boundary-stars',showlegend:false};
      let violatedNow=[];
      let violatedStarShapes=[];
      let violatedStarTrace={type:'scatter',mode:'markers+text',x:[],y:[],text:[],textposition:'top center',
        textfont:{size:12,color:'#991b1b'},marker:{size:18,symbol:'diamond-open',color:'rgba(239,68,68,.08)',line:{width:2.3,color:'#dc2626'}},
        hovertext:[],hoverinfo:'text',name:'violated-stars',showlegend:false};
      try{
        if(!rExactCache)rExactCache=new RSymbolicEngine(siteData,starData,triangleData);
        const stageState=rExactCache.run(events);
        if(stageState && !stageState.dead){
          violatedNow=starData
            .map(st=>({star:st,value:rExactCache.starExpectation(stageState,st.id)}))
            .filter(item=>Number.isFinite(item.value)&&Math.abs(item.value-1)>1e-7);
          for(const item of violatedNow){
            const path=polygonPath(item.star.inner_qubits);
            if(path)violatedStarShapes.push({type:'path',path,fillcolor:'rgba(248,113,113,.08)',line:{width:2,color:'#dc2626',dash:'dot'},layer:'below'});
            violatedStarTrace.x.push(item.star.center[0]);
            violatedStarTrace.y.push(item.star.center[1]);
            violatedStarTrace.text.push('A'+item.star.id);
            violatedStarTrace.hovertext.push(`Violated star A${item.star.id}: ⟨A⟩ = ${item.value.toFixed(6)}`);
          }
        }
      }catch(_err){}
      const labels={type:'scatter',mode:'markers+text',x:points.map(p=>rPoint(p[1]).x),y:points.map(p=>rPoint(p[1]).y),text:points.map(p=>p[0]),textposition:'bottom center',textfont:{size:15,color:'#0f172a'},marker:{size:17,symbol:'circle-open',line:{width:2,color:'#0f172a'}},hoverinfo:'skip',showlegend:false};
      const xvals=siteData.map(s=>s.x),yvals=siteData.map(s=>s.y);
      const layout={margin:{l:26,r:18,t:26,b:24},height:530,showlegend:false,hovermode:'closest',uirevision:'r-study',paper_bgcolor:'#fff',plot_bgcolor:'#fff',xaxis:{visible:false,range:[Math.min(...xvals)-.8,Math.max(...xvals)+.8]},yaxis:{visible:false,scaleanchor:'x',scaleratio:1,range:[Math.min(...yvals)-.8,Math.max(...yvals)+.8]},shapes:[...outlines,...projectorShapes,...violatedStarShapes]};
      Promise.resolve(Plotly.react(rPlot,[traceEdges,ySpineTrace,yBendTrace,traceSites,...czTraces,xTrace,allStarCenters,gapTrace,boundaryTrace,projectorTrace,violatedStarTrace,labels],layout,{displaylogo:false,responsive:true,scrollZoom:true})).then(()=>{
        if(!rPlot._rClickBound && typeof rPlot.on==='function') {
          rPlot.on('plotly_click',rHandlePlotClick);rPlot._rClickBound=true;
        }
      }).catch(console.error);
      if(rActiveStep>1){
        const move=rSequences[rActiveProcess][rActiveStep-1];
        const targetStar=rEndpointFix[move];
        const targetText=targetStar===null||targetStar===undefined?'':` Fixed destination-local P${targetStar} is applied AFTER the selected source-interface projectors in both process orders. It is shown with * on the canvas and is not part of the editable source-star list.`;
        const extraText=move==='M21'&&rExtraM21Star!==null?` Fixed P${rExtraM21Star} is applied once after the selected interface stars.`:'';
        rFixedXNote.textContent=(move==='M21'
          ? `Mandatory interface operation: X at position 2 = qubit ${rGeom.q2} (applied exactly once, after the fresh 2→1 segment). Do NOT enter this qubit again below.`
          : 'There is no mandatory source X for this movement. Additional interface X corrections are editable below.')+extraText+targetText;
        rEditX.value=rAdjust[move].x.join(', ');
        rEditStars.value=rAdjust[move].stars.join(', ');
        rEditStars.disabled=rSourceProjectionsSelect.value==='charge';
        rSaveAdjust.disabled=false;
      }else{
        rFixedXNote.textContent='';rEditX.value='';rEditStars.value='';rSaveAdjust.disabled=true;
      }
      rUpdateStatus(events,active);rValidateSelected();setTimeout(rResize,220);
    }
    function rUpdateButtons(){for(const b of rStepButtons){const seq=b.dataset.rProcess,st=Number(b.dataset.rStep);b.classList.toggle('active',rActiveProcess===seq&&rActiveStep===st);b.classList.toggle('r-done',rCompleted[seq]>=st);b.disabled=rSourceProjectionsSelect.value==='charge'&&rChargePlan?.ok===false&&st>1;}}
    function rUpdateStatus(events,active){
      const counts={X:0,R:0,Rdag:0,CZ:0,P:0};events.forEach(e=>counts[e.type]++);
      const fluxes=rFluxIds(rUnitaryOnly(events));
      const label=rActiveStep?`${rActiveProcess} · Step ${rActiveStep}: ${rDescriptions[active]} · checkpoint: ${rCheckpoint}`:'Choose one of the process buttons.';
      const value=`${counts.X} X · ${counts.R} R${counts.Rdag ? ` · ${counts.Rdag} R†` : ''} · ${counts.CZ} CZ · ${counts.P} star projectors; ${fluxes.length} excited triangles before projectors`;
      let violatedStage='';
      try{
        if(!rExactCache)rExactCache=new RSymbolicEngine(siteData,starData,triangleData);
        const stageState=rExactCache.run(events);
        if(stageState && !stageState.dead){
          const ids=starData.filter(st=>{const v=rExactCache.starExpectation(stageState,st.id);return Number.isFinite(v)&&Math.abs(v-1)>1e-7;}).map(st=>'A'+st.id);
          violatedStage=ids.length?`Violated stars shown on the canvas: ${ids.join(', ')}`:'No violated complete stars at this checkpoint.';
        }else if(stageState && stageState.dead){
          violatedStage='This checkpoint has zero postselection weight, so violated-star readout is not shown.';
        }
      }catch(_err){}
      const chargeStage=rSourceProjectionsSelect.value==='charge'?rChargePlan?.stages?.[rActiveProcess]?.[rActiveStep-1]:null;
      const diff=rSourceProjectionsSelect.value==='charge'?
        (rActiveStep===1?`Clean splitting endpoint P+: ${rChargePlan?.stages?.A?.[0]?.cleanStars?.map(id=>'A'+id).join(', ')||'not available'}. `:
          (chargeStage?.zQubits?`Transport electric charge (${chargeStage.colour}) from A${chargeStage.fromStar} to A${chargeStage.toStar}: ${chargeStage.zQubits.map(id=>'Z'+id).join(' ')}; all source stars: ${chargeStage.projectedSourceStars.map(id=>'A'+id).join(', ')}; clean destination ${chargeStage.cleanDestinationProjector===null?'already fixed':'P+'+chargeStage.cleanDestinationProjector}.`:
            `Charge-aware plan blocked: ${rChargePlan?.reason||'not available'}`))+
        (violatedStage?` ${violatedStage}`:'')
        :rActiveStep>1?
        `${active==='M21'?`Fixed X at position 2: q${rGeom.q2}; `:''}Additional interface X: ${rAdjust[active].x.length?rAdjust[active].x.join(', '):'none'}; source-interface stars: ${rAdjust[active].stars.map(id=>'A'+id).join(', ')||'none'}; ${active==='M21'&&rExtraM21Star!==null?'fixed extra P'+rExtraM21Star+'; ':''}${rEndpointFix[active]!=null?'fixed endpoint-local P'+rEndpointFix[active]+' (after source projections); ':''}${violatedStage?`; ${violatedStage}`:''}`:(`Splitting preparation: ${rInitialSplittingStars.length?rInitialSplittingStars.map(id=>'P'+id).join(' → '):'no fixed splitting projections on this geometry'}; ${violatedStage}`);
      document.getElementById('r-stage-caption').innerHTML=`<strong>${rEscape(label)}</strong><div>${rEscape(value)}</div><div>${rEscape(diff)}</div>`;
      if(rSourceProjectionsSelect.value==='charge'&&rChargePlan?.ok===false)
        rCalc.innerHTML=`<p class="r-error"><strong>Transport blocked:</strong> ${rEscape(rChargePlan.reason)}. Choose the 8-step geometry or prepare a different splitting fusion channel.</p>`;
      else if(rCompleted.A===4 && rCompleted.B===4)rComputeR();
      else rCalc.innerHTML=`<p><strong>Not evaluated yet.</strong> Complete both four-stage processes. For each move, examine the suggested interface X and projector star IDs and correct them as needed.</p><div class="r-math">R<sub>candidate</sub> = &lt;Ψ<sub>2</sub>|Ψ<sub>1</sub>&gt; / (‖Ψ<sub>1</sub>‖‖Ψ<sub>2</sub>‖)</div>`;
    }
    function rFormatComplex(z){return `${z.re.toFixed(6)} ${z.im<0?'−':'+'} ${Math.abs(z.im).toFixed(6)} i`;}
    function rWholeStateChecks(events,expected0,expectedY){
      const tris=rFluxIds(rUnitaryOnly(events));
      const colored={L:[],Y:[]};
      const p0=rPoint(expected0),py=rPoint(expectedY);
      for(const t of tris){let d0=Math.hypot(t.center[0]-p0.x,t.center[1]-p0.y),dy=Math.hypot(t.center[0]-py.x,t.center[1]-py.y);colored[d0<=dy?'L':'Y'].push(t);}
      const ok=Object.values(colored).every(arr=>arr.length===3 && new Set(arr.map(t=>t.color)).size===3);
      return {ok,fluxIds:tris.map(t=>t.id),colored};
    }
    let rLastSymbolicReport=null;
    function rWeightGroups(state,which) {
      return rSequences[which].map((move,k)=>{
        const terms=state.projectionLog.filter(x=>x.step===k+1);
        const zero=terms.some(t=>t.p===0);
        const logp=zero?-Infinity:terms.reduce((n,t)=>n+(t.log2p??0),0);
        return {step:k+1,move,stars:terms.map(t=>t.starId),p:zero?0:2**logp,w:zero?null:2**(-logp/2),log2p:zero?null:logp};
      });
    }
    function rNumber(v) {
      if(v===null||!Number.isFinite(v))return 'undefined';
      if(v===0)return '0';if(v===1)return '1';
      return (Math.abs(v)<1e-5||Math.abs(v)>1e6)?v.toExponential(6):Number(v.toPrecision(8)).toString();
    }
    function rExactForm(result) {
      if(result.zero)return '0';
      return `2<sup>${result.power}</sup> exp(iπ × ${result.phase8}/4)`;
    }
    function rWeightTable(state,which) {
      const groups=rWeightGroups(state,which);
      let html=`<details open><summary><strong>Process (${which==='A'?1:2}): projection normalization</strong></summary>`;
      html+='<table class="r-symbolic-table"><thead><tr><th>Step</th><th>p = ⟨P†P⟩</th><th>w = 1/√p</th></tr></thead><tbody>';
      for(const g of groups)html+=`<tr><td>${g.step}. ${rEscape(rDescriptions[g.move])}<br><small>${g.stars.map(id=>'A'+id).join(', ')||'No projections'}</small></td><td>${rNumber(g.p)}</td><td>${rNumber(g.w)}</td></tr>`;
      html+='</tbody></table><p class="r-caveat">p is conditional on all earlier successful, normalized steps. Each movement uses the product of its per-projector weights; no independence of outcomes is assumed.</p></details>';
      html+='<details><summary>Individual star probabilities and weights</summary><table class="r-symbolic-table"><thead><tr><th>Star / step</th><th>p</th><th>w</th></tr></thead><tbody>';
      for(const t of state.projectionLog)html+=`<tr><td>A${t.starId} / ${t.step??'–'}</td><td>${rNumber(t.p)}</td><td>${rNumber(t.w)}</td></tr>`;
      html+='</tbody></table></details>';return html;
    }
    function rSymbolicMethodHTML(engine,contraction) {
      const meta=engine.metadata();
      return `${contraction?`<details open class="calculation-working"><summary><strong>Working: normalized overlap</strong></summary>${ipContractionWorkingHTML(contraction,'⟨ψ₂|ψ₁⟩')}</details>`:''}
        <details><summary><strong>How the symbolic calculation works</strong></summary>
        <p>Evaluates ⟨Ω|K₂†K₁|Ω⟩ and projector norms by exact operator/phase-polynomial contraction. Pauli parities and CZ phases are combined algebraically. Projection branches remain binary variables in a compact quadratic polynomial; they are never expanded into an amplitude vector.</p>
        <div class="r-math">0 amplitude arrays · ${meta.physicalQubits} physical qubits · ${meta.completeStars} independent complete stars<br>Last overlap: ${contraction?.variables??0} binary variables; ${contraction?.rank??0} matching constraints; ${contraction?.freeVariables??0} free variables eliminated algebraically.</div>
        <p>All complex phases, including global R-gate phases and the signs from reordering X/CZ/star operations, are retained. A zero postselection branch has no normalization and no R value.</p>
        <p><strong>Open-boundary reference:</strong> Ω is the same normalized star-generated state from |0…0⟩ as in the earlier amplitude engine. Products of Bₜ have expectation +1, and an anticommuting star proves zero. A residual outside the Bₜ span is <em>not automatically zero</em>: this reference fixes ${meta.extraDiagonalConstraints} additional diagonal degrees of freedom beyond the ${meta.triangleRank} independent triangle constraints.</p>
        <label for="r-z-query">Check a residual Z string on Ω (qubit IDs)</label>
        <input id="r-z-query" placeholder="e.g. 99, 100, 101" aria-label="Residual Z qubit IDs"/>
        <button class="btn" id="r-z-test">Check Z residual</button><div id="r-z-answer" aria-live="polite"></div>
        <p class="r-caveat">This compresses the user's residual-Z summation rather than listing exponentially many terms. It supports the displayed X/Z/R/CZ/star-projector gate set and independent open-patch star basis; it is not a generic polynomial-time simulator for arbitrary quantum gates.</p>
      </details>`;
    }
    function rAllStageBufferAudit(engine){
      const rows=[];
      for(const which of ['A','B'])for(let step=1;step<=4;step++){
        const events=rStepEvents(which,step);
        const endpoints=step===1?[rGeom.q1,rGeom.q2]:rMoveEndpoints(which,step).after;
        const state=engine.run(events);
        const gap=rGapStarReport(events,endpoints[0],endpoints[1],engine,state);
        const boundary=rBoundaryReport(events,endpoints,engine,state);
        const flux=rEndpointFluxReport(events,endpoints);
        rows.push({which,step,endpoints,geometricStars:gap.geometricCount,
          cleanStars:gap.quantumClean,cleanIDs:gap.stars.filter(x=>x.clean).map(x=>x.id),
          separationOK:gap.quantumOK===true,boundary, boundaryOK:boundary.quantumOK===true,
          fluxCount:flux.flux.length,endpointsOK:flux.ok,postselectionAlive:!state.dead});
      }
      return rows;
    }
    function rAllStageAuditHTML(rows){
      let html='<details open><summary><strong>Complete endpoint/boundary buffer audit (all eight stages)</strong></summary>';
      html+='<table class="r-symbolic-table"><thead><tr><th>Process / step</th><th>Clean inter-endpoint stars</th><th>Clean boundary stars</th><th>Endpoint flux</th></tr></thead><tbody>';
      for(const x of rows){
        const move=rSequences[x.which][x.step-1];
        html+=`<tr><td>(${x.which==='A'?'1':'2'}) · ${x.step}: ${rEscape(rDescriptions[move])}</td>`+
          `<td>${x.cleanStars}/${x.geometricStars} ${x.separationOK?'✓':'✗'}<br><small>${x.cleanIDs.map(id=>'A'+id).join(', ')||'none'}</small></td>`+
          `<td>${x.boundary.perEndpoint.map(o=>'q'+o.endpoint+': '+o.quantumCleanCount+'/'+o.geometricCount+(o.quantumOK?' ✓':' ✗')).join('<br>')}</td>`+
          `<td>${x.fluxCount} Bₜ=−1 ${x.endpointsOK?'✓':'✗'}${x.postselectionAlive?'':' (zero branch)'}</td></tr>`;
      }
      html+='</tbody></table><p class="r-caveat">A clean buffer star is a complete Aₛ with ⟨Aₛ⟩=+1 and no excited Bₜ sharing its six X-tip qubits. At least one clean corridor star is required between each actual pair of endpoints, AND one complete clean star is required on the outward boundary side of each occupied endpoint, at every completed stage. The workbench enforces a minimum two-complete-star geometric corridor, and independently audits quantum cleanliness. Passing the gap check alone does not guarantee that all endpoint fluxes or fusion data are correct.</p></details>';
      return html;
    }
    function rComputeR(){
      const A=rStepEvents('A',4),B=rStepEvents('B',4),cA=rWholeStateChecks(A,rGeom.q0,rGeom.qY),cB=rWholeStateChecks(B,rGeom.q0,rGeom.qY);
      let section=`<p><strong>Two protocol outputs:</strong> (1): ${cA.fluxIds.length} excited triangles; (2): ${cB.fluxIds.length}. ${cA.ok&&cB.ok?'Both have three RGB triangles near each endpoint.':'The final triangle pattern is not two clean RGB endpoints.'}</p>`;
      if(!cA.ok||!cB.ok)section+='<p class="r-error">Not a calibrated exchange: the final flux syndrome does not match two RGB anyons at 0 and Y.</p>';
      rLastSymbolicReport=null;
      rCalc.innerHTML=section+'<p>Contracting operators and normalizing projector branches…</p>';
      const token=++rCalcToken;
      setTimeout(()=>{
        if(token!==rCalcToken)return;
        try {
          const start=performance.now();
          if(!rExactCache)rExactCache=new RSymbolicEngine(siteData,starData,triangleData);
          const first=rExactCache.run(A),second=rExactCache.run(B);
          section+='<p class="r-symbolic-badge">Phase-sensitive symbolic calculation · no amplitude enumeration</p>';
          if(first.dead||second.dead){
            section+='<p class="r-error">R is undefined: '+[first.dead?'process (1)':null,second.dead?'process (2)':null].filter(Boolean).join(' and ')+' has a zero-probability projection. A factor w cannot normalize the zero vector.</p>';
            const failed=[...first.projectionLog.map(x=>({...x,process:'(1)'})),...second.projectionLog.map(x=>({...x,process:'(2)'}))].filter(x=>x.p===0);
            section+=`<p class="r-error"><strong>Exact zero branches:</strong> ${failed.map(x=>`process ${x.process}, step ${x.step}, P+ at A${x.starId}`).join('; ')||'none recorded'}. The four selected source stars can have product eigenvalue −1: it is then algebraically impossible for all four Aₛ to equal +1 simultaneously. Increasing the spine length alone cannot repair that condition.</p>`;
            section+=rWeightTable(first,'A')+rWeightTable(second,'B');
            rLastSymbolicReport={status:'zero-postselection',engine:rExactCache.metadata(),kind:rSelectedKind,geometry:rGeom,adjustments:rAdjust,splittingProjectors:rInitialSplittingStars,extraM21Projector:rExtraM21Star,destinationLocalProjectors:rEndpointFix,eventsA:A,eventsB:B,projectorsA:first.projectionLog,projectorsB:second.projectionLog};
            section+='<button class="btn" id="r-export-symbolic">Export calculation JSON</button>';
            rCalc.innerHTML=section;setTimeout(rResize,120);return;
          }
          // Both states are already normalized after every successful P.
          const exact=rExactCache.innerExact(first,second,true),w=rSymComplex(exact);
          const n1=rExactCache.norm(first),n2=rExactCache.norm(second);
          const rawN1=rExactCache.rawNorm(first),rawN2=rExactCache.rawNorm(second);
          const rawExact={...exact,power:exact.power+(first.logSuccess+second.logSuccess)/2};
          const z=rSymComplex(rawExact),mag=Math.hypot(w.re,w.im),phase=mag>1e-10?Math.atan2(w.im,w.re)/Math.PI:null;
          const checked=[...new Set([...A,...B].filter(ev=>ev.type==='P').map(ev=>ev.starId))];
          const starA=checked.map(id=>({id,value:rExactCache.starExpectation(first,id)}));
          const starB=checked.map(id=>({id,value:rExactCache.starExpectation(second,id)}));
          const chosenEndpointStars=rSourceProjectionsSelect.value==='charge'?[]:[...new Set([rEndpointFix.M0,rEndpointFix.Y].filter(id=>id!==null&&id!==undefined))];
          const endpointStarChecks=chosenEndpointStars.map(id=>({id,
            process1:rExactCache.starExpectation(first,id),
            process2:rExactCache.starExpectation(second,id)}));
          const allSingleStarMismatch=starData.map(st=>({id:st.id,
            process1:rExactCache.starExpectation(first,st.id),process2:rExactCache.starExpectation(second,st.id)}))
            .filter(v=>!Number.isFinite(v.process1)||!Number.isFinite(v.process2)||Math.abs(v.process1-v.process2)>1e-8);
          const brokenA=starA.filter(s=>!Number.isFinite(s.value)||Math.abs(s.value-1)>1e-7).map(s=>s.id);
          const brokenB=starB.filter(s=>!Number.isFinite(s.value)||Math.abs(s.value-1)>1e-7).map(s=>s.id);
          // Extra local-star audit at the *vacated* source q2.  This catches
          // stars that are not among the three heuristic M(2→1) projectors.
          // An endpoint gap can be clean even if the old endpoint is not.
          const srcPoint=rPoint(rGeom.q2);
          const vacatedStars=starData.filter(st=>Math.hypot(
            st.center[0]-srcPoint.x,st.center[1]-srcPoint.y)<=2.1+1e-6);
          const vacatedA=vacatedStars.map(st=>({id:st.id,value:rExactCache.starExpectation(first,st.id)}));
          const vacatedB=vacatedStars.map(st=>({id:st.id,value:rExactCache.starExpectation(second,st.id)}));
          const unrestoredA=vacatedA.filter(st=>!Number.isFinite(st.value)||Math.abs(st.value-1)>1e-7);
          const unrestoredB=vacatedB.filter(st=>!Number.isFinite(st.value)||Math.abs(st.value-1)>1e-7);
          const gapA=rGapStarReport(A,rGeom.q0,rGeom.qY,rExactCache,first);
          const gapB=rGapStarReport(B,rGeom.q0,rGeom.qY,rExactCache,second);
          const stageAudit=rAllStageBufferAudit(rExactCache);
          const allGapsOK=stageAudit.every(x=>x.separationOK&&x.boundaryOK&&x.postselectionAlive);
          const allEndpointsOK=stageAudit.every(x=>x.endpointsOK);
          const phaseOnly=cA.ok&&cB.ok&&rSameIds(cA.fluxIds.slice().sort((a,b)=>a-b),cB.fluxIds.slice().sort((a,b)=>a-b))&&Math.abs(mag-1)<1e-9;
          const passes=phaseOnly&&allGapsOK&&allEndpointsOK&&gapA.quantumOK&&gapB.quantumOK&&brokenA.length===0&&brokenB.length===0&&unrestoredA.length===0&&unrestoredB.length===0;
          const phaseName=phaseOnly&&Math.abs(w.re)<1e-8&&Math.abs(Math.abs(w.im)-1)<1e-8?(w.im>0?'+i':'−i'):'unit-magnitude complex phase';
          const status=phaseOnly
            ?`Phase-only final states: ${phaseName} in this finite-patch calculation. ${passes?'Local audit passes;':'Some strict boundary/intermediate-stage checks remain unresolved;'} Fusion-sector identification and transport isometry are not yet independently certified.`
            :'INCONCLUSIVE — final states are not related by a unit-magnitude phase';
          section+=`<div class="r-math">Normalized ⟨ψ₂|ψ₁⟩ = <strong>${rFormatComplex(w)}</strong><br>Exact form: ${rExactForm(exact)}<br>|overlap| = ${mag.toFixed(8)}${phase===null?'':`; arg / π = ${phase.toFixed(6)}`}<br>Final normalized norms: ${rNumber(n1)}, ${rNumber(n2)}</div>`;
          section+=`<p><strong>${status}</strong></p>`;
          if(unrestoredA.length||unrestoredB.length||rSourceProjectorCount()===2){
            section+=`<p class="r-error"><strong>Source-charge restoration is not certified.</strong> The two-P+ mode leaves unprojected nearby stars; an exact ±i phase here is a property of these specific postselected circuits, not proof of a topological exchange. Vacated position 2: process (1) ${unrestoredA.length?unrestoredA.map(x=>'A'+x.id+' = '+rNumber(x.value)).join(', '):'all +1'}; process (2) ${unrestoredB.length?unrestoredB.map(x=>'A'+x.id+' = '+rNumber(x.value)).join(', '):'all +1'}. No large-patch splitting-sector projector has been independently calibrated.</p>`;
          }
          section+=rSourceProjectionsSelect.value==='charge'?`<p><strong>Charge-aware endpoint selection:</strong> each flux-free violated destination star was projected only if necessary, after its electric Z-string correction. The initial pair uses the two uniquely clean splitting stars; no fixed legacy destination projector is used.</p>`:`<p><strong>Chosen local endpoint sectors:</strong> ${endpointStarChecks.map(s=>'A'+s.id+': ⟨A⟩ in process (1) = '+rNumber(s.process1)+', process (2) = '+rNumber(s.process2)).join('; ')||'no unique outward destination-local star available on this geometry'}. The fixed destination projectors follow the selected source-interface projectors.</p>`;
          section+=`<p><strong>Single-star comparison:</strong> ${allSingleStarMismatch.length===0?'All '+starData.length+' complete-star expectations agree between the two final states.':'Different expectations at '+allSingleStarMismatch.length+' complete star(s): '+allSingleStarMismatch.map(x=>'A'+x.id).join(', ')+'.'} ${allSingleStarMismatch.length===0&&mag<1-1e-9?'Equal individual Aₛ expectations and identical triangle syndromes do not imply identical endpoint quantum states.':''}</p>`;
          section+=`<p><strong>Required one-star inter-endpoint buffer:</strong> process (1): ${gapA.quantumClean} clean out of ${gapA.geometricCount} complete corridor stars; process (2): ${gapB.quantumClean} clean out of ${gapB.geometricCount}. ${gapA.quantumOK&&gapB.quantumOK?'Both final endpoint gaps have at least one star with flux-free adjacent triangles and ⟨Aₛ⟩=+1.':'Insufficient clean-star separation in one or both final states. Correct the microscopic movement before interpreting a phase.'}</p>`;
          if(!passes&&mag<1-1e-9)section+='<p class="r-error">The output states are not proportional. Normalization is already included; it cannot turn a magnitude below one into a valid exchange phase.</p>';
          if(stageAudit.some(x=>!x.boundaryOK))section+='<p class="r-error">Boundary one-star physical-cleanliness test fails at one or more completed stages. This is independent of the purely geometric one-star clearance.</p>';
          section+=rAllStageAuditHTML(stageAudit);
          section+=rWeightTable(first,'A')+rWeightTable(second,'B');
          section+=`<details><summary><strong>Ground-state sandwich and total normalization</strong></summary><div class="r-math">Kⱼ = ordered circuit with unscaled P=(I+A)/2<br>⟨Ω|K₂†K₁|Ω⟩ = ${rFormatComplex(z)}<br>Exact raw form: ${rExactForm(rawExact)}<br>⟨Ω|K₁†K₁|Ω⟩ = ${rNumber(rawN1**2)}<br>⟨Ω|K₂†K₂|Ω⟩ = ${rNumber(rawN2**2)}<br>Total w₁ = ${rNumber(1/rawN1)}; total w₂ = ${rNumber(1/rawN2)}<br>⟨ψ₂|ψ₁⟩ = (∏ w₂)(∏ w₁) ⟨Ω|K₂†K₁|Ω⟩</div></details>`;
          section+=`<p>Final selected-star check: process (1) ${brokenA.length?'A'+brokenA.join(', A')+' not restored':'all requested stars +1'}; process (2) ${brokenB.length?'A'+brokenB.join(', A')+' not restored':'all requested stars +1'}.</p>`;
          section+=`<p><strong>Vacated position 2 (all ${vacatedStars.length} neighboring complete stars):</strong> process (1): ${unrestoredA.length?unrestoredA.map(x=>'A'+x.id+' = '+rNumber(x.value)).join(', '):'all +1'}; process (2): ${unrestoredB.length?unrestoredB.map(x=>'A'+x.id+' = '+rNumber(x.value)).join(', '):'all +1'}. ${unrestoredA.length||unrestoredB.length?'Not fully restored: a correct triangle count is insufficient for transport certification.':'Locally restored in both outputs.'}</p>`;
          section+=rSymbolicMethodHTML(rExactCache,exact);
          section+='<p class="r-caveat">The positive w factors normalize these specific successful branches. This alone does not establish state-independent success probability or preservation of a multidimensional fusion space. This longer-arm geometry changes the generated ribbons; heuristic interface operations may require recalibration, and no R phase is accepted if the clean-star buffer fails.</p>';
          const elapsed=performance.now()-start;
          section+=`<p class="r-caveat">Calculation and selected-star checks: ${elapsed.toFixed(1)} ms on this browser.</p><button class="btn" id="r-export-symbolic">Export calculation JSON</button>`;
          rLastSymbolicReport={status,kind:rSelectedKind,geometry:rGeom,chargeTransport:rSourceProjectionsSelect.value==='charge'?{ok:rChargePlan?.ok,reason:rChargePlan?.reason,initialProjectors:rChargePlan?.initialProjectors,stages:rChargePlan?.stages,perMove:rChargePlan?.perMove}:null,adjustments:rAdjust,splittingProjectors:rInitialSplittingStars,extraM21Projector:rExtraM21Star,destinationLocalProjectors:rEndpointFix,m21SyndromeCalibration:rM21SyndromeSuggestion,engine:rExactCache.metadata(),normalization:'positive normalization after every successful star projector',eventsA:A,eventsB:B,projectionGroupsA:rWeightGroups(first,'A'),projectionGroupsB:rWeightGroups(second,'B'),projectorsA:first.projectionLog,projectorsB:second.projectionLog,rawNormA:rawN1,rawNormB:rawN2,normalizedNormA:n1,normalizedNormB:n2,rawOverlap:z,overlap:w,exactOverlap:exact,exactRawOverlap:rawExact,magnitude:mag,phasePi:phase,selectedStarExpectationsA:starA,selectedStarExpectationsB:starB,endpointStarChecks,allSingleStarMismatch,vacatedSourceStarsA:vacatedA,vacatedSourceStarsB:vacatedB,bufferA:gapA,bufferB:gapB,allStageBufferAudit:stageAudit,boundaryClearanceAllStages:stageAudit.every(x=>x.boundaryOK),triangleIdsA:cA.fluxIds,triangleIdsB:cB.fluxIds,timeMs:elapsed};
          if(token!==rCalcToken)return;
          rCalc.innerHTML=section;setTimeout(rResize,120);
        }catch(e){rCalc.innerHTML=section+'<p class="r-error">Symbolic evaluation failed: '+rEscape(e.message)+'</p>';console.error(e);}
      },15);
    }

    function rValidationContext(which,step,engine){
      const move=rSequences[which][step-1],info=rMoveEndpoints(which,step);
      const beforeEv=rStageEvents(which,step,'before');
      const ribbonEv=rStageEvents(which,step,'ribbon');
      const xEv=rStageEvents(which,step,'x');
      const projEv=rStageEvents(which,step,'projected');
      const eventSnapshots=[beforeEv,ribbonEv,xEv,projEv];
      const stageEvents=[ribbonEv.slice(beforeEv.length),xEv.slice(ribbonEv.length),projEv.slice(xEv.length)];
      let state=null,stageStates=null,results=[];
      if(engine){
        state=engine.run(beforeEv);stageStates=[engine.copy(state)];
        for(const events of stageEvents){
          for(const ev of events)engine.gate(state,ev);
          stageStates.push(engine.copy(state));
        }
      }
      const projectors=projEv.slice(xEv.length).filter(e=>e.type==='P');
      const checked=[...new Set(projectors.map(e=>e.starId))];
      const nearby=starData.slice().sort((a,b)=>{
        const p=rPoint(info.source);
        return Math.hypot(a.center[0]-p.x,a.center[1]-p.y)-Math.hypot(b.center[0]-p.x,b.center[1]-p.y);
      }).slice(0,Math.max(6,checked.length)).map(s=>s.id);
      const starIds=[...new Set([...checked,...nearby])];
      for(let k=0;k<eventSnapshots.length;k++){
        const report=rEndpointFluxReport(eventSnapshots[k],k===0?info.before:info.after);
        const fluxNearSource=rNearInterfaceTriangles(eventSnapshots[k],info.source);
        const spectatorIds=rSpectatorFlux(eventSnapshots[k],info.spectator);
        const expectations=state?Object.fromEntries(starIds.map(id=>[id,engine.starExpectation(stageStates[k],id)])):null;
        results.push({events:eventSnapshots[k],report,fluxNearSource,spectatorIds,expectations,norm:state?engine.norm(stageStates[k]):null});
      }
      const beforeSpectator=rSpectatorFlux(beforeEv,info.spectator);
      const spectatorUnchanged=rSameIds(beforeSpectator,results[3].spectatorIds);
      const sourceClean=results[2].fluxNearSource.length===0;
      // Check EVERY complete star intersecting the vacated interface region,
      // not only the selected projectors. The four complete source stars in the 2.1-unit neighborhood remain
      // audited even if only two are selected for the exploratory protocol.
      const sourceCenter=rPoint(info.source);
      const interfaceStarIds=starData.filter(st=>Math.hypot(st.center[0]-sourceCenter.x,st.center[1]-sourceCenter.y)<=2.1+1e-7).map(st=>st.id);
      const unrestoredInterface=state?interfaceStarIds.filter(id=>{
        const v=results[3].expectations[id];
        return !Number.isFinite(v)||Math.abs(v-1)>1e-7;
      }):null;
      const restored=state?checked.filter(id=>!Number.isFinite(results[3].expectations[id])||Math.abs(results[3].expectations[id]-1)>1e-7):null;
      const nPrior=stageStates?stageStates[0].outcomes.length:0;
      const newRatios=stageStates?stageStates[3].outcomes.slice(nPrior):null;
      const nonzero=newRatios?newRatios.every(x=>x>1e-12):null;
      const pCombined=newRatios?newRatios.reduce((a,b)=>a*b,1):null;
      const gap=rGapStarReport(projEv,info.after[0],info.after[1],engine,stageStates?stageStates[3]:null);
      return {which,step,move,info,results,starIds,checked,projectors,restored,interfaceStarIds,unrestoredInterface,newRatios,nonzero,pCombined,spectatorUnchanged,sourceClean,inputValid:results[0].report.ok,gap};
    }
    function rVFlag(value,yes,no,unknown='not evaluated'){
      if(value===null||value===undefined)return `<span class="r-v-neutral">${unknown}</span>`;
      return `<span class="${value?'r-v-ok':'r-v-bad'}">${value?yes:no}</span>`;
    }
    function rVContextSummary(ctx){
      const fin=ctx.results[3], report=fin.report;
      return `<tr><td>${ctx.which==='A'?'(1): Y spectator':'(2): 0 spectator'}</td><td>${rVFlag(ctx.sourceClean,'clear','residual flux')}</td><td>${rVFlag(report.ok,'RGB × 2','mismatch')}</td><td>${rVFlag(ctx.spectatorUnchanged,'unchanged','changed')}</td><td>${rVFlag(ctx.restored===null?null:ctx.restored.length===0,'all +1','not all +1')}</td></tr>`;
    }
    function rValidationHTML(ctx,other){
      const v=ctx.results, labels=['Before move','After new ribbon','After interface X','After projections'];
      const info=ctx.info,validFlux=v[3].report;
      let html=`<p class="r-v-row"><strong>${ctx.which==='A'?'Process (1)':'Process (2)'}, ${rEscape(rDescriptions[ctx.move])}</strong><br>Source: q${info.source} · Target: q${info.destination} · Spectator: q${info.spectator}</p>`;
      html+=`<div class="r-v-row">${rVFlag(ctx.inputValid,'✓ Input has two expected RGB clusters','⚠ Input already has extra/misplaced flux')}</div>`;
      if(!ctx.inputValid)html+='<p class="r-v-hint">The preceding move has already failed the flux check. A failure here cannot be attributed to this movement alone; fix the earlier move first.</p>';
      html+='<table><thead><tr><th>Checkpoint</th><th>B<sub>t</sub>=−1</th><th>RGB at endpoints</th><th>Source flux*</th></tr></thead><tbody>';
      for(let i=0;i<v.length;i++){
        const out=v[i].report;
        const expectation=i===0?'before move':i===1?'intermediate':(out.ok?'yes':'no');
        html+=`<tr><td>${labels[i]}</td><td>${out.flux.length}</td><td>${expectation}</td><td>${v[i].fluxNearSource.length}</td></tr>`;
      }
      html+='</tbody></table>';
      html+=`<div class="r-v-row">${rVFlag(ctx.sourceClean,'✓ Old interface flux cleared after X','✗ Residual interface flux after X')} · ${rVFlag(validFlux.ok,'✓ Final RGB clusters at targets','✗ Final RGB clusters not clean')} · ${rVFlag(ctx.spectatorUnchanged,'✓ Spectator triangle IDs unchanged','✗ Spectator triangle IDs changed')}</div>`;
      html+=`<p class="r-v-hint">*Source flux means excited triangle centers within 1.15 lattice units of the source. RGB locality uses a 1.85-unit radius and checks three distinct colors at each expected endpoint. These geometric thresholds are diagnostics, not topological proofs.</p>`;
      html+=`<div class="r-v-row">Final triangle IDs: <span class="r-validation-codes">${validFlux.flux.map(t=>'B'+t.id).join(', ')||'none'}</span></div>`;
      if(ctx.move==='M21'&&rM21SyndromeSuggestion){
        const info=rM21SyndromeSuggestion;
        html+=`<div class="r-v-row"><strong>Both-context source syndrome check:</strong> ${rEscape(info.reason)}<br><small>Extra interface X from triangle calibration: ${info.ok?(info.qubits.map(q=>'q'+q).join(', ')||'none'):'unresolved'}. Correction settings remain editable. Matching triangles does not certify fusion-channel transport.</small></div>`;
      }
      // Projected-star success alone can conceal another unresolved complete
      // star near the source. Report it; do NOT silently add projectors.
      if(ctx.restored!==null){
        const unprojected=ctx.starIds.filter(id=>!ctx.checked.includes(id)&&
          Number.isFinite(v[3].expectations[id])&&Math.abs(v[3].expectations[id]-1)>1e-7);
        if(unprojected.length)html+=`<div class="r-v-row r-v-bad"><strong>Warning: unprojected nearby stars are not +1:</strong> ${unprojected.map(id=>'A'+id+' = '+v[3].expectations[id].toFixed(3)).join('; ')}. Flux correction alone does not restore these stars.</div>`;
      }
      const gap=ctx.gap;
      const edge=rBoundaryReport(ctx.results[3].events,ctx.info.after,null,null);
      html+=`<div class="r-v-row"><strong>Open-boundary one-star geometry:</strong> ${edge.perEndpoint.map(e=>'q'+e.endpoint+': '+e.geometricCount+' complete star(s) to nearest edge').join('; ')}. Full Aₛ/Bₜ cleanliness is checked in the eight-stage audit once both processes are completed.</div>`;
      html+=`<div class="r-v-row"><strong>One-star separation (after this move):</strong> ${gap.geometricCount} complete star centers in the endpoint gap; ${gap.geometricClean} have no adjacent Bₜ violations; ${gap.quantumOK===null?'star expectations unavailable':gap.quantumClean+' have both Bₜ=+1 locally and ⟨Aₛ⟩=+1'}. ${rVFlag(gap.quantumOK,'✓ At least one physically clean buffer star','✗ No fully restored buffer star','not yet validated')}.<br><small>Gap-star IDs: ${gap.stars.map(x=>'A'+x.id+(x.clean?' ✓':x.fluxFree?' (star unchecked)':' (flux nearby)')).join(', ')||'none'}.</small></div>`;
      if(ctx.restored!==null){
        const fullInterfaceOK=ctx.unrestoredInterface.length===0;
        html+=`<div class="r-v-row"><strong>Complete source-interface star check:</strong> ${rVFlag(fullInterfaceOK,'✓ Every nearby complete source star is +1','✗ Unrestored source stars: '+ctx.unrestoredInterface.map(id=>'A'+id).join(', '))}<br><small>Source neighborhood: ${ctx.interfaceStarIds.map(id=>'A'+id+' = '+rNumber(v[3].expectations[id])).join('; ')||'none'}.</small> This is a local diagnostic, not a fusion-space isometry proof.</div>`;
        html+=`<div class="r-v-row">${rVFlag(ctx.restored.length===0,'✓ All chosen projected stars have ⟨A⟩=+1','✗ Stars not restored: '+ctx.restored.map(id=>'A'+id).join(', '))}</div>`;
        html+=`<div class="r-v-row">${rVFlag(ctx.nonzero,'✓ Every projector branch has nonzero probability','✗ A projector branch has zero probability')}</div>`;
        html+=`<div class="r-v-row">Conditional projector probabilities: <span class="r-validation-codes">${ctx.checked.length?ctx.projectors.map((e,i)=>'A'+e.starId+': '+ctx.newRatios[i].toFixed(4)).join('; '):'no projectors'}</span><br>Combined conditional probability: <strong>${rNumber(ctx.pCombined)}</strong><br>Movement normalization w = 1/√p = <strong>${ctx.pCombined>0?rNumber(1/Math.sqrt(ctx.pCombined)):'undefined (zero branch)'}</strong><br>Each successful projector is positively normalized; the checkpoint state has norm 1.</div>`;
        html+='<details><summary>Star expectations at each checkpoint</summary><table><thead><tr><th>Star</th><th>Before</th><th>Ribbon</th><th>X</th><th>P</th></tr></thead><tbody>';
        for(const id of ctx.starIds){
          const fmt=(k)=>Number.isFinite(v[k].expectations[id])?v[k].expectations[id].toFixed(3):'undefined';
          html+=`<tr><td>A${id}${ctx.checked.includes(id)?' *':''}</td>${[0,1,2,3].map(k=>`<td>${fmt(k)}</td>`).join('')}</tr>`;
        }
        html+='</tbody></table><p class="r-v-hint">* Selected projectors. The remaining rows are nearby complete stars (diagnostic only). Expectations are conditional on the successful projector branches.</p></details>';
      }else{
        html+=`<p class="r-v-hint"><strong>Star expectations and projector probabilities unavailable:</strong> The symbolic engine could not evaluate the current reference sector. The triangle syndromes above are still evaluated exactly from X parity.</p>`;
      }
      if(other){
        html+='<details open><summary><strong>Same M(2→1) in both spectator contexts</strong></summary>';
        html+=`<p class="r-v-hint">Process (1) input: ${rVFlag(ctx.which==='A'?ctx.inputValid:other.inputValid,'clean RGB','already violated')}; Process (2) input: ${rVFlag(ctx.which==='B'?ctx.inputValid:other.inputValid,'clean RGB','already violated')}.</p>`;
        html+='<table><thead><tr><th>Context</th><th>Source</th><th>Endpoints</th><th>Spectator</th><th>Stars</th></tr></thead><tbody>';
        html+=rVContextSummary(ctx)+rVContextSummary(other)+'</tbody></table>';
        html+='<p class="r-v-hint">The exact same ribbon, one mandatory X(q2), and projector list are used in both contexts; the input quantum states differ. Matching syndromes alone does not prove preservation of the fusion space.</p></details>';
      }
      html+='<p class="r-v-hint"><strong>Not yet certified:</strong> preservation of the non-Abelian fusion space and inverse-path consistency. Passing these local tests is necessary but not sufficient to identify an R-symbol.</p>';
      return html;
    }
    function rValidateSelected(){
      const token=++rValidationToken;
      if(!rGeom||!rActiveStep){rValidationContent.innerHTML='<p>Choose one of the movement buttons to inspect its checkpoints.</p>';return;}
      if(rActiveStep===1){
        const ev=rStepEvents(rActiveProcess,1),report=rEndpointFluxReport(ev,[rGeom.q1,rGeom.q2]);
        let splitGap;
        try{if(!rExactCache)rExactCache=new RSymbolicEngine(siteData,starData,triangleData);
          splitGap=rGapStarReport(ev,rGeom.q1,rGeom.q2,rExactCache,rExactCache.run(ev));}
        catch(e){splitGap=rGapStarReport(ev,rGeom.q1,rGeom.q2);}
        let splitWeights='',splitExpectations='';
        try{
          if(!rExactCache)rExactCache=new RSymbolicEngine(siteData,starData,triangleData);
          const prepared=rExactCache.run(ev);
          const terms=prepared.projectionLog.filter(x=>x.step===1);
          splitWeights=terms.length?terms.map(x=>`P${x.starId}: p=${rNumber(x.p)}, w=${rNumber(x.w)}`).join('; '):'none for this geometry';
          splitExpectations=rInitialSplittingStars.length?rInitialSplittingStars.map(id=>`⟨A${id}⟩ = ${rNumber(rExactCache.starExpectation(prepared,id))}`).join('; '):'';
        }catch(e){splitWeights='symbolic evaluation unavailable: '+rEscape(e.message);}
        rValidationContent.innerHTML=`<p>Initial splitting S(1,2): ${report.flux.length} excited triangles. Expected two RGB endpoints: ${rVFlag(report.ok,'geometrically consistent','not yet consistent')}.</p><p><strong>Splitting-state projections (applied after S, in order):</strong> ${splitWeights}. ${splitExpectations}</p><p><strong>Buffer between 1 and 2:</strong> ${splitGap.geometricCount} complete stars, ${splitGap.geometricClean} flux-free, ${splitGap.quantumOK===null?'star expectation unavailable':splitGap.quantumClean+' fully restored'}. ${rVFlag(splitGap.quantumOK,'At least one clean star','Insufficient clean buffer star','Not fully checked')}.</p><p class="r-v-hint">Choose movement step 2, 3 or 4 to inspect the ribbon, X and projector checkpoints.</p>`;
        return;
      }
      rValidationContent.innerHTML='<p>Evaluating interface checkpoints…</p>';
      setTimeout(()=>{
        if(token!==rValidationToken)return;
        try{
          let engine=null;
          if(!rExactCache)rExactCache=new RSymbolicEngine(siteData,starData,triangleData);engine=rExactCache;
          const ctx=rValidationContext(rActiveProcess,rActiveStep,engine);
          const other=ctx.move==='M21'?rValidationContext(rActiveProcess==='A'?'B':'A',3,engine):null;
          if(token!==rValidationToken)return;
          rValidationContent.innerHTML=rValidationHTML(ctx,other);
          setTimeout(rResize,100);
        }catch(e){rValidationContent.innerHTML=`<p class="r-error">Interface validation failed: ${rEscape(e.message)}</p>`;console.error(e);}
      },15);
    }

    /* Phase-sensitive symbolic contraction for the Kagome complete-star orbit.
     * No 2^N amplitude array. Projection branches are affine variables, not vectors.
     * Gate set: X, Z, R=exp(+i*pi*Z/4), Rdag, CZ, A_s and (I +/- A_s)/2.
     * Reference: normalized product_s (I+A_s)|0...0>, independent star X supports.
     * This is NOT a claim that the physical D4 ground state is a stabilizer state.
     */
    const rSymBitsCache = new Map();
    function rSymIndex(bit) {
      let v=rSymBitsCache.get(bit);
      if(v===undefined){v=bit.toString(2).length-1;rSymBitsCache.set(bit,v);}
      return v;
    }
    function rSymIndices(mask) {
      const out=[];
      while(mask){const bit=mask&-mask;out.push(rSymIndex(bit));mask^=bit;}
      return out;
    }
    function rSymParity(mask) {let p=0;while(mask){mask&=mask-1n;p^=1;}return p;}
    function rSymMod4(x) {return ((x%4)+4)%4;}
    function rSymMod8(x) {return ((x%8)+8)%8;}
    function rSymRank(rows) {
      const basis=new Map();
      for(let v of rows){while(v){const p=v.toString(2).length-1;if(basis.has(p))v^=basis.get(p);else{basis.set(p,v);break;}}}
      return basis;
    }
    function rSymContains(basis,vec) {
      while(vec){const p=vec.toString(2).length-1;if(!basis.has(p))return false;vec^=basis.get(p);}return true;
    }
    class RPhasePolynomial {
      constructor(n=0){this.n=n;this.c=0;this.lin=Array(n).fill(0);this.adj=Array(n).fill(0n);}
      clone(){const p=new RPhasePolynomial(this.n);p.c=this.c;p.lin=this.lin.slice();p.adj=this.adj.slice();return p;}
      grow(){this.lin.push(0);this.adj.push(0n);return this.n++;}
      edge(i,j){if(i===j){this.lin[i]=(this.lin[i]+2)&3;return;}this.adj[i]^=1n<<BigInt(j);this.adj[j]^=1n<<BigInt(i);}
      // Add coeff*(constant XOR parity(mask)) mod 4. Odd parity has pair terms.
      parity(coeff,mask,constant=0){
        coeff=rSymMod4(coeff);if(!coeff)return;
        if(constant){this.c=(this.c+coeff)&3;coeff=(-coeff)&3;}
        const ids=rSymIndices(mask);
        for(const i of ids)this.lin[i]=(this.lin[i]+coeff)&3;
        if(coeff&1)for(let a=0;a<ids.length;a++)for(let b=a+1;b<ids.length;b++)this.edge(ids[a],ids[b]);
      }
      // Add 2*(ca XOR parity(a))*(cb XOR parity(b)) mod 4.
      product(a,ca,b,cb){
        if(ca&&cb)this.c^=2;
        if(ca)this.parity(2,b);if(cb)this.parity(2,a);
        const ai=rSymIndices(a),bi=rSymIndices(b);
        for(const i of ai)for(const j of bi)this.edge(i,j);
      }
      append(other,offset,sign=1){
        this.c=rSymMod4(this.c+sign*other.c);
        for(let i=0;i<other.n;i++){
          this.lin[i+offset]=rSymMod4(this.lin[i+offset]+sign*other.lin[i]);
          // A quadratic coefficient is 2; its negative is also 2 mod 4.
          for(const j of rSymIndices(other.adj[i]))if(j>i)this.edge(i+offset,j+offset);
        }
      }
      substitute(forms,nfree){
        const out=new RPhasePolynomial(nfree);out.c=this.c;
        for(let i=0;i<this.n;i++){
          if(this.lin[i])out.parity(this.lin[i],forms[i].mask,forms[i].c);
          for(const j of rSymIndices(this.adj[i]))if(j>i)out.product(forms[i].mask,forms[i].c,forms[j].mask,forms[j].c);
        }
        return out;
      }
      toJSON(){
        const quadratic=[];
        for(let i=0;i<this.n;i++)for(const j of rSymIndices(this.adj[i]))if(j>i)quadratic.push([i,j]);
        return {variables:this.n,constantMod4:this.c,linearMod4:this.lin.slice(),quadraticCoefficient2:quadratic,meaning:'q(x)=constant+sum linear_i*x_i+2*sum x_i*x_j (mod 4), with x_i in {0,1}'};
      }
      // Exact binary quadratic Gauss sum. Result is 0 or 2^power * exp(i*pi*phase8/4).
      gauss(){
        const q=this.clone();let active=(1n<<BigInt(q.n))-1n,power=0,phase8=0,oddEliminations=0,pairEliminations=0;
        const remove=(i)=>{const bit=1n<<BigInt(i);for(const j of rSymIndices(q.adj[i]))q.adj[j]&=~bit;q.adj[i]=0n;q.lin[i]=0;active&=~bit;};
        while(active){
          const ids=rSymIndices(active),odd=ids.find(i=>q.lin[i]&1);
          if(odd!==undefined){
            const coeff=q.lin[odd],neighbors=q.adj[odd]&active;
            remove(odd);q.parity(-coeff,neighbors);power+=.5;phase8+=coeff===1?1:-1;oddEliminations++;continue;
          }
          const i=ids.find(j=>(q.adj[j]&active)!==0n);
          if(i!==undefined){
            const j=rSymIndex((q.adj[i]&active)&-(q.adj[i]&active));
            const a=q.adj[i]&active&~(1n<<BigInt(j)),b=q.adj[j]&active&~(1n<<BigInt(i));
            const ca=q.lin[i]>>1,cb=q.lin[j]>>1;
            remove(i);remove(j);q.product(a,ca,b,cb);power++;pairEliminations++;continue;
          }
          if(ids.some(j=>q.lin[j]===2))return {zero:true,power:-Infinity,phase8:0,oddEliminations,pairEliminations};
          power+=ids.length;active=0n;
        }
        return {zero:false,power,phase8:rSymMod8(phase8+2*q.c),oddEliminations,pairEliminations};
      }
    }
    function rSymAffineSolve(equations,n){
      const basis=new Map();
      for(const row of equations){
        let mask=row.mask,c=row.c&1;
        while(mask){const p=mask.toString(2).length-1,old=basis.get(p);if(old){mask^=old.mask;c^=old.c;}else{basis.set(p,{mask,c});break;}}
        if(mask===0n&&c)return null;
      }
      const forms=Array(n),free=[];
      for(let i=0;i<n;i++)if(!basis.has(i)){forms[i]={mask:1n<<BigInt(free.length),c:0};free.push(i);}
      for(const i of [...basis.keys()].sort((a,b)=>a-b)){
        const row=basis.get(i);let mask=0n,c=row.c;
        for(const j of rSymIndices(row.mask^(1n<<BigInt(i)))){mask^=forms[j].mask;c^=forms[j].c;}
        forms[i]={mask,c};
      }
      return {forms,nfree:free.length,rank:basis.size};
    }
    function rSymComplex(result){
      if(result.zero)return {re:0,im:0};
      if(result.aggregate)return result.value;
      const rt=Math.SQRT1_2,root=[[1,0],[rt,rt],[0,1],[-rt,rt],[-1,0],[-rt,-rt],[0,-1],[rt,-rt]][rSymMod8(result.phase8)];
      const a=2**result.power;return {re:a*root[0],im:a*root[1]};
    }
    class RSymbolicEngine {
      constructor(sites,stars,triangles=[]){
        this.sites=sites;this.stars=stars;this.triangles=triangles;this.n=stars.length;
        if(!this.n)throw Error('The reference patch needs at least one complete star.');
        this.qIndex=new Map(sites.map((q,i)=>[Number(q.id??q.site_id),i]));
        this.triangleById=new Map(triangles.map(t=>[Number(t.id),t]));
        this.sIndex=new Map(stars.map((s,i)=>[Number(s.id),i]));
        if(this.qIndex.size!==sites.length||this.sIndex.size!==stars.length)throw Error('Duplicate site/star IDs.');
        this.siteMask=Array(sites.length).fill(0n);this.starX=[];this.starEdges=[];this.basis=new Map();
        for(let j=0;j<this.n;j++){
          let bits=0n;
          for(const q of stars[j].x_qubits){const i=this.index(q);this.siteMask[i]^=1n<<BigInt(j);bits^=1n<<BigInt(i);}
          this.starX.push(bits);this.starEdges.push(stars[j].cz_edges.map(([a,b])=>[this.index(a),this.index(b)]));
          let v=bits,comb=1n<<BigInt(j);
          while(v){const p=v.toString(2).length-1,prev=this.basis.get(p);if(prev){v^=prev.vec;comb^=prev.comb;}else{this.basis.set(p,{vec:v,comb});break;}}
          if(!v)throw Error('Dependent complete-star X supports: this reference engine requires an independent open-patch basis.');
        }
        // Verify that the assumed orbit remains in the retained triangle +1 sector.
        const triBits=[];
        for(const t of triangles){let p=0n,z=0n;for(const q of t.qubits){p^=this.siteMask[this.index(q)];z^=1n<<BigInt(this.index(q));}if(p)throw Error('A triangle anticommutes with a complete-star X support.');triBits.push(z);}
        this.triangleBasis=rSymRank(triBits);
        this.stats={contractions:0,maxVariables:0,maxFreeVariables:0,zeroContractions:0,oddEliminations:0,pairEliminations:0};
        this.lastContraction=null;this.prefixCache=new Map();
      }
      index(q){const i=this.qIndex.get(Number(q));if(i===undefined)throw Error('Unknown physical qubit '+q);return i;}
      sid(id){const i=this.sIndex.get(Number(id));if(i===undefined)throw Error('Unknown complete star '+id);return i;}
      solveOffset(delta){let shift=0n;while(delta){const p=delta.toString(2).length-1,old=this.basis.get(p);if(!old)return null;delta^=old.vec;shift^=old.comb;}return shift;}
      state(){return {poly:new RPhasePolynomial(this.n),t:Array.from({length:this.n},(_,j)=>1n<<BigInt(j)),tc:0n,off:0n,phase8:0,logScale:-this.n/2,logSuccess:0,outcomes:[],projectionLog:[],dead:false,history:[]};}
      copy(s){if(s.composite)return {composite:true,parts:s.parts.map(p=>this.copy(p)),dead:s.dead,logSuccess:s.logSuccess,logScale:s.logScale,outcomes:s.outcomes.slice(),projectionLog:s.projectionLog.map(v=>({...v})),history:s.history.map(v=>({...v,qubits:v.qubits?.slice()}))};return {poly:s.poly.clone(),t:s.t.slice(),tc:s.tc,off:s.off,phase8:s.phase8,logScale:s.logScale,logSuccess:s.logSuccess,outcomes:s.outcomes.slice(),projectionLog:s.projectionLog.map(v=>({...v})),dead:s.dead,history:s.history.map(e=>({...e,qubits:e.qubits?.slice()}))};}

      scale(s,amount){if(s.composite){for(const part of s.parts)this.scale(part,amount);s.logScale=(s.logScale||0)+amount;}else s.logScale+=amount;}
      compositeProject(s,ev) {
        const parts=s.composite?s.parts:[this.copy(s)];
        const prior=this.normSquared(s);
        if(!Number.isFinite(prior)||prior<=0)throw Error('Cannot project a zero-norm input.');
        const built=[];
        if(ev.type==='SP') {
          const t=validateSemionTriangle(ev.spTriangleId,ev.starIds);
          const loop=semionLoopAt(t);
          for(const old of parts) {
            let acted=this.copy(old);
            for(let k=0;k<4;k++) {
              if(k){for(const gate of loop)this.gate(acted,gate);}
              const term=this.copy(acted);
              term.logScale-=2; // spectral coefficient 1/4
              if(ev.sign===-1 && (k%2))term.phase8=rSymMod8(term.phase8+4);
              built.push(term);
            }
          }
        } else {
          for(const old of parts) {
            const no=this.copy(old),yes=this.copy(old);
            no.logScale-=1;yes.logScale-=1;
            this.applyStar(yes,ev.starId);
            if(ev.sign===-1)yes.phase8=rSymMod8(yes.phase8+4);
            built.push(no,yes);
          }
        }
        if(built.length>64)throw Error('Too many coherent projector branches (limit 64). Save a separate state or simplify the circuit.');
        const next={composite:true,parts:built,dead:false,
          logSuccess:s.logSuccess,logScale:s.logScale||0,
          outcomes:s.outcomes.slice(),projectionLog:s.projectionLog.map(v=>({...v})),
          history:s.history.map(v=>({...v,qubits:v.qubits?.slice()}))};
        next.history.push({...ev,qubits:[]});
        const after=this.normSquared(next);let p=after/prior;
        if(p<0&&p>-1e-10)p=0;
        if(p>1+1e-8)throw Error('Projector probability exceeds one: invalid loop or numerical instability.');
        p=Math.max(0,Math.min(1,p));
        // For a genuine orthogonal projector, probability 1 means the input
        // is already in the selected eigenspace. Preserve its original compact
        // symbolic representation rather than introducing four identical,
        // coherently cancelling branches at every subsequent star diagnostic.
        if (p>=1-1e-12) {
          s.history.push({...ev,qubits:[]});
          s.outcomes.push(1);
          s.projectionLog.push({type:ev.type,starId:ev.starId??null,
            spTriangleId:ev.spTriangleId??null,sign:ev.sign,p:1,w:1,log2p:0});
          return;
        }
        if(!(p>1e-13)){
          next.dead=true;next.parts=[];next.logSuccess=-Infinity;
        }else{
          this.scale(next,-Math.log2(after)/2);
          next.logSuccess+=Math.log2(p);
        }
        next.outcomes.push(p);
        next.projectionLog.push({type:ev.type,starId:ev.starId??null,
          spTriangleId:ev.spTriangleId??null,sign:ev.sign,p,
          w:p>0?1/Math.sqrt(p):null,log2p:p>0?Math.log2(p):-Infinity});
        Object.assign(s,next);
      }
      normSquared(s){const v=rSymComplex(this.innerExact(s,s));if(Math.abs(v.im)>2e-7)throw Error('Norm has an imaginary component.');return Math.max(0,v.re);}

      virtual(s,mask){let m=0n;for(const i of rSymIndices(mask))m^=s.t[i];return {mask:m,c:rSymParity(s.tc&mask)};}
      physical(s,i,extraVirtual=0n,includeOff=true){const f=this.virtual(s,this.siteMask[i]);f.c^=rSymParity(extraVirtual&this.siteMask[i]);if(includeOff)f.c^=Number((s.off>>BigInt(i))&1n);return f;}
      residual(s,sid){
        let m=0n,c=0;
        for(const [a,b] of this.starEdges[sid]){const oa=Number((s.off>>BigInt(a))&1n),ob=Number((s.off>>BigInt(b))&1n);if(oa)m^=this.siteMask[b];if(ob)m^=this.siteMask[a];c^=oa&ob;}
        if(m&(1n<<BigInt(sid)))throw Error('Non-Hermitian star-frame Pauli: inconsistent geometry.');
        const f=this.virtual(s,m);f.c^=c;return f;
      }
      applyStar(s,id){const sid=this.sid(id),f=this.residual(s,sid);s.poly.parity(2,f.mask,f.c);s.tc^=1n<<BigInt(sid);}
      innerExact(A,B,explain=false){
        if(A.composite||B.composite){
          const terms=[];
          for(const a of A.composite?A.parts:[A])for(const b of B.composite?B.parts:[B]){
            const t=this.innerExact(a,b,explain);if(!t.zero)terms.push(t);
          }
          const sum=ipExactSumZero();let val={re:0,im:0},numeric=false;
          for(const t of terms) {
            const z=rSymComplex(t);val.re+=z.re;val.im+=z.im;
            if(!numeric)try{ipAddExactTerm(sum,ipCRational(ipRational(1n)),t);}catch(_){numeric=true;}
          }
          const exact=numeric?null:ipExactSumResult(sum);
          return {aggregate:true,terms,zero:exact?exact.zero:Math.hypot(val.re,val.im)<1e-12,
            value:exact?exact.value:val,text:exact?exact.text:null,decimal:numeric};
        }
        const stat=this.stats;stat.contractions++;
        if(A.dead||B.dead)return {zero:true,power:-Infinity,phase8:0};
        const shift=this.solveOffset(A.off^B.off);
        if(shift===null){stat.zeroContractions++;return {zero:true,power:-Infinity,phase8:0,reason:'Disjoint computational-basis affine supports'};}
        const na=A.poly.n,nb=B.poly.n,n=na+nb,off=BigInt(na);
        stat.maxVariables=Math.max(stat.maxVariables,n);
        const p=new RPhasePolynomial(n);p.append(A.poly,0,1);p.append(B.poly,na,-1);
        // Align the eta ground-state signs, not just the bit-string supports.
        let previous=0n;
        for(const sid of rSymIndices(shift)){
          for(const [a,b] of this.starEdges[sid]){const fa=this.physical(A,a,previous,false),fb=this.physical(A,b,previous,false);p.product(fa.mask,fa.c,fb.mask,fb.c);}
          previous^=1n<<BigInt(sid);
        }
        const eq=[];
        for(let j=0;j<this.n;j++)eq.push({mask:A.t[j]^(B.t[j]<<off),c:Number(((A.tc^B.tc^shift)>>BigInt(j))&1n)});
        const solved=rSymAffineSolve(eq,n);
        if(!solved){stat.zeroContractions++;return {zero:true,power:-Infinity,phase8:0,reason:'Incompatible affine constraints'};}
        stat.maxFreeVariables=Math.max(stat.maxFreeVariables,solved.nfree);
        const reduced=p.substitute(solved.forms,solved.nfree),g=reduced.gauss();
        stat.oddEliminations+=g.oddEliminations||0;stat.pairEliminations+=g.pairEliminations||0;
        const result={...g,power:g.zero?-Infinity:g.power+A.logScale+B.logScale,phase8:rSymMod8(g.phase8+A.phase8-B.phase8),variables:n,freeVariables:solved.nfree,rank:solved.rank};
        if(result.zero)stat.zeroContractions++;
        if(explain)result.reduction={
          prefactorPower:A.logScale+B.logScale,prefactorPhase8:rSymMod8(A.phase8-B.phase8),
          groundSignAlignmentStars:rSymIndices(shift).map(i=>this.stars[i].id),
          affineConstraintRank:solved.rank,originalVariables:n,freeVariables:solved.nfree,
          reducedPolynomial:reduced.toJSON(),gaussSum:g,
          interpretation:'Sum all binary assignments of the reduced polynomial symbolically, then multiply by the power-of-two and eighth-root-of-unity prefactor. No assignments or state amplitudes are enumerated.'
        };
        this.lastContraction={...result};return result;
      }
      overlap(A,B){return rSymComplex(this.innerExact(A,B));} // <B|A>, full phase retained
      norm(s){if(s.dead)return 0;if(s.composite)return Math.sqrt(this.normSquared(s));const n=this.innerExact(s,s);if(n.zero)return 0;if(n.phase8!==0)throw Error('Norm contraction is not positive real.');return 2**(n.power/2);}
      rawNorm(s){return s.dead?0:2**(s.logSuccess/2);}
      project(s,id,meta={}){
        if(s.dead){s.outcomes.push(0);s.projectionLog.push({starId:id,p:0,w:null,step:meta.step??null,move:meta.move??null,unreachable:true});return;}
        const before=this.innerExact(s,s);if(before.zero)throw Error('Cannot project a zero branch.');
        const sid=this.sid(id),f=this.residual(s,sid),h=s.poly.grow(),bit=1n<<BigInt(h);
        // Explicit (I +/- A)/2 branch, represented by one binary variable h.
        s.poly.product(bit,0,f.mask,f.c^(meta.sign===-1?1:0));
        s.t[sid]^=bit;s.logScale-=1;
        const after=this.innerExact(s,s);
        if(after.zero){s.dead=true;s.logSuccess=-Infinity;s.outcomes.push(0);s.projectionLog.push({starId:id,p:0,w:null,step:meta.step??null,move:meta.move??null});return;}
        if(before.phase8!==0||after.phase8!==0)throw Error('Projector norm is not positive real.');
        const logp=after.power-before.power,p=2**logp;
        if(p>1+1e-9)throw Error('Projector probability exceeds one.');
        // A positive real rescaling retains the phase of the successful branch.
        s.logScale-=after.power/2;s.logSuccess+=logp;s.outcomes.push(p);
        s.projectionLog.push({starId:id,p,w:2**(-logp/2),log2p:logp,step:meta.step??null,move:meta.move??null,variables:after.variables,freeVariables:after.freeVariables});
      }
      gate(s,ev){
        if(ev.type==='SP'||(s.composite&&ev.type==='P')){
          if(s.dead)return;
          this.compositeProject(s,ev);return;
        }
        if(s.composite){
          if(s.dead)return;
          for(const part of s.parts)this.gate(part,ev);
          s.history.push({...ev,qubits:ev.qubits?.slice()});return;
        }
        s.history.push({...ev,qubits:ev.qubits?.slice()});
        if(ev.type==='P'){
          if (ev.autoTrivial === true && ev.sign === 1 && !s.dead) {
            s.outcomes.push(1);
            s.projectionLog.push({starId:ev.starId,p:1,w:1,log2p:0,
              automaticTrivial:true,step:ev.step??null,move:ev.move??null});
          } else this.project(s,ev.starId,ev);
          return;
        }
        if(s.dead)return;
        if(ev.type==='A'){this.applyStar(s,ev.starId);return;}
        if(ev.type==='B'){
          const triangle=this.triangleById.get(ev.triangleId);
          if(!triangle)throw Error('Unknown complete Bₜ triangle '+ev.triangleId);
          // Bₜ = Z_a Z_b Z_c (unitary). Record one B event, not three Z events.
          for(const q of triangle.qubits){const f=this.physical(s,this.index(q));s.poly.parity(2,f.mask,f.c);}
          return;
        }
        const ids=(ev.qubits||[]).map(q=>this.index(q));const a=ids[0],b=ids[1];
        if(ev.type==='X'){s.off^=1n<<BigInt(a);return;}
        if(ev.type==='Z'){const f=this.physical(s,a);s.poly.parity(2,f.mask,f.c);return;}
        if(ev.type==='R'||ev.type==='Rdag'){
          const sign=ev.type==='R'?1:-1,f=this.physical(s,a);
          s.phase8=rSymMod8(s.phase8+sign);s.poly.parity(-sign,f.mask,f.c);return;
        }
        if(ev.type==='CZ'){if(a===b)throw Error('CZ needs two distinct qubits.');const fa=this.physical(s,a),fb=this.physical(s,b);s.poly.product(fa.mask,fa.c,fb.mask,fb.c);return;}
        throw Error('Unsupported symbolic gate '+ev.type);
      }
      run(events){
        const key=JSON.stringify(events.map(e=>[e.type,e.qubits??null,e.starId??null,e.triangleId??null,e.sign??1,e.step??null,e.move??null,e.autoTrivial===true,e.spTriangleId??null,e.starIds??null]));
        const old=this.prefixCache.get(key);if(old)return this.copy(old);
        const s=this.state();for(const ev of events)this.gate(s,ev);
        if(this.prefixCache.size>=24)this.prefixCache.delete(this.prefixCache.keys().next().value);
        this.prefixCache.set(key,this.copy(s));return s;
      }
      starExpectation(s,id){
        if(s.dead)return NaN;
        const acted=this.copy(s);
        if(acted.composite)for(const part of acted.parts)this.applyStar(part,id);
        else this.applyStar(acted,id);
        const z=this.overlap(acted,s),norm=this.normSquared(s);
        if(Math.abs(z.im)>1e-8)throw Error('Star expectation is not real.');
        return Math.abs(z.re)<1e-12?0:z.re/norm;
      }
      zStringReference(qubits){
        let qbits=0n,parity=0n;
        for(const q of qubits){const i=this.index(q);qbits^=1n<<BigInt(i);parity^=this.siteMask[i];}
        const bt=rSymContains(this.triangleBasis,qbits);
        return {value:parity?0:1,triangleProduct:bt,witnessStar:parity?this.stars[rSymIndex(parity&-parity)].id:null,boundarySectorNeeded:!parity&&!bt};
      }
      metadata(){return {method:'Exact phase-polynomial / residual-character contraction',reference:'normalized product_s (I+A_s)|all physical qubits 0>, with retained independent complete stars',completeStars:this.n,physicalQubits:this.sites.length,triangleRank:this.triangleBasis.size,diagonalReferenceRank:this.sites.length-this.n,extraDiagonalConstraints:this.sites.length-this.n-this.triangleBasis.size,amplitudeArraysAllocated:0,...this.stats};}
    }
    if(typeof module!=='undefined'&&module.exports)module.exports={RPhasePolynomial,RSymbolicEngine,rSymAffineSolve,rSymComplex};


    rCalc.addEventListener('click',(ev)=>{
      if(ev.target.id==='r-export-symbolic'&&rLastSymbolicReport){
        const text=JSON.stringify(rLastSymbolicReport,(_,v)=>typeof v==='bigint'?v.toString():v,2);
        const blob=new Blob([text],{type:'application/json'}),url=URL.createObjectURL(blob),a=document.createElement('a');
        a.href=url;a.download='kagome_R_symbolic_'+rSelectedKind+'.json';a.click();setTimeout(()=>URL.revokeObjectURL(url),500);
      }
      if(ev.target.id==='r-z-test'){
        const input=document.getElementById('r-z-query'),answer=document.getElementById('r-z-answer');
        try{
          const qs=input.value.trim()?input.value.trim().split(/[\s,;]+/).map(Number):[];
          if(qs.some(q=>!Number.isInteger(q)||!siteById.has(q)))throw Error('Enter valid qubit IDs; an empty list means identity.');
          const c=rExactCache.zStringReference(qs);
          answer.innerHTML='<p><strong>⟨Ω|Z(residual)|Ω⟩ = '+c.value+'</strong><br>'+(c.triangleProduct?'Residual is in the span of Bₜ (expectation +1).':c.witnessStar!==null?'It anticommutes with complete star A'+c.witnessStar+', proving expectation zero.':'Outside the Bₜ span, but +1 in the chosen open-boundary reference sector. Setting this term to zero would change the reference state.')+'</p>';
        }catch(e){answer.textContent=e.message;}
      }
    });

    rSelect.addEventListener('change',()=>rSetup(rSelect.value));
    rArmStepsSelect.addEventListener('change',()=>rSetup(rSelect.value));
    rSourceProjectionsSelect.addEventListener('change',()=>rSetup(rSelect.value));
    // Click the second canvas to edit interface X and star projector choices.
    function rHandlePlotClick(event){
      if(!rGeom||rActiveStep<=1||!event?.points?.length)return;
      const p=event.points[0],name=p.data?.name||p.fullData?.name;
      const move=rSequences[rActiveProcess][rActiveStep-1];
      if(name==='qubits' && Number.isInteger(Number(p.customdata))) {
        const id=Number(p.customdata),arr=rAdjust[move].x;
        // The fixed X(q2) already exists as a mandatory interface gate.
        if(move==='M21'&&id===rGeom.q2)return;
        rAdjust[move].x=arr.includes(id)?arr.filter(q=>q!==id):[...arr,id];
      } else if((name==='r-star-centers'||name==='geometric-buffer-stars') && Number.isInteger(Number(p.customdata))) {
        const id=Number(p.customdata),arr=rAdjust[move].stars;
        if(id===rEndpointFix[move]||(move==='M21'&&id===rExtraM21Star))return; // fixed projector already supplied
        rAdjust[move].stars=arr.includes(id)?arr.filter(q=>q!==id):[...arr,id];
      } else return;
      rCalcToken++;rValidationToken++;rRenderStep();
    }
    for(const btn of rStepButtons){
      btn.addEventListener('click',()=>{
        if(!rGeom)return;
        rActiveProcess=btn.dataset.rProcess;rActiveStep=Number(btn.dataset.rStep);rCheckpoint='projected';rCheckpointSelect.value=rCheckpoint;rValidationToken++;
        rCompleted[rActiveProcess]=Math.max(rCompleted[rActiveProcess],rActiveStep);
        rUpdateButtons();rRenderStep();
      });
    }
    rSaveAdjust.addEventListener('click',()=>{
      if(rActiveStep<=1||!rGeom)return;
      const move=rSequences[rActiveProcess][rActiveStep-1];
      const parse=(s)=>s.split(/[\s,;]+/).map(x=>x.trim()).filter(x=>x!=='').map(Number);
      const qs=parse(rEditX.value),stars=parse(rEditStars.value);
      if(qs.some(q=>!Number.isInteger(q)||!siteById.has(q))||stars.some(q=>!Number.isInteger(q)||!starById.has(q))){
        rCalc.innerHTML='<p class="r-error">Invalid qubit or complete-star ID.</p>';return;
      }
      if(qs.length>8||stars.length>8){rCalc.innerHTML='<p class="r-error">Interface has too many proposed corrections; review the geometry.</p>';return;}
      if((move==='M21'||move==='M0')&&stars.length!==rSourceProjectorCount()){
        rCalc.innerHTML=`<p class="r-error">Parallel movement in this protocol requires ${rSourceProjectorCount()} editable SOURCE-interface stars. Any fixed destination-local projector is separate.</p>`;return;
      }
      if(stars.includes(rEndpointFix[move])){rCalc.innerHTML=`<p class="r-error">P${rEndpointFix[move]} is already included as the fixed destination-local projector for this movement; do not duplicate it in the source list.</p>`;return;}
      if(move==='M21'&&rExtraM21Star!==null&&stars.includes(rExtraM21Star)){
        rCalc.innerHTML=`<p class="r-error">P${rExtraM21Star} is already included as an additional fixed M(2→1) projector. Remove it from the selected source-star list.</p>`;return;
      }
      if(move==='M21'&&qs.includes(rGeom.q2)){
        rCalc.innerHTML=`<p class="r-error">Position 2 (qubit ${rGeom.q2}) already receives one mandatory interface X. Remove it from the additional X list to avoid X²=I.</p>`;
        return;
      }
      // Duplicate entries would generate unintended pairwise X cancellations.
      if(new Set(qs).size!==qs.length||new Set(stars).size!==stars.length){
        rCalc.innerHTML='<p class="r-error">Please remove duplicate qubit or star IDs.</p>';return;
      }
      rAdjust[move]={x:qs,stars};
      if(rSourceProjectionsSelect.value==='charge'){
        rChargeEvents=null;
        try{rChargePlan=rBuildChargeTransportPlan();rChargeEvents=rChargePlan.events||null;}
        catch(err){rChargePlan={ok:false,reason:err.message};rChargeEvents=null;}
        if(!rChargePlan.ok)rCalc.innerHTML='<p class="r-error">'+rEscape(rChargePlan.reason)+'</p>';
      }
      rExactCache=null;rCalcToken++;rValidationToken++;rRenderStep();
    });

    rCheckpointSelect.addEventListener('change',()=>{
      rCheckpoint=rCheckpointSelect.value;rValidationToken++;rRenderStep();
    });

    initializeQubitSelector();
    updateTrackedTable();
    updateVisibilityButtons();
    updateViolationButtons();
    updateExpectationButtons();
    render();

    plotDiv.on("plotly_click", (eventData) => {
      if (zoomMode) {
        return;
      }
      if (!eventData || !eventData.points || eventData.points.length === 0) {
        return;
      }

      const point = eventData.points[0];
      // Star-selection clicks use the polygon hit test above. Returning here
      // prevents a center-marker click from also applying a qubit operator.
      if (isPolygonSelectionMode()) return;
      if (expectationMode) {
        if (point.data && point.data.name==="inspect-centers") {
          const id=Number(point.customdata);
          const obj=(expectationMode==="STAR"?starById:triangleById).get(id);
          if (obj) selectExpectationPoint(obj.center[0],obj.center[1]);
        }
        // In inspection mode, never apply Z/X/R/CZ by clicking a qubit.
        return;
      }

      // Named traces avoid fragile curve-index dependencies as overlays
      // (violation markers, anyon highlights) are added or removed.
      const traceName = (point.data && point.data.name)
        || (point.fullData && point.fullData.name)
        || "";
      if (traceName === "applied-projectors") {
        if (currentMode === "ERASE") handleEraseProjector(Number(point.customdata));
        return;
      }
      if (traceName === 'applied-semion-projectors') {
        if (currentMode==='ERASE') handleEraseSemionProjector(Number(point.customdata));
        return;
      }
      if (traceName === 'applied-hamiltonian-stars') {
        if(currentMode==='ERASE')handleEraseHamiltonian('A',Number(point.customdata));
        return;
      }
      if (traceName === 'applied-hamiltonian-triangles') {
        if(currentMode==='ERASE')handleEraseHamiltonian('B',Number(point.customdata));
        return;
      }
      if (traceName === "m2-options") {
        if (isPairMagneticGuide()) handleMPairBond(String(point.customdata));
        return;
      }
      const clickableTraceNames = new Set([
        "qubit-nodes", "operator-labels", "pending-cz",
        "anyon-path", "anyon-next",
      ]);

      if (!clickableTraceNames.has(traceName)) {
        return;
      }

      const siteId = Number(point.customdata);
      if (Number.isNaN(siteId)) {
        return;
      }

      handleSiteClick(siteId);
    });
  </script>
</body>
</html>
"""

    html = (
        template
        .replace("__SITE_DATA__", json.dumps(site_data))
        .replace("__EDGE_PAIRS__", json.dumps(edge_pairs))
        .replace("__BASE_EDGE_X__", json.dumps(base_edge_x))
        .replace("__BASE_EDGE_Y__", json.dumps(base_edge_y))
        .replace("__STAR_DATA__", json.dumps(star_data))
        .replace("__TRIANGLE_DATA__", json.dumps(triangle_data))
    )

    return html
