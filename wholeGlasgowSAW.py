# glasgow_saw_full.py
#
# Build the Glasgow road graph (within a bbox) and:
# 1) show the whole graph
# 2) animate a self-avoiding random walk on the WHOLE graph.

import random
from collections import deque

import geopandas as gpd
import pandas as pd
import networkx as nx
from shapely.geometry import LineString, MultiLineString, box
from pyproj import Transformer

import stddraw
from color import Color


# ---------- 1. BBox + graph helpers ----------

def compute_bbox_in_data_crs(data_crs):
    """
    A small bounding box around central Glasgow in WGS84,
    then convert it to shapefile CRS.
    """
    # These were chosen to roughly cover central Glasgow, not global minima/maxima.
    min_lon, max_lon = -4.35, -4.20
    min_lat, max_lat = 55.84, 55.90

    transformer = Transformer.from_crs("EPSG:4326", data_crs, always_xy=True)

    corners = [
        (min_lon, min_lat),
        (min_lon, max_lat),
        (max_lon, min_lat),
        (max_lon, max_lat),
    ]

    xs, ys = [], []
    for lon, lat in corners:
        x, y = transformer.transform(lon, lat)
        xs.append(x)
        ys.append(y)

    minx, maxx = min(xs), max(xs)
    miny, maxy = min(ys), max(ys)

    return (minx, miny, maxx, maxy)


def add_edge_from_line(G, geom, attrs):
    coords = list(geom.coords)
    if len(coords) < 2:
        return

    u = coords[0]
    v = coords[-1]

    G.add_node(u, x=u[0], y=u[1])
    G.add_node(v, x=v[0], y=v[1])

    length = geom.length
    edge_attrs = {"length": length, **attrs}
    G.add_edge(u, v, **edge_attrs)


def pick_central_node(G):
    xs = [d["x"] for _, d in G.nodes(data=True)]
    ys = [d["y"] for _, d in G.nodes(data=True)]

    cx = (min(xs) + max(xs)) / 2
    cy = (min(ys) + max(ys)) / 2

    best_node = None
    best_d2 = float("inf")
    for n, d in G.nodes(data=True):
        dx = d["x"] - cx
        dy = d["y"] - cy
        d2 = dx * dx + dy * dy
        if d2 < best_d2:
            best_d2 = d2
            best_node = n

    return best_node


def make_normaliser(G):
    xs = [d["x"] for _, d in G.nodes(data=True)]
    ys = [d["y"] for _, d in G.nodes(data=True)]

    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)

    def norm(x, y):
        X = (x - xmin) / (xmax - xmin) if xmax > xmin else 0.5
        Y = (y - ymin) / (ymax - ymin) if ymax > ymin else 0.5
        return X, Y

    return norm


# ---------- 2. SAW ----------

def self_avoiding_random_walk(G, start=None, max_steps=200):
    if G.number_of_nodes() == 0:
        return [], []

    if start is None:
        start = random.choice(list(G.nodes()))

    visited = {start}
    path_nodes = [start]
    path_edges = []

    current = start

    for _ in range(max_steps):
        neighbours = [nbr for nbr in G.neighbors(current) if nbr not in visited]
        if not neighbours:
            break

        nxt = random.choice(neighbours)
        visited.add(nxt)
        path_nodes.append(nxt)
        path_edges.append((current, nxt))
        current = nxt

    return path_nodes, path_edges


# ---------- 3. Drawing & animation ----------

def draw_graph_background(G, norm):
    """Draw only the grey Glasgow graph (edges + nodes)."""
    stddraw.clear(Color(255, 255, 255))

    # edges
    stddraw.setPenRadius(0.002)
    stddraw.setPenColor(Color(200, 200, 200))
    for u, v in G.edges():
        x1, y1 = G.nodes[u]["x"], G.nodes[u]["y"]
        x2, y2 = G.nodes[v]["x"], G.nodes[v]["y"]
        X1, Y1 = norm(x1, y1)
        X2, Y2 = norm(x2, y2)
        stddraw.line(X1, Y1, X2, Y2)

    # nodes
    stddraw.setPenRadius(0.0)
    stddraw.setPenColor(Color(150, 150, 150))
    for n in G.nodes():
        x, y = G.nodes[n]["x"], G.nodes[n]["y"]
        X, Y = norm(x, y)
        stddraw.filledCircle(X, Y, 0.006)


def animate_saw_only(G, norm, max_steps=200, delay_ms=120, initial_pause_ms=2000):
    # --- show full Glasgow graph first ---
    draw_graph_background(G, norm)
    try:
        stddraw.show(initial_pause_ms)
    except TypeError:
        stddraw.show()
        stddraw.pause(initial_pause_ms)

    # --- then run SAW on the WHOLE graph ---
    start = pick_central_node(G)
    path_nodes, path_edges = self_avoiding_random_walk(G, start=start, max_steps=max_steps)

    print(f"SAW nodes visited: {len(path_nodes)}")
    print(f"SAW edges: {len(path_edges)}")

    if not path_edges:
        print("SAW path is empty.")
        return

    for step in range(len(path_edges)):
        # background Glasgow graph
        draw_graph_background(G, norm)

        # SAW edges (green)
        stddraw.setPenRadius(0.004)
        stddraw.setPenColor(Color(0, 180, 0))
        for (u, v) in path_edges[: step + 1]:
            x1, y1 = G.nodes[u]["x"], G.nodes[u]["y"]
            x2, y2 = G.nodes[v]["x"], G.nodes[v]["y"]
            X1, Y1 = norm(x1, y1)
            X2, Y2 = norm(x2, y2)
            stddraw.line(X1, Y1, X2, Y2)

        # visited nodes (yellow)
        stddraw.setPenRadius(0.0)
        stddraw.setPenColor(Color(255, 215, 0))
        for n in path_nodes[: step + 2]:
            x, y = G.nodes[n]["x"], G.nodes[n]["y"]
            X, Y = norm(x, y)
            stddraw.filledCircle(X, Y, 0.008)

        try:
            stddraw.show(delay_ms)
        except TypeError:
            stddraw.show()
            stddraw.pause(delay_ms)

    # --- final frame: highlight last node in blue ---
    last = path_nodes[-1]
    x_last, y_last = G.nodes[last]["x"], G.nodes[last]["y"]
    X_last, Y_last = norm(x_last, y_last)

    draw_graph_background(G, norm)

    # full SAW path
    stddraw.setPenColor(Color(0, 180, 0))
    stddraw.setPenRadius(0.004)
    for (u, v) in path_edges:
        x1, y1 = G.nodes[u]["x"], G.nodes[u]["y"]
        x2, y2 = G.nodes[v]["x"], G.nodes[v]["y"]
        X1, Y1 = norm(x1, y1)
        X2, Y2 = norm(x2, y2)
        stddraw.line(X1, Y1, X2, Y2)

    # yellow visited nodes
    stddraw.setPenColor(Color(255, 215, 0))
    stddraw.setPenRadius(0.0)
    for n in path_nodes:
        X, Y = norm(G.nodes[n]["x"], G.nodes[n]["y"])
        stddraw.filledCircle(X, Y, 0.008)

    # final node (blue)
    stddraw.setPenColor(Color(0, 0, 255))
    stddraw.filledCircle(X_last, Y_last, 0.012)

    stddraw.show()


# ---------- 4. Main ----------

def main():
    shapefiles = [
        "motorway_polyline.shp",
        "a_road_polyline.shp",
    ]

    sample = gpd.read_file(shapefiles[0])
    data_crs = sample.crs
    print("Data CRS:", data_crs)

    glasgow_bbox = compute_bbox_in_data_crs(data_crs)
    print("Glasgow small bbox:", glasgow_bbox)
    bbox_geom = box(*glasgow_bbox)

    roads_list = []
    for shp in shapefiles:
        print(f"Reading {shp}...")
        gdf = gpd.read_file(shp, bbox=glasgow_bbox)
        gdf = gpd.clip(gdf, bbox_geom)
        print(f"  {len(gdf)} features in small Glasgow area.")
        roads_list.append(gdf)

    roads = gpd.GeoDataFrame(pd.concat(roads_list, ignore_index=True))
    print("Total features (small Glasgow):", len(roads))

    fullG = nx.Graph()
    for _, row in roads.iterrows():
        geom = row.geometry
        attrs = row.drop(labels=["geometry"]).to_dict()

        if isinstance(geom, LineString):
            add_edge_from_line(fullG, geom, attrs)
        elif isinstance(geom, MultiLineString):
            for line in geom.geoms:
                add_edge_from_line(fullG, line, attrs)

    print("Full Glasgow-local graph:")
    print("  Nodes:", fullG.number_of_nodes())
    print("  Edges:", fullG.number_of_edges())

    if fullG.number_of_nodes() == 0:
        print("Empty graph — adjust bbox.")
        return

    # Use the largest connected component as THE Glasgow graph
    components = list(nx.connected_components(fullG))
    largest_cc = max(components, key=len)
    Gcc = fullG.subgraph(largest_cc).copy()
    print("Largest component (used for SAW):")
    print("  Nodes:", Gcc.number_of_nodes())
    print("  Edges:", Gcc.number_of_edges())

    # Normaliser for the whole Glasgow graph
    norm = make_normaliser(Gcc)

    # set up canvas
    stddraw.setCanvasSize(800, 800)
    stddraw.setXscale(0.0, 1.0)
    stddraw.setYscale(0.0, 1.0)

    try:
        stddraw.enableDoubleBuffering()
    except AttributeError:
        pass

    # 1) show full graph
    # 2) then animate SAW on the WHOLE graph
    animate_saw_only(Gcc, norm, max_steps=300, delay_ms=150, initial_pause_ms=2500)


if __name__ == "__main__":
    main()
