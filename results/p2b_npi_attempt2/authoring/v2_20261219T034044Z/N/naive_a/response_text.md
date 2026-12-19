```python
import glob
import json
import math
import os
import re
import xml.etree.ElementTree as ET

import geopandas as gpd
import networkx as nx
import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree

# Parse max distance threshold from prompt.md
max_dist = 3500.0
if os.path.exists("prompt.md"):
    with open("prompt.md", "r", encoding="utf-8") as f:
        text = f.read()
    m = re.search(r"within\s+`?(\d+(?:\.\d+)?)`?\s*m", text)
    if m:
        max_dist = float(m.group(1))

# Discover input files inside ./data/
osm_files = sorted(glob.glob(os.path.join("data", "*.osm")))
depots_path = os.path.join("data", "depots.geojson")
targets_path = os.path.join("data", "targets.geojson")
osm_path = osm_files[0]

# Read depots and targets
depots = gpd.read_file(depots_path)
targets = gpd.read_file(targets_path)

if depots.crs is None:
    depots = depots.set_crs("EPSG:4326")
else:
    depots = depots.to_crs("EPSG:4326")

if targets.crs is None:
    targets = targets.set_crs("EPSG:4326")
else:
    targets = targets.to_crs("EPSG:4326")

# Parse OSM XML
tree = ET.parse(osm_path)
root = tree.getroot()

nodes = {}
for elem in root.findall("node"):
    nid = elem.attrib["id"]
    lat = float(elem.attrib["lat"])
    lon = float(elem.attrib["lon"])
    nodes[nid] = (lon, lat)

# Determine local UTM CRS from mean coordinate
all_lons = [v[0] for v in nodes.values()]
all_lats = [v[1] for v in nodes.values()]
mean_lon = float(np.mean(all_lons))
mean_lat = float(np.mean(all_lats))
utm_zone = int((mean_lon + 180) // 6) + 1
epsg = 32600 + utm_zone if mean_lat >= 0 else 32700 + utm_zone
transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)

# Legal motor-vehicle highway types
DRIVABLE_HIGHWAYS = {
    "motorway",
    "motorway_link",
    "trunk",
    "trunk_link",
    "primary",
    "primary_link",
    "secondary",
    "secondary_link",
    "tertiary",
    "tertiary_link",
    "unclassified",
    "residential",
    "living_street",
    "service",
    "road",
}

NO_ACCESS = {"no", "private", "agricultural", "forestry", "delivery", "emergency", "bus"}


def is_drivable(tags):
    hw = tags.get("highway")
    if hw not in DRIVABLE_HIGHWAYS:
        return False
    mv = tags.get("motor_vehicle")
    if mv in NO_ACCESS:
        return False
    if mv in {"yes", "designated", "permissive", "destination"}:
        return True
    access = tags.get("access")
    if access in NO_ACCESS:
        return False
    return True


def project_node(nid):
    lon, lat = nodes[nid]
    return transformer.transform(lon, lat)


# Build directed graph
G = nx.DiGraph()
proj_cache = {}


def get_xy(nid):
    if nid not in proj_cache:
        proj_cache[nid] = project_node(nid)
    return proj_cache[nid]


for way in root.findall("way"):
    tags = {t.attrib["k"]: t.attrib["v"] for t in way.findall("tag")}
    if not is_drivable(tags):
        continue

    nds = [nd.attrib["ref"] for nd in way.findall("nd") if nd.attrib["ref"] in nodes]
    if len(nds) < 2:
        continue

    oneway = tags.get("oneway", "").lower()
    junction = tags.get("junction", "").lower()
    hw = tags.get("highway", "").lower()

    if oneway in {"yes", "true", "1"} or junction == "roundabout" or hw == "motorway":
        forward, backward = True, False
    elif oneway in {"-1", "reverse"}:
        forward, backward = False, True
    else:
        forward, backward = True, True

    for u, v in zip(nds[:-1], nds[1:]):
        if u == v:
            continue
        x1, y1 = get_xy(u)
        x2, y2 = get_xy(v)
        dist = math.hypot(x2 - x1, y2 - y1)
        if forward:
            if not G.has_edge(u, v) or dist < G[u][v]["weight"]:
                G.add_edge(u, v, weight=dist)
        if backward:
            if not G.has_edge(v, u) or dist < G[v][u]["weight"]:
                G.add_edge(v, u, weight=dist)

# Build KDTree of routable nodes
routable_nodes = list(G.nodes())
routable_coords = np.array([get_xy(nid) for nid in routable_nodes])
kdtree = cKDTree(routable_coords)

# Snap depots
depot_nodes = set()
for geom in depots.geometry:
    x, y = transformer.transform(geom.x, geom.y)
    _, idx = kdtree.query([x, y])
    depot_nodes.add(routable_nodes[idx])

# Multi-source Dijkstra from all depot nodes
lengths = nx.multi_source_dijkstra_path_length(
    G, sources=depot_nodes, cutoff=max_dist, weight="weight"
)

# Snap targets and compute answer
answer = {}
for _, row in targets.iterrows():
    tid = str(row["target_id"])
    geom = row.geometry
    x, y = transformer.transform(geom.x, geom.y)
    _, idx = kdtree.query([x, y])
    tnode = routable_nodes[idx]
    d = lengths.get(tnode)
    if d is None or d > max_dist:
        answer[tid] = None
    else:
        answer[tid] = round(float(d), 1)

with open("answer.json", "w", encoding="utf-8") as f:
    json.dump(answer, f, indent=2)
```