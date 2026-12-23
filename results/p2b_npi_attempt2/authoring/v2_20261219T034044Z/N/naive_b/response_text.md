```python
import json, glob, math
import xml.etree.ElementTree as ET
import numpy as np
import networkx as nx
from shapely.geometry import Point, LineString
from pyproj import Transformer

# --- load points ---
def load_points(path, idkey):
    import geopandas as gpd
    g = gpd.read_file(path)
    return [(str(r[idkey]), r.geometry.x, r.geometry.y) for _, r in g.iterrows()]

depots = load_points('data/depots.geojson', 'depot_id')
targets = load_points('data/targets.geojson', 'target_id')

# --- parse OSM ---
tree = ET.parse('data/roads.osm')
root = tree.getroot()

nodes = {}
for n in root.findall('node'):
    nodes[n.get('id')] = (float(n.get('lon')), float(n.get('lat')))

# legal motor-vehicle highway tags
MOTOR = {'motorway','motorway_link','trunk','trunk_link','primary','primary_link',
         'secondary','secondary_link','tertiary','tertiary_link','unclassified',
         'residential','living_street','service','road'}

G = nx.Graph()
for w in root.findall('way'):
    tags = {t.get('k'): t.get('v') for t in w.findall('tag')}
    hw = tags.get('highway')
    if hw not in MOTOR:
        continue
    if tags.get('access') in ('no','private'):
        continue
    if tags.get('motor_vehicle') in ('no','private'):
        continue
    nds = [nd.get('ref') for nd in w.findall('nd')]
    for a, b in zip(nds[:-1], nds[1:]):
        if a in nodes and b in nodes:
            lon1, lat1 = nodes[a]
            lon2, lat2 = nodes[b]
            # haversine
            R = 6371000.0
            p1, p2 = math.radians(lat1), math.radians(lat2)
            dp = math.radians(lat2 - lat1)
            dl = math.radians(lon2 - lon1)
            h = math.sin(dp/2)**2 + math.cos(p1)*math.cos(p2)*math.sin(dl/2)**2
            d = 2*R*math.asin(math.sqrt(h))
            if G.has_edge(a, b):
                if d < G[a][b]['weight']:
                    G[a][b]['weight'] = d
            else:
                G.add_edge(a, b, weight=d)

# --- snap to nearest node ---
node_ids = list(nodes.keys())
node_xy = np.array([nodes[i] for i in node_ids])

def snap(lon, lat):
    d = (node_xy[:,0]-lon)**2 + (node_xy[:,1]-lat)**2
    return node_ids[int(np.argmin(d))]

depot_nodes = [snap(x, y) for _, x, y in depots]
target_nodes = [snap(x, y) for _, x, y in targets]

# --- multi-source dijkstra ---
dist = {}
if depot_nodes:
    lengths = nx.multi_source_dijkstra_path_length(G, set(depot_nodes), weight='weight')

LIMIT = 3500.0
ans = {}
for (tid, _, _), tn in zip(targets, target_nodes):
    d = lengths.get(tn)
    if d is None or d > LIMIT:
        ans[tid] = None
    else:
        ans[tid] = round(d, 1)

with open('answer.json', 'w') as f:
    json.dump(ans, f, indent=2)
```