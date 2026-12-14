"""Build the footer's dot grid and fixed region labels from Natural Earth.
Run from repository root with a directory containing ne_110m_land.geojson
and ne_10m_admin_0_countries.geojson (public domain, naturalearthdata.com).
"""
import json
import math
from pathlib import Path
import sys

source = Path(sys.argv[1])
def features(name):
    return json.loads((source / (name + ".geojson")).read_text())["features"]

def project(lon, lat):
    return (round(360 + 1.94 * lon * (1 - 0.34 * (lat/90)**2)),
            round(182 - 2.05 * lat))

# Intersect rows with the coastlines, then sample a staggered grid.
dots = set()
for feature in features("ne_110m_land"):
    geom = feature["geometry"]
    polygons = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    for polygon in polygons:
        edges = []
        for ring in polygon:
            points = [project(*xy[:2]) for xy in ring]
            edges.extend(zip(points, points[1:]))
        for y in range(6,306,4):
            crossings = sorted(x1+(x2-x1)*(y-y1)/(y2-y1) for (x1,y1),(x2,y2) in edges
                               if (y1<=y<y2) or (y2<=y<y1))
            offset = y%8//2
            for start,end in zip(crossings[::2],crossings[1::2]):
                for x in range(math.ceil((start-offset)/4)*4+offset,math.ceil(end),4):
                    dots.add((y,x))
path = "".join(f"M{x} {y}h.1" for y,x in sorted(dots))
Path("assets/world.svg").write_text(
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 314">\n'
    '  <title>World coastlines · Natural Earth</title>\n'
    f'  <path stroke="black" stroke-width="2.8" stroke-linecap="round" d="{path}"/>\n</svg>\n')
labels = {}
for feature in features("ne_10m_admin_0_countries"):
    p = feature["properties"]
    code = p["ISO_A2_EH"]
    if len(code)==2 and (code not in labels or p["ISO_A2"]==code):
        labels[code] = project(p["LABEL_X"],p["LABEL_Y"])
# Small territories represented as part of their parent country in the dataset.
for code,lon,lat in [('AX',20,60),('BQ',-68,12),('CC',97,-12),('CX',106,-10),
                     ('GF',-53,4),('GP',-62,16),('MQ',-61,15),('RE',56,-21),
                     ('SJ',16,78),('YT',45,-13),('AQ',0,-60)]:
    labels[code] = project(lon,lat)
Path("_data/region_points.json").write_text(json.dumps(labels,sort_keys=True)+'\n')
