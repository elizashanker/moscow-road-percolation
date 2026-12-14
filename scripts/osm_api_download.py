"""Прямая выгрузка OSM Map API при недоступности Overpass."""

from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
import time
import xml.etree.ElementTree as ET

import osmnx as ox
from osmnx import _overpass
import requests


def download_area(area, directory, network_type="drive"):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    nodes, ways, requests_log = {}, {}, []
    session = requests.Session()
    session.headers["User-Agent"] = (
        "MoscowRoadPercolation-UniversityResearch/1.0 (+https://github.com/elizashanker/moscow-road-percolation)"
    )
    network_filter = _overpass._get_network_filter(network_type)
    if re.sub(r'\["highway"\]|\["[^\"]+"!~"[^\"]*"\]', "", network_filter):
        raise ValueError("Изменился формат drive-фильтра OSMnx; проверьте его обработку")
    exclusions = re.findall(r'\["([^\"]+)"!~"([^\"]*)"\]', network_filter)

    def fetch(bounds):
        bbox = ",".join(f"{v:.7f}" for v in bounds)
        key = sha256(bbox.encode()).hexdigest()[:16]
        path = directory / f"{key}.osm"
        info_path = directory / f"{key}.json"
        if path.exists():
            payload = path.read_bytes()
            info = json.loads(info_path.read_text())
        else:
            response = session.get("https://api.openstreetmap.org/api/0.6/map",
                                   params={"bbox": bbox}, timeout=90)
            if response.status_code == 400 and any(message in response.text.lower()
                                                    for message in ("maximum", "too many nodes")):
                x0, y0, x1, y1 = bounds
                if min(x1 - x0, y1 - y0) < 0.002:
                    response.raise_for_status()
                xm, ym = (x0 + x1) / 2, (y0 + y1) / 2
                for tile in ((x0, y0, xm, ym), (xm, y0, x1, ym),
                             (x0, ym, xm, y1), (xm, ym, x1, y1)):
                    fetch(tile)
                return
            response.raise_for_status()
            payload = response.content
            document = ET.fromstring(payload)
            if document.tag != "osm":
                raise ValueError("Map API вернул не OSM XML")
            info = dict(url=response.url, retrieved_at_utc=datetime.now(timezone.utc).isoformat(),
                        response_sha256=sha256(payload).hexdigest(),
                        osm_base_timestamp_utc=document.find("meta").get("osm_base") if document.find("meta") is not None else None)
            path.write_bytes(payload)
            info_path.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n")
            time.sleep(0.5)
        if sha256(payload).hexdigest() != info["response_sha256"]:
            raise ValueError(f"Изменился сохранённый ответ Map API: {path}")
        document = ET.fromstring(payload)
        requests_log.append(info)
        for element in document:
            if element.tag == "node":
                nodes[element.get("id")] = element
            elif element.tag == "way":
                tags = {tag.get("k"): tag.get("v") for tag in element.findall("tag")}
                if "highway" in tags and not any(re.search(pattern, tags.get(key, "")) for key, pattern in exclusions):
                    ways[element.get("id")] = element
        needed = {node.get("ref") for way in ways.values() for node in way.findall("nd")}
        for node_id in list(nodes):
            if node_id not in needed:
                del nodes[node_id]
        print(f"Map API: {bbox}, {len(payload) / 1e6:.1f} МБ, дорог накоплено {len(ways)}", flush=True)

    # Небольшие прямоугольники уменьшают нагрузку и ограничивают число узлов запроса.
    x0, y0, x1, y1 = area.bounds
    nx = max(1, int((x1 - x0) / 0.02) + 1)
    ny = max(1, int((y1 - y0) / 0.02) + 1)
    try:
        for ix in range(nx):
            for iy in range(ny):
                fetch((x0 + (x1 - x0) * ix / nx, y0 + (y1 - y0) * iy / ny,
                       x0 + (x1 - x0) * (ix + 1) / nx, y0 + (y1 - y0) * (iy + 1) / ny))
    finally:
        session.close()
    referenced = {node.get("ref") for way in ways.values() for node in way.findall("nd")}
    missing = referenced - nodes.keys()
    if missing:
        raise ValueError(f"В OSM XML нет {len(missing)} узлов дорог")
    document = ET.Element("osm", version="0.6", generator="MoscowRoadPercolation-MapAPI",
                          copyright="OpenStreetMap contributors", license="https://opendatacommons.org/licenses/odbl/1-0/")
    for node_id in sorted(referenced, key=int):
        document.append(nodes[node_id])
    for way_id in sorted(ways, key=int):
        document.append(ways[way_id])
    stitched = directory / f"{network_type}.osm"
    ET.ElementTree(document).write(stitched, encoding="utf-8", xml_declaration=True)
    graph = ox.graph_from_xml(stitched, simplify=False, retain_all=True, bidirectional=network_type == "walk")
    graph = ox.truncate.truncate_graph_polygon(graph, area, truncate_by_edge=False)
    return graph, dict(
        retrieved_at_utc=datetime.now(timezone.utc).isoformat(),
        endpoint="https://api.openstreetmap.org/api/0.6/map", requests=requests_log,
        acquisition_area=dict(scope="expanded_rectangle", margin_m=500, bounds=list(area.bounds), crs="EPSG:4326"),
        parameters=dict(network_type=network_type, drive_filter=network_filter, simplify=False, retain_all=True,
                        truncate_by_edge=False, transport="OSM Map API tiled XML", remove_rings=False),
        stitched_xml_sha256=sha256(stitched.read_bytes()).hexdigest(),
    )
