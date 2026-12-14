"""Сохранить входы, остановочные зоны и порядок остановок из ответов OSM Map API."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import xml.etree.ElementTree as ET


def extract(directory):
    nodes, relations, sources = {}, {}, []
    for path in sorted(directory.glob("*.osm")):
        if path.name == "walk.osm":
            continue
        info = json.loads(path.with_suffix(".json").read_text())
        if sha256(path.read_bytes()).hexdigest() != info["response_sha256"]:
            raise ValueError(f"Изменился исходный XML: {path}")
        sources.append(info)
        for _, element in ET.iterparse(path, events=("end",)):
            if element.tag not in ("node", "way", "relation"):
                continue
            tags = {tag.get("k"): tag.get("v") for tag in element.findall("tag")}
            key = element.get("id")
            version = int(element.get("version", "0"))
            if element.tag == "node" and tags.get("railway") == "subway_entrance":
                record = dict(version=version, lat=float(element.get("lat")), lon=float(element.get("lon")))
                current = nodes.setdefault(key, record)
                if version > current["version"]:
                    nodes[key] = record
            if element.tag == "relation" and (tags.get("public_transport") in ("stop_area", "stop_area_group")
                                                or tags.get("route") == "subway"):
                record = dict(version=version, tags=tags,
                              members=[dict(member.attrib) for member in element.findall("member")])
                current = relations.setdefault(key, record)
                if version > current["version"]:
                    relations[key] = record
            element.clear()
    if not sources or not nodes or not relations:
        raise ValueError("В ответах отсутствуют входы или отношения метро")
    return dict(extracted_at_utc=datetime.now(timezone.utc).isoformat(),
                sources=sources, entrances=nodes, relations=relations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(extract(args.directory), ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
