"""Получить отдельный новый снимок OSM для карт, сохранив прежнюю серию."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import tomllib

import requests

from check_boundaries import EXPECTED, make_snapshot, read_or_fetch
from fetch_osm import build_snapshots


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("reports/t13_snapshot"))
    parser.add_argument("--config", type=Path, default=Path("configs/experiment.toml"))
    args = parser.parse_args()
    root = args.output.resolve()
    raw = root / "data/raw"
    cache = root / "boundary_responses"
    raw.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    config = tomllib.loads(args.config.read_text(encoding="utf-8"))
    expected = EXPECTED | {
        district["slug"]: (district["osm_id"], district["osm_name"], "")
        for district in config["districts"] if district["slug"] not in EXPECTED
    }
    specs = {}
    with requests.Session() as session:
        session.headers["User-Agent"] = (
            "MoscowRoadPercolation/1.0 (+https://github.com/elizashanker/moscow-road-percolation)"
        )
        for district in config["districts"]:
            slug = district["slug"]
            cached = read_or_fetch(session, cache, district)
            content, _ = make_snapshot(cached, slug, expected)
            path = raw / f"{slug}.geojson"
            if path.exists() and path.read_bytes() != content:
                raise FileExistsError(f"Другой снимок границы уже существует: {path}")
            path.write_bytes(content)
            specs[slug] = (*expected[slug][:2], sha256(content).hexdigest())
            print(f"Граница {slug}: {specs[slug][2]}", flush=True)
    (root / "boundary_hashes.json").write_text(
        json.dumps(specs, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    from osm_api_download import download_area

    def download(area):
        key = sha256(str(area.bounds).encode()).hexdigest()[:16]
        return download_area(area, root / "map_api_responses" / key)

    for path in build_snapshots(root, config["districts"], specs, downloader=download):
        print(path, flush=True)


if __name__ == "__main__":
    main()
