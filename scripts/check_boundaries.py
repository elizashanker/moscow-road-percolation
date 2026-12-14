"""Save, validate and plot the two district boundaries for T04."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import time
import tomllib

import geopandas as gpd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import requests
from shapely.geometry import Point, shape


ROOT = Path(__file__).resolve().parents[1]
SEARCH_URL = "https://nominatim.openstreetmap.org/search"
EXPECTED = {
    "khamovniki": (1255987, "район Хамовники", "#137D8A"),
    "basmanny": (2162195, "Басманный район", "#A84766"),
}
MAP_CRS = "EPSG:32637"


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")


def read_or_fetch(session, directory, district):
    params = {
        "q": district["osm_query"], "format": "json", "polygon_geojson": 1,
        "dedupe": 0, "limit": 50, "addressdetails": 1, "extratags": 1,
        "accept-language": "ru",
    }
    url = requests.Request("GET", SEARCH_URL, params=params).prepare().url
    path = directory / f"{district['slug']}.json"
    if not path.exists():
        response = session.get(url, timeout=30)
        retrieved_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        response.raise_for_status()
        cached = {"url": url, "retrieved_at_utc": retrieved_at, "results": response.json()}
        with path.open("xb") as file:
            file.write(json_bytes(cached))
        time.sleep(1.1)
    cached = json.loads(path.read_bytes())
    if cached["url"] != url or datetime.fromisoformat(cached["retrieved_at_utc"]).utcoffset() is None:
        raise ValueError(f"Invalid query or retrieval time in {path}")
    return cached


def validate_boundary(row, slug, expected_boundaries=EXPECTED):
    osm_id, name, _ = expected_boundaries[slug]
    expected = {
        "osm_type": "relation", "osm_id": osm_id, "name": name,
        "class": "boundary", "type": "administrative", "admin_level": "8",
    }
    for key, value in expected.items():
        if row[key] != value:
            raise ValueError(f"{slug}: expected {key}={value!r}, got {row[key]!r}")
    address = row["address"]
    if address.get("city") != "Москва" or address.get("country_code") != "ru":
        raise ValueError(f"{slug}: expected Moscow, Russia, got {address}")

    polygon = shape(row["geometry"])
    if polygon.geom_type not in {"Polygon", "MultiPolygon"} or polygon.is_empty or not polygon.is_valid:
        raise ValueError(f"{slug}: expected a nonempty, valid administrative polygon")
    if not polygon.covers(Point(float(row["lon"]), float(row["lat"]))):
        raise ValueError(f"{slug}: Nominatim label point is outside the polygon")
    return polygon


def make_snapshot(cached, slug, expected_boundaries=EXPECTED):
    if len(cached["results"]) != 1:
        raise ValueError(f"{slug}: expected one candidate, got {len(cached['results'])}")
    row = cached["results"][0]
    properties = {
        key: row[key] for key in ("osm_type", "osm_id", "name", "display_name", "class", "type", "lon", "lat")
    }
    properties.update(
        admin_level=row["extratags"]["admin_level"],
        address=row["address"],
        licence=row["licence"],
        query_url=cached["url"],
        retrieved_at_utc=cached["retrieved_at_utc"],
    )
    polygon = validate_boundary({**properties, "geometry": row["geojson"]}, slug, expected_boundaries)
    feature = {"type": "Feature", "properties": properties, "geometry": row["geojson"]}
    return json_bytes({"type": "FeatureCollection", "features": [feature]}), polygon


def plot_boundaries(polygons, path):
    figure = Figure(figsize=(9, 6), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    grid = figure.add_gridspec(3, 1, height_ratios=[0.7, 5.2, 0.42])
    title, ax, note = (figure.add_subplot(grid[i]) for i in range(3))
    for panel in (title, note):
        panel.set_axis_off()
    title.text(0.02, 0.88, "Административные границы районов Москвы",
               fontsize=18, fontweight="bold", va="top", color="#172A35")
    title.text(0.02, 0.23, "Хамовники и Басманный район · Центральный административный округ",
               fontsize=10, color="#475861", va="center")

    ax.set_facecolor("#F4F7F8")
    legend = []
    for slug, polygon in polygons.items():
        _, name, color = EXPECTED[slug]
        gpd.GeoSeries([polygon], crs=MAP_CRS).plot(
            ax=ax, facecolor=color, edgecolor=color, alpha=0.24, linewidth=0.8,
        )
        gpd.GeoSeries([polygon.boundary], crs=MAP_CRS).plot(ax=ax, color=color, linewidth=1.25)
        name = name.removeprefix("район ")
        label = polygon.centroid
        if not polygon.covers(label):
            label = polygon.representative_point()
        ax.text(label.x, label.y, name.replace(" район", "\nрайон"),
                ha="center", va="center", color=color, fontsize=10, fontweight="bold")
        legend.append(Patch(facecolor=color, alpha=0.55, label=name))

    # UNESCO World Heritage List 545, N55°45′14.5″ E37°37′13.5″.
    landmark = gpd.GeoSeries(
        [Point(37 + 37 / 60 + 13.5 / 3600, 55 + 45 / 60 + 14.5 / 3600)], crs=4326,
    ).to_crs(MAP_CRS).iloc[0]
    ax.scatter(landmark.x, landmark.y, marker="D", s=24, color="#475861", zorder=4)
    legend.append(Line2D([], [], marker="D", linestyle="none", color="#475861", markersize=4,
                         label="Кремль и Красная площадь"))
    ax.legend(handles=legend, loc="upper left", frameon=False, fontsize=9,
              borderaxespad=1.1, labelspacing=0.7)
    ax.set_aspect("equal")
    ax.margins(0.10)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("#CFD9DE")

    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    x = xmax - 2000 - 0.05 * (xmax - xmin)
    y = ymin + 0.065 * (ymax - ymin)
    ax.plot([x, x + 2000], [y, y], color="#172A35", linewidth=2.5,
            marker="|", markersize=9, markeredgewidth=1.25, scalex=False, scaley=False)
    ax.text(x + 1000, y + 65, "2 км", ha="center", va="bottom", fontsize=9, color="#172A35")

    note.text(0.02, 0.68, "Границы: © OpenStreetMap contributors · openstreetmap.org/copyright",
              fontsize=8, color="#475861", va="center")
    note.text(0.02, 0.05, "Ориентир: ЮНЕСКО, объект № 545 · проекция WGS 84 / UTM 37N",
              fontsize=8, color="#475861", va="center")
    figure.savefig(path, dpi=230, metadata={"Title": "Административные границы районов Москвы"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--responses-dir", type=Path, default=ROOT / "cache/boundaries")
    args = parser.parse_args()
    args.responses_dir.mkdir(parents=True, exist_ok=True)
    config = tomllib.loads((ROOT / "configs/experiment.toml").read_text(encoding="utf-8"))
    districts = {district["slug"]: district for district in config["districts"]}
    snapshots = {}
    with requests.Session() as session:
        session.headers["User-Agent"] = (
            "MoscowRoadPercolation-UniversityDiagnostics/1.0 "
            "(+https://github.com/xlnway/moscow-road-percolation)"
        )
        for slug in EXPECTED:
            snapshots[slug] = make_snapshot(read_or_fetch(session, args.responses_dir, districts[slug]), slug)

    paths = {slug: ROOT / "data/raw" / f"{slug}.geojson" for slug in snapshots}
    for slug, path in paths.items():
        if path.exists() and path.read_bytes() != snapshots[slug][0]:
            raise FileExistsError(f"Different snapshot exists at {path}; preserve it before restoring another")

    wgs84 = gpd.GeoSeries({slug: polygon for slug, (_, polygon) in snapshots.items()}, crs=4326)
    projected = wgs84.to_crs(MAP_CRS)
    overlap = projected.iloc[0].intersection(projected.iloc[1]).area
    if overlap > 0:
        raise ValueError(f"Districts overlap by {overlap:.2f} m²")

    metric_polygons = {}
    for slug, path in paths.items():
        content, original = snapshots[slug]
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as file:
                file.write(content)
        saved = gpd.read_file(path)
        if (
            len(saved) != 1 or saved.crs is None or saved.crs.to_epsg() != 4326
            or saved.iloc[0]["osm_id"] != EXPECTED[slug][0]
            or not saved.geometry.iloc[0].is_valid
            or not saved.geometry.iloc[0].equals_exact(original, tolerance=0)
        ):
            raise ValueError(f"Invalid saved snapshot at {path}")
        polygon = saved.to_crs(MAP_CRS).geometry.iloc[0]
        metric_polygons[slug] = polygon
        print(f"{path.relative_to(ROOT)}  {polygon.area / 1_000_000:.6f} km²  {sha256(path.read_bytes()).hexdigest()}")
    print(f"Intersection area: {overlap:.2f} m²")
    figure_path = ROOT / "reports/figures/boundaries_check.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    plot_boundaries(metric_polygons, figure_path)


if __name__ == "__main__":
    main()
