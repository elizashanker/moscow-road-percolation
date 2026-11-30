"""Запись и чтение GraphML дорожных снимков с сохранением типов."""

import json
import math
from numbers import Integral, Real

import networkx as nx
from shapely import from_wkb
from shapely.geometry.base import BaseGeometry


_PREFIX = "road-percolation:v1:"


def _encode(value):
    if isinstance(value, str):
        if not value or value.startswith(_PREFIX) or any(
            (ord(char) < 32 and char not in "\t\n")
            or 0xD800 <= ord(char) <= 0xDFFF
            or char in "\ufffe\uffff"
            for char in value
        ):
            kind, payload = "text", value
        else:
            return value
    elif isinstance(value, bool):
        return value
    elif isinstance(value, Integral):
        return int(value)
    elif isinstance(value, Real) and math.isfinite(value):
        return float(value)
    elif isinstance(value, BaseGeometry):
        kind, payload = "geometry", value.wkb_hex
    elif isinstance(value, (list, tuple)):
        kind, payload = type(value).__name__, [_encode(item) for item in value]
    elif value is None:
        kind, payload = "null", None
    else:
        raise ValueError(f"GraphML дорожного графа не поддерживает значение {value!r}")
    return _PREFIX + json.dumps([kind, payload], allow_nan=False)


def _decode(value):
    if not isinstance(value, str) or not value.startswith(_PREFIX):
        return value
    kind, payload = json.loads(value[len(_PREFIX):])
    if kind in {"text", "null"}:
        return payload
    if kind == "geometry":
        return from_wkb(bytes.fromhex(payload))
    if kind == "list":
        return [_decode(item) for item in payload]
    if kind == "tuple":
        return tuple(_decode(item) for item in payload)
    raise ValueError(f"Неизвестный тип в GraphML: {kind!r}")


def _attribute_sets(graph):
    yield graph.graph
    yield from (data for _, data in graph.nodes(data=True))
    yield from (data for _, _, data in graph.edges(data=True))


def save_road_graphml(graph, filepath):
    stored = graph.copy()
    for attrs in _attribute_sets(stored):
        attrs.update({key: _encode(value) for key, value in attrs.items()})
    nx.write_graphml(stored, filepath)


def load_road_graphml(filepath):
    graph = nx.read_graphml(filepath, node_type=int, edge_key_type=int, force_multigraph=True)
    for name in ("node_default", "edge_default"):
        if not graph.graph.get(name):
            graph.graph.pop(name, None)
    for attrs in _attribute_sets(graph):
        attrs.update({key: _decode(value) for key, value in attrs.items()})
    return graph


def same_attributes(before, after):
    if before.keys() != after.keys():
        return False
    for key, value in before.items():
        expected = _encode(value)
        actual = _encode(after[key])
        if type(expected) is not type(actual) or expected != actual:
            return False
    return True
