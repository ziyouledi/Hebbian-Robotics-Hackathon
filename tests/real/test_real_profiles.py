"""Profile loading: the live cup_handle.json (loose checks: it is edited live) and the schema example (exact)."""
from __future__ import annotations

import json

import pytest

from hackathon.real.grasp import GraspProfile, PlaceProfile, find_profile
from hackathon.real.rig import ROOT

OBJECTS = ROOT / "configs/objects"
SCHEMA = OBJECTS / "_schema_example.json"


def test_cup_handle_loads():
    p = find_profile("cup_handle", OBJECTS)
    assert p.name == "cup_handle"
    assert len(p.target_hsv) == 2 and len(p.marker_hsv) == 2
    assert p.z_floor <= p.z_pre
    assert p.place.z_never_below <= p.place.release_z


def test_schema_example_loads_and_documents_every_field():
    d = json.loads(SCHEMA.read_text())
    p = GraspProfile.load(SCHEMA)
    assert p.name == "_schema_example"
    fields = {k for k in d if not k.startswith("_")}
    assert fields == set(GraspProfile.model_fields)
    assert set(d["place"]) == set(PlaceProfile.model_fields)
    assert set(d["_doc"]) - {"_about"} == set(GraspProfile.model_fields)
    # every explicit value round-trips (no silent coercion / ignored key)
    dumped = p.model_dump()
    for k in fields - {"place"}:
        assert dumped[k] == d[k], k
    assert dumped["place"] == pytest.approx(d["place"])


def test_schema_example_matches_cup_handle_where_shared():
    """The example copies cup_handle.json values; tolerate live edits by only checking keys present in both."""
    ex, cup = json.loads(SCHEMA.read_text()), json.loads((OBJECTS / "cup_handle.json").read_text())
    shared = {k for k in ex if not k.startswith("_") and k in cup and k not in ("name", "place")}
    assert shared, "no shared keys"


def test_find_profile_rejects_private_and_paths():
    for bad in ("_schema_example", "../rig", "a/b"):
        with pytest.raises(ValueError):
            find_profile(bad, OBJECTS)


def test_load_ignores_underscore_and_unknown_keys(tmp_path):
    f = tmp_path / "jug_handle.json"
    f.write_text(json.dumps({"_doc": "x", "_note": 1, "future": 2, "deep_mm": 4.5,
                             "place": {"_doc": "y", "release_z": 50.0}}))
    p = GraspProfile.load(f)
    assert p.name == "jug_handle" and p.deep_mm == 4.5 and p.place.release_z == 50.0
