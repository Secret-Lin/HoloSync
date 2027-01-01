"""Motive EE definitions. Keep measured hashes for provenance, never alias them."""
import hashlib
import json
from pathlib import Path

from .rizon_geometry import compare_geometry


BASELINE = "accepted_ee_geometry.json"
CONTEXT = ("robot_serial", "ots_reference_id", "marker_name", "rigid_body_id", "model_hash")


def model_digest(model):
    # Preserve the wire signature recorded by older HoloSync versions.
    data = [model["parent"], model["origin"], sorted(tuple(p) for p in model["points"])]
    return hashlib.sha256(json.dumps(data, allow_nan=False).encode()).hexdigest()


def check_model(ref, row):
    """Compare a live EE to a fixed reference. Never learn from a mismatched frame."""
    if (row.get("name") != ref["marker_name"] or type(row.get("rigid_body_id")) is not int
            or row["rigid_body_id"] != ref["rigid_body_id"]):
        raise ValueError("Motive EE identity changed (name or rigid_body_id)")
    if "model_geometry" in ref:
        return compare_geometry(ref["model_geometry"], row.get("model_geometry"))
    if not ref.get("model_hash") or row.get("model_hash") != ref["model_hash"]:
        raise ValueError("Motive EE identity changed (model_hash differs and no reference geometry)")
    return None


def reference_geometry(directory, fit):
    """Prefer the immutable calibration itself. Only old datasets need a sidecar."""
    source = fit.get("source_measurements", {})
    path = Path(directory) / BASELINE
    if "model_geometry" in source:
        model, expected = source["model_geometry"], fit["model_hash"]
    elif path.exists():
        entry = json.loads(path.read_text(encoding="utf-8-sig"))
        if (not isinstance(entry, dict) or entry.get("schema_version") != 1
                or entry.get("kind") != "operator_accepted_ee_geometry"
                or entry.get("units") != "m" or entry.get("operator_accepted") is not True
                or entry.get("handeye_source_sha256") != fit["source_sha256"]
                or any(entry.get(key) != fit[key] for key in CONTEXT)):
            raise ValueError("EE geometry reference does not belong to this calibration")
        model, expected = entry.get("model_geometry"), entry.get("observed_model_hash")
    else:
        return None
    compare_geometry(model, model)
    if model_digest(model) != expected:
        raise ValueError("Stored EE geometry does not match its archived digest")
    return model


def model_report(ref, row):
    stats = check_model(ref, row)
    return dict(method="local_geometry" if stats else "legacy_exact_hash",
                calibration_hash=ref["model_hash"], observed_hash=row["model_hash"],
                reference_hash=model_digest(ref["model_geometry"]) if stats else ref["model_hash"],
                observed_geometry=row.get("model_geometry"), **(stats or {}))
