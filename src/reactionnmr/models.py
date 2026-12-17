"""Shared interchange vocabulary and validation; numerical data live in artifacts."""

from __future__ import annotations

from typing import Any
from uuid import uuid4
from datetime import datetime, timezone
import hashlib
import json


SCHEMA_VERSION = 1


EXPERIMENT_AXES = {
    "1H": ["1H"], "13C": ["13C"], "19F": ["19F"], "31P": ["31P"],
    "HSQC": ["1H", "13C"], "HMQC": ["1H", "13C"],
    "HMBC": ["1H", "13C"], "COSY": ["1H", "1H"],
    "TOCSY": ["1H", "1H"], "NOESY": ["1H", "1H"],
    "ROESY": ["1H", "1H"], "DEPT": ["13C"], "APT": ["13C"],
    # read for the Claude modes only: no 15N shift is predicted, so the comparison leaves these maps out
    "15N HSQC": ["1H", "15N"], "15N HMBC": ["1H", "15N"],
}


class BridgeError(ValueError):
    """Actionable input or capability error safe to show in the interface."""

    code = "invalid_input"


def new_id() -> str:
    return str(uuid4())


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def input_hash(value: Any) -> str:
    """Hash only explicit consumed inputs, never a mutable display name."""
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                         separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def validate_features(features: list[dict], dimension: int) -> list[dict]:
    import math

    ids = set()
    result = []
    for item in features:
        feature = dict(item)
        feature.setdefault("id", new_id())
        if feature["id"] in ids:
            raise BridgeError("Feature IDs must be unique within a snapshot.")
        ids.add(feature["id"])
        positions = feature.get("positions", [feature.get("ppm")])
        if len(positions) != dimension or any(
            not isinstance(p, (int, float)) or not math.isfinite(p) for p in positions
        ):
            raise BridgeError("Each feature needs one finite ppm coordinate per axis.")
        feature["positions"] = positions
        result.append(feature)
    return result
