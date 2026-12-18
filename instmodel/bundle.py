import json
from pathlib import Path

BUNDLE_FORMAT = "instmodel-bundle-v1"


def validate_bundle(bundle):
    from .instruction_model import _validate_references

    if not isinstance(bundle, dict):
        raise ValueError("Bundle must be a JSON object.")
    if bundle.get("format") != BUNDLE_FORMAT:
        raise ValueError(f"Unsupported bundle format: {bundle.get('format')!r} (expected {BUNDLE_FORMAT!r}).")
    models = bundle.get("models")
    if not isinstance(models, dict) or not models:
        raise ValueError("Bundle 'models' must be a non-empty mapping.")
    for name, model in models.items():
        if not isinstance(name, str) or not name:
            raise ValueError(f"Bundle model name must be a non-empty string, got {name!r}.")
        if not isinstance(model, dict):
            raise ValueError(f"Bundle model {name!r} must be a dict.")
        try:
            _validate_references(model)
        except (KeyError, TypeError, IndexError, AttributeError, ValueError) as exc:
            raise ValueError(f"Invalid bundle model {name!r}: {exc}") from exc
    metadata = bundle.get("metadata")
    if metadata is not None and not isinstance(metadata, dict):
        raise ValueError("Bundle 'metadata' must be a dict when present.")
    return bundle


def save_bundle(path, models, metadata=None):
    """Writes a validated instmodel-bundle-v1 JSON file and returns the bundle dict."""
    bundle = {"format": BUNDLE_FORMAT, "models": dict(models)}
    if metadata is not None:
        bundle["metadata"] = dict(metadata)
    validate_bundle(bundle)
    Path(path).write_text(json.dumps(bundle, allow_nan=False), encoding="utf-8")
    return bundle


def load_bundle(path):
    """Loads and validates an instmodel-bundle-v1 JSON file."""
    p = Path(path)
    if not p.exists():
        raise ValueError(f"Bundle not found at {path}")
    with p.open("r", encoding="utf-8") as f:
        bundle = json.load(f)
    return validate_bundle(bundle)
