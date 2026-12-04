"""Schema and path validation for portable adapter manifests."""

import json
import math
import re
from pathlib import Path, PureWindowsPath

TYPES = {"residual-swiglu", "lora"}


def read_json(text):
    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"Duplicate JSON field: {key}")
            result[key] = value
        return result

    return json.loads(text, object_pairs_hook=unique_object)


def check_fields(value, fields, label):
    if not isinstance(value, dict) or value.keys() != fields:
        raise ValueError(
            f"Invalid {label} fields, expected {', '.join(sorted(fields))}"
        )


def is_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def positive_int(value):
    return type(value) is int and value > 0


def validate_hyperparameters(kind, spec):
    if kind == "residual-swiglu":
        check_fields(spec, {"hidden_width"}, "residual hyperparameter")
        if not positive_int(spec["hidden_width"]):
            raise ValueError("Invalid adapter hidden width")
    else:
        check_fields(spec, {"rank", "alpha"}, "LoRA hyperparameter")
        rank, alpha = spec["rank"], spec["alpha"]
        if not positive_int(rank) or type(alpha) not in (int, float) or not 0 < alpha:
            raise ValueError("LoRA rank and alpha must be positive and finite")
        try:
            finite = (
                math.isfinite(alpha)
                and math.isfinite(alpha / rank)
                and alpha / rank > 0
            )
        except OverflowError:
            finite = False
        if not finite:
            raise ValueError("LoRA alpha and scale must be positive and finite")


def resolve_weights(directory, filename):
    if (
        not isinstance(filename, str)
        or not filename
        or "\\" in filename
        or "\x00" in filename
    ):
        raise ValueError("Invalid weight path")
    # Parse foreign Windows syntax too, even when this process runs on POSIX.
    windows = PureWindowsPath(filename)
    relative = Path(filename)
    if (
        relative.is_absolute()
        or windows.is_absolute()
        or bool(windows.drive)
        or ".." in relative.parts
        or ".." in windows.parts
        or relative.suffix != ".safetensors"
    ):
        raise ValueError("Expected a safe relative .safetensors weight path")
    resolved = (directory / relative).resolve()
    if not resolved.is_relative_to(directory):
        raise ValueError("Weight path escapes the manifest directory")
    if not resolved.is_file():
        raise ValueError("Weight file is missing")
    return resolved


def read_module_manifest(path):
    path = Path(path)
    data = read_json(path.read_text(encoding="utf-8"))
    if (
        not isinstance(data, dict)
        or type(data.get("schema_version")) is not int
        or data["schema_version"] != 1
    ):
        raise ValueError("Unsupported module manifest schema_version")
    fields = {
        "schema_version",
        "module_id",
        "module_version",
        "module_type",
        "architecture",
        "base_sha256",
        "tokenizer_sha256",
        "hook_contract_version",
        "weights",
        "hyperparameters",
        "sites",
        "parameters",
        "execution",
        "cache_policy",
    }
    check_fields(data, fields | ({"dependencies"} & data.keys()), "module manifest")
    if (
        not isinstance(data["module_id"], str)
        or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}", data["module_id"]) is None
    ):
        raise ValueError("Invalid module_id")
    if type(data["module_version"]) is not int or data["module_version"] != 1:
        raise ValueError("Unsupported module_version")
    if not isinstance(data["module_type"], str) or data["module_type"] not in TYPES:
        raise ValueError("Unsupported module_type")
    if (
        type(data["hook_contract_version"]) is not int
        or data["hook_contract_version"] != 1
    ):
        raise ValueError("Unsupported hook_contract_version")
    if (
        data["execution"] != "single-active"
        or data["cache_policy"] != "invalidate-on-active-change"
    ):
        raise ValueError("Unsupported execution or cache policy")
    if data.get("dependencies", []) != []:
        raise ValueError("Module dependencies are unsupported in schema v1")
    if not is_hash(data["base_sha256"]) or not is_hash(data["tokenizer_sha256"]):
        raise ValueError("Invalid base or tokenizer fingerprint")

    weights = data["weights"]
    check_fields(weights, {"path", "sha256", "format", "dtype"}, "weights")
    if (
        weights["format"] != "safetensors"
        or weights["dtype"] != "float32"
        or not is_hash(weights["sha256"])
    ):
        raise ValueError("Invalid weight format, dtype, or SHA-256")

    architecture = data["architecture"]
    check_fields(architecture, {"id", "config"}, "architecture")
    sites = data["sites"]
    if not isinstance(sites, list) or not sites:
        raise ValueError("Expected a nonempty site list")
    for site in sites:
        check_fields(site, {"id", "input_dim", "output_dim"}, "attachment site")
        if (
            not isinstance(site["id"], str)
            or not positive_int(site["input_dim"])
            or not positive_int(site["output_dim"])
        ):
            raise ValueError("Invalid attachment site identifiers or dimensions")
    parameters = data["parameters"]
    if (
        not isinstance(parameters, dict)
        or not parameters
        or any(
            not isinstance(shape, list)
            or len(shape) != 2
            or not all(map(positive_int, shape))
            for shape in parameters.values()
        )
    ):
        raise ValueError("Invalid parameter names or tensor shapes")

    validate_hyperparameters(data["module_type"], data["hyperparameters"])
    return data, resolve_weights(path.parent.resolve(), weights["path"])
