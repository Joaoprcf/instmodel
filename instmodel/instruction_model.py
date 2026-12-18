import json
import operator
import os

import numpy as np
from scipy.special import erf, expit

from .bundle import BUNDLE_FORMAT, load_bundle, save_bundle  # noqa: F401


_I32_MIN_F32 = -2147483648.0
_I32_MAX_EXCL_F32 = 2147483648.0


def parse_feature_size(features):
    """Total width of a feature list where ``name`` has width 1 and ``name[n]`` has width n."""
    if isinstance(features, str):
        raise ValueError("Expected a sequence of feature names, got a single string.")
    total = 0
    for feature in features:
        if not isinstance(feature, str):
            raise ValueError(f"Feature name must be a string, got {feature!r}.")
        open_idx = feature.find("[")
        if open_idx == -1:
            if "]" in feature:
                raise ValueError(f"Invalid feature format: {feature!r}.")
            total += 1
        else:
            if open_idx == 0 or not feature.endswith("]") or "]" in feature[:open_idx]:
                raise ValueError(f"Invalid feature format: {feature!r}.")
            inner = feature[open_idx + 1 : -1]
            if not inner or not inner.isascii() or not inner.isdigit():
                raise ValueError(f"Invalid feature format: {feature!r}.")
            count = int(inner)
            if count <= 0:
                raise ValueError(f"Invalid feature format: {feature!r}.")
            total += count
    return total


def load_model_from_label(model_location):
    if not os.path.exists(model_location):
        raise ValueError(f"Model not found at {model_location}")
    with open(model_location, "r") as f:
        return json.load(f)


def generate_features(model_label, dataset, output_features):
    model_json = load_model_from_label(model_label)
    features = model_json.get("features")
    if not features:
        raise ValueError(
            "Model JSON has missing or empty 'features'; pass explicit input_features via generate_features_IO."
        )
    return generate_features_IO(model_label, dataset, features, output_features)


def output_slice(model, output, name):
    """Slices named head ``name`` from a model output array using ``model['output_slices']``."""
    slices = model.get("output_slices")
    if not slices or name not in slices:
        raise KeyError(f"Unknown output slice {name!r}")
    offset, length = _output_span(name, slices[name], output.shape[-1])
    return output[..., offset : offset + length]


def generate_features_IO(model_label, dataset, input_features, output_features):
    """Returns a copy of the DataFrame with output_features set to the model's outputs."""
    model_json = load_model_from_label(model_label)
    *_, output = instruction_model_inference(model_json, dataset[input_features].to_numpy())
    dataset_new = dataset.copy()
    dataset_new[output_features] = output
    return dataset_new


def _softmax(x):
    axis = 0 if x.ndim == 1 else 1
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def _log_positive(x, log):
    result = np.zeros_like(x)
    mask = x > 0
    result[mask] = log(x[mask] + 1)
    return result


# Same switch points as TensorFlow's float32 softplus: log(eps) + 2.
_SOFTPLUS_THRESHOLD = np.float32(np.log(np.finfo(np.float32).eps) + 2)


def _softplus(x):
    # np.where evaluates both branches. Keep unused exponentials in float32 range.
    exp = np.exp(np.minimum(x, -_SOFTPLUS_THRESHOLD))
    return np.where(x > -_SOFTPLUS_THRESHOLD, x, np.where(x < _SOFTPLUS_THRESHOLD, exp, np.log1p(exp)))


_ACTIVATIONS = {
    "RELU": lambda x: np.maximum(0, x),
    "SIGMOID": expit,
    "SOFTMAX": _softmax,
    "TANH": np.tanh,
    "SQRT": lambda x: np.sqrt(np.where(x > 0, x, 0)),
    "LOG": lambda x: _log_positive(x, np.log),
    "LOG10": lambda x: _log_positive(x, np.log10),
    "INVERSE": lambda x: 1 - x,
    "GELU": lambda x: x * 0.5 * (1 + erf(x / np.sqrt(2))),
    "SOFTPLUS": _softplus,
    "EXP": lambda x: np.exp(np.clip(x, -88, 88)),  # stays finite in float32
    "SIGN": np.sign,
}


def apply_activation(instruction, buffers, output_index):
    """Applies instruction["activation"] (if any) in place to buffers[output_index]."""
    act = instruction.get("activation")
    if act is None:
        return
    fn = _ACTIVATIONS.get(act)
    if fn is None:
        raise ValueError(f"Unexpected activation: {act}")
    buffers[output_index] = np.asarray(fn(buffers[output_index]), dtype=np.float32)


def _check_index(value, count, what):
    if isinstance(value, bool):
        raise ValueError(f"{what} index must be an integer, got {value!r}")
    try:
        index = operator.index(value)
    except TypeError:
        raise ValueError(f"{what} index must be an integer, got {value!r}") from None
    if not 0 <= index < count:
        raise ValueError(f"{what} index {index} out of range [0, {count})")
    return index


def _check_span(start, length, capacity, what):
    start = _check_index(start, capacity + 1, f"{what} offset")
    if start + length > capacity:
        raise ValueError(f"{what} writes columns [{start}, {start + length}) past buffer size {capacity}")


def _output_span(name, span, width):
    if not isinstance(name, str) or not name:
        raise ValueError("output_slices keys must be non-empty strings")
    if not isinstance(span, (list, tuple)) or len(span) != 2:
        raise ValueError(f"output_slices[{name!r}] must be [offset, length]")
    offset, length = span
    if isinstance(length, bool) or not isinstance(length, int) or length < 1:
        raise ValueError(f"output_slices[{name!r}] length must be a positive integer")
    _check_span(offset, length, width, f"output_slices[{name!r}]")
    return offset, length


def _input_count(sizes, width):
    """Return the number of whole leading buffers occupied by the input."""
    accumulated, capacities = 0, []
    for size in sizes:
        accumulated += size
        capacities.append(accumulated)
        if accumulated == width:
            return len(capacities)
        if accumulated > width:
            break
    raise ValueError(f"Invalid input feature size: expected one of the cumulative capacities {capacities} but got {width}")


def _validate_references(model):
    """Rejects out-of-range or negative references, which NumPy would otherwise wrap or misread."""
    sizes = model["buffer_sizes"]
    n_buffers = len(sizes)
    if not sizes:
        raise ValueError("buffer_sizes must not be empty")
    if len(model["weights"]) != len(model["bias"]):
        raise ValueError("Each weight matrix requires a corresponding bias vector")
    if "feature_size" in model:
        width = model["feature_size"]
        if isinstance(width, bool) or not isinstance(width, int) or width < 1:
            raise ValueError("feature_size must be a positive integer")
        _input_count(sizes, width)
        if model.get("features"):
            parsed = parse_feature_size(model["features"])
            if parsed != width:
                raise ValueError(f"features declare width {parsed}, expected feature_size {width}")
    if "sequence" in model:
        info = model["sequence"]
        capacity = info["max_positions"]
        if isinstance(capacity, bool) or not isinstance(capacity, int) or capacity < 1:
            raise ValueError("sequence max_positions must be a positive integer")
        if not isinstance(info.get("rolling", False), bool):
            raise ValueError("sequence rolling must be a boolean")
        if "input_size" in info:
            width = info["input_size"]
            if (isinstance(width, bool) or not isinstance(width, int) or width < 1
                    or width != sizes[0] or width != model.get("feature_size", width)):
                raise ValueError("sequence input_size must match the first buffer and feature_size")
        if "output_names" in info:
            names = info["output_names"]
            if not isinstance(names, list) or len(names) != sizes[-1] or not all(isinstance(n, str) for n in names):
                raise ValueError("sequence output_names must contain one string per output")
    counts = {
        "weights": len(model["weights"]),
        "parameters": len(model["parameters"]),
        "parameters_min": len(model["parameters"]),
        "parameters_max": len(model["parameters"]),
        "gain": len(model["parameters"]),
        "bias": len(model["parameters"]),
        "map": len(model.get("maps", [])),
        "slot": len(model.get("sequence", {}).get("kv_slots", [])),
        "scanner": model.get("sequence", {}).get("scanners", 0),
    }
    for instr in model["instructions"]:
        if instr.get("activation") is not None and instr["activation"] not in _ACTIVATIONS:
            raise ValueError(f"Unexpected activation: {instr['activation']}")
        inputs = instr.get("input")
        for value in inputs if isinstance(inputs, list) else [inputs]:
            _check_index(value, n_buffers, "buffer")
        for key in ("output", "key"):
            if key in instr:
                _check_index(instr[key], n_buffers, "buffer")
        for key, count in counts.items():
            if key in instr:
                _check_index(instr[key], count, key)
        if instr["type"] == "COPY_MASKED":
            if len(instr["indexes"]) > sizes[instr["output"]]:
                raise ValueError("COPY_MASKED selects more columns than its output buffer holds")
            for value in instr["indexes"]:
                _check_index(value, sizes[instr["input"]], "COPY_MASKED column")
        elif instr["type"] == "COPY":
            _check_span(instr["internal_index"], sizes[instr["input"]], sizes[instr["output"]], "COPY")
        elif instr["type"] == "MAP_TRANSFORM":
            _check_index(instr["internal_input_index"], sizes[instr["input"]], "MAP_TRANSFORM column")
            if isinstance(instr["size"], bool) or not isinstance(instr["size"], int) or instr["size"] < 1:
                raise ValueError("MAP_TRANSFORM size must be a positive integer")
            _check_span(
                instr["internal_output_index"], instr["size"], sizes[instr["output"]], "MAP_TRANSFORM"
            )
            if len(instr["default"]) != instr["size"]:
                raise ValueError("MAP_TRANSFORM default length differs from size")
            for k, v in model["maps"][instr["map"]].items():
                if len(v) != instr["size"]:
                    raise ValueError(f"MAP_TRANSFORM entry {k!r} length differs from size")
        elif instr["type"] == "EMBEDDING":
            _check_index(instr.get("internal_input_index", 0), sizes[instr["input"]], "EMBEDDING column")
        elif instr["type"] == "SEGMENT_FEATURES":
            if sizes[instr["output"]] != 2:
                raise ValueError("SEGMENT_FEATURES writes an (ordinal, index) buffer of size 2")
        elif instr["type"] == "CAUSAL_ATTENTION":
            slot = model["sequence"]["kv_slots"][instr["slot"]]
            heads, shared, head = instr["heads"], instr["kv_heads"], slot["head_dim"]
            if (heads, shared) != (slot["heads"], slot["kv_heads"]) or shared < 1 or heads % shared:
                raise ValueError("CAUSAL_ATTENTION heads differ from its key/value slot")
            if sizes[instr["input"]] != (heads + 2 * shared) * head or sizes[instr["output"]] != heads * head:
                raise ValueError("CAUSAL_ATTENTION buffers do not match its heads and head_dim")
            if "window" in instr:
                window = instr["window"]
                if isinstance(window, bool) or not isinstance(window, int) or not 1 <= window <= model["sequence"]["max_positions"]:
                    raise ValueError("CAUSAL_ATTENTION window must be an integer in [1, max_positions]")
        elif instr["type"] not in _BUFFER_REDUCERS and instr["type"] not in _HEAD_COMBINERS and instr["type"] not in (
            "DOT", "ATTENTION", "ACTIVATION", "REDUCE_SUM", "LAYER_NORM",
            "ADD_ELEMENTWISE", "MUL_ELEMENTWISE", "CLIP_ELEMENTWISE",
        ):
            raise ValueError(f"Unknown instruction type: {instr['type']}")
    if "output_slices" in model:
        if not isinstance(model["output_slices"], dict):
            raise ValueError("output_slices must be a mapping")
        for name, span in model["output_slices"].items():
            _output_span(name, span, sizes[-1])


def _segment_features(instruction, tokens, scanner):
    """Advances one feature scanner by a token per row and returns ``[ordinal, index]`` columns."""
    member = np.isin(tokens, instruction["members"])
    run = member | (np.isin(tokens, instruction["openers"]) & ~scanner["prev_member"])
    start = run & ~scanner["prev_run"]
    scanner["ordinal"] = scanner["ordinal"] + start
    scanner["index"] = np.where(start, 1, np.where(run, scanner["index"] + 1, 0))
    scanner["prev_member"], scanner["prev_run"] = member, run
    limit = instruction["rows"] - 1
    return np.minimum(np.stack((scanner["ordinal"], scanner["index"]), -1), limit).astype(np.float32)


def _causal_attention(instruction, x, slot, position, rolling=False):
    """Appends this token's keys and values to ``slot`` and attends over the cached prefix or window."""
    heads, shared = instruction["heads"], instruction["kv_heads"]
    head = x.shape[1] // (heads + 2 * shared)
    rows = x.shape[0]
    capacity = slot["keys"].shape[1]
    window = instruction.get("window")
    query = x[:, : heads * head].reshape(rows, shared, heads // shared, head)
    k_new = x[:, heads * head : (heads + shared) * head].reshape(rows, shared, head)
    v_new = x[:, (heads + shared) * head :].reshape(rows, shared, head)
    if rolling:
        write_idx = position % capacity
        slot["keys"][:, write_idx] = k_new
        slot["values"][:, write_idx] = v_new
        count = min(position + 1, capacity if window is None else window)
        positions = np.arange(position - count + 1, position + 1) % capacity
        keys, values = slot["keys"][:, positions], slot["values"][:, positions]
    else:
        if position >= capacity:
            raise ValueError("sequence exceeds the model's max_positions")
        slot["keys"][:, position] = k_new
        slot["values"][:, position] = v_new
        start = 0 if window is None else max(0, position + 1 - window)
        keys, values = slot["keys"][:, start : position + 1], slot["values"][:, start : position + 1]
    # Query head h reads key/value head h // (heads // kv_heads).
    scores = np.einsum("rgqd,rtgd->rgqt", query, keys) * np.float32(head ** -0.5)
    scores = np.exp(scores - scores.max(-1, keepdims=True))
    scores = scores / scores.sum(-1, keepdims=True)
    return np.einsum("rgqt,rtgd->rgqd", scores, values).reshape(rows, heads * head).astype(np.float32)


def _output_buffer(buffers, buffer_sizes, index, rows):
    if buffers[index] is None:
        buffers[index] = np.zeros((rows, buffer_sizes[index]), dtype=np.float32)
    return buffers[index]


_BUFFER_REDUCERS = {"ADD_ELEMENTWISE_BUFFERS": np.sum, "MULTIPLY_ELEMENTWISE_BUFFERS": np.prod}
_HEAD_COMBINERS = {"ADD_BUFFER_HEADS": np.add, "MULTIPLY_BUFFER_HEADS": np.multiply}


def model_arrays(model):
    """Validates references and returns the model's (weights, bias, parameters) as float32 arrays."""
    _validate_references(model)
    return tuple([np.array(v, dtype=np.float32) for v in model[key]] for key in ("weights", "bias", "parameters"))


def instruction_model_inference(model, input_data, state=None, arrays=None):
    """Runs the model on a 2D array (split across the leading buffers) or a list of per-buffer arrays.

    Returns every buffer; the last one is the model output. ``state`` carries
    the caches of the stateful instructions (see ``instmodel.sequence``), with
    one row per sequence; ``arrays`` reuses the result of ``model_arrays``.
    """
    weights, bias, parameters = arrays if arrays is not None else model_arrays(model)
    buffer_sizes = model["buffer_sizes"]
    buffers = [None] * len(buffer_sizes)

    if isinstance(input_data, list):
        if not 1 <= len(input_data) <= len(buffer_sizes):
            raise ValueError("Expected one array per input buffer")
        total_features = 0
        for i, data in enumerate(input_data):
            buffers[i] = np.array(data, dtype=np.float32, copy=True)
            if buffers[i].ndim != 2 or buffers[i].shape[0] != buffers[0].shape[0]:
                raise ValueError("Input buffers must be 2D arrays with the same number of rows")
            if buffers[i].shape[1] != buffer_sizes[i]:
                raise ValueError(
                    f"Input data shape does not match the expected shape. Expected {buffer_sizes[i]} but got {buffers[i].shape[1]}"
                )
            total_features += buffers[i].shape[1]
    else:
        input_arr = np.asarray(input_data, dtype=np.float32)
        if input_arr.ndim != 2:
            raise ValueError("Expected a 2D input array")
        total_features = input_arr.shape[1]
        count = _input_count(buffer_sizes, total_features)
        start = 0
        for i, size in enumerate(buffer_sizes[:count]):
            buffers[i] = input_arr[:, start : start + size].copy()
            start += size

    if "feature_size" in model and total_features != model["feature_size"]:
        raise ValueError(f"Expected feature_size {model['feature_size']}, got {total_features}")
    rolling = bool(model.get("sequence", {}).get("rolling", False))
    for instruction in model["instructions"]:
        kind = instruction["type"]
        src = instruction["input"]
        if kind == "ACTIVATION":
            apply_activation(instruction, buffers, src)
            continue
        if kind in _BUFFER_REDUCERS:
            stacked = np.stack([buffers[i] for i in src], axis=0)
            buffers[instruction["output"]] = np.asarray(
                _BUFFER_REDUCERS[kind](stacked, axis=0), dtype=np.float32
            )
            continue
        if kind in _HEAD_COMBINERS:
            data, heads = buffers[src[0]], buffers[src[1]]
            expanded = np.repeat(heads, repeats=data.shape[1] // heads.shape[1], axis=1)
            buffers[instruction["output"]] = np.asarray(
                _HEAD_COMBINERS[kind](data, expanded), dtype=np.float32
            )
            continue
        if kind == "REDUCE_SUM":
            buffers[instruction["output"]] = np.asarray(
                np.sum(buffers[src], axis=-1, keepdims=True), dtype=np.float32
            )
            continue
        if kind == "EMBEDDING":
            table = weights[instruction["weights"]]
            rounded = np.rint(buffers[src][:, instruction.get("internal_input_index", 0)])
            if not np.isfinite(rounded).all() or (rounded < 0).any() or (rounded >= len(table)).any():
                raise ValueError(f"EMBEDDING id outside [0, {len(table)})")
            buffers[instruction["output"]] = table[rounded.astype(np.int64)]
            continue
        if kind == "LAYER_NORM":
            x = buffers[src]
            centered = x - x.mean(-1, keepdims=True)
            scale = np.sqrt((centered * centered).mean(-1, keepdims=True) + np.float32(instruction["epsilon"]))
            buffers[instruction["output"]] = np.asarray(
                centered / scale * parameters[instruction["gain"]] + parameters[instruction["bias"]],
                dtype=np.float32,
            )
            continue
        if kind in ("SEGMENT_FEATURES", "CAUSAL_ATTENTION"):
            if state is None:
                raise ValueError(f"{kind} needs sequence state; step the model with instmodel.sequence")
            if kind == "SEGMENT_FEATURES":
                tokens = np.rint(buffers[src][:, 0]).astype(np.int64)
                buffers[instruction["output"]] = _segment_features(
                    instruction, tokens, state["scanners"][instruction["scanner"]]
                )
            else:
                buffers[instruction["output"]] = _causal_attention(
                    instruction, buffers[src], state["kv"][instruction["slot"]], state["position"], rolling=rolling
                )
            continue

        x = buffers[src]
        if kind == "COPY_MASKED":
            indexes = instruction["indexes"]
            out = _output_buffer(buffers, buffer_sizes, instruction["output"], x.shape[0])
            out[:, : len(indexes)] = x[:, indexes]
        elif kind == "COPY":
            start = instruction["internal_index"]
            out = _output_buffer(buffers, buffer_sizes, instruction["output"], x.shape[0])
            out[:, start : start + buffer_sizes[src]] = x
        elif kind == "MAP_TRANSFORM":
            size = instruction["size"]
            default = instruction["default"]
            map_data = {int(k): v for k, v in model["maps"][instruction["map"]].items()}
            col = instruction["internal_input_index"]
            start = instruction["internal_output_index"]
            out = _output_buffer(buffers, buffer_sizes, instruction["output"], x.shape[0])
            rows = []
            for r in np.rint(x[:, col]).tolist():
                if np.isfinite(r) and _I32_MIN_F32 <= r < _I32_MAX_EXCL_F32:
                    rows.append(map_data.get(int(r), default))
                else:
                    rows.append(default)
            out[:, start : start + size] = np.asarray(rows, dtype=np.float32).reshape(-1, size)
        elif kind == "DOT":
            w = instruction["weights"]
            buffers[instruction["output"]] = np.asarray(x @ weights[w].T + bias[w], dtype=np.float32)
            apply_activation(instruction, buffers, instruction["output"])
        elif kind == "ATTENTION":
            w = instruction["weights"]
            scores = buffers[instruction["key"]] @ weights[w].T + bias[w]
            buffers[instruction["output"]] = np.asarray(_softmax(scores) * x, dtype=np.float32)
        elif kind == "ADD_ELEMENTWISE":
            buffers[src] = x + parameters[instruction["parameters"]]
        elif kind == "MUL_ELEMENTWISE":
            buffers[src] = x * parameters[instruction["parameters"]]
        elif kind == "CLIP_ELEMENTWISE":
            if "parameters_min" in instruction:
                x = np.maximum(x, parameters[instruction["parameters_min"]])
            if "parameters_max" in instruction:
                x = np.minimum(x, parameters[instruction["parameters_max"]])
            buffers[src] = x
        else:
            raise ValueError(f"Unknown instruction type: {kind}")
        buffers[src] = np.asarray(buffers[src], dtype=np.float32)

    return buffers


def validate_instruction_model(model):
    """Raises AssertionError unless inference on validation_data matches expected_outputs (atol 1e-6)."""
    expected = np.array(model["validation_data"]["expected_outputs"])
    actual = instruction_model_inference(model, np.array(model["validation_data"]["inputs"]))[-1]
    if expected.shape != actual.shape:
        raise AssertionError(f"Expected validation output shape {expected.shape}, got {actual.shape}")
    if not np.allclose(expected, actual, atol=1e-6):
        print("output_data_all shape:", expected.shape)
        print("output_inference shape:", actual.shape)
        print("MAX ERROR: ", np.max(np.abs(expected - actual)))
        print("MEAN ERROR: ", np.mean(np.abs(expected - actual)))
        print("All ERROR: ", np.abs(expected - actual))
        raise AssertionError("Instruction model output does not match validation_data.")


def concatenate_instruction_models(models, start_from_first=False):
    """Chains models: each model's first buffer is the previous model's last buffer."""
    if not models:
        raise ValueError("Expected at least one model")
    if any("sequence" in model for model in models):
        raise ValueError("sequence models carry state and cannot be concatenated")
    concatenated_buffer_sizes = models[0]["buffer_sizes"][:]
    for model in models[1:]:
        if model.get("feature_size", model["buffer_sizes"][0]) != model["buffer_sizes"][0]:
            raise ValueError("Only the first model in a chain can have multiple input buffers")
        if concatenated_buffer_sizes[-1] != model["buffer_sizes"][0]:
            raise AssertionError("Last buffer of a model must match the first buffer of the next.")
        concatenated_buffer_sizes += model["buffer_sizes"][1:]

    if start_from_first:
        new_model = models[0]
        if len(models) == 1:
            return new_model
        offset = len(new_model["buffer_sizes"]) - 1
        new_model["buffer_sizes"] = concatenated_buffer_sizes
        new_model.pop("output_slices", None)
        new_model.pop("validation_data", None)
        new_model.setdefault("maps", [])
    else:
        new_model = {
            "buffer_sizes": concatenated_buffer_sizes,
            "instructions": [],
            "weights": [],
            "bias": [],
            "parameters": [],
            "maps": [],
        }
        if models[0].get("features"):
            new_model["features"] = list(models[0]["features"])
        if "feature_size" in models[0]:
            new_model["feature_size"] = models[0]["feature_size"]
        offset = 0

    for model in models[int(start_from_first) :]:
        shifts = {
            "weights": len(new_model["weights"]),
            "parameters": len(new_model["parameters"]),
            "parameters_min": len(new_model["parameters"]),
            "parameters_max": len(new_model["parameters"]),
            "gain": len(new_model["parameters"]),
            "bias": len(new_model["parameters"]),
            "map": len(new_model["maps"]),
            "output": offset,
            "key": offset,
        }
        for instruction in model["instructions"]:
            new_instruction = instruction.copy()
            for key, shift in shifts.items():
                if key in new_instruction:
                    new_instruction[key] += shift
            if "input" in new_instruction:
                inputs = new_instruction["input"]
                new_instruction["input"] = (
                    [x + offset for x in inputs] if isinstance(inputs, list) else inputs + offset
                )
            new_model["instructions"].append(new_instruction)

        for key in ("weights", "bias", "parameters"):
            new_model[key] += model[key]
        new_model["maps"].extend(model.get("maps", []))
        offset += len(model["buffer_sizes"]) - 1
    if "output_slices" in models[-1]:
        new_model["output_slices"] = {k: list(v) for k, v in models[-1]["output_slices"].items()}
    return new_model


def create_instructions_model_from_transformation_list(features, transformation_list):
    """Builds a feature-preprocessing model from {"delete": f} and {"from", "to", "map", "size", "default"} items.

    Returns (instruction model, output feature names).
    """
    # Feature labels can describe multiple adjacent scalar columns (e.g. "vector[3]").
    offsets, input_size = [], 0
    for name in features:
        offsets.append(input_size)
        input_size += parse_feature_size([name])
    offsets.append(input_size)

    new_features = features.copy()
    deleted = set()
    for transformation in transformation_list:
        if "delete" in transformation:
            name = transformation["delete"]
            new_features.remove(name)
            idx = features.index(name)
            deleted.update(range(offsets[idx], offsets[idx + 1]))

    keep_indexes = [i for i in range(input_size) if i not in deleted]
    instructions = [{"type": "COPY_MASKED", "input": 0, "output": 1, "indexes": keep_indexes}]
    maps = []
    new_size = len(keep_indexes)
    for transformation in transformation_list:
        if "to" not in transformation:
            continue
        idx = features.index(transformation["from"])
        if offsets[idx + 1] - offsets[idx] != 1:
            raise ValueError("MAP_TRANSFORM requires a scalar source feature")
        size = transformation["size"]
        if parse_feature_size(transformation["to"]) != size:
            raise ValueError("MAP_TRANSFORM output feature width differs from size")
        instructions.append(
            {
                "type": "MAP_TRANSFORM",
                "input": 0,
                "output": 1,
                "internal_input_index": offsets[idx],
                "internal_output_index": new_size,
                "map": len(maps),
                "size": size,
                "default": transformation["default"],
            }
        )
        maps.append(transformation["map"])
        new_features.extend(transformation["to"])
        new_size += size

    return {
        "features": features,
        "feature_size": input_size,
        "buffer_sizes": [input_size, new_size],
        "instructions": instructions,
        "weights": [],
        "bias": [],
        "parameters": [],
        "maps": maps,
    }, new_features
