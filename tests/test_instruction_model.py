import copy

import numpy as np
import pandas as pd
import pytest

from instmodel.instruction_model import (
    concatenate_instruction_models,
    create_instructions_model_from_transformation_list,
    generate_features,
    instruction_model_inference,
    validate_instruction_model,
)

DENSE = {
    "features": ["a", "b"],
    "buffer_sizes": [2, 2, 1],
    "instructions": [
        {"type": "DOT", "input": 0, "output": 1, "weights": 0, "activation": "RELU"},
        {"type": "COPY_MASKED", "input": 1, "output": 2, "indexes": [1]},
    ],
    "weights": [[[1.0, 0.0], [0.0, 2.0]]],
    "bias": [[0.0, 1.0]],
    "parameters": [],
    "maps": [],
}


def test_generate_features():
    df = pd.DataFrame({"feature1": [1, 0.5], "feature2": [2, -5.0]})
    out = generate_features("tests/files/instmodel.json", df, ["feature3"])
    assert out.columns.tolist() == ["feature1", "feature2", "feature3"]
    assert out["feature3"].tolist() == [3, -4.5]
    with pytest.raises(ValueError, match="Model not found"):
        generate_features("tests/files/missing.json", df, ["feature3"])


def test_input_partitioning():
    x = np.array([[1.0, -3.0]])
    assert instruction_model_inference(DENSE, x)[-1].tolist() == [[0.0]]
    with pytest.raises(ValueError, match="cumulative capacities"):
        instruction_model_inference(DENSE, np.ones((1, 3)))
    with pytest.raises(ValueError, match="Expected 2 but got 3"):
        instruction_model_inference(DENSE, [np.ones((1, 3))])


def test_validate_instruction_model_raises_on_mismatch():
    model = dict(DENSE, validation_data={"inputs": [[1.0, 2.0]], "expected_outputs": [[5.0]]})
    validate_instruction_model(model)
    model["validation_data"]["expected_outputs"] = [[4.0]]
    with pytest.raises(AssertionError):
        validate_instruction_model(model)
    model["validation_data"]["expected_outputs"] = [[5.0, 5.0]]
    with pytest.raises(AssertionError, match="shape"):
        validate_instruction_model(model)


@pytest.mark.parametrize(
    "patch, message",
    [
        ({"input": -1}, "buffer index -1"),
        ({"output": 3}, "buffer index 3"),
        ({"input": "0"}, "must be an integer"),
        ({"weights": 1}, "weights index 1"),
        ({"type": "BOGUS"}, "Unknown instruction type"),
        ({"activation": "NONE"}, "Unexpected activation"),
    ],
)
def test_malformed_dot_is_rejected(patch, message):
    model = copy.deepcopy(DENSE)
    model["instructions"][0].update(patch)
    with pytest.raises(ValueError, match=message):
        instruction_model_inference(model, np.ones((1, 2)))


@pytest.mark.parametrize(
    "instr, message",
    [
        ({"type": "COPY_MASKED", "input": 0, "output": 2, "indexes": [-1]}, "COPY_MASKED column index -1"),
        ({"type": "COPY_MASKED", "input": 0, "output": 2, "indexes": [0, 1]}, "more columns"),
        ({"type": "COPY", "input": 2, "output": 1, "internal_index": -1}, "COPY offset index -1"),
        ({"type": "COPY", "input": 1, "output": 2, "internal_index": 0}, "past buffer size"),
        ({"type": "ADD_ELEMENTWISE", "input": 0, "parameters": 0}, "parameters index 0"),
        ({"type": "ADD_ELEMENTWISE_BUFFERS", "input": [0, 7], "output": 1}, "buffer index 7"),
        (
            {"type": "MAP_TRANSFORM", "input": 0, "output": 2, "internal_input_index": -2,
             "internal_output_index": 0, "map": 0, "size": 1, "default": [0]},
            "MAP_TRANSFORM column index -2",
        ),
        (
            {"type": "MAP_TRANSFORM", "input": 0, "output": 2, "internal_input_index": 0,
             "internal_output_index": 0, "map": 1, "size": 1, "default": [0]},
            "map index 1",
        ),
    ],
)
def test_out_of_range_references_are_rejected(instr, message):
    model = copy.deepcopy(DENSE)
    model["maps"] = [{"1": [5.0]}]
    model["instructions"] = [instr]
    with pytest.raises(ValueError, match=message):
        instruction_model_inference(model, np.ones((1, 2)))


def test_transformation_list_and_concatenation():
    features = ["a", "id", "b"]
    pre, new_features = create_instructions_model_from_transformation_list(
        features,
        [{"delete": "id"}, {"from": "id", "to": ["e0", "e1"], "map": {"7": [1.0, 2.0]}, "size": 2, "default": [0.0, -1.0]}],
    )
    assert new_features == ["a", "b", "e0", "e1"]
    x = np.array([[1.0, 7.0, 2.0], [3.0, 9.0, 4.0]])
    assert instruction_model_inference(pre, x)[-1].tolist() == [[1.0, 2.0, 1.0, 2.0], [3.0, 4.0, 0.0, -1.0]]

    head = {
        "features": [],
        "buffer_sizes": [4, 1],
        "instructions": [{"type": "DOT", "input": 0, "output": 1, "weights": 0}],
        "weights": [[[1.0, 1.0, 1.0, 1.0]]],
        "bias": [[0.5]],
        "parameters": [],
        "maps": [],
    }
    chained = concatenate_instruction_models([pre, head])
    assert chained["buffer_sizes"] == [3, 4, 1]
    assert chained["instructions"][-1] == {"type": "DOT", "input": 1, "output": 2, "weights": 0}
    assert instruction_model_inference(chained, x)[-1].tolist() == [[6.5], [6.5]]
    assert concatenate_instruction_models([copy.deepcopy(pre), head], start_from_first=True) == chained


def test_convert_to_serializable():
    from decimal import Decimal

    from instmodel.training_utils import convert_to_serializable

    out = convert_to_serializable({"w": np.array([[1.5, 2.0]], dtype=np.float32), "i": [np.int64(3)], "s": "x"})
    assert out == {"w": [[1.5, 2.0]], "i": [3], "s": "x"}
    assert isinstance(convert_to_serializable(np.float32(0.1)), Decimal)


def test_parse_feature_size_and_generate_features_requires_features(tmp_path):
    import json
    from instmodel.instruction_model import parse_feature_size

    assert parse_feature_size(["a", "b[3]", "c"]) == 5
    for bad in ["f[]", "f[[5]]", "f[5", "f[abc]", "f[0]", "[3]", "a]b[3]", "f]", "f[+2]", "f[ 2]"]:
        with pytest.raises(ValueError, match="Invalid feature format"):
            parse_feature_size([bad])

    df = pd.DataFrame({"a": [1.0], "b": [2.0]})
    no_features = {k: v for k, v in DENSE.items() if k != "features"}
    no_features["feature_size"] = 2
    p1 = tmp_path / "no_feat.json"
    p1.write_text(json.dumps(no_features))
    with pytest.raises(ValueError, match="features"):
        generate_features(str(p1), df, ["out"])

    empty_features = dict(DENSE, features=[])
    p2 = tmp_path / "empty_feat.json"
    p2.write_text(json.dumps(empty_features))
    with pytest.raises(ValueError, match="features"):
        generate_features(str(p2), df, ["out"])


def test_map_transform_golden_rounding_and_fp32_parity():
    model = {
        "feature_size": 1,
        "buffer_sizes": [1, 2],
        "instructions": [
            {
                "type": "MAP_TRANSFORM",
                "input": 0,
                "output": 1,
                "internal_input_index": 0,
                "internal_output_index": 0,
                "map": 0,
                "size": 2,
                "default": [-9.0, -9.0],
            }
        ],
        "weights": [],
        "bias": [],
        "parameters": [],
        "maps": [{"0": [10.0, 0.0], "1": [11.0, 1.0], "2": [12.0, 2.0]}],
    }
    golden = np.array(
        [[-1.0], [0.0], [0.5], [1.5], [2.5], [np.nan], [np.inf], [-np.inf], [float(2**31)], [-2147483904.0]],
        dtype=np.float32,
    )
    out = instruction_model_inference(model, golden)[-1]
    assert out.dtype == np.float32
    expected = np.array(
        [
            [-9.0, -9.0],  # -1 -> default
            [10.0, 0.0],   # 0 -> "0"
            [10.0, 0.0],   # 0.5 -> round_ties_even = 0 -> "0"
            [12.0, 2.0],   # 1.5 -> round_ties_even = 2 -> "2"
            [12.0, 2.0],   # 2.5 -> round_ties_even = 2 -> "2"
            [-9.0, -9.0],  # NaN -> default (not "0")
            [-9.0, -9.0],  # +Inf -> default
            [-9.0, -9.0],  # -Inf -> default
            [-9.0, -9.0],  # 2^31 out of i32 -> default
            [-9.0, -9.0],  # < -2^31 out of i32 -> default
        ],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(out, expected)

    # FP64 input must be cast to float32 at entry (identical to float32 input).
    x64 = np.array([[1.0 + 1e-10, 2.0 - 1e-10]], dtype=np.float64)
    bufs64 = instruction_model_inference(DENSE, x64)
    bufs32 = instruction_model_inference(DENSE, x64.astype(np.float32))
    assert all(b.dtype == np.float32 for b in bufs64)
    np.testing.assert_array_equal(bufs64[-1], bufs32[-1])

    # Validation rejects mismatched default / entry lengths and non-finite EMBEDDING ids.
    bad_default = copy.deepcopy(model)
    bad_default["instructions"][0]["default"] = [0.0]
    with pytest.raises(ValueError, match="default length"):
        instruction_model_inference(bad_default, np.zeros((1, 1), dtype=np.float32))
    bad_entry = copy.deepcopy(model)
    bad_entry["maps"][0]["0"] = [1.0]
    with pytest.raises(ValueError, match="length differs"):
        instruction_model_inference(bad_entry, np.zeros((1, 1), dtype=np.float32))

    emb_model = {
        "feature_size": 1,
        "buffer_sizes": [1, 2],
        "instructions": [{"type": "EMBEDDING", "input": 0, "output": 1, "weights": 0}],
        "weights": [[[1.0, 2.0], [3.0, 4.0]]],
        "bias": [[0.0, 0.0]],
        "parameters": [],
        "maps": [],
    }
    for bad_id in (np.nan, np.inf, -np.inf, -1.0, 2.0):
        with pytest.raises(ValueError, match="EMBEDDING id"):
            instruction_model_inference(emb_model, np.array([[bad_id]], dtype=np.float32))


def test_output_slice_concatenation_and_model_bundle(tmp_path):
    from instmodel import BUNDLE_FORMAT, load_bundle, save_bundle
    from instmodel.instruction_model import output_slice

    m1 = {
        "feature_size": 2,
        "buffer_sizes": [2, 3],
        "instructions": [{"type": "DOT", "input": 0, "output": 1, "weights": 0}],
        "weights": [[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]],
        "bias": [[0.0, 0.0, 0.0]],
        "parameters": [],
        "maps": [],
        "output_slices": {"first": [0, 2], "sum": [2, 1]},
    }
    out = instruction_model_inference(m1, np.array([[2.0, 5.0]], dtype=np.float32))[-1]
    np.testing.assert_array_equal(output_slice(m1, out, "first"), [[2.0, 5.0]])
    np.testing.assert_array_equal(output_slice(m1, out, "sum"), [[7.0]])
    with pytest.raises(KeyError):
        output_slice(m1, out, "missing")

    # Concatenating models without "features" preserves feature_size and trailing output_slices.
    m0 = {
        "feature_size": 2,
        "buffer_sizes": [2, 2],
        "instructions": [{"type": "COPY", "input": 0, "output": 1, "internal_index": 0}],
        "weights": [],
        "bias": [],
        "parameters": [],
        "maps": [],
    }
    chained = concatenate_instruction_models([m0, m1])
    assert "features" not in chained and chained["feature_size"] == 2
    assert chained["output_slices"] == {"first": [0, 2], "sum": [2, 1]}

    bundle_path = tmp_path / "pack.json"
    saved = save_bundle(bundle_path, {"enc": m0, "head": m1}, metadata={"version": 1})
    assert saved["format"] == BUNDLE_FORMAT
    loaded = load_bundle(bundle_path)
    assert loaded == saved
    assert loaded["metadata"] == {"version": 1}

    with pytest.raises(ValueError, match="non-empty"):
        save_bundle(tmp_path / "empty.json", {})
    bad_path = tmp_path / "bad.json"
    bad_path.write_text('{"format": "wrong", "models": {"a": {}}}')
    with pytest.raises(ValueError, match="Unsupported bundle format"):
        load_bundle(bad_path)
    with pytest.raises(ValueError, match="Bundle not found"):
        load_bundle(tmp_path / "nope.json")


def test_feature_size_prevents_reading_partial_inputs_and_overwriting_internal_buffers():
    model = dict(DENSE, feature_size=2)
    for data in (np.ones((2, 4)), [np.ones((2, 2)), np.ones((2, 2))]):
        with pytest.raises(ValueError, match="feature_size"):
            instruction_model_inference(model, data)
    with pytest.raises(ValueError, match="cumulative capacities"):
        instruction_model_inference(dict(model, feature_size=3), np.ones((2, 2)))
    with pytest.raises(ValueError, match="same number of rows"):
        instruction_model_inference(model, [np.ones((2, 2)), np.ones((1, 2))])
    model = dict(model, buffer_sizes=[1, 1, 1], instructions=[{
        "type": "COPY", "input": 0, "output": 2, "internal_index": 0,
    }])
    for data in (np.ones((2, 1)), [np.ones((2, 1))]):
        with pytest.raises(ValueError, match="feature_size"):
            instruction_model_inference(model, data)
    with pytest.raises(ValueError, match="multiple input"):
        concatenate_instruction_models([DENSE, model])


def test_transformation_list_respects_vector_offsets():
    mapping = {"from": "id", "to": ["embedding[2]"], "map": {"5": [8., 9.]}, "size": 2, "default": [0., 0.]}
    model, names = create_instructions_model_from_transformation_list(
        ["a[2]", "b[2]", "id"], [mapping, {"delete": "id"}, {"delete": "b[2]"}]
    )
    assert names == ["a[2]", "embedding[2]"]
    assert model["feature_size"] == 5 and model["buffer_sizes"] == [5, 4]
    out = instruction_model_inference(model, np.array([[1., 2., 3., 4., 5.]]))[-1]
    np.testing.assert_array_equal(out, [[1., 2., 8., 9.]])
    with pytest.raises(ValueError, match="width"):
        create_instructions_model_from_transformation_list(["id"], [dict(mapping, size=1)])


def test_output_slices_checked_on_use_and_preserved_in_single_model_chain():
    from instmodel.instruction_model import output_slice

    model = dict(DENSE, output_slices={"value": [0, 1]})
    single = concatenate_instruction_models([model], start_from_first=True)
    np.testing.assert_array_equal(output_slice(single, np.ones((3, 1)), "value"), np.ones((3, 1)))
    with pytest.raises(ValueError, match="past buffer size"):
        output_slice(dict(model, output_slices={"value": [0, 2]}), np.ones((3, 1)), "value")


def test_bundle_rejects_bad_nested_models_and_sequence_metadata(tmp_path):
    import json
    from instmodel import load_bundle, save_bundle, sequence

    path = tmp_path / "model.json"
    with pytest.raises(ValueError, match="broken"):
        save_bundle(path, {"broken": {}})
    with pytest.raises(ValueError, match="broken.*bias"):
        save_bundle(path, {"broken": dict(DENSE, bias=[])})
    with pytest.raises(ValueError, match="broken.*Unknown instruction"):
        save_bundle(path, {"broken": dict(DENSE, instructions=[{"type": "UNKNOWN", "input": 0}])})
    cfg = sequence.TransformerConfig(vocab_size=3, width=4, heads=2, layers=1)
    model = sequence.export_step_model(cfg, sequence.init_parameters(cfg, seed=3), continuous_input=True)
    pack = save_bundle(path, {"policy": model})
    for key, value in [("input_size", 4), ("output_names", ["one"]), ("rolling", "false"), ("max_positions", 0)]:
        invalid = copy.deepcopy(pack)
        invalid["models"]["policy"]["sequence"][key] = value
        path.write_text(json.dumps(invalid))
        with pytest.raises(ValueError, match=f"policy.*{key}"):
            load_bundle(path)
