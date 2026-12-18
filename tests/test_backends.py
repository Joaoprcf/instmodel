import importlib
import json

import numpy as np
import pytest

from instmodel.instruction_model import instruction_model_inference, validate_instruction_model


@pytest.fixture(params=["tf", "torch"], scope="module")
def B(request):
    if request.param == "tf":
        tf = pytest.importorskip("tensorflow")
        tf.config.experimental.enable_tensor_float_32_execution(False)
    else:
        pytest.importorskip("torch")
    return importlib.import_module(f"instmodel.{request.param}")


def structure(im):
    return {k: v for k, v in im.items() if k not in ("weights", "bias", "parameters", "maps", "validation_data")}


def roundtrip(model, x, features=None):
    """Exports `model`, checks NumPy inference against the backend on `x`, returns (instruction model, prediction)."""
    pred = model.predict(x, verbose=0)
    im = model.create_instruction_model(features)
    im["validation_data"] = {"inputs": np.asarray(x).tolist(), "expected_outputs": pred.tolist()}
    validate_instruction_model(im)
    json.dumps(im)
    return im, pred


def train(model, x, y, loss="mse", epochs=1):
    model.compile(optimizer="adam", loss=loss)
    model.fit(x, y, epochs=epochs, verbose=0)


def dot(i, o, w, act=None):
    d = {"type": "DOT", "input": i, "output": o, "weights": w}
    if act:
        d["activation"] = act
    return d


def copy(i, o, at):
    return {"type": "COPY", "input": i, "output": o, "internal_index": at}


def bn(buf, p):
    return [
        {"type": "ADD_ELEMENTWISE", "input": buf, "parameters": p},
        {"type": "MUL_ELEMENTWISE", "input": buf, "parameters": p + 1},
        {"type": "ADD_ELEMENTWISE", "input": buf, "parameters": p + 2},
    ]


def test_simple_dense_model(B):
    inp = B.InputBuffer(4)
    h = B.Dense(8, activation="relu", name="hidden_relu_1")(inp)
    h = B.Dense(6, activation="relu", name="hidden_relu_2")(h)
    model = B.ModelGraph(inp, B.Dense(1, activation="sigmoid", name="output_sigmoid")(h))
    x = np.random.random((10, 4))
    train(model, x, np.random.randint(0, 2, size=(10, 1)), loss="binary_crossentropy")

    im, _ = roundtrip(model, x)
    B.validate_model(model, im["validation_data"])
    assert structure(im) == {
        "feature_size": 4,
        "buffer_sizes": [4, 8, 6, 1],
        "instructions": [dot(0, 1, 0, "RELU"), dot(1, 2, 1, "RELU"), dot(2, 3, 2, "SIGMOID")],
    }
    assert structure(B.ff_model([4, 8, 6, 1], B.NO_BATCH_NORM, "rrs").create_instruction_model()) == structure(im)

    im["validation_data"]["expected_outputs"][0][0] += 1.0
    with pytest.raises(AssertionError):
        B.validate_model(model, im["validation_data"])


def test_complex_attention_model(B):
    target = B.InputBuffer(20)
    key = B.Dense(10, name="key_dense")(target)
    out = B.Dense(1, activation="sigmoid", name="dense_output")(B.Attention(name="attention")([target, key]))
    model = B.create_model_graph(target, out)
    x = np.random.random((50, 20))
    train(model, x, np.random.random((50, 1)), epochs=2)

    result = B.create_instruction_model(target, out)
    pred = model.predict(x, verbose=0)
    result["validation_data"] = {"inputs": x.tolist(), "expected_outputs": pred.tolist()}
    validate_instruction_model(result)
    assert structure(result) == {
        "feature_size": 20,
        "buffer_sizes": [20, 10, 20, 1],
        "instructions": [
            dot(0, 1, 0),
            {"type": "ATTENTION", "input": 0, "key": 1, "output": 2, "weights": 1},
            dot(2, 3, 2, "SIGMOID"),
        ],
    }


def test_nested_model(B):
    inner = B.ff_model([3, 3, 3], B.NOT_INPLACE, "ll")
    inp = B.InputBuffer(3)
    first = inner(inp)
    second = inner(first)
    model = B.ModelGraph(inp, B.Dense(1)(B.Concatenate()([inp, first, second])))
    x = np.random.random((50, 3)) + 2
    train(model, x, np.random.random((50, 1)))

    im, _ = roundtrip(model, x)
    assert structure(im) == {
        "feature_size": 3,
        "buffer_sizes": [3, 3, 3, 3, 3, 3, 3, 9, 1],
        "instructions": [
            copy(0, 1, 0), *bn(1, 0), dot(1, 2, 0), dot(2, 3, 1),
            copy(3, 4, 0), *bn(4, 0), dot(4, 5, 0), dot(5, 6, 1),
            copy(0, 7, 0), copy(3, 7, 3), copy(6, 7, 6), dot(7, 8, 2),
        ],
    }


def test_ff_models(B):
    inp = B.InputBuffer(3)
    path1 = B.ff_model([3, 5, 3], B.NOT_INPLACE, "rs")(inp)
    path2 = B.ff_model([3, 4, 6], B.NOT_INPLACE, "tr")(inp)
    concat = B.Concatenate()([path1, path2])
    out = B.ff_model([concat.os, 2, 1], B.NO_BATCH_NORM, "ts")(concat)

    assert structure(B.ModelGraph(inp, out).create_instruction_model()) == {
        "feature_size": 3,
        "buffer_sizes": [3, 3, 5, 3, 3, 4, 6, 9, 2, 1],
        "instructions": [
            copy(0, 1, 0), *bn(1, 0), dot(1, 2, 0, "RELU"), dot(2, 3, 1, "SIGMOID"),
            copy(0, 4, 0), *bn(4, 3), dot(4, 5, 2, "TANH"), dot(5, 6, 3, "RELU"),
            copy(3, 7, 0), copy(6, 7, 3), dot(7, 8, 4, "TANH"), dot(8, 9, 5, "SIGMOID"),
        ],
    }


def test_ff_model_validates_activation_count(B):
    with pytest.raises(ValueError, match="number of activations"):
        B.ff_model([3, 4, 1], B.NO_BATCH_NORM, "r")


@pytest.mark.parametrize("use_batch_norm", [False, True])
def test_stair_structure(B, use_batch_norm):
    model, layers = B.create_stair_structure(4, [3, 2], use_batch_norm=use_batch_norm)
    assert len(layers) == 2 + use_batch_norm
    im, _ = roundtrip(model, np.random.randn(5, 4).astype(np.float32))
    assert im["buffer_sizes"][-1] == 4 + 3 + 2


def test_slices(B):
    inp = B.InputBuffer(3)
    model = B.ModelGraph(inp, B.Concatenate()([inp[1:], inp[:1]]))
    im, _ = roundtrip(model, np.random.randn(4, 3).astype(np.float32))
    assert structure(im) == {
        "feature_size": 3,
        "buffer_sizes": [3, 2, 1, 3],
        "instructions": [
            {"type": "COPY_MASKED", "input": 0, "output": 1, "indexes": [1, 2]},
            {"type": "COPY_MASKED", "input": 0, "output": 2, "indexes": [0]},
            copy(1, 3, 0),
            copy(2, 3, 2),
        ],
    }
    with pytest.raises(TypeError):
        inp["a"]


def test_feature_computing(B):
    inputs = [B.InputBuffer(1), B.InputBuffer(1)]
    im = B.ModelGraph(inputs, B.Add()(inputs)).create_instruction_model(["feature1", "feature2"])
    with open("tests/files/instmodel.json") as f:
        assert json.load(f) == im
    assert [b.item() for b in instruction_model_inference(im, [np.array([[1]]), np.array([[2]])])] == [1, 2, 3]


def test_embeddings(B):
    x = np.random.random((50, 3))
    x[:, 1] = np.random.randint(1, 4, size=(50,))
    y = np.select(
        [x[:, 1] == 1, x[:, 1] == 2],
        [x[:, 0] + x[:, 2], x[:, 0] - x[:, 2] * 0.5],
        default=-x[:, 0] + x[:, 2] * 1.5,
    ).reshape(-1, 1)
    features = ["non-id1", "id1", "non-id2"]
    inp = B.InputBuffer(3)

    embedded = B.SingleIdEmbeddings([1, 2], 3)(inp[(1,)])
    concat = B.Concatenate()([inp[0, 2], embedded])
    model = B.ModelGraph(inp, B.Dense(1)(B.Dense(8, activation="relu")(concat)))
    train(model, x, y, epochs=20)
    im, _ = roundtrip(model, x, features)
    assert (len(im["weights"]), len(im["bias"]), len(im["maps"])) == (2, 2, 1)
    assert im["maps"][0].keys() == {1, 2}
    assert len(im["instructions"][2].pop("default")) == 3
    assert structure(im) == {
        "features": features,
        "feature_size": 3,
        "buffer_sizes": [3, 2, 1, 3, 5, 8, 1],
        "instructions": [
            {"type": "COPY_MASKED", "input": 0, "output": 1, "indexes": [0, 2]},
            {"type": "COPY_MASKED", "input": 0, "output": 2, "indexes": [1]},
            {
                "type": "MAP_TRANSFORM", "input": 2, "output": 3, "internal_input_index": 0,
                "internal_output_index": 0, "map": 0, "size": 3,
            },
            copy(1, 4, 0),
            copy(3, 4, 2),
            dot(4, 5, 0, "RELU"),
            dot(5, 6, 1),
        ],
    }

    encoded = B.MultiIdEmbeddings([1], [[1, 2]], [4])(inp)
    model = B.ModelGraph(inp, B.Dense(1)(B.Dense(8, activation="relu")(encoded)))
    train(model, x, y, epochs=20)
    im, _ = roundtrip(model, x, features)
    assert (len(im["weights"]), len(im["bias"]), len(im["maps"])) == (2, 2, 1)
    assert im["maps"][0].keys() == {1, 2}
    assert len(im["instructions"][1].pop("default")) == 4
    assert structure(im) == {
        "features": features,
        "feature_size": 3,
        "buffer_sizes": [3, 6, 8, 1],
        "instructions": [
            {"type": "COPY_MASKED", "input": 0, "output": 1, "indexes": [0, 2]},
            {
                "type": "MAP_TRANSFORM", "input": 0, "output": 1, "internal_input_index": 1,
                "internal_output_index": 2, "map": 0, "size": 4,
            },
            dot(1, 2, 0, "RELU"),
            dot(2, 3, 1),
        ],
    }


def test_embeddings_reject_duplicate_and_default_ids(B):
    with pytest.raises(ValueError, match="Duplicate ID"):
        B.SingleIdEmbeddings([1, 1], 2)
    with pytest.raises(ValueError, match="default_id"):
        B.SingleIdEmbeddings([1, -1], 2)


def test_scale_and_shift_vectorized(B):
    inp = B.InputBuffer(3)
    scaled = B.ScaleVectorized([2.0, 0.5, 3.0], in_place=True)(inp)
    model = B.ModelGraph(inp, B.ShiftVectorized([1.0, -1.0, 0.0], in_place=True)(scaled))
    x = np.array([[1.0, 2.0, 3.0], [0.0, -4.0, 2.0]])

    im, pred = roundtrip(model, x)
    assert np.allclose(pred, x * [2.0, 0.5, 3.0] + [1.0, -1.0, 0.0], atol=1e-6)
    assert im["parameters"] == [[2.0, 0.5, 3.0], [1.0, -1.0, 0.0]]
    assert structure(im) == {
        "feature_size": 3,
        "buffer_sizes": [3, 3, 3],
        "instructions": [
            copy(0, 1, 0),
            {"type": "MUL_ELEMENTWISE", "input": 1, "parameters": 0},
            copy(1, 2, 0),
            {"type": "ADD_ELEMENTWISE", "input": 2, "parameters": 1},
        ],
    }


def test_scale_and_shift_not_inplace(B):
    inp = B.InputBuffer(2)
    scaled = B.ScaleVectorized([2.0, 3.0], in_place=False)(inp)
    model = B.ModelGraph(inp, B.ShiftVectorized([10.0, 20.0], in_place=False)(scaled))
    assert structure(model.create_instruction_model()) == {
        "feature_size": 2,
        "buffer_sizes": [2, 2, 2],
        "instructions": [
            copy(0, 1, 0),
            {"type": "MUL_ELEMENTWISE", "input": 1, "parameters": 0},
            copy(1, 2, 0),
            {"type": "ADD_ELEMENTWISE", "input": 2, "parameters": 1},
        ],
    }


@pytest.mark.parametrize("op, value, fn", [("ScaleVectorized", 2.0, np.multiply), ("ShiftVectorized", 5.0, np.add)])
def test_scalar_constant_broadcasts(B, op, value, fn):
    inp = B.InputBuffer(4)
    model = B.ModelGraph(inp, getattr(B, op)(value, in_place=True)(inp))
    x = np.array([[1.0, 2.0, 3.0, 4.0], [0.5, -1.0, 0.0, 2.0]])
    im, pred = roundtrip(model, x)
    assert im["parameters"] == [[value] * 4]
    assert np.allclose(pred, fn(x, value), atol=1e-6)


def test_reduce_sum(B):
    inp = B.InputBuffer(5)
    model = B.ModelGraph(inp, B.ReduceSum()(inp))
    x = np.array([[1.0, 2.0, 3.0, 4.0, 5.0], [0.5, 1.5, 2.5, 3.5, 4.5]], dtype=np.float32)
    assert np.allclose(model.predict_on_batch(x), [[15.0], [12.5]], atol=1e-6)
    im, _ = roundtrip(model, x)
    assert im["buffer_sizes"] == [5, 1]
    assert im["instructions"] == [{"type": "REDUCE_SUM", "input": 0, "output": 1}]

    inp = B.InputBuffer(4)
    model = B.ModelGraph(inp, B.ReduceSum()(B.Dense(8, activation="relu")(inp)))
    _, pred = roundtrip(model, np.random.randn(10, 4).astype(np.float32))
    assert pred.shape == (10, 1)


@pytest.mark.parametrize("activation", ["gelu", "softplus"])
def test_dense_activation_trains_and_exports(B, activation):
    inp = B.InputBuffer(4)
    h = B.Dense(8, activation=activation)(inp)
    model = B.ModelGraph(inp, B.Dense(1, activation="sigmoid")(h))
    x = np.random.random((10, 4)).astype(np.float32)
    train(model, x, np.random.randint(0, 2, size=(10, 1)), loss="binary_crossentropy")
    im, _ = roundtrip(model, x)
    assert [i["activation"] for i in im["instructions"]] == [activation.upper(), "SIGMOID"]

    code = {"gelu": "g", "softplus": "p"}[activation]
    ff = B.ff_model([4, 8, 1], B.NO_BATCH_NORM, code + "s").create_instruction_model()
    assert [i["activation"] for i in ff["instructions"]] == [activation.upper(), "SIGMOID"]

    model = B.ModelGraph(inp, B.Dense(3)(h))
    roundtrip(model, np.random.randn(20, 4).astype(np.float32) * 5)


ACTIVATION_INPUT = np.array(
    [[-100.0, -88.0, -20.0, -2.0, -1.0, -0.01, 0.0, 0.01, 0.5, 1.0, 2.0, 20.0, 88.0, 100.0]], dtype=np.float32
)


@pytest.mark.parametrize(
    "activation",
    ["relu", "sigmoid", "tanh", "softmax", "gelu", "softplus", "sqrt", "log", "log10", "inverse", "exp", "sign"],
)
def test_activation_computation_matches_instruction_model(B, activation):
    inp = B.InputBuffer(ACTIVATION_INPUT.shape[1])
    model = B.ModelGraph(inp, B.ActivationComputation(activation, in_place=False)(inp))
    im, pred = roundtrip(model, ACTIVATION_INPUT)
    assert im["instructions"][-1] == {"type": "ACTIVATION", "input": 1, "activation": activation.upper()}
    if activation == "exp":
        assert pred[0, 0] == pred[0, 1] and pred[0, -1] == pred[0, -2]  # clamped to [-88, 88]
        assert np.allclose(pred, np.exp(np.clip(ACTIVATION_INPUT, -88, 88)), rtol=1e-6)
    if activation == "sign":
        assert np.array_equal(pred, np.sign(ACTIVATION_INPUT))


def test_activation_in_place_reuses_buffer(B):
    inp = B.InputBuffer(3)
    h = B.Dense(4)(inp)
    act = B.ActivationComputation("tanh", in_place=True)(h)
    model = B.ModelGraph(inp, B.Dense(2)(act))
    im, _ = roundtrip(model, np.random.randn(4, 3).astype(np.float32))
    assert im["buffer_sizes"] == [3, 4, 2]
    assert im["instructions"][1] == {"type": "ACTIVATION", "input": 1, "activation": "TANH"}

    # An in-place op on an input or output buffer copies first so the input stays intact.
    direct = B.ModelGraph(inp, B.ActivationComputation("tanh", in_place=True)(inp))
    im_direct, _ = roundtrip(direct, np.random.randn(4, 3).astype(np.float32))
    assert im_direct["buffer_sizes"] == [3, 3]
    assert im_direct["instructions"] == [copy(0, 1, 0), {"type": "ACTIVATION", "input": 1, "activation": "TANH"}]


@pytest.mark.parametrize(
    "op, instr, heads, data, expected",
    [
        ("MultiplyHeads", "MULTIPLY_BUFFER_HEADS", [[2.0, 3.0, 4.0, 5.0]], [[1.0] * 20], [[2.0] * 5 + [3.0] * 5 + [4.0] * 5 + [5.0] * 5]),
        ("AddHeads", "ADD_BUFFER_HEADS", [[1.0, 2.0, 3.0, 4.0]], [[0.0] * 20], [[1.0] * 5 + [2.0] * 5 + [3.0] * 5 + [4.0] * 5]),
        ("MultiplyHeads", "MULTIPLY_BUFFER_HEADS", [[2.0]], [list(range(1, 11))], [[2.0 * i for i in range(1, 11)]]),
    ],
)
def test_heads(B, op, instr, heads, data, expected):
    data, heads = np.array(data, dtype=float), np.array(heads)
    d_buf, h_buf = B.InputBuffer(data.shape[1]), B.InputBuffer(heads.shape[1])
    model = B.ModelGraph([d_buf, h_buf], getattr(B, op)()([d_buf, h_buf]))
    pred = model.predict([data, heads], verbose=0)
    assert np.allclose(pred, expected, atol=1e-6)
    im = model.create_instruction_model()
    assert im["instructions"][-1]["type"] == instr
    assert np.allclose(instruction_model_inference(im, [data, heads])[-1], pred, atol=1e-6)


def test_heads_reject_indivisible_sizes(B):
    with pytest.raises(ValueError, match="divisible"):
        B.MultiplyHeads()([B.InputBuffer(5), B.InputBuffer(2)])
    with pytest.raises(ValueError, match="exactly two inputs"):
        B.AddHeads()([B.InputBuffer(4)])


def test_multiply_buffers(B):
    a, b = B.InputBuffer(3), B.InputBuffer(3)
    model = B.ModelGraph([a, b], B.Multiply()([a, b]))
    x = [np.random.randn(4, 3), np.random.randn(4, 3)]
    im = model.create_instruction_model()
    assert im["instructions"] == [{"type": "MULTIPLY_ELEMENTWISE_BUFFERS", "input": [0, 1], "output": 2}]
    assert np.allclose(instruction_model_inference(im, x)[-1], model.predict(x, verbose=0), atol=1e-6)
    with pytest.raises(ValueError, match="at least two"):
        B.Multiply()([a])


@pytest.mark.parametrize(
    "kwargs, params, bounds",
    [
        ({"clip_min": [0.0, -1.0, 0.5], "clip_max": [1.0, 2.0, 3.0]}, [[0.0, -1.0, 0.5], [1.0, 2.0, 3.0]], ("min", "max")),
        ({"clip_min": [0.0, -1.0, 0.5]}, [[0.0, -1.0, 0.5]], ("min",)),
        ({"clip_max": [1.0, 2.0, 3.0]}, [[1.0, 2.0, 3.0]], ("max",)),
        ({"clip_min": 0.0, "clip_max": 1.0}, [[0.0] * 3, [1.0] * 3], ("min", "max")),
    ],
)
def test_clip_vectorized(B, kwargs, params, bounds):
    inp = B.InputBuffer(3)
    model = B.ModelGraph(inp, B.ClipVectorized(in_place=True, **kwargs)(inp))
    x = np.array([[-2.0, 5.0, 1.0], [0.5, -3.0, 4.0], [0.2, 0.3, 0.9]])
    im, pred = roundtrip(model, x)
    assert np.allclose(pred, np.clip(x, kwargs.get("clip_min"), kwargs.get("clip_max")), atol=1e-6)
    assert im["parameters"] == params
    assert structure(im) == {
        "feature_size": 3,
        "buffer_sizes": [3, 3],
        "instructions": [
            copy(0, 1, 0),
            {"type": "CLIP_ELEMENTWISE", "input": 1, **{f"parameters_{b}": i for i, b in enumerate(bounds)}},
        ],
    }


def test_clip_vectorized_not_inplace(B):
    inp = B.InputBuffer(2)
    model = B.ModelGraph(inp, B.ClipVectorized(clip_min=0.0, clip_max=1.0, in_place=False)(inp))
    assert structure(model.create_instruction_model()) == {
        "feature_size": 2,
        "buffer_sizes": [2, 2],
        "instructions": [
            copy(0, 1, 0),
            {"type": "CLIP_ELEMENTWISE", "input": 1, "parameters_min": 0, "parameters_max": 1},
        ],
    }


def test_clip_vectorized_no_bounds_raises(B):
    with pytest.raises(ValueError, match="at least one"):
        B.ClipVectorized()


def test_clip_vectorized_in_pipeline(B):
    inp = B.InputBuffer(4)
    clipped = B.ClipVectorized(clip_min=0.0, clip_max=5.0, in_place=True)(B.Dense(8, activation="relu")(inp))
    model = B.ModelGraph(inp, B.Dense(1, activation="sigmoid")(clipped))
    x = np.random.random((10, 4)).astype(np.float32)
    train(model, x, np.random.randint(0, 2, size=(10, 1)).astype(np.float32), loss="binary_crossentropy")
    roundtrip(model, x)


def test_validation_data_and_scoring(B):
    model = B.ff_model([3, 4, 1], B.INPLACE, "rs")
    features = ["a", "vec[2]"]
    im = model.create_instruction_model(features)
    im["validation_data"] = B.generate_validation_data(features, model, means=[1, 2, 3], stds=[1, 1, 2])
    validate_instruction_model(im)

    x = np.random.randn(30, 3).astype(np.float32)
    y = np.random.randn(30)
    assert B.score_selection(model, x, y) == pytest.approx(B.score_selection(im, x, y), abs=1e-6)
    assert B.tau_compare(np.c_[y, -y], np.c_[y, y]) == pytest.approx([1.0, -1.0])


def test_torch_fit_history_and_sample_weight():
    torch_backend = pytest.importorskip("instmodel.torch")
    import torch

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    model = torch_backend.ff_model([3, 4, 1], torch_backend.NO_BATCH_NORM, "rl")
    active = model.compile(optimizer="sgd", loss="mse", lr=0.05)
    assert model._compiled_module is None and active is model.get_torch()
    x = rng.standard_normal((64, 3)).astype(np.float32)
    y = rng.standard_normal((64, 1)).astype(np.float32)
    history = model.fit(x, y, epochs=3, batch_size=16, verbose=0, sample_weight=np.ones(64, dtype=np.float32))
    assert len(history) == 3 and all(np.isfinite(history))
    with pytest.raises(ValueError, match="Unknown loss"):
        model.compile(loss="nope")


def test_torch_sample_weight_preserves_configured_loss():
    torch_backend = pytest.importorskip("instmodel.torch")
    import torch
    import torch.nn.functional as F

    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    x = rng.standard_normal((12, 3)).astype(np.float32)
    y = rng.integers(0, 2, size=(12, 1)).astype(np.float32)
    w = np.array([3.0, 0.2, 1.5, 0.0, 2.0, 0.5, 4.0, 0.1, 1.0, 0.0, 2.5, 0.8], dtype=np.float32)

    m = torch_backend.ff_model([3, 4, 1], torch_backend.NO_BATCH_NORM, "rs")
    with torch.no_grad():
        pred0 = torch.tensor(m.predict(x), dtype=torch.float32)
    expected_bce = (F.binary_cross_entropy(pred0, torch.tensor(y), reduction="none").mean(dim=-1) * torch.tensor(w)).mean().item()
    expected_mse = ((pred0 - torch.tensor(y)).pow(2).mean(dim=-1) * torch.tensor(w)).mean().item()
    assert abs(expected_bce - expected_mse) > 0.1

    m.compile(optimizer="sgd", loss="binary_crossentropy", lr=0.0)
    hist_bce = m.fit(x, y, epochs=1, batch_size=12, verbose=0, shuffle=False, sample_weight=w)
    assert hist_bce[0] == pytest.approx(expected_bce, abs=1e-6)

    # Unit weights match unweighted loss.
    hist_unweighted = m.fit(x, y, epochs=1, batch_size=12, verbose=0, shuffle=False)
    hist_ones = m.fit(x, y, epochs=1, batch_size=12, verbose=0, shuffle=False, sample_weight=np.ones(12, dtype=np.float32))
    assert hist_ones[0] == pytest.approx(hist_unweighted[0], abs=1e-6)

    # CrossEntropyLoss with integer class labels and sample weights.
    m_ce = torch_backend.ff_model([3, 4, 3], torch_backend.NO_BATCH_NORM, "rl")
    y_cls = rng.integers(0, 3, size=(12,), dtype=np.int64)
    with torch.no_grad():
        logits0 = torch.tensor(m_ce.predict(x), dtype=torch.float32)
    expected_ce = (F.cross_entropy(logits0, torch.tensor(y_cls), reduction="none") * torch.tensor(w)).mean().item()
    m_ce.compile(optimizer="sgd", loss="cross_entropy", lr=0.0)
    hist_ce = m_ce.fit(x, y_cls, epochs=1, batch_size=12, verbose=0, shuffle=False, sample_weight=w)
    assert hist_ce[0] == pytest.approx(expected_ce, abs=1e-6)


def test_torch_deterministic_state_dict_keys_and_fresh_process_reload():
    import subprocess
    import sys

    torch_backend = pytest.importorskip("instmodel.torch")
    import torch

    def build_graph(seed):
        torch.manual_seed(seed)
        inp = torch_backend.InputBuffer(4)
        shared = torch_backend.Dense(4, activation="relu", name="shared_dense")
        ln = torch_backend.LayerNorm(name="ln_main")
        emb = torch_backend.Embedding(5, 4, internal_input_index=0)
        h = torch_backend.Add()([shared(ln(inp)), shared(emb(inp))])
        sub = torch_backend.ModelGraph(
            sub_inp := torch_backend.InputBuffer(4),
            torch_backend.Dense(2)(sub_inp),
            name="sub_head",
        )
        return torch_backend.ModelGraph(inp, sub(h))

    m1 = build_graph(1)
    m2 = build_graph(2)
    keys = list(m1.get_torch().state_dict().keys())
    assert keys == list(m2.get_torch().state_dict().keys())
    assert any("shared_dense" in k for k in keys)
    assert any("ln_main" in k for k in keys)
    assert any("embedding_0" in k for k in keys)
    assert any("sub_head" in k for k in keys)
    assert sum("shared_dense.weight" in k for k in keys) == 1  # weight-tied op registered once

    m2.get_torch().load_state_dict(m1.get_torch().state_dict(), strict=True)
    x = torch.tensor(
        [[1.0, 0.5, -0.5, 2.0], [3.0, -1.0, 0.25, 0.0]],
        dtype=torch.float32,
        device=next(m1.get_torch().parameters()).device,
    )
    y1, y2 = m1.get_torch()(x), m2.get_torch()(x)
    torch.testing.assert_close(y1, y2, atol=0.0, rtol=0.0)
    y1.square().sum().backward()
    y2.square().sum().backward()
    for p1, p2 in zip(m1.get_torch().parameters(), m2.get_torch().parameters()):
        torch.testing.assert_close(p1.grad, p2.grad, atol=0.0, rtol=0.0)

    # Duplicate explicit name across distinct stateful ops must be rejected.
    inp = torch_backend.InputBuffer(4)
    with pytest.raises(ValueError, match="Duplicate op name"):
        torch_backend.ModelGraph(inp, torch_backend.Dense(2, name="dup")(torch_backend.Dense(4, name="dup")(inp)))

    # Keys match identically in a brand-new Python process (independent of heap addresses).
    code = (
        "import json, instmodel.torch as t; "
        "inp = t.InputBuffer(4); "
        "s = t.Dense(4, activation='relu', name='shared_dense'); "
        "ln = t.LayerNorm(name='ln_main'); "
        "emb = t.Embedding(5, 4, internal_input_index=0); "
        "h = t.Add()([s(ln(inp)), s(emb(inp))]); "
        "si = t.InputBuffer(4); sub = t.ModelGraph(si, t.Dense(2)(si), name='sub_head'); "
        "m = t.ModelGraph(inp, sub(h)); "
        "print(json.dumps(list(m.get_torch().state_dict().keys())))"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert json.loads(proc.stdout) == keys


def test_feature_width_validation(B):
    inp = B.InputBuffer(5)
    model = B.ModelGraph(inp, B.Dense(2)(inp))
    im_default = model.create_instruction_model()
    assert "features" not in im_default and im_default["feature_size"] == 5

    im_vec = model.create_instruction_model(["a", "vec[3]", "b"])
    assert im_vec["features"] == ["a", "vec[3]", "b"] and im_vec["feature_size"] == 5

    with pytest.raises(ValueError, match="expected feature_size 5"):
        model.create_instruction_model(["a", "b"])
    with pytest.raises(ValueError, match="Invalid feature format"):
        model.create_instruction_model(["a", "vec[0]", "b[4]"])


def test_vector_feature_validation_data(B):
    a, b = B.InputBuffer(1), B.InputBuffer(2)
    model = B.ModelGraph([a, b], B.Concatenate()([b, a]))
    with pytest.raises(ValueError, match="string"):
        model.create_instruction_model("abc")
    features = ["a", "b[2]"]
    im = model.create_instruction_model(iter(features))
    assert im["features"] == features
    data = B.generate_validation_data(features, model, means=[1, 2, 3], stds=[1, 1, 2])
    assert np.shape(data["inputs"]) == (10, 3)
    im["validation_data"] = data
    validate_instruction_model(im)
    B.validate_model(model, data)
    with pytest.raises(ValueError, match="3 columns"):
        B.generate_validation_data(["a", "b"], model)


def test_nested_passthrough_preserves_shared_buffer(B):
    inner = B.InputBuffer(2)
    passthrough = B.ModelGraph(inner, inner)
    inp = B.InputBuffer(2)
    shared = B.ShiftVectorized(1.0)(inp)
    scaled = B.ScaleVectorized(2.0, in_place=True)(passthrough(shared))
    model = B.ModelGraph(inp, {"scaled": scaled, "original": shared})
    x = np.array([[1.0, -2.0]], dtype=np.float32)
    im, _ = roundtrip(model, x)
    np.testing.assert_array_equal(instruction_model_inference(im, x)[-1], [[4, -2, 2, -1]])


def test_invalid_graph_inputs(B):
    a, b = B.InputBuffer(2), B.InputBuffer(3)
    with pytest.raises(ValueError, match="distinct"):
        B.ModelGraph([a, a], B.Add()([a, a]))
    with pytest.raises(ValueError):
        B.ModelGraph(a, B.Dense(2)(b)).create_instruction_model()
    inner = B.ModelGraph(a, B.ShiftVectorized(1)(a))
    with pytest.raises(ValueError):
        B.ModelGraph(b, inner(b)).create_instruction_model()
    with pytest.raises(ValueError):
        B.ModelGraph([a, b], inner([a, b])).create_instruction_model()

    # A cycle introduced after construction must not stall iterative export.
    inner.output_buffer.inputs[0] = inner.output_buffer
    with pytest.raises(ValueError, match="Cycle"):
        inner.create_instruction_model()


def test_export_snapshots_constants_and_uses_local_indices(B):
    inp = B.InputBuffer(3)
    values = np.array([2, 3], dtype=np.float32)
    scaled = B.ScaleVectorized(values)(inp[np.array([-1, 0])])
    values[:] = 0
    model = B.ModelGraph(inp, B.Dense(1)(scaled))
    cache = {"weights": {}, "parameters": {}, "maps": {}}
    im = model.create_instruction_model(weights_visited=cache)
    assert im["parameters"] == [[2, 3]]
    assert im["instructions"][0]["indexes"] == [2, 0]
    assert model.create_instruction_model(weights_visited=cache) == im
    roundtrip(model, np.ones((2, 3), dtype=np.float32))


def test_embedding_and_mask_shape_checks(B):
    inp = B.InputBuffer(2)
    with pytest.raises(ValueError, match="integer"):
        B.Embedding(3, 2, internal_input_index=0.5)
    with pytest.raises(ValueError, match="integer"):
        B.SingleIdEmbeddings([1], 2, internal_input_index=True)
    with pytest.raises(ValueError, match="positive"):
        B.Embedding(3, 0)
    with pytest.raises(ValueError, match="equal length"):
        B.MultiIdEmbeddings([0, 1], [[1]], [2, 2])
    with pytest.raises(ValueError, match="unique"):
        B.MultiIdEmbeddings([0, 0], [[1], [2]], [2, 2])
    with pytest.raises(ValueError, match="out of range"):
        B.MultiIdEmbeddings([2], [[1]], [2])(inp)
    with pytest.raises(ValueError, match="out of range"):
        inp[[2, 0]]
    with pytest.raises(ValueError, match="integer"):
        inp[[0.5]]


def test_p02_aliasing_passthrough_multiwidth_and_reuse_checks(B):
    rng = np.random.default_rng(11)
    x = rng.standard_normal((6, 3)).astype(np.float32)

    # Aliased in_place on input buffer: Scale(2.0, in_place=True)(inp) + inp == 3 * inp.
    inp = B.InputBuffer(3)
    aliased_in = B.ModelGraph(inp, B.Add()([B.ScaleVectorized(2.0, in_place=True)(inp), inp]))
    _, pred = roundtrip(aliased_in, x)
    np.testing.assert_allclose(pred, 3.0 * x, atol=1e-6)

    # Aliased in_place on intermediate buffer: Scale(2.0, in_place=True)(h) + h == 3 * h.
    h = B.Dense(4)(inp)
    aliased_mid = B.ModelGraph(inp, B.Add()([B.ScaleVectorized(2.0, in_place=True)(h), h]))
    roundtrip(aliased_mid, x)

    # Single-consumer non-input non-output intermediate fuses in-place with zero extra copies.
    h2 = B.Dense(4)(inp)
    s1 = B.ScaleVectorized(2.0, in_place=True)(h2)
    s2 = B.ShiftVectorized(1.0, in_place=True)(s1)
    fused = B.ModelGraph(inp, B.Dense(2)(s2))
    im_fused, _ = roundtrip(fused, x)
    assert im_fused["buffer_sizes"] == [3, 4, 2]
    assert [i["type"] for i in im_fused["instructions"]] == ["DOT", "MUL_ELEMENTWISE", "ADD_ELEMENTWISE", "DOT"]

    # Nested ModelGraph using INPLACE normalization must not corrupt outer graph's input buffer.
    inner = B.ff_model([3, 3, 3], B.INPLACE, "ll")
    outer_inp = B.InputBuffer(3)
    first = inner(outer_inp)
    second = inner(first)
    nested_inplace = B.ModelGraph(outer_inp, B.Dense(1)(B.Concatenate()([outer_inp, first, second])))
    roundtrip(nested_inplace, x)

    # Non-trailing output buffer and empty-instruction passthrough get trailing COPY.
    a, b = B.InputBuffer(2), B.InputBuffer(3)
    xa, xb = rng.standard_normal((4, 2)).astype(np.float32), rng.standard_normal((4, 3)).astype(np.float32)
    non_trailing = B.ModelGraph([a, b], a)
    im_nt = non_trailing.create_instruction_model()
    assert im_nt["buffer_sizes"] == [2, 3, 2]
    assert im_nt["instructions"] == [copy(0, 2, 0)]
    np.testing.assert_allclose(instruction_model_inference(im_nt, [xa, xb])[-1], xa, atol=1e-6)

    passthrough = B.ModelGraph(inp, inp)
    im_pt, _ = roundtrip(passthrough, x)
    assert im_pt["buffer_sizes"] == [3, 3] and im_pt["instructions"] == [copy(0, 1, 0)]

    # Scalar constant op reused across different widths gets width-specific parameters.
    neg = B.ScaleVectorized(-1.0)
    bias = B.ShiftVectorized(0.5)
    clip = B.ClipVectorized(-2.0, 2.0)
    wide = B.Dense(5)(inp)
    multi = B.ModelGraph(inp, B.Concatenate()([clip(bias(neg(inp))), clip(bias(neg(wide)))]))
    im_multi, _ = roundtrip(multi, x)
    assert [len(p) for p in im_multi["parameters"]] == [3, 3, 3, 3, 5, 5, 5, 5]

    # Constant vector length mismatches and reused Dense/Attention width mismatches raise ValueError.
    with pytest.raises(ValueError, match="vector length"):
        B.ScaleVectorized([1.0, 2.0])(B.InputBuffer(3))
    with pytest.raises(ValueError, match="clip_min length"):
        B.ClipVectorized(clip_min=[0.0, 1.0])(B.InputBuffer(3))
    with pytest.raises(ValueError, match="1D vector"):
        B.ScaleVectorized([[1.0, 2.0]])
    d_op = B.Dense(4)
    d_op(B.InputBuffer(3))
    with pytest.raises(ValueError, match="expected input size 3"):
        d_op(B.InputBuffer(5))
    att_op = B.Attention()
    att_op([B.InputBuffer(3), B.InputBuffer(4)])
    with pytest.raises(ValueError, match="expected input sizes"):
        att_op([B.InputBuffer(3), B.InputBuffer(5)])


def test_p04_3d_copy_masked_and_single_id_embeddings(B):
    rng = np.random.default_rng(13)
    # 3D [batch=2, entities=5, features=3] CopyMasked slices feature axis -1.
    inp3 = B.InputBuffer((5, 3))
    m3 = B.ModelGraph(inp3, B.CopyMaskedComputation([2, 0])(inp3))
    x3 = rng.standard_normal((2, 5, 3)).astype(np.float32)
    y3 = m3.predict(x3, verbose=0)
    assert y3.shape == (2, 5, 2)
    np.testing.assert_allclose(y3, x3[..., [2, 0]], atol=1e-6)
    im3 = m3.create_instruction_model()
    np.testing.assert_allclose(
        instruction_model_inference(im3, x3.reshape(-1, 3))[-1].reshape(2, 5, 2), y3, atol=1e-6
    )

    # Multi-column SingleIdEmbeddings slices internal_input_index=1 on both 2D and 3D inputs.
    inp2 = B.InputBuffer(3)
    emb2 = B.SingleIdEmbeddings([0, 1, 2], 4, internal_input_index=1)(inp2)
    m2 = B.ModelGraph(inp2, emb2)
    x2 = np.array(
        [
            [9.0, -1.0, 3.0],
            [9.0, 0.0, 3.0],
            [9.0, 0.5, 3.0],
            [9.0, 1.5, 3.0],
            [9.0, 2.5, 3.0],
            [9.0, np.nan, 3.0],
            [9.0, np.inf, 3.0],
            [9.0, -np.inf, 3.0],
            [9.0, float(2**31), 3.0],
        ],
        dtype=np.float32,
    )
    im2, pred2 = roundtrip(m2, x2)
    assert pred2.shape == (len(x2), 4)
    # Verify golden rounding & NaN/Inf/overflow -> default (same row as -1.0), 0.5 -> 0, 1.5/2.5 -> 2.
    np.testing.assert_allclose(pred2[2], pred2[1], atol=1e-6)  # 0.5 -> 0
    np.testing.assert_allclose(pred2[3], pred2[4], atol=1e-6)  # 1.5 == 2.5 -> 2
    for idx in (5, 6, 7, 8):
        np.testing.assert_allclose(pred2[idx], pred2[0], atol=1e-6)  # NaN/Inf/2^31 -> default

    # 3D SingleIdEmbeddings with internal_input_index=1.
    emb3 = B.SingleIdEmbeddings([1, 2], 4, internal_input_index=1)(inp3)
    m3_emb = B.ModelGraph(inp3, emb3)
    x3_ids = rng.standard_normal((2, 5, 3)).astype(np.float32)
    x3_ids[..., 1] = np.array([[0, 1, 2, 3, 1], [2, -1, 1, 2, 0]], dtype=np.float32)
    pred3_emb = m3_emb.predict(x3_ids, verbose=0)
    assert pred3_emb.shape == (2, 5, 4)
    im3_emb = m3_emb.create_instruction_model()
    np.testing.assert_allclose(
        instruction_model_inference(im3_emb, x3_ids.reshape(-1, 3))[-1].reshape(2, 5, 4),
        pred3_emb,
        atol=1e-6,
    )
    with pytest.raises(ValueError, match="out of range"):
        B.SingleIdEmbeddings([1, 2], 4, internal_input_index=3)(inp2)


def test_p12_named_multi_output_slices(B):
    rng = np.random.default_rng(19)
    inp = B.InputBuffer(4)
    h = B.Dense(6, activation="relu")(inp)
    policy = B.Dense(3)(h)
    value = B.Dense(1, activation="tanh")(h)
    model = B.ModelGraph(inp, {"policy": policy, "value": value})
    x = rng.standard_normal((12, 4)).astype(np.float32)
    y = rng.standard_normal((12, 4)).astype(np.float32)
    train(model, x, y, epochs=2)
    im, pred = roundtrip(model, x)
    assert im["output_slices"] == {"policy": [0, 3], "value": [3, 1]}
    assert pred.shape == (12, 4)

    from instmodel.instruction_model import output_slice

    p_only = B.ModelGraph(inp, policy).predict(x, verbose=0)
    v_only = B.ModelGraph(inp, value).predict(x, verbose=0)
    np.testing.assert_allclose(output_slice(im, pred, "policy"), p_only, atol=1e-6)
    np.testing.assert_allclose(output_slice(im, pred, "value"), v_only, atol=1e-6)

    # Single-head dict does not add a redundant Concatenate.
    single = B.ModelGraph(inp, {"value": value})
    im_s, _ = roundtrip(single, x)
    assert im_s["output_slices"] == {"value": [0, 1]}
    assert all(i["type"] != "COPY" for i in im_s["instructions"])

    with pytest.raises(ValueError, match="not be empty"):
        B.ModelGraph(inp, {})


def test_p14_layernorm_and_embedding_dsl(B):
    rng = np.random.default_rng(23)
    inp = B.InputBuffer(4)
    emb = B.Embedding(6, 4, internal_input_index=1, name="tok_emb")
    ln = B.LayerNorm(epsilon=1e-5, name="ln0")
    h1 = ln(B.Dense(4)(inp))
    h2 = ln(emb(inp))  # weight-tied LayerNorm reused across same width
    out = B.Dense(2)(B.Add()([h1, h2]))
    model = B.ModelGraph(inp, out)

    x = rng.standard_normal((16, 4)).astype(np.float32)
    x[:, 1] = rng.integers(0, 6, size=(16,)).astype(np.float32)
    y = rng.standard_normal((16, 2)).astype(np.float32)
    train(model, x, y, epochs=3)

    im, _ = roundtrip(model, x)
    types = [i["type"] for i in im["instructions"]]
    assert "EMBEDDING" in types and types.count("LAYER_NORM") == 2
    ln_instrs = [i for i in im["instructions"] if i["type"] == "LAYER_NORM"]
    assert ln_instrs[0]["gain"] == ln_instrs[1]["gain"]
    assert ln_instrs[0]["bias"] == ln_instrs[1]["bias"]
    emb_instr = next(i for i in im["instructions"] if i["type"] == "EMBEDDING")
    assert emb_instr["internal_input_index"] == 1
    assert len(im["weights"][emb_instr["weights"]]) == 6
    assert len(im["weights"][emb_instr["weights"]][0]) == 4

    with pytest.raises(ValueError, match="epsilon"):
        B.LayerNorm(epsilon=-1e-5)
    with pytest.raises(ValueError, match="expected input size 4"):
        ln(B.InputBuffer(5))
    with pytest.raises(ValueError, match="out of range"):
        B.Embedding(4, 3, internal_input_index=4)(inp)
