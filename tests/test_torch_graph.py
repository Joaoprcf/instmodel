import numpy as np
import pytest


@pytest.fixture(scope="module")
def backend():
    pytest.importorskip("torch")
    from instmodel import torch as backend

    return backend


def identity_graph(backend, shape, loss):
    torch = backend.torch
    inp = backend.InputBuffer(shape)
    layer = backend.Dense(inp.os, use_bias=False)
    model = backend.ModelGraph(inp, layer(inp), device="cpu")
    with torch.no_grad():
        layer.torch_module.weight.copy_(torch.eye(inp.os))
    model.compile(optimizer="sgd", loss=loss, lr=0.0)
    return model


@pytest.mark.parametrize("one_hot", [False, True])
@pytest.mark.parametrize("entities", [False, True])
def test_cross_entropy_features_last(backend, one_hot, entities):
    torch = backend.torch
    x = torch.tensor([[2., 0., 1.], [1., 2., 0.], [0., 1., 2.], [3., 1., 0.]])
    labels = torch.tensor([0, 2, 1, 2])
    losses = torch.nn.functional.cross_entropy(x, labels, reduction="none")
    if entities:
        x, labels = x.reshape(2, 2, 3), labels.reshape(2, 2)
        losses = losses.reshape(2, 2).mean(-1)
    target = torch.nn.functional.one_hot(labels, 3) if one_hot else labels
    model = identity_graph(backend, x.shape[1:], "cross_entropy")
    weights = torch.arange(len(x), dtype=torch.float32)
    history = model.fit(x, target, sample_weight=weights[:, None], shuffle=False, verbose=0)
    assert history == pytest.approx([(losses * weights).mean().item()])
    assert model.fit(x, target, verbose=0) == pytest.approx([losses.mean().item()])


@pytest.mark.parametrize("reduction", ["mean", "sum"])
@pytest.mark.parametrize("batch_size", [2, 3])
def test_sample_weight_preserves_class_weights_and_ignored_labels(backend, reduction, batch_size):
    torch = backend.torch
    x = torch.tensor([[1., 0.], [0., 2.], [1., 3.]])
    y = torch.tensor([0, -1, 1])
    loss = torch.nn.CrossEntropyLoss(weight=torch.tensor([1., 3.]), ignore_index=-1, reduction=reduction)
    model = identity_graph(backend, 2, loss)
    expected = loss(x, y).item()
    history = model.fit(x, y, sample_weight=np.ones(3), batch_size=batch_size, shuffle=False, verbose=0)
    assert history == pytest.approx([expected])
    assert loss.reduction == reduction


def test_zero_class_weight_batch_does_not_corrupt_parameters(backend):
    torch = backend.torch
    loss = torch.nn.CrossEntropyLoss(weight=torch.tensor([0., 1.]))
    model = identity_graph(backend, 2, loss)
    x = torch.eye(2)
    y = torch.tensor([0, 1])
    history = model.fit(x, y, batch_size=1, shuffle=False, sample_weight=[1., 1.], verbose=0)
    assert history == pytest.approx([loss(x, y).item()])
    np.testing.assert_array_equal(model.predict(x), x.numpy())


def test_weighted_scalar_targets_and_partial_batch(backend):
    model = identity_graph(backend, 1, "mae")
    x = np.array([[1.], [3.], [7.]])
    y = np.array([1., 2., 4.])
    weights = np.array([2., 0., 4.])
    history = model.fit(x, y, sample_weight=weights, batch_size=2, shuffle=False, verbose=0)
    assert history == pytest.approx([4.0])


@pytest.mark.parametrize("shape", [(1,), (2, 2), (3,)])
def test_reject_misaligned_sample_weights(backend, shape):
    model = identity_graph(backend, 1, "mse")
    x = np.ones((2, 1))
    with pytest.raises(ValueError, match="sample_weight"):
        model.fit(x, x, sample_weight=np.ones(shape), shuffle=False, verbose=0)


def test_callable_must_return_one_loss_per_sample(backend):
    model = identity_graph(backend, 1, lambda pred, target: (pred - target).abs().mean(0))
    x = np.ones((2, 1))
    with pytest.raises(ValueError, match="per-sample"):
        model.fit(x, x, sample_weight=np.ones(2), shuffle=False, verbose=0)


def test_weighted_callable_updates_only_selected_samples(backend):
    torch = backend.torch

    def loss(pred, target):
        return (pred - target).abs().mean(dim=-1)

    model = identity_graph(backend, 2, loss)
    model.compile(optimizer="sgd", loss=loss, lr=1.0)
    x = torch.eye(2)
    model.fit(x, torch.zeros_like(x), sample_weight=[0., 2.], verbose=0)
    np.testing.assert_array_equal(model.predict(x), [[1., 0.], [0., 0.5]])


def test_module_keys_reserve_explicit_names_and_handle_moduledict_attributes(backend):
    def build():
        inp = backend.InputBuffer(2)
        shared = backend.Dense(2)
        h = backend.Dense(2, name="dense_0")(shared(inp))
        outputs = [backend.Dense(1, name=name)(shared(h)) for name in ("values", "_values")]
        return backend.ModelGraph(inp, backend.Concatenate()(outputs), device="cpu").get_torch()

    first, second = build(), build()
    keys = list(first.state_dict())
    assert keys == list(second.state_dict())
    assert keys.count("_modules_dict.dense_1.weight") == 1
    assert "_modules_dict.dense_0.weight" in keys
    assert len(keys) == 8
    second.load_state_dict(first.state_dict(), strict=True)
    x = backend.torch.ones(2, 2)
    backend.torch.testing.assert_close(first(x), second(x))


def test_topology_stops_at_declared_inputs_and_rejects_cycles(backend):
    inp = backend.Dense(2)(backend.InputBuffer(3))
    out = backend.Dense(1)(inp)
    graph = backend.ModelGraph(inp, out, device="cpu")
    assert len(graph.get_torch().state_dict()) == 2
    x = np.ones((3, 2), dtype=np.float32)
    expected = backend.instruction_model_inference(graph.create_instruction_model(), x)[-1]
    np.testing.assert_allclose(graph.predict(x), expected, atol=1e-6)
    out.inputs = [out]
    with pytest.raises(ValueError, match="Cycle"):
        backend.ModelGraph(inp, out, device="cpu")


def test_batch_norm_uses_last_axis_in_training_and_export(backend):
    torch = backend.torch
    inp = backend.InputBuffer((2, 3))
    model = backend.ModelGraph(inp, backend.NormalizationComputation()(inp), device="cpu")
    x = torch.arange(12, dtype=torch.float32).reshape(2, 2, 3)
    expected = torch.nn.BatchNorm1d(3, eps=1e-3)(x.reshape(-1, 3)).reshape_as(x)
    torch.testing.assert_close(model.get_torch()(x), expected)
    exported = backend.instruction_model_inference(model.create_instruction_model(), x.numpy().reshape(-1, 3))
    np.testing.assert_allclose(model.predict(x), exported[-1].reshape(x.shape), atol=1e-6)


def test_single_column_id_vector_keeps_batch_and_core_bucket_order(backend):
    inp = backend.InputBuffer(1)
    op = backend.SingleIdEmbeddings(iter([1, 0]), 2)
    model = backend.ModelGraph(inp, op(inp), device="cpu")
    x = np.array([0., 1., -1.])
    expected = backend.instruction_model_inference(model.create_instruction_model(), x[:, None])[-1]
    np.testing.assert_array_equal(model.predict(x), expected)
    np.testing.assert_array_equal(model.predict(x[:, None]), expected)


def test_multi_id_rounding_and_i32_bounds_on_feature_axis(backend):
    torch = backend.torch
    inp = backend.InputBuffer((5, 3))
    ids = [-2**31, -2, 0, 2, 2**31 - 128, 2**31]
    op = backend.MultiIdEmbeddings([2, 0], [ids, [1]], [1, 1])
    model = backend.ModelGraph(inp, op(inp), device="cpu")
    with torch.no_grad():
        for encoder in op.layer.singleIdEncoders:
            encoder.dense.weight.copy_(torch.arange(encoder.depth)[None, :])
    x = np.ones((2, 5, 3), dtype=np.float64)
    x[..., 1] = 9
    x[..., 2] = [[-2**31, -1.5, 0.500000001, 2.5, 2**31 - 128],
                 [-2**31 - 256, np.inf, np.nan, -np.inf, 2**31]]
    pred = model.predict(x)
    np.testing.assert_array_equal(pred[..., 0], 9)
    np.testing.assert_array_equal(pred[..., 1], [[0, 1, 2, 3, 4], [6] * 5])
    np.testing.assert_array_equal(pred[..., 2], 0)
    exported = backend.instruction_model_inference(model.create_instruction_model(), x.reshape(-1, 3))
    np.testing.assert_array_equal(pred, exported[-1].reshape(2, 5, 3))
