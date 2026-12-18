import numpy as np
import pytest

from instmodel.instruction_model import instruction_model_inference


@pytest.fixture(scope="module")
def backend():
    # Keep collection independent of the installed training framework.
    pytest.importorskip("tensorflow")
    import instmodel.tf as backend

    return backend


def test_fresh_passthrough(backend):
    inp = backend.InputBuffer(2)
    graph = backend.ModelGraph(inp, inp)
    x = np.array([[1, 2], [3, 4]], np.float32)
    np.testing.assert_array_equal(graph.predict_on_batch(x), x)
    np.testing.assert_array_equal(instruction_model_inference(graph.create_instruction_model(), x)[-1], x)


@pytest.mark.parametrize("computed", [False, True])
def test_unused_input_preserves_signature_and_output(backend, computed):
    a, b = backend.InputBuffer(2), backend.InputBuffer(3)
    if computed:
        dense = backend.Dense(np.int64(1), use_bias=False)
        out = dense(a)
        dense.keras_layer.set_weights([np.array([[2], [-1]], np.float32)])
    else:
        out = a
    graph = backend.ModelGraph([b, a], {"result": out})
    x = np.array([[1, 2], [3, 4]], np.float32)
    unused = np.array([[np.inf, 0, 0], [0, np.nan, 0]], np.float32)
    assert graph.get_keras().inputs == [b.tensor, a.tensor]
    im = graph.create_instruction_model()
    assert im["feature_size"] == 5
    assert im["output_slices"] == {"result": [0, out.os]}
    expected = [[0], [2]] if computed else x
    np.testing.assert_array_equal(instruction_model_inference(im, [unused, x])[-1], expected)
    np.testing.assert_array_equal(graph.predict_on_batch([unused, x]), expected)


def test_unused_input_does_not_hide_undeclared_dependency(backend):
    a, b, missing = (backend.InputBuffer(2) for _ in range(3))
    with pytest.raises(ValueError, match="not a declared input"):
        backend.ModelGraph([a, b], backend.Add()([a, missing]))


@pytest.mark.parametrize("eager", [True, False])
def test_embedding_checks_rounded_ids_before_lookup(backend, eager):
    import tensorflow as tf

    inp = backend.InputBuffer((2, 2))
    graph = backend.ModelGraph(inp, backend.Embedding(3, 2, internal_input_index=1)(inp))
    predict = graph.get_keras() if eager else graph.predict_on_batch
    x = np.array([[[np.nan, -0.5], [np.inf, 1.5]]], np.float32)
    im = graph.create_instruction_model()
    expected = instruction_model_inference(im, x.reshape(-1, 2))[-1]
    np.testing.assert_array_equal(predict([x]), expected.reshape(1, 2, 2))
    for bad_id in (-1, -3, 3, np.nan, np.inf, -np.inf, 2**32):
        x[0, 1, 1] = bad_id
        with pytest.raises(tf.errors.InvalidArgumentError, match="EMBEDDING id"):
            predict([x])


def test_single_id_uses_core_bucket_order(backend):
    inp = backend.InputBuffer(1)
    # The core consumes the iterator once. The encoder must use that same list.
    op = backend.SingleIdEmbeddings(iter([7, 2]), np.int64(1))
    graph = backend.ModelGraph(inp, op(inp))
    op.layer.set_weights([np.array([[10], [20], [30]], np.float32)])
    x = np.array([[2], [7], [0], [np.nan]], np.float32)
    expected = [[20], [10], [30], [30]]
    np.testing.assert_array_equal(graph.predict_on_batch(x), expected)
    np.testing.assert_array_equal(instruction_model_inference(graph.create_instruction_model(), x)[-1], expected)


def test_multi_id_with_no_remaining_features(backend):
    inp = backend.InputBuffer((2, 2))
    op = backend.MultiIdEmbeddings([1, 0], [[7, 2], [1]], [2, 1])
    graph = backend.ModelGraph(inp, op(inp))
    x = np.array([[[1, 7], [0, 2]], [[1, np.inf], [np.nan, 7]]], np.float32)
    expected = instruction_model_inference(graph.create_instruction_model(), x.reshape(-1, 2))[-1]
    np.testing.assert_array_equal(graph.predict_on_batch(x), expected.reshape(2, 2, 3))


def test_layernorm_centers_before_scaling(backend):
    inp = backend.InputBuffer(3)
    graph = backend.ModelGraph(inp, backend.LayerNorm()(inp))
    x = np.array([[1e6, 1e6 + 1, 1e6 + 2]], np.float32)
    expected = instruction_model_inference(graph.create_instruction_model(), x)[-1]
    np.testing.assert_allclose(graph.predict_on_batch(x), expected, atol=1e-6)
