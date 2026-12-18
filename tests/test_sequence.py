import copy
import json
from dataclasses import replace

import numpy as np
import pytest

from instmodel import sequence
from instmodel.instruction_model import concatenate_instruction_models, instruction_model_inference

FEATURES = sequence.SegmentFeatures(members=range(10), openers=[11], rows=6)
CONFIGS = {
    "plain": dict(vocab_size=14, width=8, heads=2),
    "custom": dict(vocab_size=3, width=8, heads=2, layers=1, tied=False, output_size=5),
    "features": dict(vocab_size=14, width=8, heads=2, features=FEATURES),
    "grouped": dict(vocab_size=14, width=12, heads=4, kv_heads=2, ff_width=10, features=FEATURES),
    "untied": dict(vocab_size=14, width=8, heads=4, kv_heads=1, tied=False, layers=1),
    "looped": dict(vocab_size=14, width=8, heads=2, layers=1, loops=3, inject=True, pass_embed=True,
                   pass_norms=True, lora=2, features=FEATURES),
    "stacked_loops": dict(vocab_size=14, width=8, heads=2, layers=2, loops=2, pass_embed=True),
}


def randomized(config, seed=0):
    """Parameters with every array random, so zero-initialized pieces are exercised too."""
    rng = np.random.default_rng(seed)
    return {name: (value + rng.normal(0, 0.3, value.shape)).astype(np.float32)
            for name, value in sequence.init_parameters(config, seed).items()}


def forward(config, p, tokens):
    """Independent whole-sequence forward for one token row, written from the model definition."""
    c, d, time = config, config.width, len(tokens)

    def norm(x, values):
        x = x - x.mean(-1, keepdims=True)
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + c.epsilon) * values[0] + values[1]

    def gelu(x):
        from scipy.special import erf
        return x * 0.5 * (1 + erf(x / np.sqrt(2)))

    source = p["embedding"][tokens]
    if c.features is not None:
        ordinal, index = sequence.segment_features(tokens, c.features)
        source = source + p["ordinal"][ordinal] + p["index"][index]
    x, head, group = source, c.head_dim, c.heads // c.kv_heads
    blocked = np.triu(np.ones((time, time), dtype=bool), 1)
    for step in range(c.loops):
        if step and c.inject:
            x = x + source
        if c.pass_embed:
            x = x + p["passes"][step]
        row = step if c.pass_norms else 0
        for layer in range(c.layers):
            b = {name.split(".")[-1]: value for name, value in p.items() if name.startswith(f"blocks.{layer}.")}
            hidden = norm(x, b["norm1"][row])
            qkv = hidden @ b["qkv"] + b["qkv_bias"]
            if c.lora:
                qkv = qkv + hidden @ b["lora_a"][step] @ b["lora_b"][step]
            q = qkv[:, :d].reshape(time, c.heads, head)
            k = qkv[:, d:d + c.kv_heads * head].reshape(time, c.kv_heads, head)
            v = qkv[:, d + c.kv_heads * head:].reshape(time, c.kv_heads, head)
            mixed = np.zeros((time, c.heads, head))
            for h in range(c.heads):
                scores = q[:, h] @ k[:, h // group].T / np.sqrt(head)
                scores[blocked] = -np.inf
                scores = np.exp(scores - scores.max(-1, keepdims=True))
                mixed[:, h] = scores / scores.sum(-1, keepdims=True) @ v[:, h // group]
            x = x + mixed.reshape(time, d) @ b["out"] + b["out_bias"]
            x = x + gelu(norm(x, b["norm2"][row]) @ b["up"] + b["up_bias"]) @ b["down"] + b["down_bias"]
    readout = p["embedding"].T if c.tied else p["readout"]
    return norm(x, p["norm"]) @ readout + p["readout_bias"]


def tokens_for(config, rows=3, time=17, seed=1):
    return np.random.default_rng(seed).integers(0, config.vocab_size, (rows, time))


@pytest.mark.parametrize("name", CONFIGS)
def test_steps_match_the_sequence_definition(name):
    config = sequence.TransformerConfig(**CONFIGS[name])
    parameters = randomized(config)
    model = json.loads(json.dumps(sequence.export_step_model(config, parameters)))
    tokens = tokens_for(config)
    stepped = sequence.SequenceSession(model, len(tokens)).run(tokens)
    for row, expected in zip(stepped, (forward(config, parameters, t) for t in tokens)):
        np.testing.assert_allclose(row, expected, atol=2e-5)
    assert len(model["sequence"]["kv_slots"]) == config.layers * config.loops
    assert sequence.parameter_count(config) == sum(v.size for v in parameters.values())


def test_shared_weights_are_stored_once():
    config = sequence.TransformerConfig(**CONFIGS["looped"])
    model = sequence.export_step_model(config, randomized(config))
    by_type = {}
    for instruction in model["instructions"]:
        by_type.setdefault(instruction["type"], []).append(instruction)
    table = by_type["EMBEDDING"][0]["weights"]
    assert model["instructions"][-1] == dict(type="DOT", input=len(model["buffer_sizes"]) - 2,
                                             output=len(model["buffer_sizes"]) - 1, weights=table)
    assert model["bias"][table] == pytest.approx(randomized(config)["readout_bias"].tolist())
    wide = [i["weights"] for i in by_type["DOT"] if model["buffer_sizes"][i["output"]] == config.qkv_size
            and model["buffer_sizes"][i["input"]] == config.width]
    assert len(wide) == config.loops and len(set(wide)) == 1  # One qkv matrix serves every pass.
    norms = [i["gain"] for i in by_type["LAYER_NORM"]]
    assert len(set(norms)) == len(norms)  # Per-pass norms stay distinct.
    assert [i["slot"] for i in by_type["CAUSAL_ATTENTION"]] == list(range(config.loops))


def test_segment_features_follow_signed_runs():
    features = sequence.SegmentFeatures(members=range(10), openers=[11], rows=4)
    text = [11, 1, 2, 11, 11, 3, 12, 4, 5, 6, 7, 8, 11, 12, 9]  # -12--3=45678-=9
    ordinal, index = sequence.segment_features(text, features)
    assert index.tolist() == [1, 2, 3, 0, 1, 2, 0, 1, 2, 3, 3, 3, 0, 0, 1]
    assert ordinal.tolist() == [1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3]
    with pytest.raises(ValueError):
        sequence.SegmentFeatures(members=[1], openers=[1])


def test_state_can_be_kept_restored_and_batched():
    config = sequence.TransformerConfig(**CONFIGS["grouped"])
    model = sequence.export_step_model(config, randomized(config))
    tokens = tokens_for(config, rows=2, time=12)
    whole = sequence.SequenceSession(model, 2).run(tokens)
    session = sequence.SequenceSession(model, 2)
    session.run(tokens[:, :5])
    kept = copy.deepcopy(session.state)
    session.run(tokens_for(config, rows=2, time=4, seed=9))  # A discarded continuation.
    session.state = kept
    np.testing.assert_array_equal(session.run(tokens[:, 5:]), whole[:, 5:])
    np.testing.assert_allclose(sequence.SequenceSession(model).run(tokens[1])[0], whole[1], atol=1e-5)


def test_validation_sequences_detect_changed_weights():
    config = sequence.TransformerConfig(**CONFIGS["features"])
    model = sequence.export_step_model(config, randomized(config), vocabulary=[f"t{i}" for i in range(14)],
                                       metadata=dict(note="kept"))
    sequence.add_validation_sequences(model, tokens_for(config, rows=2).tolist())
    assert sequence.validate_sequence_model(json.loads(json.dumps(model))) < 1e-6
    assert model["sequence"]["metadata"] == dict(note="kept") and model["format_version"] == 2
    model["parameters"][0][0] += 0.5
    with pytest.raises(AssertionError):
        sequence.validate_sequence_model(model)


def test_invalid_use_is_rejected():
    config = sequence.TransformerConfig(vocab_size=14, width=8, heads=2, max_positions=3)
    model = sequence.export_step_model(config, randomized(config))
    session = sequence.SequenceSession(model)
    session.run([1, 2, 3])
    with pytest.raises(ValueError, match="max_positions"):
        session.step([1])
    with pytest.raises(ValueError, match="EMBEDDING id"):
        sequence.SequenceSession(model).step([14])
    with pytest.raises(ValueError, match="needs sequence state"):
        instruction_model_inference(model, np.zeros((1, 1), dtype=np.float32))
    with pytest.raises(ValueError, match="cannot be concatenated"):
        concatenate_instruction_models([model, model])
    with pytest.raises(ValueError, match="vocabulary length"):
        sequence.export_step_model(config, randomized(config), vocabulary=["a"])
    with pytest.raises(ValueError, match="parameter names"):
        sequence.export_step_model(config, {})
    broken = copy.deepcopy(model)
    next(i for i in broken["instructions"] if i["type"] == "CAUSAL_ATTENTION")["slot"] = 9
    with pytest.raises(ValueError, match="slot index"):
        sequence.SequenceSession(broken)
    for bad in (dict(width=9), dict(heads=4, kv_heads=3), dict(loops=0)):
        with pytest.raises(ValueError):
            sequence.TransformerConfig(**{**CONFIGS["plain"], **bad})


def forward_windowed(config, p, x_in, continuous=False):
    """Independent reference supporting continuous inputs, custom output_size, and attention_window."""
    c, d, time = config, config.width, len(x_in)

    def norm(x, values):
        x = x - x.mean(-1, keepdims=True)
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + c.epsilon) * values[0] + values[1]

    def gelu(x):
        from scipy.special import erf
        return x * 0.5 * (1 + erf(x / np.sqrt(2)))

    if continuous:
        source = x_in.astype(np.float32) @ p["embedding"]
    else:
        source = p["embedding"][x_in]
        if c.features is not None:
            ordinal, index = sequence.segment_features(x_in, c.features)
            source = source + p["ordinal"][ordinal] + p["index"][index]
    x, head, group = source, c.head_dim, c.heads // c.kv_heads
    idx = np.arange(time)
    diff = idx[:, None] - idx[None, :]
    allowed = (diff >= 0) if c.attention_window is None else ((diff >= 0) & (diff < c.attention_window))
    for step in range(c.loops):
        if step and c.inject:
            x = x + source
        if c.pass_embed:
            x = x + p["passes"][step]
        row = step if c.pass_norms else 0
        for layer in range(c.layers):
            b = {name.split(".")[-1]: value for name, value in p.items() if name.startswith(f"blocks.{layer}.")}
            hidden = norm(x, b["norm1"][row])
            qkv = hidden @ b["qkv"] + b["qkv_bias"]
            if c.lora:
                qkv = qkv + hidden @ b["lora_a"][step] @ b["lora_b"][step]
            q = qkv[:, :d].reshape(time, c.heads, head)
            k = qkv[:, d : d + c.kv_heads * head].reshape(time, c.kv_heads, head)
            v = qkv[:, d + c.kv_heads * head :].reshape(time, c.kv_heads, head)
            mixed = np.zeros((time, c.heads, head), dtype=np.float32)
            for h in range(c.heads):
                scores = q[:, h] @ k[:, h // group].T / np.sqrt(head)
                scores = np.where(allowed, scores, -np.inf)
                scores = np.exp(scores - scores.max(-1, keepdims=True))
                mixed[:, h] = scores / scores.sum(-1, keepdims=True) @ v[:, h // group]
            x = x + mixed.reshape(time, d) @ b["out"] + b["out_bias"]
            x = x + gelu(norm(x, b["norm2"][row]) @ b["up"] + b["up_bias"]) @ b["down"] + b["down_bias"]
    readout = p["embedding"].T if c.tied else p["readout"]
    return norm(x, p["norm"]) @ readout + p["readout_bias"]


def test_continuous_input_and_arbitrary_readout_sequence_model(tmp_path):
    from instmodel import load_bundle, save_bundle

    rng = np.random.default_rng(31)
    # 1. Continuous input + arbitrary readout (untied): 11 continuous features -> 5 outputs.
    cfg = sequence.TransformerConfig(
        vocab_size=11, width=8, heads=2, kv_heads=1, layers=2, tied=False, output_size=5, max_positions=24
    )
    params = randomized(cfg, seed=3)
    names = ["p0", "p1", "p2", "p3", "val"]
    model = json.loads(
        json.dumps(
            sequence.export_step_model(cfg, params, continuous_input=True, output_names=names, metadata={"task": "ppo"})
        )
    )
    assert model["feature_size"] == 11 and "features" not in model
    assert model["buffer_sizes"][0] == 11 and model["buffer_sizes"][-1] == 5
    assert model["instructions"][0]["type"] == "DOT"
    assert model["sequence"]["input_size"] == 11
    assert model["sequence"]["output_names"] == names
    assert "vocabulary" not in model["sequence"]

    feats = rng.standard_normal((2, 10, 11)).astype(np.float32)
    stepped = sequence.SequenceSession(model, sequences=2).run_features(feats)
    assert stepped.shape == (2, 10, 5)
    for row, x_seq in zip(stepped, feats):
        np.testing.assert_allclose(row, forward_windowed(cfg, params, x_seq, continuous=True), atol=2e-5)

    # Validation feature sequences roundtrip and detect weight tampering.
    sequence.add_validation_feature_sequences(model, feats.tolist())
    assert sequence.validate_sequence_model(json.loads(json.dumps(model))) < 1e-6
    tampered = copy.deepcopy(model)
    tampered["weights"][-1][0][0] += 0.5
    with pytest.raises(AssertionError, match="validation feature outputs"):
        sequence.validate_sequence_model(tampered)

    # Bundle containing a continuous sequence model roundtrips cleanly.
    bundle_path = tmp_path / "seq_bundle.json"
    save_bundle(bundle_path, {"policy": model})
    assert load_bundle(bundle_path)["models"]["policy"]["sequence"]["input_size"] == 11

    # 2. Continuous input with tied=True reproduces discrete token lookup on one-hot inputs.
    cfg_tied = sequence.TransformerConfig(vocab_size=7, width=8, heads=2, layers=1, tied=True, max_positions=16)
    p_tied = randomized(cfg_tied, seed=4)
    m_disc = sequence.export_step_model(cfg_tied, p_tied)
    m_cont = sequence.export_step_model(cfg_tied, p_tied, continuous_input=True)
    toks = rng.integers(0, 7, size=(2, 9))
    one_hot = np.eye(7, dtype=np.float32)[toks]
    np.testing.assert_allclose(
        sequence.SequenceSession(m_cont, 2).run_features(one_hot),
        sequence.SequenceSession(m_disc, 2).run(toks),
        atol=2e-5,
    )

    # 3. Discrete input + arbitrary readout (untied).
    cfg_disc_out = sequence.TransformerConfig(vocab_size=10, width=8, heads=2, layers=1, tied=False, output_size=3)
    p_do = randomized(cfg_disc_out, seed=5)
    m_do = sequence.export_step_model(cfg_disc_out, p_do, output_names=["a", "b", "c"])
    assert len(m_do["sequence"]["vocabulary"]) == 10
    assert m_do["sequence"]["output_names"] == ["a", "b", "c"]
    toks_do = rng.integers(0, 10, size=(2, 8))
    out_do = sequence.SequenceSession(m_do, 2).run(toks_do)
    assert out_do.shape == (2, 8, 3)
    for row, x_seq in zip(out_do, toks_do):
        np.testing.assert_allclose(row, forward_windowed(cfg_disc_out, p_do, x_seq, continuous=False), atol=2e-5)

    # Error checks.
    with pytest.raises(ValueError, match="step_features"):
        sequence.SequenceSession(model).step([0])
    with pytest.raises(ValueError, match="step / run"):
        sequence.SequenceSession(m_disc).step_features(np.zeros((1, 7), dtype=np.float32))
    with pytest.raises(ValueError, match="tied=False"):
        sequence.TransformerConfig(vocab_size=8, width=8, heads=2, tied=True, output_size=4)
    with pytest.raises(ValueError, match="output_names length"):
        sequence.export_step_model(cfg, params, continuous_input=True, output_names=["only_one"])
    with pytest.raises(ValueError, match="vocabulary"):
        sequence.export_step_model(cfg, params, continuous_input=True, vocabulary=["a"] * 11)
    with pytest.raises(ValueError, match="segment features"):
        cfg_sf = sequence.TransformerConfig(**CONFIGS["features"])
        sequence.export_step_model(cfg_sf, randomized(cfg_sf), continuous_input=True)


def test_sliding_window_and_rolling_kv_cache():
    rng = np.random.default_rng(41)
    # Non-rolling windowed model matches windowed reference and ignores tokens outside window.
    cfg_long = sequence.TransformerConfig(
        vocab_size=9, width=8, heads=2, kv_heads=1, layers=2, max_positions=32, attention_window=4
    )
    params = randomized(cfg_long, seed=6)
    m_long = sequence.export_step_model(cfg_long, params)
    attn_instrs = [i for i in m_long["instructions"] if i["type"] == "CAUSAL_ATTENTION"]
    assert all(i["window"] == 4 for i in attn_instrs)
    assert "rolling" not in m_long["sequence"]

    toks = rng.integers(0, 9, size=(2, 22))
    out_long = sequence.SequenceSession(m_long, 2).run(toks)
    for row, x_seq in zip(out_long, toks):
        np.testing.assert_allclose(row, forward_windowed(cfg_long, params, x_seq), atol=2e-5)

    # Rolling KV cache with smaller max_positions=6 streams past max_positions and matches long model!
    cfg_roll = sequence.TransformerConfig(
        vocab_size=9, width=8, heads=2, kv_heads=1, layers=2, max_positions=6, attention_window=4
    )
    m_roll = json.loads(json.dumps(sequence.export_step_model(cfg_roll, params, rolling=True)))
    assert m_roll["sequence"]["rolling"] is True
    out_roll = sequence.SequenceSession(m_roll, 2).run(toks)
    np.testing.assert_allclose(out_roll, out_long, atol=1e-6)

    # Rolling KV cache with continuous input and no explicit window uses capacity as effective window.
    cfg_c_long = sequence.TransformerConfig(
        vocab_size=5, width=8, heads=2, layers=1, tied=False, output_size=3, max_positions=30, attention_window=5
    )
    cfg_c_roll = sequence.TransformerConfig(
        vocab_size=5, width=8, heads=2, layers=1, tied=False, output_size=3, max_positions=5
    )
    p_c = randomized(cfg_c_roll, seed=7)
    feats = rng.standard_normal((2, 18, 5)).astype(np.float32)
    out_c_long = sequence.SequenceSession(
        sequence.export_step_model(cfg_c_long, p_c, continuous_input=True), 2
    ).run_features(feats)
    out_c_roll = sequence.SequenceSession(
        sequence.export_step_model(cfg_c_roll, p_c, continuous_input=True, rolling=True), 2
    ).run_features(feats)
    np.testing.assert_allclose(out_c_roll, out_c_long, atol=1e-6)

    # Window=1 attends only to self (changing earlier tokens leaves last step invariant).
    cfg_w1 = sequence.TransformerConfig(vocab_size=7, width=8, heads=2, layers=1, max_positions=12, attention_window=1)
    m_w1 = sequence.export_step_model(cfg_w1, randomized(cfg_w1, seed=8))
    t1 = np.array([[1, 2, 3, 4, 5]])
    t2 = np.array([[6, 0, 1, 2, 5]])
    np.testing.assert_allclose(
        sequence.SequenceSession(m_w1).run(t1)[0, -1],
        sequence.SequenceSession(m_w1).run(t2)[0, -1],
        atol=1e-6,
    )

    for bad_w in (0, -2, True, 200):
        with pytest.raises(ValueError, match="attention_window"):
            sequence.TransformerConfig(vocab_size=8, width=8, heads=2, max_positions=16, attention_window=bad_w)


def check_rolling_features(model, features, outputs):
    """Replay each member's JSON with a cache just large enough for its window."""
    config = replace(model.config, max_positions=model.config.attention_window)
    for member in range(model.members):
        exported = sequence.export_step_model(config, model.member_parameters(member), continuous_input=True, rolling=True)
        session = sequence.SequenceSession(json.loads(json.dumps(exported)), sequences=features.shape[1])
        first = session.step_features(features[member, :, 0])
        rest = session.run_features(features[member, :, 1:])
        np.testing.assert_allclose(np.concatenate((first[:, None], rest), axis=1), outputs[member], atol=2e-5)


def check_rolling_generation(backend, logits_of, **options):
    """Compare greedy decoding through multiple cache wraps to full-prefix training forwards."""
    config = sequence.TransformerConfig(**CONFIGS["looped"], attention_window=3, kv_heads=1)
    model = backend.Transformer(config, **options).load_parameters(randomized(config))
    exported = sequence.export_step_model(replace(config, max_positions=4), model.member_parameters(), rolling=True)
    session = sequence.SequenceSession(json.loads(json.dumps(exported)), sequences=2)
    tokens = np.array([[11, 1, 2], [12, 4, 11]])
    stepped = session.run(tokens)[:, -1]
    for _ in range(10):
        expected = logits_of(model, tokens[None])[0, :, -1]
        np.testing.assert_allclose(stepped, expected, atol=2e-5)
        next_ids = stepped.argmax(-1)
        np.testing.assert_array_equal(next_ids, expected.argmax(-1))
        tokens = np.column_stack((tokens, next_ids))
        stepped = session.step(next_ids)


@pytest.mark.parametrize("dense", [False, True])
def test_validation_rejects_broadcasting_and_nonfinite_outputs(dense):
    cfg = sequence.TransformerConfig(1, 4, 1, layers=1, tied=False, output_size=1)
    model = sequence.export_step_model(cfg, randomized(cfg), continuous_input=dense)
    if dense:
        sequence.add_validation_feature_sequences(model, [[[1.0], [1.0]]])
        case, key = model["validation_feature_sequences"][0], "outputs"
    else:
        sequence.add_validation_sequences(model, [[0, 0]])
        case, key = model["validation_sequences"][0], "logits"
    expected = case[key]
    assert sequence.validate_sequence_model(model) == 0
    for malformed in (expected[:1], [[np.nan], [1.0]]):
        case[key] = malformed
        with pytest.raises(AssertionError, match="validation"):
            sequence.validate_sequence_model(model)
    case[key] = expected
    model["bias"][-1][0] = np.nan
    with pytest.raises(AssertionError, match="non-finite"):
        sequence.validate_sequence_model(model)
    with pytest.raises(ValueError, match="non-finite"):
        if dense:
            sequence.add_validation_feature_sequences(model, [[[1.0]]])
        else:
            sequence.add_validation_sequences(model, [[0]])


def test_validation_argmax_only_for_token_predictions():
    for output_size in (None, 2):
        cfg = sequence.TransformerConfig(2, 4, 1, layers=1, tied=False, output_size=output_size)
        params = sequence.init_parameters(cfg)
        params["readout"].fill(0)
        model = sequence.export_step_model(cfg, params)
        sequence.add_validation_sequences(model, [[1]])
        model["validation_sequences"][0]["logits"][0][1] = 1e-6
        if output_size is None:
            with pytest.raises(AssertionError, match="validation logits"):
                sequence.validate_sequence_model(model)
        else:
            assert sequence.validate_sequence_model(model) == pytest.approx(1e-6)


def test_validation_inputs_must_round_trip():
    cfg = sequence.TransformerConfig(2, 4, 1)
    params = sequence.init_parameters(cfg)
    tokens = sequence.export_step_model(cfg, params)
    features = sequence.export_step_model(cfg, params, continuous_input=True)
    for bad in ([], [0.7]):
        with pytest.raises(ValueError, match="validation"):
            sequence.add_validation_sequences(tokens, [bad])
    for bad in (np.empty((0, 2)), [[0, np.inf]]):
        with pytest.raises(ValueError, match="validation"):
            sequence.add_validation_feature_sequences(features, [bad])


def test_overflow_preserves_state_and_wrong_batch_is_rejected():
    cfg = sequence.TransformerConfig(**CONFIGS["features"], max_positions=2)
    model = sequence.export_step_model(cfg, randomized(cfg))
    session = sequence.SequenceSession(model)
    session.step([1])
    with pytest.raises(ValueError, match="tokens shape"):
        session.run([[2], [3]])
    with pytest.raises(ValueError, match="max_positions"):
        session.run([2, 3])
    assert session.state["position"] == 1
    session.step([2])
    with pytest.raises(ValueError, match="max_positions"):
        session.step([3])
    assert session.state["scanners"][0]["index"].tolist() == [2]
    assert session.run([]).shape == (1, 0, cfg.readout_size)


def test_export_rejects_invalid_sequence_metadata():
    cfg = sequence.TransformerConfig(2, 4, 1)
    params = sequence.init_parameters(cfg)
    for bad in (dict(rolling="false"), dict(continuous_input=1), dict(output_names=["a", 2]), dict(output_names="ab")):
        with pytest.raises(ValueError, match=next(iter(bad))):
            sequence.export_step_model(cfg, params, **bad)
    for bad in (dict(max_positions=True), dict(max_positions=2.5), dict(heads=0), dict(kv_heads=-1),
                dict(vocab_size=True), dict(output_size=False, tied=False), dict(output_size=0, tied=False),
                dict(features=sequence.SegmentFeatures([-1]))):
        with pytest.raises(ValueError):
            replace(cfg, **bad)
