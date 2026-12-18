"""NumPy reference for sequence models: token-by-token steps with explicit state.

This is the ground truth the training backends and the Rust runtime are
checked against. It runs the exported instruction list once per token on
float32 arrays, for several sequences at a time.
"""

import numpy as np

from ..instruction_model import instruction_model_inference, model_arrays


def new_state(model, sequences=1):
    """Empty state for ``sequences`` parallel sequences: attention caches, scanners and position."""
    info = model["sequence"]
    capacity = info["max_positions"]

    def cache(slot):
        return np.zeros((sequences, capacity, slot["kv_heads"], slot["head_dim"]), dtype=np.float32)

    def scanner():
        return dict(prev_member=np.zeros(sequences, dtype=bool), prev_run=np.zeros(sequences, dtype=bool),
                    index=np.zeros(sequences, dtype=np.int64), ordinal=np.zeros(sequences, dtype=np.int64))

    return dict(position=0, kv=[dict(keys=cache(slot), values=cache(slot)) for slot in info["kv_slots"]],
                scanners=[scanner() for _ in range(info["scanners"])])


class SequenceSession:
    """Steps a format-v2 sequence model; ``state`` may be copied, kept and restored by the caller."""

    def __init__(self, model, sequences=1):
        if model.get("format_version") != 2 or "sequence" not in model:
            raise ValueError("not a format-v2 sequence model")
        self.model, self.sequences = model, sequences
        self._input_size = model["sequence"].get("input_size")
        self._arrays = model_arrays(model)
        self.state = new_state(model, sequences)

    def _check_capacity(self, length):
        # Reject the entire request before any scanner or cache is advanced.
        info = self.model["sequence"]
        if not info.get("rolling", False) and self.state["position"] + length > info["max_positions"]:
            raise ValueError("sequence exceeds the model's max_positions")

    def _step(self, inputs):
        out = instruction_model_inference(self.model, [inputs], self.state, self._arrays)[-1]
        self.state["position"] += 1
        return out

    def _run(self, inputs):
        self._check_capacity(inputs.shape[1])
        if inputs.shape[1] == 0:
            return np.empty((self.sequences, 0, self.model["buffer_sizes"][-1]), dtype=np.float32)
        return np.stack([self._step(inputs[:, t]) for t in range(inputs.shape[1])], 1)

    def step(self, tokens):
        """Feeds one token id per sequence and returns outputs ``[sequences, readout]``."""
        if self._input_size is not None:
            raise ValueError("continuous-input sequence model requires step_features / run_features")
        tokens = np.asarray(tokens, dtype=np.float32).reshape(self.sequences, 1)
        self._check_capacity(1)
        return self._step(tokens)

    def run(self, tokens):
        """Outputs ``[sequences, time, readout]`` for token arrays ``[sequences, time]``."""
        if self._input_size is not None:
            raise ValueError("continuous-input sequence model requires step_features / run_features")
        tokens = np.asarray(tokens)
        if tokens.ndim == 1 and self.sequences == 1:
            tokens = tokens[None]
        if tokens.ndim != 2 or tokens.shape[0] != self.sequences:
            raise ValueError(f"expected tokens shape ({self.sequences}, time), got {tokens.shape}")
        return self._run(tokens[..., None])

    def step_features(self, features):
        """Feeds one continuous feature vector per sequence and returns outputs ``[sequences, readout]``."""
        if self._input_size is None:
            raise ValueError("token-input sequence model requires step / run, not step_features")
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim == 1 and self.sequences == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2 or arr.shape != (self.sequences, self._input_size):
            raise ValueError(f"expected features shape ({self.sequences}, {self._input_size}), got {arr.shape}")
        self._check_capacity(1)
        return self._step(arr)

    def run_features(self, features):
        """Outputs ``[sequences, time, readout]`` for feature arrays ``[sequences, time, input_size]``."""
        if self._input_size is None:
            raise ValueError("token-input sequence model requires step / run, not run_features")
        arr = np.asarray(features, dtype=np.float32)
        if arr.ndim == 2 and self.sequences == 1:
            arr = arr[None]
        if arr.ndim != 3 or arr.shape[0] != self.sequences or arr.shape[2] != self._input_size:
            raise ValueError(
                f"expected features shape ({self.sequences}, time, {self._input_size}), got {arr.shape}"
            )
        return self._run(arr)


def add_validation_sequences(model, sequences):
    """Stores token sequences with the reference logits, for runtimes to replay on load."""
    cases = []
    for tokens in sequences:
        tokens = np.asarray(tokens)
        if (tokens.ndim != 1 or not tokens.size or tokens.dtype.kind not in "iuf"
                or not np.isfinite(tokens).all() or not np.array_equal(tokens, np.rint(tokens))):
            raise ValueError("validation sequences require a nonempty vector of integer token ids")
        logits = SequenceSession(model).run(tokens)[0]
        if not np.isfinite(logits).all():
            raise ValueError("cannot store non-finite validation logits")
        cases.append(dict(tokens=[int(t) for t in tokens], logits=logits.tolist()))
    model["validation_sequences"] = cases
    return model


def add_validation_feature_sequences(model, sequences):
    """Stores continuous feature sequences with reference outputs, for runtimes to replay on load."""
    cases = []
    for seq in sequences:
        features = np.asarray(seq, dtype=np.float32)
        if features.ndim != 2 or not features.size or not np.isfinite(features).all():
            raise ValueError("validation feature sequences require a nonempty matrix of finite features")
        outputs = SequenceSession(model).run_features(features)[0]
        if not np.isfinite(outputs).all():
            raise ValueError("cannot store non-finite validation feature outputs")
        cases.append(dict(features=features.tolist(), outputs=outputs.tolist()))
    model["validation_feature_sequences"] = cases
    return model


def validate_sequence_model(model, atol=1e-4):
    """Replays validation sequences; returns the largest output error or raises on a mismatch."""
    if not np.isfinite(atol) or atol < 0:
        raise ValueError("atol must be finite and nonnegative")

    def error(actual, expected, label, check_argmax=False):
        expected = np.asarray(expected, dtype=np.float32)
        if not actual.size or actual.shape != expected.shape:
            raise AssertionError(f"validation {label} shape {expected.shape} differs from {actual.shape}")
        if not np.isfinite(actual).all() or not np.isfinite(expected).all():
            raise AssertionError(f"non-finite validation {label}")
        diff = float(np.abs(actual - expected).max())
        if diff > atol or (check_argmax and (actual.argmax(-1) != expected.argmax(-1)).any()):
            raise AssertionError(f"sequence model differs from its validation {label} (max error {diff})")
        return diff

    worst = 0.0
    # Only vocabulary logits determine the next generated token.
    predict_tokens = model["sequence"].get("config", {}).get("output_size") is None
    for case in model.get("validation_sequences", []):
        actual = SequenceSession(model).run(case["tokens"])[0]
        worst = max(worst, error(actual, case["logits"], "logits", predict_tokens))
    for case in model.get("validation_feature_sequences", []):
        actual = SequenceSession(model).run_features(case["features"])[0]
        worst = max(worst, error(actual, case["outputs"], "feature outputs"))
    return worst
