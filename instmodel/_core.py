"""Backend-agnostic graph ops and instruction emission shared by instmodel.tf and instmodel.torch.

Each backend subclasses these ops and supplies `_build(inputs)` (create the output DataBuffer),
`_linear_params()` (weight as (out, in), bias or None), `_to_numpy(t)` and, for normalization,
`_bn_stats()` -> (gamma, beta, moving_mean, moving_variance).
"""

import operator
from abc import ABC, abstractmethod

import numpy as np
from scipy.stats import kendalltau

from .instruction_model import instruction_model_inference, parse_feature_size

NO_BATCH_NORM = 0
INPLACE = 1
NOT_INPLACE = 2

_ACTIVATION_CODES = {"r": "relu", "s": "sigmoid", "t": "tanh", "g": "gelu", "p": "softplus", "l": None}


def as_list(inputs):
    return inputs if isinstance(inputs, list) else [inputs]


def _integer(value, label, minimum=0):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{label} must be an integer.")
    try:
        value = operator.index(value)
    except TypeError:
        raise ValueError(f"{label} must be an integer.") from None
    if value < minimum:
        raise ValueError(f"{label} must be {'positive' if minimum else 'non-negative'}.")
    return value


def as_shape(shape_or_os):
    return (shape_or_os,) if isinstance(shape_or_os, (int, np.integer)) else shape_or_os


def _new_buffer(ms, size):
    ms["buffer_sizes"].append(_integer(size, "Buffer size", 1))
    return len(ms["buffer_sizes"]) - 1


def _target(ms, src, in_place, weights_visited=None):
    can_inplace = True if weights_visited is None else weights_visited.get("_can_inplace", True)
    if in_place and can_inplace:
        return src
    out = _new_buffer(ms, ms["buffer_sizes"][src])
    ms["instructions"].append({"type": "COPY", "input": src, "output": out, "internal_index": 0})
    return out


def _const(value):
    """Return (is_scalar, scalar, vector) for a constant given as a scalar or a vector."""
    arr = np.asarray(value, dtype=np.float32)
    if arr.ndim == 0 or (arr.ndim == 1 and arr.size == 1):
        return True, float(arr.flat[0]), None
    if arr.ndim != 1:
        raise ValueError(f"Constant must be a scalar or 1D vector, got shape {arr.shape}.")
    # Backends can capture the value at construction, before the graph is exported.
    return False, None, arr.copy()


def _const_param(ms, is_scalar, scalar, vector, size):
    if not is_scalar and len(vector) != size:
        raise ValueError(f"Constant vector length {len(vector)} does not match buffer size {size}.")
    ms["parameters"].append([scalar] * size if is_scalar else vector.tolist())
    return len(ms["parameters"]) - 1


def _register_linear(op, weights_visited, ms):
    wv = weights_visited["weights"]
    if id(op) not in wv:
        wv[id(op)] = len(ms["weights"])
        weight, bias = op._linear_params()
        ms["weights"].append(weight.tolist())
        ms["bias"].append([0.0] * len(weight) if bias is None else bias.tolist())
    return wv[id(op)]


def _emit_map(op, weights_visited, ms, weight_matrix, ids, src, out, in_index, out_index, size):
    wm = op._to_numpy(weight_matrix).astype(np.float32)
    weights_visited["maps"][id(op)] = len(ms["maps"])
    ms["maps"].append({int(real_id): wm[bucket].tolist() for bucket, real_id in enumerate(ids)})
    ms["instructions"].append(
        {
            "type": "MAP_TRANSFORM",
            "input": src,
            "output": out,
            "internal_input_index": in_index,
            "internal_output_index": out_index,
            "map": len(ms["maps"]) - 1,
            "size": size,
            "default": wm[-1].tolist(),  # last bucket = unknown ids
        }
    )


def bucket_ids(train_ids, default_id):
    """Map each training id to its one-hot bucket; the extra last bucket is for unknown ids."""
    buckets = {}
    for _id in train_ids:
        i = int(_id)
        if i in buckets:
            raise ValueError(f"Duplicate ID found in train_ids: {_id}")
        buckets[i] = len(buckets)
    if default_id in buckets:
        raise ValueError(f"default_id ({default_id}) must not be in train_ids")
    return buckets


class DataBuffer:
    _copy_masked = None  # each backend sets its CopyMaskedComputation

    def __init__(self, op=None, inputs=None):
        self.op = op
        self.inputs = list(inputs) if inputs is not None else []

    def __getitem__(self, key):
        if isinstance(key, (int, np.integer)):
            indexes = [key]
        elif isinstance(key, slice):
            indexes = list(range(self.os))[key]
        elif isinstance(key, (list, tuple, np.ndarray)):
            indexes = list(key)
        else:
            raise TypeError("Unsupported index type for DataBuffer: " + str(type(key)))
        # Python negative subscripts are relative to this buffer's feature axis.
        indexes = [int(i) + self.os if isinstance(i, (int, np.integer)) and i < 0 else i for i in indexes]
        return self._copy_masked(indexes)([self])


class InputBuffer(DataBuffer):
    def __repr__(self):
        return f"InputBuffer(shape={self.shape})"

    def __call__(self, *args, **kwargs):
        return self


class ComputationOp(ABC):
    @abstractmethod
    def __call__(self, inputs):
        raise NotImplementedError("Subclasses must implement __call__.")

    @abstractmethod
    def compile_instructions(self, input_indices, weights_visited, model_structure) -> int:
        raise NotImplementedError("Subclasses must implement compile_instructions.")


class _Op(ComputationOp):
    def __call__(self, inputs):
        inputs = as_list(inputs)
        self._check(inputs)
        return self._build(inputs)

    def _check(self, inputs):
        pass

    def _out_size(self, inputs):
        return inputs[0].os


def _expect_one(items, message):
    if len(items) != 1:
        raise ValueError(message)


class ActivationComputation(_Op):
    def __init__(self, activation, in_place=False, name=None):
        super().__init__()
        self.in_place = in_place
        self.activation = activation.upper()
        self.name = name

    def _check(self, inputs):
        _expect_one(inputs, "ActivationComputation expects exactly one input.")

    def compile_instructions(self, input_indices, weights_visited, model_structure):
        _expect_one(input_indices, "ActivationComputation expects exactly one input.")
        target = _target(model_structure, input_indices[0], self.in_place, weights_visited)
        model_structure["instructions"].append(
            {"type": "ACTIVATION", "input": target, "activation": self.activation}
        )
        return target


class ReduceSum(_Op):
    def __init__(self, name=None):
        super().__init__()
        self.name = name

    def _check(self, inputs):
        _expect_one(inputs, "ReduceSum expects exactly one input.")

    def _out_size(self, inputs):
        return 1

    def compile_instructions(self, input_indices, weights_visited, model_structure):
        _expect_one(input_indices, "ReduceSum expects exactly one input.")
        out = _new_buffer(model_structure, 1)
        model_structure["instructions"].append(
            {"type": "REDUCE_SUM", "input": input_indices[0], "output": out}
        )
        return out


class Dense(_Op):
    def __init__(self, output_size, activation=None, use_bias=True, name=None):
        super().__init__()
        self.input_size = None
        self.output_size = _integer(output_size, "Dense output_size", 1)
        self.activation = activation
        self.use_bias = use_bias
        self.name = name

    def _check(self, inputs):
        _expect_one(inputs, "Dense expects exactly one input in the list.")
        if self.input_size is None:
            self.input_size = inputs[0].os
        elif inputs[0].os != self.input_size:
            raise ValueError(f"Dense expected input size {self.input_size}, got {inputs[0].os}.")

    def _out_size(self, inputs):
        return self.output_size

    def compile_instructions(self, input_indices, weights_visited, model_structure):
        _expect_one(input_indices, "Dense.compile_instructions expects one input index.")
        weights = _register_linear(self, weights_visited, model_structure)
        out = _new_buffer(model_structure, self.output_size)
        instr = {"type": "DOT", "input": input_indices[0], "output": out, "weights": weights}
        if self.activation is not None:
            instr["activation"] = self.activation.upper()
        model_structure["instructions"].append(instr)
        return out


class CopyMaskedComputation(_Op):
    def __init__(self, indexes, name=None):
        super().__init__()
        self.indexes = [_integer(i, "CopyMaskedComputation index") for i in indexes]
        self.name = name

    def _check(self, inputs):
        _expect_one(inputs, "CopyMaskedComputation expects exactly one input.")
        if any(i >= inputs[0].os for i in self.indexes):
            raise ValueError(f"CopyMaskedComputation index out of range [0, {inputs[0].os}).")

    def _out_size(self, inputs):
        return len(self.indexes)

    def compile_instructions(self, input_indices, weights_visited, model_structure):
        out = _new_buffer(model_structure, len(self.indexes))
        model_structure["instructions"].append(
            {"type": "COPY_MASKED", "input": input_indices[0], "output": out, "indexes": self.indexes.copy()}
        )
        return out


class Concatenate(_Op):
    def __init__(self, axis=-1, name=None):
        super().__init__()
        self.axis = axis
        self.name = name

    def _out_size(self, inputs):
        return sum(inp.os for inp in inputs)

    def compile_instructions(self, input_indices, weights_visited, model_structure):
        sizes = [model_structure["buffer_sizes"][i] for i in input_indices]
        out = _new_buffer(model_structure, sum(sizes))
        offset = 0
        for idx, size in zip(input_indices, sizes):
            model_structure["instructions"].append(
                {"type": "COPY", "input": idx, "output": out, "internal_index": offset}
            )
            offset += size
        return out


class MultiIdEmbeddings(_Op):
    """Replaces the id columns `feature_indexes` with learned embeddings appended after the other columns."""

    def __init__(self, feature_indexes, training_ids, output_dims, name=None):
        super().__init__()
        if not len(feature_indexes) == len(training_ids) == len(output_dims):
            raise ValueError("MultiIdEmbeddings feature_indexes, training_ids and output_dims must have equal length.")
        self.feature_indexes = [_integer(i, "MultiIdEmbeddings feature index") for i in feature_indexes]
        if len(set(self.feature_indexes)) != len(self.feature_indexes):
            raise ValueError("MultiIdEmbeddings feature indexes must be unique.")
        self.training_ids = [list(ids) for ids in training_ids]
        self.output_dims = [_integer(d, "MultiIdEmbeddings output dimension", 1) for d in output_dims]
        self.name = name

    def _check(self, inputs):
        _expect_one(inputs, "MultiIdEmbeddings expects exactly one input buffer.")
        if any(i >= inputs[0].os for i in self.feature_indexes):
            raise ValueError(f"MultiIdEmbeddings feature index out of range [0, {inputs[0].os}).")

    def _out_size(self, inputs):
        return inputs[0].os + self.layer.added_buffer_size

    def compile_instructions(self, input_indices, weights_visited, model_structure):
        _expect_one(input_indices, "MultiIdEmbeddings.compile_instructions expects one input index.")
        src = input_indices[0]
        in_size = model_structure["buffer_sizes"][src]
        out = _new_buffer(model_structure, in_size + self.layer.added_buffer_size)
        keep = [i for i in range(in_size) if i not in self.feature_indexes]
        model_structure["instructions"].append(
            {"type": "COPY_MASKED", "input": src, "output": out, "indexes": keep}
        )
        out_index = len(keep)
        for k, encoder in enumerate(self.layer.singleIdEncoders):
            _emit_map(
                self, weights_visited, model_structure, encoder.weight_matrix, self.training_ids[k],
                src, out, self.feature_indexes[k], out_index, self.output_dims[k],
            )
            out_index += self.output_dims[k]
        return out


class SingleIdEmbeddings(_Op):
    """Learned embedding of the id at column `internal_input_index`; unknown ids share one vector."""

    def __init__(self, train_ids, output_dim, internal_input_index=0, name=None):
        super().__init__()
        self.output_dim = _integer(output_dim, "SingleIdEmbeddings output_dim", 1)
        self.default_id = -1
        # Preserve duplicates for the encoder's bucket_ids validation.
        self.train_ids = list(train_ids)
        self.internal_input_index = _integer(internal_input_index, "SingleIdEmbeddings internal_input_index")
        self.name = name

    def _check(self, inputs):
        _expect_one(inputs, "SingleIdEmbeddings expects exactly one input buffer.")
        if self.internal_input_index >= inputs[0].os:
            raise ValueError(
                f"SingleIdEmbeddings internal_input_index {self.internal_input_index} out of range [0, {inputs[0].os})."
            )

    def _out_size(self, inputs):
        return self.output_dim

    def compile_instructions(self, input_indices, weights_visited, model_structure):
        _expect_one(input_indices, "SingleIdEmbeddings.compile_instructions expects one input index.")
        out = _new_buffer(model_structure, self.output_dim)
        _emit_map(
            self, weights_visited, model_structure, self.layer.weight_matrix, self.train_ids,
            input_indices[0], out, self.internal_input_index, 0, self.output_dim,
        )
        return out


class NormalizationComputation(_Op):
    def __init__(self, in_place=False, center=True, scale=True, epsilon=1e-3, name=None):
        super().__init__()
        self.in_place = in_place
        self.center = center
        self.scale = scale
        self.epsilon = epsilon
        self.input_size = None
        self.name = name

    def _check(self, inputs):
        _expect_one(inputs, "NormalizationComputation expects exactly one input.")
        if self.input_size is None:
            self.input_size = inputs[0].os
        elif inputs[0].os != self.input_size:
            raise ValueError(
                f"NormalizationComputation expected input size {self.input_size}, got {inputs[0].os}."
            )

    def compile_instructions(self, input_indices, weights_visited, model_structure):
        gamma, beta, moving_mean, moving_variance = self._bn_stats()
        std = gamma / np.sqrt(moving_variance + self.epsilon)
        target = _target(model_structure, input_indices[0], self.in_place, weights_visited)
        pw = weights_visited["parameters"]
        if id(self) not in pw:
            params = model_structure["parameters"]
            pw[id(self)] = [len(params), len(params) + 1, len(params) + 2]
            params += [(-moving_mean).tolist(), std.tolist(), beta.tolist()]
        for kind, p in zip(("ADD_ELEMENTWISE", "MUL_ELEMENTWISE", "ADD_ELEMENTWISE"), pw[id(self)]):
            model_structure["instructions"].append({"type": kind, "input": target, "parameters": p})
        return target


class LayerNorm(_Op):
    def __init__(self, epsilon=1e-5, name=None):
        super().__init__()
        if not np.isfinite(epsilon) or epsilon < 0:
            raise ValueError(f"LayerNorm epsilon must be finite and non-negative, got {epsilon}.")
        self.epsilon = float(epsilon)
        self.input_size = None
        self.name = name

    def _check(self, inputs):
        _expect_one(inputs, "LayerNorm expects exactly one input.")
        if self.input_size is None:
            self.input_size = inputs[0].os
        elif inputs[0].os != self.input_size:
            raise ValueError(f"LayerNorm expected input size {self.input_size}, got {inputs[0].os}.")

    def compile_instructions(self, input_indices, weights_visited, model_structure):
        _expect_one(input_indices, "LayerNorm.compile_instructions expects one input index.")
        pw = weights_visited["parameters"]
        if id(self) not in pw:
            gain, bias = self._ln_params()
            params = model_structure["parameters"]
            pw[id(self)] = (len(params), len(params) + 1)
            params.append(np.asarray(gain, dtype=np.float32).tolist())
            params.append(np.asarray(bias, dtype=np.float32).tolist())
        gain_idx, bias_idx = pw[id(self)]
        out = _new_buffer(model_structure, self.input_size)
        model_structure["instructions"].append(
            {
                "type": "LAYER_NORM",
                "input": input_indices[0],
                "output": out,
                "gain": gain_idx,
                "bias": bias_idx,
                "epsilon": self.epsilon,
            }
        )
        return out


class Embedding(_Op):
    def __init__(self, num_embeddings, dim, internal_input_index=0, name=None):
        super().__init__()
        self.num_embeddings = _integer(num_embeddings, "Embedding num_embeddings", 1)
        self.dim = _integer(dim, "Embedding dim", 1)
        self.internal_input_index = _integer(internal_input_index, "Embedding internal_input_index")
        self.name = name

    def _check(self, inputs):
        _expect_one(inputs, "Embedding expects exactly one input.")
        if self.internal_input_index >= inputs[0].os:
            raise ValueError(
                f"Embedding internal_input_index {self.internal_input_index} out of range [0, {inputs[0].os})."
            )

    def _out_size(self, inputs):
        return self.dim

    def compile_instructions(self, input_indices, weights_visited, model_structure):
        _expect_one(input_indices, "Embedding.compile_instructions expects one input index.")
        weights = _register_linear(self, weights_visited, model_structure)
        out = _new_buffer(model_structure, self.dim)
        instr = {"type": "EMBEDDING", "input": input_indices[0], "output": out, "weights": weights}
        if self.internal_input_index:
            instr["internal_input_index"] = self.internal_input_index
        model_structure["instructions"].append(instr)
        return out


class _ConstOp(_Op):
    """Elementwise op with one constant operand (scalar broadcast or per-element vector)."""

    _label = _instr = None

    def _check(self, inputs):
        _expect_one(inputs, f"{self._label} expects exactly one input.")
        if not self._is_scalar and len(self._vector) != inputs[0].os:
            raise ValueError(
                f"{self._label} vector length {len(self._vector)} does not match input size {inputs[0].os}."
            )

    def compile_instructions(self, input_indices, weights_visited, model_structure):
        _expect_one(input_indices, f"{self._label} expects exactly one input.")
        size = model_structure["buffer_sizes"][input_indices[0]]
        target = _target(model_structure, input_indices[0], self.in_place, weights_visited)
        pw = weights_visited["parameters"]
        cache_key = (id(self), size)
        if cache_key not in pw:
            pw[cache_key] = _const_param(
                model_structure, self._is_scalar, self._scalar_value, self._vector, size
            )
        model_structure["instructions"].append(
            {"type": self._instr, "input": target, "parameters": pw[cache_key]}
        )
        return target


class ScaleVectorized(_ConstOp):
    _label, _instr = "ScaleVectorized", "MUL_ELEMENTWISE"

    def __init__(self, scaling_vector, in_place=False, name=None):
        super().__init__()
        self._is_scalar, self._scalar_value, self.scaling_vector = _const(scaling_vector)
        self.in_place = in_place
        self.name = name

    @property
    def _vector(self):
        return self.scaling_vector


class ShiftVectorized(_ConstOp):
    _label, _instr = "ShiftVectorized", "ADD_ELEMENTWISE"

    def __init__(self, shift_vector, in_place=False, name=None):
        super().__init__()
        self._is_scalar, self._scalar_value, self.shift_vector = _const(shift_vector)
        self.in_place = in_place
        self.name = name

    @property
    def _vector(self):
        return self.shift_vector


class ClipVectorized(_Op):
    def __init__(self, clip_min=None, clip_max=None, in_place=False, name=None):
        super().__init__()
        if clip_min is None and clip_max is None:
            raise ValueError("ClipVectorized requires at least one of clip_min or clip_max.")
        self.in_place = in_place
        self.name = name
        self._has_min = clip_min is not None
        self._has_max = clip_max is not None
        none = (None, None, None)
        self._min_is_scalar, self._min_scalar, self.clip_min_vector = (
            _const(clip_min) if self._has_min else none
        )
        self._max_is_scalar, self._max_scalar, self.clip_max_vector = (
            _const(clip_max) if self._has_max else none
        )

    def _check(self, inputs):
        _expect_one(inputs, "ClipVectorized expects exactly one input.")
        size = inputs[0].os
        if self._has_min and not self._min_is_scalar and len(self.clip_min_vector) != size:
            raise ValueError(
                f"ClipVectorized clip_min length {len(self.clip_min_vector)} does not match input size {size}."
            )
        if self._has_max and not self._max_is_scalar and len(self.clip_max_vector) != size:
            raise ValueError(
                f"ClipVectorized clip_max length {len(self.clip_max_vector)} does not match input size {size}."
            )

    def compile_instructions(self, input_indices, weights_visited, model_structure):
        _expect_one(input_indices, "ClipVectorized expects exactly one input.")
        size = model_structure["buffer_sizes"][input_indices[0]]
        target = _target(model_structure, input_indices[0], self.in_place, weights_visited)
        pw = weights_visited["parameters"]
        cache_key = (id(self), size)
        if cache_key not in pw:
            cached = {}
            if self._has_min:
                cached["min"] = _const_param(
                    model_structure, self._min_is_scalar, self._min_scalar, self.clip_min_vector, size
                )
            if self._has_max:
                cached["max"] = _const_param(
                    model_structure, self._max_is_scalar, self._max_scalar, self.clip_max_vector, size
                )
            pw[cache_key] = cached
        instr = {"type": "CLIP_ELEMENTWISE", "input": target}
        for bound, p in pw[cache_key].items():
            instr[f"parameters_{bound}"] = p
        model_structure["instructions"].append(instr)
        return target


class Attention(_Op):
    """target * softmax(Dense(key)); inputs are [target, key]."""

    def __init__(self, name=None):
        super().__init__()
        self.a = None  # target (and output) size
        self.b = None  # key size
        self.name = name

    def _check(self, inputs):
        if len(inputs) != 2:
            raise ValueError("Attention expects two inputs: [target, key]")
        if self.a is None:
            self.a, self.b = inputs[0].os, inputs[1].os
        elif (inputs[0].os, inputs[1].os) != (self.a, self.b):
            raise ValueError(
                f"Attention expected input sizes ({self.a}, {self.b}), got ({inputs[0].os}, {inputs[1].os})."
            )

    def _out_size(self, inputs):
        return self.a

    def compile_instructions(self, input_indices, weights_visited, model_structure):
        weights = _register_linear(self, weights_visited, model_structure)
        out = _new_buffer(model_structure, self.a)
        model_structure["instructions"].append(
            {
                "type": "ATTENTION",
                "input": input_indices[0],
                "key": input_indices[1],
                "output": out,
                "weights": weights,
            }
        )
        return out


class _BufferReduce(_Op):
    """Elementwise reduction over equally sized input buffers."""

    _label = _verb = _instr = None

    def compile_instructions(self, input_indices, weights_visited, model_structure):
        if not input_indices:
            raise ValueError(f"{self._label} expects at least one input.")
        sizes = model_structure["buffer_sizes"]
        if any(sizes[i] != sizes[input_indices[0]] for i in input_indices):
            raise ValueError(f"All inputs must have the same size for {self._verb}.")
        out = _new_buffer(model_structure, sizes[input_indices[0]])
        model_structure["instructions"].append(
            {"type": self._instr, "input": input_indices, "output": out}
        )
        return out


class Add(_BufferReduce):
    _label, _verb, _instr = "Add", "addition", "ADD_ELEMENTWISE_BUFFERS"

    def __init__(self, name=None):
        super().__init__()
        self.name = name


class Multiply(_BufferReduce):
    _label, _verb, _instr = "Multiply", "multiplication", "MULTIPLY_ELEMENTWISE_BUFFERS"

    def __init__(self, name=None):
        super().__init__()
        self.name = name

    def _check(self, inputs):
        if len(inputs) < 2:
            raise ValueError("Multiply expects at least two inputs.")


def _check_heads(data_size, heads_size):
    if heads_size <= 0 or data_size % heads_size != 0:
        raise ValueError(
            f"Data buffer size ({data_size}) must be divisible by heads buffer size ({heads_size})."
        )


class _Heads(_Op):
    """data (size H*D) combined with heads (size H): each head value is broadcast over its D elements."""

    _label = _instr = None

    def __init__(self, name=None):
        super().__init__()
        self.name = name
        self.head_dim = None

    def _check(self, inputs):
        if len(inputs) != 2:
            raise ValueError(f"{self._label} expects exactly two inputs.")
        data_size, heads_size = inputs[0].os, inputs[1].os
        _check_heads(data_size, heads_size)
        self.head_dim = data_size // heads_size

    def compile_instructions(self, input_indices, weights_visited, model_structure):
        if len(input_indices) != 2:
            raise ValueError(f"{self._label} expects exactly two inputs.")
        data_idx, heads_idx = input_indices
        data_size = model_structure["buffer_sizes"][data_idx]
        _check_heads(data_size, model_structure["buffer_sizes"][heads_idx])
        out = _new_buffer(model_structure, data_size)
        model_structure["instructions"].append(
            {"type": self._instr, "input": [data_idx, heads_idx], "output": out}
        )
        return out


class MultiplyHeads(_Heads):
    _label, _instr = "MultiplyHeads", "MULTIPLY_BUFFER_HEADS"


class AddHeads(_Heads):
    _label, _instr = "AddHeads", "ADD_BUFFER_HEADS"


def _count_consumer_edges(output_buffer, stop_ids):
    edges = {}
    visited = {id(output_buffer)}
    stack = [output_buffer]
    while stack:
        node = stack.pop()
        if id(node) in stop_ids:
            continue
        for inp in node.inputs:
            inp_id = id(inp)
            edges[inp_id] = edges.get(inp_id, 0) + 1
            if inp_id not in visited:
                visited.add(inp_id)
                stack.append(inp)
    return edges


class ModelGraph(ComputationOp):
    _concatenate = None  # each backend sets its Concatenate op

    def __init__(self, input_buffers, output_buffer):
        super().__init__()
        self.input_buffers = list(as_list(input_buffers))
        if not self.input_buffers or not all(isinstance(buf, DataBuffer) for buf in self.input_buffers):
            raise ValueError("ModelGraph requires one or more input buffers.")
        if len({id(buf) for buf in self.input_buffers}) != len(self.input_buffers):
            raise ValueError("ModelGraph input buffers must be distinct.")
        self.output_slices = None
        if isinstance(output_buffer, dict):
            if not output_buffer:
                raise ValueError("output_buffer dict must not be empty.")
            slices, heads, offset = {}, [], 0
            for head_name, buf in output_buffer.items():
                if not isinstance(head_name, str) or not head_name:
                    raise ValueError(f"Output head name must be a non-empty string, got {head_name!r}.")
                if not isinstance(buf, DataBuffer):
                    raise TypeError(f"Output head {head_name!r} must be a DataBuffer, got {type(buf).__name__}.")
                width = _integer(buf.os, f"Output head {head_name!r} width", 1)
                slices[head_name] = [offset, width]
                offset += width
                heads.append(buf)
            self.output_slices = slices
            output_buffer = heads[0] if len(heads) == 1 else self._concatenate()(heads)
        if not isinstance(output_buffer, DataBuffer):
            raise TypeError("ModelGraph output must be a DataBuffer or a dict of named buffers.")
        self.output_buffer = output_buffer

    @property
    def os(self):
        return self.output_buffer.os

    def _emit(self, visited, weights_visited, ms):
        input_ids = set(visited)
        output_id = id(self.output_buffer)
        consumer_edges = _count_consumer_edges(self.output_buffer, input_ids)

        active = set()
        stack = [(self.output_buffer, False)]
        while stack:
            buf, ready = stack.pop()
            bid = id(buf)
            if bid in visited:
                continue
            if ready:
                active.remove(bid)
                input_idx = [visited[id(inp)] for inp in buf.inputs]
                can_inplace = (
                    len(buf.inputs) == 1
                    and consumer_edges.get(id(buf.inputs[0]), 0) == 1
                    and id(buf.inputs[0]) not in input_ids
                    and not isinstance(buf.inputs[0], InputBuffer)
                    and bid != output_id
                )
                prev = weights_visited.get("_can_inplace")
                weights_visited["_can_inplace"] = can_inplace
                try:
                    idx = buf.op.compile_instructions(input_idx, weights_visited, ms)
                finally:
                    if prev is None:
                        weights_visited.pop("_can_inplace", None)
                    else:
                        weights_visited["_can_inplace"] = prev
                if ms["buffer_sizes"][idx] != buf.os:
                    raise ValueError(f"{type(buf.op).__name__} exported width does not match output size {buf.os}.")
                visited[bid] = idx
            elif buf.op is None:
                raise ValueError(f"{buf} is not a declared input of this ModelGraph.")
            else:
                if bid in active:
                    raise ValueError("Cycle in ModelGraph inputs.")
                active.add(bid)
                stack.append((buf, True))
                for inp in reversed(buf.inputs):
                    if id(inp) not in visited:
                        stack.append((inp, False))

        return visited[output_id]

    def compile_instructions(self, input_indices, weights_visited, model_structure):
        if len(input_indices) != len(self.input_buffers):
            raise ValueError(f"Nested ModelGraph expected {len(self.input_buffers)} inputs, got {len(input_indices)}.")
        visited = {}
        for buffer, idx in zip(self.input_buffers, input_indices):
            size = model_structure["buffer_sizes"][idx]
            if size != buffer.os:
                raise ValueError(f"Nested ModelGraph expected input size {buffer.os}, got {size}.")
            visited[id(buffer)] = idx
        out = self._emit(visited, weights_visited, model_structure)
        # A passthrough looks like a new node to the caller's consumer count.
        # Give it its own storage before a downstream op can overwrite the original.
        return _target(model_structure, out, False) if out in input_indices else out

    def create_instruction_model(self, features=None, weights_visited=None):
        ms = {
            "buffer_sizes": [],
            "instructions": [],
            "maps": [],
            "weights": [],
            "bias": [],
            "parameters": [],
        }
        # Indices are local to the freshly allocated model tables.
        if weights_visited is None:
            weights_visited = {}
        weights_visited.update(weights={}, parameters={}, maps={})
        visited = {id(buffer): _new_buffer(ms, buffer.os) for buffer in self.input_buffers}
        feature_size = sum(ms["buffer_sizes"])
        ms["feature_size"] = feature_size
        if isinstance(features, str):
            raise ValueError("Expected a sequence of feature names, got a single string.")
        if features is not None:
            features = list(features)
        if features:
            parsed = parse_feature_size(features)
            if parsed != feature_size:
                raise ValueError(f"features declare width {parsed}, expected feature_size {feature_size}.")
            ms["features"] = features
        out_idx = self._emit(visited, weights_visited, ms)
        if out_idx != len(ms["buffer_sizes"]) - 1 or not ms["instructions"]:
            _target(ms, out_idx, False)
        if self.output_slices is not None:
            ms["output_slices"] = {k: list(v) for k, v in self.output_slices.items()}
        return ms


def ff_model(ns, sizes, use_batch_norm=NO_BATCH_NORM, activations=None):
    features_len, *hidden_sizes, last_layer_size = sizes
    if activations is None:
        activations = ["relu"] * len(hidden_sizes) + ["sigmoid"]
    elif len(activations) != len(hidden_sizes) + 1:
        raise ValueError("The number of activations must match the number of hidden layers + 1.")
    if isinstance(activations, str):
        activations = [_ACTIVATION_CODES[a] for a in activations]
    inp = x = ns.InputBuffer(features_len)
    if use_batch_norm != NO_BATCH_NORM:
        x = ns.NormalizationComputation(in_place=use_batch_norm == INPLACE)(x)
    for size, activation in zip([*hidden_sizes, last_layer_size], activations):
        x = ns.Dense(size, activation=activation)(x)
    return ns.ModelGraph(inp, x)


def create_stair_structure(ns, features_len, hidden_sizes=None, use_batch_norm=False):
    """Dense stack whose output concatenates the (optionally normalized) input and every hidden layer."""
    inp = ns.InputBuffer(features_len)
    ops, x = [], inp
    if use_batch_norm:
        ops.append(ns.NormalizationComputation())
        x = ops[-1](x)
    buffers = [x]
    for size in hidden_sizes or [14, 12, 10]:
        ops.append(ns.Dense(size, activation="relu"))
        x = ops[-1](x)
        buffers.append(x)
    out = ns.Concatenate()(buffers) if len(buffers) > 1 else x
    return ns.ModelGraph(inp, out), ops


def _validation_inputs(model, data):
    """Keep validation fixtures flat, splitting columns only for the backend call."""
    buffers = getattr(model, "input_buffers", None)
    if not buffers:
        return data
    widths = [buf.os for buf in buffers]
    if data.ndim < 2 or data.shape[-1] != sum(widths):
        raise ValueError(f"Expected validation inputs with {sum(widths)} columns, got shape {data.shape}.")
    return data if len(widths) == 1 else np.split(data, np.cumsum(widths[:-1]), axis=-1)


def generate_validation_data(features, model, means=None, stds=None):
    """Random inputs and model outputs, with one column per expanded feature component."""
    input_data = np.random.randn(10, parse_feature_size(features)).astype(np.float32)
    if stds is not None:
        input_data *= np.asarray(stds, dtype=np.float32) + 1e-6
    if means is not None:
        input_data += np.asarray(means, dtype=np.float32)
    output_data = model.predict_on_batch(_validation_inputs(model, input_data))
    return {"inputs": input_data.tolist(), "expected_outputs": output_data.tolist()}


def tau_compare(predictions, y_data):
    """Kendall tau-b per column (NaN -> 0.0); a float when there is a single column."""
    results = []
    for col in range(y_data.shape[1]):
        tau, _ = kendalltau(predictions[:, col], y_data[:, col])
        results.append(0.0 if np.isnan(tau) else tau)
    return results if len(results) > 1 else results[0]


def _as_2d(a):
    if hasattr(a, "to_numpy"):
        a = a.to_numpy()
    return a.reshape(-1, 1) if a.ndim == 1 else a


def score_selection(model, x_data, y_data):
    """tau_compare of a model (anything with .predict, or an instruction model dict) against y_data."""
    y_data = _as_2d(y_data)
    if hasattr(model, "predict"):
        predictions = model.predict(x_data)
    else:
        predictions = instruction_model_inference(model, x_data)[-1]
    return tau_compare(_as_2d(predictions), y_data)


def validate_predictions(model, validation_data, label):
    x_val = np.array(validation_data["inputs"])
    y_expected = np.array(validation_data["expected_outputs"])
    y_pred = model.predict(_validation_inputs(model, x_val))
    if y_expected.shape == y_pred.shape and np.allclose(y_expected, y_pred, atol=1e-6):
        print(f"{label} model validation successful: predictions match expected outputs.")
        return
    print(f"{label} model validation failed.")
    print("Expected outputs:", y_expected)
    print("Predictions:", y_pred)
    raise AssertionError(f"{label} model validation failed.")
