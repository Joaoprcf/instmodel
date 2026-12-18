# instmodel

This repo is meant to be used with coding agents, not read manually.

Build and train small neural networks with PyTorch or TensorFlow/Keras through one shared graph API,
then export them to a compact JSON "instruction model" that runs anywhere with plain NumPy (or the
Rust/C++ inference ports) — no training framework needed at inference time.

## Install

```bash
pip install instmodel              # NumPy inference only
pip install instmodel[pytorch]     # + PyTorch training backend (instmodel.torch)
pip install instmodel[tensorflow]  # + TensorFlow/Keras training backend (instmodel.tf)
```

## Example

```python
import numpy as np
from instmodel.torch import Dense, InputBuffer, ModelGraph  # same API in instmodel.tf
from instmodel.instruction_model import instruction_model_inference

x = InputBuffer(4)
y = Dense(1, activation="sigmoid")(Dense(8, activation="relu")(x))
model = ModelGraph(x, y)
model.compile(optimizer="adam", loss="binary_crossentropy")
model.fit(np.random.rand(64, 4), np.random.randint(0, 2, (64, 1)), epochs=5, verbose=0)

exported = model.create_instruction_model()  # JSON-serialisable dict
print(instruction_model_inference(exported, np.random.rand(3, 4))[-1])
```

Both backends support `Embedding`, `LayerNorm` and named outputs. For example,
`ModelGraph(x, {"policy": policy, "value": value})` concatenates the heads in
insertion order. Use `instmodel.instruction_model.output_slice(exported, output, "value")`
to retrieve one head. Exports include the input width (`feature_size`). Optional
feature names can describe vectors, so `["age", "position[3]"]` describes four columns.

Use `instmodel.save_bundle(path, {"encoder": exported}, metadata={"version": 1})`
to store named instruction models together. Read one back with
`instmodel.load_bundle(path)["models"]["encoder"]`.

PyTorch graph training defaults to eager execution. Pass `compile=True` to
`model.compile()` to opt into `torch.compile`. Graph state dictionaries now use
stable layer names. Older checkpoints with process-specific keys need a key
mapping before loading. This change does not affect instruction JSON.

## Sequence models

`instmodel.sequence` trains small causal transformers and exports them as an instruction model
that processes one token per run. The attention caches are explicit state owned by the caller,
so any runtime can decode token by token (NumPy here, or `SequenceModel` in the Rust port).

```python
import numpy as np
from instmodel import sequence
from instmodel.sequence import torch as backend

config = sequence.TransformerConfig(vocab_size=16, width=16, heads=4, kv_heads=2)
model = backend.Transformer(config, members=2)   # two copies trained in one batch

start = np.random.randint(0, 16, (4096, 1))
tokens = (start + np.arange(13)) % 16            # rows [N, time + 1]; learn "next = token + 1"
rows = dict(tokens=backend.torch.as_tensor(tokens), groups=backend.torch.zeros(4096, 12, dtype=int))
trainer = backend.Trainer(model, rows, batch=64, lr=3e-3, ema=0.99)
for step in range(400):
    trainer.step(backend.schedule(step / 400, 3e-3))

exported = sequence.export_step_model(config, trainer.averaged().member_parameters(0))
session = sequence.SequenceSession(exported)     # keeps the key/value cache between steps
print(session.step([3]).argmax(-1))              # -> [4]
```

For TensorFlow, import `tf as backend` from `instmodel.sequence` and use
`rows = dict(tokens=tokens, groups=np.zeros((4096, 12), dtype=np.int64))`.

`TransformerConfig` also covers grouped-query attention, looped (weight-shared) passes and
`SegmentFeatures`; `sequence_loss` takes per-position groups, allowed-token masks and soft targets.
`add_validation_sequences` stores reference logits in the file for other runtimes to replay.

### Continuous inputs and validation in PyTorch and TensorFlow

For continuous sequences, use a configuration without token segment features.
Call `model.forward_features(x)` with floating-point input shaped
`[members, batch, time, vocab_size]`. Each feature weights one row of the embedding
table. Values can be signed, and one-hot inputs reproduce token lookup. By default,
the output has the same shape as the input. You can train with a regression loss on
CPU or CUDA. Set `tied=False` and `output_size` to choose a different output width.

To run a trained member on continuous inputs with NumPy, export its input projection.

```python
exported = sequence.export_step_model(config, model.member_parameters(0), continuous_input=True)
features = np.zeros((2, 12, config.vocab_size), dtype=np.float32)
outputs = sequence.SequenceSession(exported, sequences=2).run_features(features)
sequence.add_validation_feature_sequences(exported, features)
sequence.validate_sequence_model(exported)
```

Set `attention_window` in the configuration to limit each attention layer to recent
positions. Pass `rolling=True` to the exporter to stream beyond `max_positions`
with a circular cache. Check that external runtimes support these extensions before
using them, especially windowed attention, which older runtimes may ignore.

`backend.CrossAttentionPool` pools peer values using attention scores.
Pass `bias` to adjust the scores and a boolean `allowed` mask to exclude peers.
Queries with no allowed peers receive a zero context vector.

Use `archive = backend.FullScoreArchive()` to keep the parameters with the
lowest finite validation loss. Call `archive.consider(model, validation_loss, step)`
before training and after each evaluation on the same full validation set, then
`archive.restore(model)` to load the selected parameters for inference.

## License

[MIT](LICENSE)
