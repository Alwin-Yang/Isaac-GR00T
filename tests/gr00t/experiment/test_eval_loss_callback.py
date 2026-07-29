# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""EvalLossCallback: what makes ``eval_loss`` a trustworthy curve.

Each test pins one property that is easy to regress and expensive to notice in a
real run: val data built in eval mode, batches reused instead of rebuilt, the
forward going through the wrapped model, the metric reaching metric-driven
callbacks, and a final-step data point.
"""

from gr00t.experiment.utils import BestMetricCheckpointCallback, EvalLossCallback
import pytest
import torch
from torch.utils.data import IterableDataset
from transformers.trainer_callback import CallbackHandler, TrainerControl, TrainerState
from transformers.training_args import TrainingArguments


class FakeProcessor:
    """Mirrors BaseProcessor's train/eval flag, which gates augmentation."""

    def __init__(self):
        self.training = True

    def train(self):
        self.training = True

    def eval(self):
        self.training = False


class FakeValDataset(IterableDataset):
    """Infinite, like ShardedMixtureDataset; records how it was consumed."""

    def __init__(self, processor):
        self.processor = processor
        self.modes_seen: list[bool] = []
        self.iter_count = 0
        self.release_count = 0
        self.curr_shard = ["shard"]

    def __iter__(self):
        self.iter_count += 1
        while True:
            self.modes_seen.append(self.processor.training)
            yield {"x": torch.ones(2)}

    def release_cache(self):
        self.release_count += 1
        self.curr_shard = None


class RecordingCallbackHandler:
    """Stand-in for CallbackHandler that just records the eval events."""

    def __init__(self):
        self.metrics: list[dict] = []

    def on_evaluate(self, args, state, control, metrics):
        self.metrics.append(metrics)
        return control


class FakeTrainer:
    """Enough Trainer surface for the callback, with model_wrapped != model."""

    def __init__(self, output_dir, model, wrapped):
        self.args = TrainingArguments(output_dir=output_dir, report_to=[])
        self.model = model
        self.model_wrapped = wrapped
        self.data_collator = None
        self.callback_handler = RecordingCallbackHandler()
        self.logged: list[dict] = []
        self.models_forwarded: list = []
        self.saved: list[str] = []

    def _prepare_inputs(self, batch):
        # HF returns a new mapping rather than mutating the caller's.
        return {k: v for k, v in batch.items()}

    def compute_loss(self, model, inputs):
        self.models_forwarded.append(model)
        return model(inputs["x"]).sum()

    def log(self, logs):
        logs["epoch"] = 1.0  # HF mutates the dict it is handed
        self.logged.append(dict(logs))

    def save_model(self, path):
        self.saved.append(path)


def _collate(items):
    return {"x": torch.stack([item["x"] for item in items])}


@pytest.fixture
def setup(tmp_path):
    processor = FakeProcessor()
    dataset = FakeValDataset(processor)
    model = torch.nn.Linear(2, 2)
    wrapped = torch.nn.Sequential(model)  # stands in for DDP / DeepSpeed wrapping
    model.train()
    wrapped.train()
    trainer = FakeTrainer(str(tmp_path), model, wrapped)
    callback = EvalLossCallback(
        trainer=trainer,
        eval_dataset=dataset,
        eval_steps=10,
        max_batches=4,
        batch_size=2,
        data_collator=_collate,
        processor=processor,
    )
    return callback, trainer, dataset, processor, model, wrapped


def _step(callback, step, *, max_steps=100):
    state = TrainerState()
    state.global_step = step
    state.max_steps = max_steps
    state.is_world_process_zero = True
    return callback.on_step_end(callback._trainer.args, state, TrainerControl())


def test_skips_non_eval_steps(setup):
    callback, trainer, dataset, *_ = setup
    _step(callback, 7)
    assert dataset.modes_seen == []
    assert trainer.logged == []


def test_val_batches_are_built_in_eval_mode(setup):
    """Augmentation and state dropout are gated on the processor's mode, and the
    processor is not a submodule of the model, so model.eval() cannot reach it."""
    callback, _, dataset, processor, model, wrapped = setup
    _step(callback, 10)

    assert dataset.modes_seen, "no val samples were built"
    assert set(dataset.modes_seen) == {False}
    assert processor.training is True
    assert model.training is True and wrapped.training is True


def test_builds_exactly_max_batches(setup):
    callback, _, dataset, *_ = setup
    _step(callback, 10)
    assert len(dataset.modes_seen) == 8  # 4 batches x 2, no read-ahead past the limit


def test_forwards_through_the_wrapped_model(setup):
    """CallbackHandler hands out the unwrapped Trainer.model, whose parameters are
    empty shards under DeepSpeed ZeRO-3."""
    callback, trainer, _, _, model, wrapped = setup
    _step(callback, 10)

    assert trainer.models_forwarded
    assert all(m is wrapped for m in trainer.models_forwarded)
    assert model not in trainer.models_forwarded


def test_batches_are_cached_across_rounds(setup):
    callback, trainer, dataset, *_ = setup
    _step(callback, 10)
    samples_after_first = len(dataset.modes_seen)

    _step(callback, 20)

    assert len(dataset.modes_seen) == samples_after_first, "val samples were rebuilt"
    assert dataset.iter_count == 1, "val dataset was re-iterated"
    assert len(trainer.logged) == 2
    # Same weights, same inputs -> same number.
    assert trainer.logged[0]["eval_loss"] == trainer.logged[1]["eval_loss"]
    assert all(batch["x"].device.type == "cpu" for batch in callback._batches)


def test_releases_the_val_shard_after_caching(setup):
    """The mixture caches a transformed shard plus a prefetch Future; a partial
    pass never reaches delete_cached_shard()."""
    callback, _, dataset, *_ = setup
    _step(callback, 10)

    assert dataset.release_count == 1
    assert dataset.curr_shard is None


def test_evaluates_on_the_final_step(setup):
    callback, trainer, *_ = setup
    _step(callback, 25, max_steps=25)  # 25 % eval_steps != 0
    assert len(trainer.logged) == 1


def test_does_not_evaluate_on_an_ordinary_step(setup):
    callback, trainer, *_ = setup
    _step(callback, 24, max_steps=25)
    assert trainer.logged == []


def test_no_batches_skips_without_logging(setup):
    """The skip must not be a bare `return`: under DDP a rank that bailed while
    its peers reduced would hang them."""
    callback, trainer, *_ = setup
    callback._batches = []
    control = _step(callback, 10)

    assert control is not None
    assert trainer.logged == []


def test_restores_modes_when_the_forward_raises(setup):
    callback, trainer, _, processor, _, wrapped = setup

    def boom(model, inputs):
        raise RuntimeError("forward blew up")

    trainer.compute_loss = boom
    with pytest.raises(RuntimeError, match="forward blew up"):
        _step(callback, 10)

    assert processor.training is True
    assert wrapped.training is True


def test_metric_reaches_best_metric_callback(tmp_path):
    """trainer.log() only fires on_log, so BestMetricCheckpointCallback — which
    hooks on_evaluate — would never see eval_loss without the fan-out."""
    processor = FakeProcessor()
    model = torch.nn.Linear(2, 2)
    trainer = FakeTrainer(str(tmp_path), model, model)
    best = BestMetricCheckpointCallback(
        metric_name="eval_loss", trainer=trainer, greater_is_better=False
    )
    evaler = EvalLossCallback(
        trainer=trainer,
        eval_dataset=FakeValDataset(processor),
        eval_steps=10,
        max_batches=2,
        batch_size=1,
        data_collator=_collate,
        processor=processor,
    )
    # Real handler: it is what injects `model`, `optimizer`, ... into on_evaluate.
    trainer.callback_handler = CallbackHandler([best, evaler], model, None, None, None)

    state = TrainerState()
    state.max_steps = 100
    state.is_world_process_zero = True
    control = TrainerControl()

    state.global_step = 10
    control = trainer.callback_handler.on_step_end(trainer.args, state, control)
    assert len(trainer.logged) == 1
    assert len(trainer.saved) == 1
    assert "best-eval_loss" in trainer.saved[0]

    # Unchanged weights -> no improvement -> no second checkpoint.
    state.global_step = 20
    trainer.callback_handler.on_step_end(trainer.args, state, control)
    assert len(trainer.logged) == 2
    assert len(trainer.saved) == 1
