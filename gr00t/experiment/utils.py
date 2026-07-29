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

from collections.abc import Mapping
from contextlib import contextmanager
from itertools import islice
import logging
from pathlib import Path
import shutil

import torch
import torch.distributed as dist
from transformers import Trainer, TrainerCallback
from transformers.trainer_callback import TrainerControl, TrainerState
from transformers.training_args import TrainingArguments

from gr00t.utils.dist_utils import run_on_rank0, run_or_wait_on_rank0


logger = logging.getLogger(__name__)


def _broadcast_save_decision(save_flag: int, metric_value: float) -> tuple[int, float]:
    """Broadcast rank-0's `(save_flag, metric_value)` decision to every rank.

    HF's eval loop populates ``metrics`` only on rank-0 in some configurations,
    so the "should we save?" branch must be decided there and synced. Without
    this, non-rank-0 ranks would skip the collective ``Trainer.save_model``
    call below and rank-0 would deadlock inside the consolidated-gather.

    Returns the broadcast pair on every rank. Single-rank or non-distributed
    case: returns the input unchanged.
    """
    if not (dist.is_available() and dist.is_initialized()):
        return save_flag, metric_value

    # Use float64 so the metric reaches every rank bit-for-bit identical to
    # rank-0 — the value is interpolated into the checkpoint directory name
    # and must agree across ranks.
    payload = torch.tensor(
        [float(save_flag), float(metric_value)], device=_collective_device(), dtype=torch.float64
    )
    dist.broadcast(payload, src=0)
    return int(payload[0].item()), float(payload[1].item())


def _collective_device() -> torch.device:
    """Device the current process group's collectives must run on."""
    if dist.get_backend() == "nccl":
        return torch.device(f"cuda:{torch.cuda.current_device()}")
    return torch.device("cpu")


def _all_reduce_sum(values: list[float]) -> list[float]:
    """Sum ``values`` element-wise across ranks; identity when not distributed.

    float64 so every rank ends up with a bit-for-bit identical result — callers
    branch on these numbers and must agree.
    """
    if not (dist.is_available() and dist.is_initialized()):
        return list(values)

    payload = torch.tensor(values, device=_collective_device(), dtype=torch.float64)
    dist.all_reduce(payload)
    return payload.tolist()


def _nested_nbytes(obj) -> int:
    """Total bytes held by the tensors inside a nested container."""
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size()
    if isinstance(obj, Mapping):
        return sum(_nested_nbytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_nested_nbytes(v) for v in obj)
    return 0


class CheckpointFormatCallback(TrainerCallback):
    """This callback format checkpoint to make them standalone. For now, it copies all config
    files to /checkpoint-{step}/experiment_cfg/:
    - conf.yaml
    - initial_actions.npz
    - metadata.json
    """

    def __init__(
        self,
        run_name: str,
        exp_cfg_dir: Path | None = None,
        processor_dir: Path | None = None,
    ):
        """
        Args:
            run_name: Name of the experiment run
            exp_cfg_dir: Path to the directory containing all experiment metadata
        """
        self.exp_cfg_dir = exp_cfg_dir
        self.processor_dir = processor_dir

    def on_save(self, args, state, control, **kwargs):
        """Called after the trainer saves a checkpoint."""
        if state.is_world_process_zero:
            checkpoint_dir = Path(args.output_dir) / f"checkpoint-{state.global_step}"

            # Copy experiment config directory if provided
            if self.exp_cfg_dir is not None:
                exp_cfg_dst = checkpoint_dir / self.exp_cfg_dir.name
                if self.exp_cfg_dir.exists():
                    print(
                        f"Copying experiment config directory {self.exp_cfg_dir} to {exp_cfg_dst}"
                    )
                    shutil.copytree(self.exp_cfg_dir, exp_cfg_dst, dirs_exist_ok=True)

            # Copy processor directory if provided
            if self.processor_dir is not None:
                if self.processor_dir.exists():
                    print(f"Copying processor directory {self.processor_dir} to {checkpoint_dir}")
                    shutil.copytree(self.processor_dir, checkpoint_dir, dirs_exist_ok=True)

            # Copy wandb_config.json if provided
            wandb_config_src = Path(args.output_dir) / "wandb_config.json"
            wandb_config_dst = checkpoint_dir / "wandb_config.json"
            if wandb_config_src.exists():
                print(f"Copying wandb_config.json from {wandb_config_src} to {wandb_config_dst}")
                shutil.copy2(wandb_config_src, wandb_config_dst)


class BestMetricCheckpointCallback(TrainerCallback):
    """Save a copy of the model whenever an evaluation metric improves.

    Works under DDP, DeepSpeed ZeRO 1/2/3, and PyTorch FSDP: the save is
    delegated to ``Trainer.save_model``, which handles parameter
    consolidation under sharded backends. The callback's own job is to
    agree across ranks on whether this eval round should save, and to
    manage the best-checkpoint directory (mkdir, optional ``exp_cfg_dir``
    copy, previous-best cleanup).
    """

    def __init__(
        self,
        metric_name: str,
        trainer: Trainer,
        *,
        greater_is_better: bool = True,
        exp_cfg_dir: Path | None = None,
    ):
        """
        Args:
            metric_name: Key in the eval ``metrics`` dict to track.
            trainer: The owning ``Trainer``; needed to call
                ``trainer.save_model`` (the sharded-aware save path).
            greater_is_better: True when the metric should be maximized.
            exp_cfg_dir: Directory copied alongside each best checkpoint.
        """
        self.metric_name = metric_name
        self.greater_is_better = greater_is_better
        self.best_metric = -float("inf") if greater_is_better else float("inf")
        self.exp_cfg_dir = exp_cfg_dir
        self._best_checkpoint_dir = None
        self._trainer = trainer

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        metrics,
        model,
        **kwargs,
    ):
        save_flag = 0
        metric_value = 0.0
        if state.is_world_process_zero and metrics is not None:
            current = metrics.get(self.metric_name, None)
            if current is not None:
                is_better = (
                    current > self.best_metric
                    if self.greater_is_better
                    else current < self.best_metric
                )
                if is_better:
                    save_flag = 1
                    metric_value = float(current)

        save_flag, metric_value = _broadcast_save_decision(save_flag, metric_value)
        if save_flag == 0:
            return

        self.best_metric = metric_value

        best_checkpoint_dir = (
            Path(args.output_dir)
            / f"checkpoint-{state.global_step}-best-{self.metric_name}_{metric_value}"
        )

        run_on_rank0(best_checkpoint_dir.mkdir, exist_ok=True, label="best_checkpoint.mkdir")
        # Collective on every rank: gathers params under ZeRO-3 / FSDP, then
        # writes from rank-0. Calling this only on rank-0 would deadlock the
        # rest of the process group inside the gather.
        self._trainer.save_model(str(best_checkpoint_dir))

        with run_or_wait_on_rank0(label="best_checkpoint.copy") as is_rank0:
            if is_rank0:
                if self.exp_cfg_dir is not None and self.exp_cfg_dir.exists():
                    exp_cfg_dst = best_checkpoint_dir / self.exp_cfg_dir.name
                    logger.info(
                        "Copying experiment config directory %s to %s",
                        self.exp_cfg_dir,
                        exp_cfg_dst,
                    )
                    shutil.copytree(self.exp_cfg_dir, exp_cfg_dst, dirs_exist_ok=True)

                logger.info(
                    "Best checkpoint saved to %s with metric %s = %s",
                    best_checkpoint_dir,
                    self.metric_name,
                    metric_value,
                )

                if (
                    self._best_checkpoint_dir is not None
                    and Path(self._best_checkpoint_dir).exists()
                ):
                    shutil.rmtree(self._best_checkpoint_dir)

                self._best_checkpoint_dir = str(best_checkpoint_dir)


class EvalLossCallback(TrainerCallback):
    """Periodically compute eval loss on a fixed set of val batches.

    Keeps HF ``eval_strategy="no"`` (sharded IterableDataset is infinite and
    incompatible with the native eval loop). Runs every ``eval_steps`` steps and
    on the final step, logs ``eval_loss``, and re-emits it as an ``on_evaluate``
    event so metric-driven callbacks see it.

    The val batches are built once and reused (``_get_batches``), in eval mode
    (``_processor_eval_mode``), so the metric is comparable across rounds: same
    samples, same pixels, only the weights change. Every rank evaluates its own
    shard partition and the loss is all-reduced, so the logged value is identical
    everywhere and no rank can skip a collective.

    Pass ``processor`` to get the eval-mode switch — without it the val batches
    are built with train-time augmentation.
    """

    def __init__(
        self,
        trainer: Trainer,
        eval_dataset,
        *,
        eval_steps: int = 500,
        max_batches: int = 32,
        batch_size: int = 2,
        data_collator=None,
        processor=None,
    ):
        if eval_steps < 1:
            raise ValueError(f"eval_steps must be >= 1, got {eval_steps}")
        if max_batches < 1:
            raise ValueError(f"max_batches must be >= 1, got {max_batches}")
        self._trainer = trainer
        self.eval_dataset = eval_dataset
        self.eval_steps = eval_steps
        self.max_batches = max_batches
        self.batch_size = batch_size
        self.data_collator = data_collator
        self.processor = processor
        self._batches: list | None = None

        if processor is None:
            logger.warning(
                "EvalLossCallback: no processor passed; val samples will be "
                "transformed in train mode (random crop / rotation / color jitter "
                "plus state dropout), which inflates eval_loss and makes it jitter "
                "between rounds."
            )
        elif trainer.args.dataloader_num_workers == 0 and trainer.args.process_index == 0:
            # With in-process train loading, the train mixture's shard-prefetch
            # thread shares this processor object: a train shard prefetched while
            # we hold eval mode would be built without augmentation. Only the
            # first eval round holds eval mode (later rounds replay the cache).
            logger.warning(
                "EvalLossCallback: dataloader_num_workers=0 makes the train mixture "
                "share this process's processor; a train shard prefetched during the "
                "first eval round can pick up eval-mode transforms. Use "
                "dataloader_num_workers >= 1 to keep the two isolated."
            )

    @contextmanager
    def _processor_eval_mode(self):
        """Put the data processor in eval mode for the duration of the round.

        The processor is a plain object shared with the train mixture, not a
        module registered on the model, so ``model.eval()`` does not reach it.
        Left in train mode it selects ``train_image_transform`` (random crop /
        rotation / color jitter) and applies ``state_dropout_prob``, so
        ``eval_loss`` would be measured on augmented inputs that differ every
        round — the val samples are fixed but their pixels are not.

        The switch must cover the whole iteration, not just the forwards:
        ``ShardedSingleStepDataset.get_shard`` applies the processor eagerly to
        a whole shard, on the mixture's background prefetch thread.
        """
        processor = self.processor
        if processor is None:
            yield
            return

        was_training = getattr(processor, "training", True)
        processor.eval()
        try:
            yield
        finally:
            if was_training:
                processor.train()

    def _get_batches(self) -> list:
        """Return the fixed val batches, materializing them on first use.

        The first round is the expensive one: the mixture decodes and transforms
        a whole shard on its prefetch thread to hand us ``max_batches`` batches.
        Keeping the collated CPU batches means every later round replays exactly
        the same inputs — no re-decode, no re-transform, no dependence on
        ``ShardedMixtureDataset`` iteration state or on the per-shard
        ``random.choice`` of language annotations — so ``eval_loss`` moves only
        because the weights moved. ``_prepare_inputs`` builds a new dict per
        round (it does not mutate ours), so the cache stays on the host and only
        the copy handed to the model lives on device.

        Note the coverage this implies: ``max_batches * batch_size`` samples per
        rank, taken from the head of that rank's shard schedule. This is a fixed
        probe for monitoring, not a pass over the val set. (The previous
        re-iterating version had the same coverage — a fresh iterator restarted
        the same schedule at the same epoch — it just paid for it every round.)
        """
        if self._batches is not None:
            return self._batches

        collator = self.data_collator or self._trainer.data_collator
        dataloader = torch.utils.data.DataLoader(
            self.eval_dataset,
            batch_size=self.batch_size,
            collate_fn=collator,
            num_workers=0,
            pin_memory=False,
        )
        with self._processor_eval_mode():
            # islice, not `enumerate` + break: the latter pulls (and transforms)
            # one batch past the limit before discarding it.
            self._batches = list(islice(dataloader, self.max_batches))
        del dataloader

        release_cache = getattr(self.eval_dataset, "release_cache", None)
        if release_cache is not None:
            release_cache()

        if self._trainer.args.process_index == 0:
            mib = _nested_nbytes(self._batches) / 2**20
            logger.info(
                "EvalLossCallback: cached %d val batches (batch_size=%d, %.0f MiB/rank)",
                len(self._batches),
                self.batch_size,
                mib,
            )
            if mib > 4096:
                logger.warning(
                    "EvalLossCallback: the cached val batches hold %.1f GiB of host "
                    "memory per rank; lower eval_max_batches / eval_batch_size.",
                    mib / 1024,
                )
        return self._batches

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,
    ):
        if state.global_step <= 0:
            return
        # Also evaluate on the final step, so a max_steps that isn't a multiple
        # of eval_steps still ends with a val point. Done here rather than in
        # on_train_end to stay inside the training loop, ahead of the reporting
        # integrations' own teardown.
        is_final_step = state.max_steps > 0 and state.global_step >= state.max_steps
        if not (is_final_step or state.global_step % self.eval_steps == 0):
            return
        return self._run_eval(args, state, control)

    def _run_eval(self, args: TrainingArguments, state: TrainerState, control: TrainerControl):
        # Forward through the wrapper the training loop uses, NOT the `model`
        # kwarg: CallbackHandler captures Trainer.model (unwrapped) at
        # construction and never updates it, and under DeepSpeed ZeRO-3 the raw
        # module's parameters are empty shards — no gather hooks, so the forward
        # would raise or silently compute on nothing.
        model = self._trainer.model_wrapped
        if model is None:
            model = self._trainer.model

        batches = self._get_batches()
        was_training = model.training
        model.eval()
        losses: list[torch.Tensor] = []

        try:
            with torch.no_grad():
                for batch in batches:
                    inputs = self._trainer._prepare_inputs(batch)
                    loss = self._trainer.compute_loss(model, inputs)
                    if isinstance(loss, tuple):
                        loss = loss[0]
                    losses.append(loss.detach().float())
        finally:
            if was_training:
                model.train()

        # Reduce (sum, count) rather than gathering per-rank means and branching
        # locally: a rank that produced no batches must not `return` while its
        # peers wait inside the collective. Every rank decides from the same
        # reduced numbers.
        local_sum = float(torch.stack(losses).sum().item()) if losses else 0.0
        loss_sum, batch_count = _all_reduce_sum([local_sum, float(len(losses))])
        if int(batch_count) == 0:
            logger.warning(
                "EvalLossCallback: no val batches produced at step %d; skipping",
                state.global_step,
            )
            return control

        loss_value = loss_sum / batch_count
        self._trainer.log({"eval_loss": loss_value})
        if state.is_world_process_zero:
            logger.info(
                "Step %d — eval_loss=%.6f (%d batches/rank)",
                state.global_step,
                loss_value,
                len(losses),
            )

        # Fan the metric out as an eval event: trainer.log() only reaches
        # on_log, so metric-driven callbacks that hook on_evaluate (e.g.
        # BestMetricCheckpointCallback with save_best_eval_metric_name=
        # "eval_loss") would otherwise never fire. Safe as a collective: every
        # rank passes the same all-reduced value.
        return self._trainer.callback_handler.on_evaluate(
            args, state, control, metrics={"eval_loss": loss_value}
        )
