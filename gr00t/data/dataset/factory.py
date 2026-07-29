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

import numpy as np
from tqdm import tqdm

from gr00t.configs.base_config import Config
from gr00t.data.dataset.sharded_mixture_dataset import ShardedMixtureDataset
from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.interfaces import BaseProcessor
from gr00t.data.stats import generate_rel_stats, generate_stats
from gr00t.utils.dist_utils import run_or_wait_on_rank0


class DatasetFactory:
    """
    Factory class for building training datasets. Model-agnostic.
    """

    def __init__(self, config: Config):
        self.config = config

    def _build_single_step_datasets(
        self, dataset_paths: list, embodiment_tag: str
    ) -> list[ShardedSingleStepDataset]:
        datasets = []
        for dataset_path in dataset_paths:
            assert embodiment_tag is not None, "Embodiment tag is required"
            assert self.config.data.mode == "single_turn", "Only single turn mode is supported"
            # rank-0 writes stats; helper barriers before peers read them.
            with run_or_wait_on_rank0(label=f"generate_stats({dataset_path})") as is_rank0:
                if is_rank0:
                    generate_stats(dataset_path)
                    generate_rel_stats(dataset_path, EmbodimentTag(embodiment_tag))
            dataset = ShardedSingleStepDataset(
                dataset_path=dataset_path,
                embodiment_tag=EmbodimentTag(embodiment_tag),
                modality_configs=self.config.data.modality_configs[embodiment_tag],
                shard_size=self.config.data.shard_size,
                episode_sampling_rate=self.config.data.episode_sampling_rate,
                seed=self.config.data.seed,
                allow_padding=self.config.data.allow_padding,
            )
            datasets.append(dataset)
        return datasets

    def build(
        self, processor: BaseProcessor
    ) -> tuple[ShardedMixtureDataset, ShardedMixtureDataset | None]:
        """Build the dataset. Returns a tuple of (train_dataset, eval_dataset).

        Native HF ``eval_strategy`` must stay ``"no"``: sharded IterableDatasets
        are infinite and incompatible with Trainer's eval loop. When
        ``val_dataset_path`` is set on a dataset spec, we still build an eval
        mixture for ``EvalLossCallback`` (fixed-batch loss logging).
        """
        if self.config.training.eval_strategy != "no":
            raise ValueError(
                "Sharded dataset does not support HF native evaluation "
                f"(eval_strategy={self.config.training.eval_strategy!r}). "
                "Keep eval_strategy='no' and use EvalLossCallback via "
                "val_dataset_path / --eval-dataset-path instead."
            )

        all_datasets = []
        all_weights = []
        eval_datasets = []
        eval_weights = []
        for dataset_spec in tqdm(
            self.config.data.datasets,
            total=len(self.config.data.datasets),
            desc="Initializing datasets",
        ):
            datasets = self._build_single_step_datasets(
                dataset_spec.dataset_paths, dataset_spec.embodiment_tag
            )
            dataset_lengths = np.array([len(dataset) for dataset in datasets])
            dataset_relative_lengths = dataset_lengths / dataset_lengths.sum()
            for dataset, relative_length in zip(datasets, dataset_relative_lengths):
                weight = relative_length * dataset_spec.mix_ratio
                all_datasets.append(dataset)
                all_weights.append(weight)

            if dataset_spec.val_dataset_path:
                val_datasets = self._build_single_step_datasets(
                    [dataset_spec.val_dataset_path], dataset_spec.embodiment_tag
                )
                for dataset in val_datasets:
                    eval_datasets.append(dataset)
                    eval_weights.append(dataset_spec.mix_ratio)

        alpha = self.config.data.ds_weights_alpha
        if alpha is not None and len(all_datasets) > 1:
            ds_lengths = np.array([len(dataset) for dataset in all_datasets], dtype=np.float64)
            all_weights = (np.power(ds_lengths, alpha) / np.power(ds_lengths[0], alpha)).tolist()
            print(
                f"Applied ds_weights_alpha={alpha} across {len(all_datasets)} datasets; "
                "this overrides per-dataset mix_ratio sampling weights."
            )

        train_dataset = ShardedMixtureDataset(
            datasets=all_datasets,
            weights=all_weights,
            processor=processor,
            seed=self.config.data.seed,
            training=True,
            num_shards_per_epoch=self.config.data.num_shards_per_epoch,
            override_pretraining_statistics=self.config.data.override_pretraining_statistics,
        )

        eval_dataset = None
        if eval_datasets:
            # Eval mixture would overwrite processor stats; build it then restore train stats.
            # Use training=True so every rank gets a non-empty shard schedule under DDP
            # (training=False enumerates shards once and can leave some ranks empty when
            # world_size > num_val_shards). EvalLossCallback only reads max_batches anyway.
            train_stats = train_dataset.get_dataset_statistics()
            eval_dataset = ShardedMixtureDataset(
                datasets=eval_datasets,
                weights=eval_weights,
                processor=processor,
                seed=self.config.data.seed + 1,
                training=True,
                num_shards_per_epoch=max(
                    self.config.data.num_shards_per_epoch // 10,
                    self.config.training.num_gpus * 8,
                ),
                override_pretraining_statistics=self.config.data.override_pretraining_statistics,
            )
            processor.set_statistics(train_stats, override=True)
            print(
                f"Built eval dataset from {len(eval_datasets)} val path(s) "
                f"for EvalLossCallback (HF eval_strategy stays 'no')."
            )

        return train_dataset, eval_dataset
