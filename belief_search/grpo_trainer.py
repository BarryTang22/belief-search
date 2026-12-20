"""GRPO trainer for belief-search VLM.

Forked from TimeSearch-R's grpo_trainer_env.py. Key changes:
  - BeliefVideoInteraction as environment (returns belief_results with entropy)
  - belief_results passed to the reward functions
  - No counterfactual reasoning or replay buffer
  - Simplified multimodal processing for our SigLIP-based pipeline
"""

# Copyright 2020-2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import logging
import os
import textwrap
import warnings

logger = logging.getLogger(__name__)
from collections import defaultdict, deque
from collections.abc import Sized
from contextlib import nullcontext
from copy import deepcopy
from typing import Callable, Optional, Union

import datasets
import torch
import torch.utils.data
import transformers
from accelerate.utils import (
    broadcast_object_list, gather, gather_object,
    is_peft_model, set_seed,
)
from datasets import Dataset, IterableDataset
from packaging import version
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.utils.data import DataLoader, Sampler
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    GenerationConfig,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Trainer,
    TrainerCallback,
    is_wandb_available,
    AutoModelForVision2Seq,
    AutoProcessor,
)
from transformers.trainer_utils import seed_worker
from transformers.utils import is_datasets_available, is_peft_available, is_rich_available

from trl.data_utils import apply_chat_template, is_conversational
from trl.extras.profiling import profiling_context, profiling_decorator
from trl.extras.vllm_client import VLLMClient
from trl.import_utils import is_liger_kernel_available, is_vllm_available
from trl.models import (
    create_reference_model, prepare_deepspeed, prepare_fsdp,
    unwrap_model_for_generation,
)
from trl.models.utils import _ForwardRedirection
from trl.trainer.grpo_config import GRPOConfig
from trl.trainer.utils import (
    disable_dropout_in_model,
    generate_model_card,
    get_comet_experiment_url,
    pad,
    print_prompt_completions_sample,
    selective_log_softmax,
)

from belief_search.prompts import question_and_options
from belief_search.qwen_vl_utils import process_vision_info
from belief_search.video import load_video

if is_peft_available():
    from peft import PeftConfig, get_peft_model

if is_liger_kernel_available():
    from liger_kernel.chunked_loss import LigerFusedLinearGRPOLoss

if is_vllm_available():
    from vllm import LLM, SamplingParams

if is_wandb_available():
    import wandb

RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]


class RepeatSampler(Sampler):
    """Sampler that repeats indices for GRPO's group-relative normalization."""

    def __init__(
        self,
        data_source: Sized,
        mini_repeat_count: int,
        batch_size: int = 1,
        repeat_count: int = 1,
        shuffle: bool = True,
        seed: Optional[int] = None,
    ):
        self.data_source = data_source
        self.mini_repeat_count = mini_repeat_count
        self.batch_size = batch_size
        self.repeat_count = repeat_count
        self.num_samples = len(data_source)
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        # Epochs only move forward: the loader Accelerate rebuilds to skip the
        # finished batches of a resumed epoch counts from 0 again.
        self.epoch = max(self.epoch, epoch)

    def __iter__(self):
        if self.shuffle:
            # One permutation per epoch, drawn in sequence from the seed, so a
            # resumed run continues its epoch in the order it started with.
            generator = torch.Generator()
            if self.seed is not None:
                generator.manual_seed(self.seed)
            for _ in range(self.epoch + 1):
                indexes = torch.randperm(self.num_samples, generator=generator).tolist()
        else:
            indexes = list(range(self.num_samples))

        indexes = [indexes[i : i + self.batch_size] for i in range(0, len(indexes), self.batch_size)]
        indexes = [chunk for chunk in indexes if len(chunk) == self.batch_size]

        for chunk in indexes:
            for _ in range(self.repeat_count):
                for index in chunk:
                    for _ in range(self.mini_repeat_count):
                        yield index

    def __len__(self) -> int:
        # Prompts that do not fill a generation batch are dropped, as in __iter__.
        kept = self.num_samples // self.batch_size * self.batch_size
        return kept * self.mini_repeat_count * self.repeat_count


def nanstd(tensor: torch.Tensor) -> torch.Tensor:
    variance = torch.nanmean((tensor - torch.nanmean(tensor, keepdim=True)) ** 2)
    count = torch.sum(~torch.isnan(tensor))
    if count <= 1:
        return torch.tensor(0.0, dtype=tensor.dtype, device=tensor.device)
    variance *= count / (count - 1)
    return torch.sqrt(variance)


def _build_per_turn_views(messages: list[dict]) -> list[list[dict]]:
    """Per reply, the context the model generated it from, followed by the reply.

    Mirrors environment._truncated_for_generation:
    - Turn 0 (preview): [system, preview_user_with_images, preview_asst]
    - Turn 1 (first search, len<=4 during gen): keeps preview images
    - Turn 2+ (later search): preview images stripped
    """
    if len(messages) < 3:
        return []
    views = [[messages[0], messages[1], messages[2]]]

    preview_user = messages[1]
    content = preview_user.get("content", [])
    if isinstance(content, list):
        stripped = dict(preview_user)
        stripped["content"] = [b for b in content if b.get("type") != "image"]
    else:
        stripped = preview_user

    for i in range(3, len(messages) - 1, 2):
        # First search turn saw preview images (len(messages)==4 during generation)
        prev = messages[1] if i == 3 else stripped
        views.append([messages[0], prev, messages[2], messages[i], messages[i + 1]])
    return views


class BeliefGRPOTrainer(Trainer):
    """GRPO trainer for belief-search with BeliefVideoInteraction environment."""

    _tag_names = ["trl", "grpo", "belief-search"]

    def __init__(
        self,
        model: Union[str, PreTrainedModel],
        reward_funcs: Union[RewardFunc, list[RewardFunc]],
        args: Optional[GRPOConfig] = None,
        train_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        eval_dataset=None,
        processing_class: Optional[PreTrainedTokenizerBase] = None,
        reward_processing_classes=None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers=(None, None),
        peft_config=None,
        environment=None,
        video_root: str = "workdir/datasets",
    ):
        if args is None:
            model_name = model if isinstance(model, str) else model.config._name_or_path
            args = GRPOConfig(f"{model_name.split('/')[-1]}-GRPO")

        # Model
        model_init_kwargs = args.model_init_kwargs or {}
        model_init_kwargs["attn_implementation"] = "flash_attention_2"
        model_init_kwargs["torch_dtype"] = torch.bfloat16
        if isinstance(model, str):
            model_id = model
            dtype = model_init_kwargs.get("torch_dtype")
            if isinstance(dtype, str) and dtype != "auto":
                model_init_kwargs["torch_dtype"] = getattr(torch, dtype)
            model_init_kwargs["use_cache"] = (
                False if args.gradient_checkpointing else model_init_kwargs.get("use_cache")
            )
            model = AutoModelForVision2Seq.from_pretrained(model_id, **model_init_kwargs)
        else:
            model_id = model.config._name_or_path

        if peft_config is not None:
            if not is_peft_available():
                raise ImportError("PEFT is required. Run `pip install peft`.")
            model = get_peft_model(model, peft_config)

        if args.gradient_checkpointing:
            model = self._enable_gradient_checkpointing(model, args)

        # Processing class
        if processing_class is None:
            processing_class = AutoProcessor.from_pretrained(model_id)
            processing_class.pad_token_id = processing_class.tokenizer.pad_token_id
            processing_class.bos_token_id = processing_class.tokenizer.bos_token_id
            processing_class.eos_token_id = processing_class.tokenizer.eos_token_id
            processing_class.pad_token = processing_class.tokenizer.pad_token
        if processing_class.pad_token is None:
            processing_class.pad_token = processing_class.eos_token

        # Reward functions
        if not isinstance(reward_funcs, list):
            reward_funcs = [reward_funcs]
        self.reward_func_names = []
        for i, reward_func in enumerate(reward_funcs):
            if isinstance(reward_func, str):
                reward_funcs[i] = AutoModelForSequenceClassification.from_pretrained(
                    reward_func, num_labels=1, **model_init_kwargs
                )
            if isinstance(reward_funcs[i], nn.Module):
                self.reward_func_names.append(reward_funcs[i].config._name_or_path.split("/")[-1])
            else:
                self.reward_func_names.append(reward_funcs[i].__name__)
        self.reward_funcs = reward_funcs

        # Reward weights
        if args.reward_weights is not None:
            if len(args.reward_weights) != len(reward_funcs):
                raise ValueError(
                    f"Number of reward weights ({len(args.reward_weights)}) must match "
                    f"number of reward functions ({len(reward_funcs)})"
                )
            self.reward_weights = torch.tensor(args.reward_weights, dtype=torch.float32)
        else:
            self.reward_weights = torch.ones(len(reward_funcs), dtype=torch.float32)

        # Reward processing classes
        if reward_processing_classes is None:
            reward_processing_classes = [None] * len(reward_funcs)
        elif not isinstance(reward_processing_classes, list):
            reward_processing_classes = [reward_processing_classes]
        for i, (rpc, rf) in enumerate(zip(reward_processing_classes, reward_funcs)):
            if isinstance(rf, PreTrainedModel) and rpc is None:
                rpc = AutoTokenizer.from_pretrained(rf.config._name_or_path)
                if rpc.pad_token_id is None:
                    rpc.pad_token = rpc.eos_token
                rf.config.pad_token_id = rpc.pad_token_id
                reward_processing_classes[i] = rpc
        self.reward_processing_classes = reward_processing_classes

        def data_collator(features):
            return features

        # Training arguments
        self.max_prompt_length = args.max_prompt_length
        self.max_completion_length = args.max_completion_length
        self.num_generations = args.num_generations
        self.temperature = args.temperature
        self.top_p = args.top_p
        self.top_k = args.top_k
        self.min_p = args.min_p
        self.repetition_penalty = args.repetition_penalty
        self.use_vllm = args.use_vllm
        self.vllm_mode = args.vllm_mode
        self.vllm_gpu_memory_utilization = args.vllm_gpu_memory_utilization
        self.vllm_tensor_parallel_size = args.vllm_tensor_parallel_size
        self.use_liger_loss = args.use_liger_loss
        self.loss_type = args.loss_type
        self.scale_rewards = args.scale_rewards
        self.mask_truncated_completions = args.mask_truncated_completions
        self.shuffle_dataset = args.shuffle_dataset
        self.use_belief_advantages = getattr(args, "use_belief_advantages", False)
        self.gae_lambda = getattr(args, "gae_lambda", 0.95)
        self.gae_gamma = getattr(args, "gae_gamma", 1.0)

        if isinstance(train_dataset, IterableDataset):
            raise NotImplementedError("Iterable datasets not supported in GRPO.")

        # Multi-step
        self.num_iterations = args.num_iterations
        self.epsilon_low = args.epsilon
        self.epsilon_high = args.epsilon_high if args.epsilon_high is not None else args.epsilon
        self._step = 0
        self._buffered_inputs = None
        self._buffered_rows = None
        if args.steps_per_generation > 1:
            logger.warning(
                "steps_per_generation=%d (TRL defaults it to gradient_accumulation_steps): this trainer "
                "does not split a generation batch across steps. Each step trains on a full batch of "
                "%d x per_device_train_batch_size rollouts and every batch is rolled out %d times. "
                "Pass --steps_per_generation 1 for one rollout per prompt group.",
                args.steps_per_generation, args.steps_per_generation, args.steps_per_generation,
            )

        model.warnings_issued["estimate_tokens"] = True

        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
        )

        # Reference model — use generation-time logps instead of separate model
        # to avoid OOM from loading two 8B models per GPU.
        self.beta = args.beta
        self.ref_model = None

        if args.disable_dropout:
            disable_dropout_in_model(model)
            if self.ref_model is not None:
                disable_dropout_in_model(self.ref_model)

        if self.use_liger_loss:
            if not is_liger_kernel_available():
                raise ImportError("Liger required for liger_loss. Run `pip install liger-kernel`.")
            self._forward_redirection = _ForwardRedirection()
            self.liger_grpo_loss = LigerFusedLinearGRPOLoss(
                beta=self.beta,
                epsilon_low=self.epsilon_low,
                epsilon_high=self.epsilon_high,
                temperature=self.temperature,
                use_ref_model=self.beta != 0.0,
                loss_type=self.loss_type,
                max_completion_length=self.max_completion_length,
            )

        self._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
        self._total_train_tokens = 0
        self.log_completions = args.log_completions
        self.wandb_log_unique_prompts = args.wandb_log_unique_prompts
        self.num_completions_to_print = args.num_completions_to_print
        maxlen = self.accelerator.num_processes * args.per_device_train_batch_size * args.steps_per_generation
        self._textual_logs = {
            "prompt": deque(maxlen=maxlen),
            "completion": deque(maxlen=maxlen),
            "rewards": defaultdict(lambda: deque(maxlen=maxlen)),
        }

        set_seed(args.seed, device_specific=True)

        if self.use_vllm:
            if not is_vllm_available():
                raise ImportError("vLLM not available. Install with `pip install vllm`.")

            if self.vllm_mode == "colocate":
                if self.accelerator.num_processes % self.vllm_tensor_parallel_size != 0:
                    raise ValueError(
                        f"vllm_tensor_parallel_size ({self.vllm_tensor_parallel_size}) "
                        f"must divide world size ({self.accelerator.num_processes})."
                    )
                if self.vllm_tensor_parallel_size > 1:
                    self.tp_group, _ = torch.distributed.new_subgroups_by_enumeration(
                        [list(range(i * self.vllm_tensor_parallel_size,
                                    (i + 1) * self.vllm_tensor_parallel_size))
                         for i in range(self.accelerator.num_processes // self.vllm_tensor_parallel_size)]
                    )
                self.llm = LLM(
                    model=model.config._name_or_path,
                    tensor_parallel_size=args.vllm_tensor_parallel_size,
                    gpu_memory_utilization=self.vllm_gpu_memory_utilization,
                    max_num_seqs=self.args.per_device_train_batch_size
                    * self.vllm_tensor_parallel_size
                    * self.args.gradient_accumulation_steps,
                    max_model_len=self.max_prompt_length + self.max_completion_length,
                    distributed_executor_backend="external_launcher",
                    seed=self.accelerator.process_index // self.vllm_tensor_parallel_size,
                    limit_mm_per_prompt={"image": 1024, "video": 10},
                )
            elif self.vllm_mode == "server" and self.accelerator.is_main_process:
                self.vllm_client = VLLMClient(
                    args.vllm_server_host, args.vllm_server_port,
                    connection_timeout=args.vllm_server_timeout,
                )
                self.vllm_client.init_communicator()

            self.guided_decoding_regex = args.vllm_guided_decoding_regex
            self._last_loaded_step = -1
            self.accelerator.wait_for_everyone()
        else:
            self.generation_config = GenerationConfig(
                max_new_tokens=self.max_completion_length,
                do_sample=True,
                pad_token_id=processing_class.pad_token_id,
                bos_token_id=processing_class.bos_token_id,
                eos_token_id=processing_class.eos_token_id,
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                min_p=self.min_p,
                repetition_penalty=self.repetition_penalty,
                cache_implementation=args.cache_implementation,
            )

        if environment is not None and not (args.use_vllm and self.vllm_mode == "colocate"):
            raise ValueError("Environment requires colocate mode vLLM.")
        self.environment = environment
        self.video_root = video_root
        if self.environment is not None:
            self.environment.update_model_and_processor(
                model=self.llm, processor=self.processing_class,
            )

        self.model_accepts_loss_kwargs = False
        self.model.add_model_tags(self._tag_names)

        if args.sync_ref_model:
            warnings.warn("sync_ref_model ignored — using generation-time logps as reference.")

        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, PreTrainedModel):
                if self.is_deepspeed_enabled:
                    self.reward_funcs[i] = prepare_deepspeed(reward_func, self.accelerator)
                else:
                    self.reward_funcs[i] = self.accelerator.prepare_model(
                        reward_func, evaluation_mode=True, device_placement=True,
                    )

    def _set_signature_columns_if_needed(self):
        if self._signature_columns is None:
            self._signature_columns = ["prompt"]

    def get_train_dataloader(self):
        if self.train_dataset is None:
            raise ValueError("Training requires train_dataset.")

        train_dataset = self.train_dataset
        data_collator = self.data_collator
        if is_datasets_available() and isinstance(train_dataset, datasets.Dataset):
            train_dataset = self._remove_unused_columns(train_dataset, description="training")
        else:
            data_collator = self._get_collator_with_removed_columns(data_collator, description="training")

        dataloader_params = {
            "batch_size": self._train_batch_size * self.args.steps_per_generation,
            "collate_fn": data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": self.args.dataloader_persistent_workers,
        }

        if not isinstance(train_dataset, torch.utils.data.IterableDataset):
            dataloader_params["sampler"] = self._get_train_sampler()
            dataloader_params["drop_last"] = self.args.dataloader_drop_last
            dataloader_params["worker_init_fn"] = seed_worker
            dataloader_params["prefetch_factor"] = self.args.dataloader_prefetch_factor

        return self.accelerator.prepare(DataLoader(train_dataset, **dataloader_params))

    def _get_train_sampler(self) -> Sampler:
        return RepeatSampler(
            data_source=self.train_dataset,
            mini_repeat_count=self.num_generations,
            batch_size=self.args.generation_batch_size // self.num_generations,
            repeat_count=self.num_iterations * self.args.steps_per_generation,
            shuffle=self.shuffle_dataset,
            seed=self.args.seed,
        )

    def _get_eval_sampler(self, eval_dataset) -> Sampler:
        return RepeatSampler(
            data_source=eval_dataset,
            mini_repeat_count=self.num_generations,
            seed=self.args.seed,
        )

    def _enable_gradient_checkpointing(self, model, args):
        model.config.use_cache = False
        if is_peft_model(model):
            model.base_model.gradient_checkpointing_enable()
        else:
            model.gradient_checkpointing_enable()
        gradient_checkpointing_kwargs = args.gradient_checkpointing_kwargs or {}
        use_reentrant = gradient_checkpointing_kwargs.get("use_reentrant", True)
        if use_reentrant:
            model.enable_input_require_grads()
        return model

    @profiling_decorator
    def _get_per_token_logps(self, model, input_ids, attention_mask,
                             multimodal_inputs, logits_to_keep, batch_size=None):
        # Multimodal inputs (pixel_values, image_grid_thw) are not batch-sliceable,
        # so force full-batch when they're present to avoid shape mismatches.
        if multimodal_inputs:
            batch_size = input_ids.size(0)
        else:
            batch_size = batch_size or input_ids.size(0)
        all_logps = []
        for i in range(0, input_ids.size(0), batch_size):
            input_ids_batch = input_ids[i : i + batch_size]
            attention_mask_batch = attention_mask[i : i + batch_size]
            logits = model(
                input_ids=input_ids_batch, attention_mask=attention_mask_batch,
                **multimodal_inputs,
            ).logits
            logits = logits[:, :-1, :]
            input_ids_batch = input_ids_batch[:, -logits_to_keep:]
            logits = logits[:, -logits_to_keep:]
            logits = logits / self.temperature
            logps = selective_log_softmax(logits, input_ids_batch)
            all_logps.append(logps)
        return torch.cat(all_logps, dim=0)

    @profiling_decorator
    def _get_per_token_logps_multiturn(self, model, per_turn_data):
        """Compute logps per (rollout, turn) then concatenate and pad.

        Args:
            per_turn_data: list[B] of list[T_b] of dicts, each with
                prompt_ids [1, P], prompt_mask [1, P], comp_ids [1, C],
                comp_mask [1, C], mm dict.
        Returns: [B, max_comp_len] padded logps tensor.
        """
        all_logps = []
        for turns in per_turn_data:
            turn_logps = []
            for td in turns:
                ids = torch.cat([td["prompt_ids"], td["comp_ids"]], dim=1)
                mask = torch.cat([td["prompt_mask"], td["comp_mask"]], dim=1)
                logits_to_keep = td["comp_ids"].size(1)
                lp = self._get_per_token_logps(model, ids, mask, td["mm"], logits_to_keep)
                turn_logps.append(lp[0])
            all_logps.append(torch.cat(turn_logps) if turn_logps else None)
        # An empty rollout (unreadable video) has no turns and gets an empty row.
        filled = [lp for lp in all_logps if lp is not None]
        if not filled:
            raise RuntimeError("Every rollout in the batch is empty")
        return pad([filled[0].new_empty(0) if lp is None else lp for lp in all_logps], padding_value=0.0)

    def _sync_fsdp_params_to_vllm(self, module, prefix="", visited=None):
        if visited is None:
            visited = set()
        for child_name, child_module in module.named_children():
            child_prefix = f"{prefix}.{child_name}" if prefix else child_name
            self._sync_fsdp_params_to_vllm(child_module, prefix=child_prefix, visited=visited)

        if isinstance(module, FSDP):
            with FSDP.summon_full_params(module, recurse=False, writeback=False):
                for param_name, param in module.named_parameters():
                    full_name = f"{prefix}.{param_name}" if prefix else param_name
                    for extra in ("_fsdp_wrapped_module.", "_checkpoint_wrapped_module."):
                        full_name = full_name.replace(extra, "")
                    if full_name in visited:
                        continue
                    visited.add(full_name)
                    if self.vllm_mode == "server" and self.accelerator.is_main_process:
                        self.vllm_client.update_named_param(full_name, param.data)
                    elif self.vllm_mode == "colocate":
                        llm_model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
                        llm_model.load_weights([(full_name, param.data)])

    @profiling_decorator
    def _move_model_to_vllm(self):
        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        zero_stage_3 = deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3
        if zero_stage_3:
            import deepspeed
            gather_if_zero3 = deepspeed.zero.GatheredParameters
        else:
            gather_if_zero3 = nullcontext

        if is_peft_model(self.model):
            with gather_if_zero3(list(self.model.parameters())):
                self.model.merge_adapter()
                if self.is_fsdp_enabled:
                    self._sync_fsdp_params_to_vllm(self.model)
                else:
                    for name, param in self.model.named_parameters():
                        name = name.removeprefix("base_model.model.").replace(".base_layer", "")
                        if self.model.prefix in name:
                            continue
                        if "original_module" in name:
                            continue
                        name = name.replace("modules_to_save.default.", "")
                        if self.vllm_mode == "server" and self.accelerator.is_main_process:
                            self.vllm_client.update_named_param(name, param.data)
                        elif self.vllm_mode == "colocate":
                            llm_model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
                            llm_model.load_weights([(name, param.data)])
                self.model.unmerge_adapter()
        else:
            if self.is_fsdp_enabled:
                self._sync_fsdp_params_to_vllm(self.model)
            else:
                for name, param in self.model.named_parameters():
                    with gather_if_zero3([param]):
                        if self.vllm_mode == "server" and self.accelerator.is_main_process:
                            self.vllm_client.update_named_param(name, param.data)
                        elif self.vllm_mode == "colocate":
                            llm_model = self.llm.llm_engine.model_executor.driver_worker.model_runner.model
                            llm_model.load_weights([(name, param.data)])

        if self.vllm_mode == "server" and self.accelerator.is_main_process:
            self.vllm_client.reset_prefix_cache()
        elif self.vllm_mode == "colocate":
            self.llm.reset_prefix_cache()

    @profiling_decorator
    def _prepare_inputs(self, generation_batch):
        if not self.model.training:
            return self._generate_and_score_completions(generation_batch)
        self._step += 1

        # With num_iterations>1 the sampler repeats each batch and the repeats reuse
        # the rollouts of the first, so old_per_token_logps (from the pre-update
        # model) diverge from current logps → KL > 0. A repeat is known by its rows:
        # a run resumed between two repeats rolls the rest of that group out again.
        rows = repr(generation_batch)
        if self._buffered_inputs and rows == self._buffered_rows:
            return self._buffered_inputs.pop()

        result = self._generate_and_score_completions(generation_batch)
        self._buffered_rows = rows
        self._buffered_inputs = [result] * (self.num_iterations - 1)
        return result

    def _build_multimodal_cache(self, inputs):
        """Build multimodal cache from raw dataset rows for environment rollouts.

        Note: all videos in the batch are loaded into memory at once. Memory is bounded
        by the per-GPU batch size (num_generations * per_device_train_batch_size).
        An unreadable video leaves a None entry, which the environment turns into
        an empty zero-reward trajectory, so the caches stay aligned with `inputs`.
        """
        caches = []
        encoder = self.environment.encoder
        for x in inputs:
            video_path = os.path.join(self.video_root, x.get("video_path") or x["video"])
            try:
                video_data = load_video(video_path)
                embeddings = encoder.encode_video(video_path)
            except Exception as e:
                logger.warning(f"Failed to load video {video_path}: {e}; using an empty trajectory")
                caches.append(None)
                continue
            frames = video_data["frames"]
            fps = video_data["fps"]
            duration = video_data["duration"]

            question, options = question_and_options(x)
            question_emb = encoder.encode_text([question])

            cache = {
                "video": frames,
                "embedding": embeddings,
                "fps": fps,
                "duration": duration,
                "question": question,
                "options": options,
                "question_emb": question_emb,
            }
            caches.append(cache)
        if all(c is None for c in caches):
            raise RuntimeError("All videos in batch failed to load")
        return caches

    def _generate_and_score_completions(self, inputs):
        device = self.accelerator.device
        mode = "train" if self.model.training else "eval"

        # Generate via environment
        if self.environment is not None:
            if self.state.global_step != self._last_loaded_step:
                self._move_model_to_vllm()
                self._last_loaded_step = self.state.global_step

            sampling_params = SamplingParams(
                n=1,
                repetition_penalty=self.repetition_penalty,
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=-1 if self.top_k is None else self.top_k,
                min_p=0.0 if self.min_p is None else self.min_p,
                max_tokens=self.max_completion_length,
            )

            with profiling_context(self, "build_multimodal_cache"):
                multimodal_cache = self._build_multimodal_cache(inputs)

            if self.vllm_tensor_parallel_size > 1:
                orig_size = len(inputs)
                gathered_caches = [None for _ in range(self.vllm_tensor_parallel_size)]
                torch.distributed.all_gather_object(gathered_caches, multimodal_cache, group=self.tp_group)
                multimodal_cache = [c for sublist in gathered_caches for c in sublist]

            with profiling_context(self, "environment.generate"):
                belief_results = self.environment.generate(
                    None, multimodal_cache,
                    sampling_params=sampling_params,
                )

            generated_messages = [r["messages"] for r in belief_results]
            sampled = [r["sampled"] for r in belief_results]
            belief_results_meta = [
                {
                    "initial_entropy": r.get("initial_entropy", 0.0),
                    "final_entropy": r.get("final_entropy", 0.0),
                    "turns": r.get("turns", 0),
                    "per_turn_info": r.get("per_turn_info", []),
                    "stopping_info": r.get("stopping_info", {}),
                    "initial_max_belief": r.get("initial_max_belief", 0.0),
                    "initial_concentration": r.get("initial_concentration", 0.0),
                    "final_concentration": r.get("final_concentration", 0.0),
                    "route": r.get("route", "search"),
                    "n_eff": r.get("n_eff", 0.0),
                    "n_eff_ratio": r.get("n_eff_ratio", 0.0),
                }
                for r in belief_results
            ]

            if self.vllm_tensor_parallel_size > 1:
                local_rank_in_group = torch.distributed.get_rank(group=self.tp_group)
                tp_slice = slice(local_rank_in_group * orig_size, (local_rank_in_group + 1) * orig_size)
                generated_messages = generated_messages[tp_slice]
                sampled = sampled[tp_slice]
                belief_results_meta = belief_results_meta[tp_slice]

            # Each reply is scored as it was generated: the prompt of its turn, with
            # that turn's images, followed by the token ids vLLM sampled. The loss
            # covers exactly those ids, the stop token included when one was sampled.
            pad_id = self.processing_class.pad_token_id
            empty = torch.tensor([], dtype=torch.long, device=device)
            per_turn_data = []
            turn_lengths = []
            all_comp_ids = []
            all_prompt_ids = []
            all_prompt_masks = []

            for messages, samples in zip(generated_messages, sampled):
                turn_data = []
                for view, sample in zip(_build_per_turn_views(messages), samples, strict=True):
                    if not sample["token_ids"]:
                        continue
                    text = self.processing_class.apply_chat_template(
                        view[:-1], tokenize=False, add_generation_prompt=True,
                    )
                    img_inputs, vid_inputs = process_vision_info([view[:-1]])
                    enc = self.processing_class(
                        text=[text], images=img_inputs, videos=vid_inputs,
                        padding=False, return_tensors="pt", add_special_tokens=False,
                    )
                    enc = {k: v.to(device) if isinstance(v, torch.Tensor) else v
                           for k, v in enc.items()}
                    comp_ids = torch.tensor([sample["token_ids"]], dtype=torch.long, device=device)
                    turn_data.append({
                        "prompt_ids": enc["input_ids"], "prompt_mask": enc["attention_mask"],
                        "comp_ids": comp_ids, "comp_mask": torch.ones_like(comp_ids),
                        "mm": {k: v for k, v in enc.items() if k not in ["input_ids", "attention_mask"]},
                    })

                per_turn_data.append(turn_data)
                turn_lengths.append([len(sample["token_ids"]) for sample in samples])
                all_comp_ids.append(torch.cat([td["comp_ids"][0] for td in turn_data]) if turn_data else empty)
                all_prompt_ids.append(turn_data[0]["prompt_ids"][0] if turn_data else empty)
                all_prompt_masks.append(turn_data[0]["prompt_mask"][0] if turn_data else empty)

            completion_ids = pad(all_comp_ids, padding_value=pad_id)
            completion_mask = pad([torch.ones_like(ids) for ids in all_comp_ids], padding_value=0)
            prompt_ids = pad(all_prompt_ids, padding_value=pad_id, padding_side="left")
            prompt_mask = pad(all_prompt_masks, padding_value=0, padding_side="left")
            multimodal_inputs = {}
            # A rollout is truncated when one of its replies ran into the token limit.
            truncated = torch.tensor(
                [any(sample["finish_reason"] == "length" for sample in samples) for samples in sampled],
                dtype=torch.bool, device=device,
            )

            prompt_completion_ids = torch.cat([prompt_ids, completion_ids], dim=1)
            prompt_completion_mask = torch.cat([prompt_mask, completion_mask], dim=1)
            prompts_text = [x["question"] for x in inputs]

        else:
            # Standard single-turn generation (no environment)
            prompts = [x["messages"] for x in inputs]
            prompts_text = [
                self.processing_class.apply_chat_template(x, tokenize=False, add_generation_prompt=True)
                for x in prompts
            ]
            images, videos = process_vision_info(prompts)
            prompt_inputs = self.processing_class(
                text=deepcopy(prompts_text),
                images=images,
                videos=videos,
                padding=True,
                return_tensors="pt",
                padding_side="left",
                add_special_tokens=False,
            )
            prompt_inputs = super()._prepare_inputs(prompt_inputs)
            prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]
            multimodal_inputs = {
                k: v for k, v in prompt_inputs.items() if k not in ["input_ids", "attention_mask"]
            }

            with unwrap_model_for_generation(
                self.model_wrapped, self.accelerator,
                gather_deepspeed3_params=self.args.ds3_gather_for_generation,
            ) as unwrapped_model:
                with (
                    FSDP.summon_full_params(self.model_wrapped, recurse=False)
                    if self.is_fsdp_enabled else nullcontext()
                ):
                    prompt_completion_ids = unwrapped_model.generate(
                        prompt_ids, attention_mask=prompt_mask,
                        generation_config=self.generation_config,
                        **multimodal_inputs,
                    )
            prompt_length = prompt_ids.size(1)
            prompt_ids = prompt_completion_ids[:, :prompt_length]
            completion_ids = prompt_completion_ids[:, prompt_length:]
            belief_results_meta = None
            generated_messages = None

        if self.environment is None:
            # Mask after EOS
            is_eos = completion_ids == self.processing_class.eos_token_id
            eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
            eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
            sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
            completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()
            truncated = ~is_eos.any(dim=1)

        if self.mask_truncated_completions:
            completion_mask = completion_mask * (~truncated).unsqueeze(1).int()

        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)

        with torch.no_grad():
            if self.num_iterations > 1 or self.args.steps_per_generation > self.args.gradient_accumulation_steps or self.beta != 0.0:
                if self.environment is not None and per_turn_data:
                    old_per_token_logps = self._get_per_token_logps_multiturn(
                        self.model, per_turn_data,
                    )
                else:
                    old_per_token_logps = self._get_per_token_logps(
                        self.model, prompt_completion_ids, attention_mask,
                        multimodal_inputs, logits_to_keep,
                    )
            else:
                old_per_token_logps = None

        completions_text = self.processing_class.batch_decode(completion_ids, skip_special_tokens=True)
        if self.environment is None and is_conversational(inputs[0]):
            completions = []
            for prompt, completion in zip(prompts, completions_text):
                bootstrap = prompt.pop()["content"] if prompt[-1]["role"] == "assistant" else ""
                completions.append([{"role": "assistant", "content": bootstrap + completion}])
        else:
            completions = completions_text

        # Compute rewards
        rewards_per_func = torch.zeros(len(inputs), len(self.reward_funcs), device=device)
        for i, (reward_func, reward_processing_class, reward_func_name) in enumerate(
            zip(self.reward_funcs, self.reward_processing_classes, self.reward_func_names)
        ):
            with profiling_context(self, reward_func_name):
                if isinstance(reward_func, nn.Module):
                    if is_conversational(inputs[0]):
                        messages = [{"messages": p + c} for p, c in zip(prompts, completions)]
                        texts = [apply_chat_template(x, reward_processing_class)["text"] for x in messages]
                    else:
                        texts = [p + c for p, c in zip(prompts, completions)]
                    reward_inputs = reward_processing_class(
                        text=texts, return_tensors="pt", padding=True,
                        padding_side="right", add_special_tokens=False,
                    )
                    reward_inputs = super()._prepare_inputs(reward_inputs)
                    with torch.inference_mode():
                        rewards_per_func[:, i] = reward_func(**reward_inputs).logits[:, 0]
                else:
                    exclude = {"prompt", "completion", "messages", "multimodal_cache", "video_path", "video"}
                    keys = [k for k in inputs[0] if k not in exclude]
                    reward_kwargs = {key: [example[key] for example in inputs] for key in keys}
                    if "answer" in reward_kwargs and "target" not in reward_kwargs:
                        reward_kwargs["target"] = reward_kwargs.pop("answer")
                    # A row with options is multiple choice whatever else it declares;
                    # without options it is open-ended unless it names its own type.
                    parsed = [question_and_options(example) for example in inputs]
                    reward_kwargs["question"] = [question for question, _ in parsed]
                    reward_kwargs["options"] = [options for _, options in parsed]
                    reward_kwargs["question_type"] = [
                        "multiple_choice" if options
                        else example.get("question_type") or example.get("type") or "open_ended"
                        for example, (_, options) in zip(inputs, parsed)
                    ]
                    if self.environment is not None:
                        reward_kwargs["messages_batch"] = generated_messages
                        reward_kwargs["belief_results_batch"] = belief_results_meta
                    else:
                        reward_kwargs["messages_batch"] = [[{"role": "assistant", "content": c}] for c in completions_text]
                    output_reward_func = reward_func(**reward_kwargs)
                    output_reward_func = [r if r is not None else torch.nan for r in output_reward_func]
                    rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)

        if torch.isnan(rewards_per_func).all(dim=1).any():
            warnings.warn("All reward functions returned None for some samples.")

        rewards_per_func = gather(rewards_per_func)
        rewards = (rewards_per_func * self.reward_weights.to(device).unsqueeze(0)).nansum(dim=1)

        batch_size = len(inputs)
        process_slice = slice(
            self.accelerator.process_index * batch_size,
            (self.accelerator.process_index + 1) * batch_size,
        )

        if self.use_belief_advantages and belief_results_meta is not None:
            # TD-Belief: per-turn GAE advantages + group normalization on top. Groups are
            # formed within this process, so its batch must hold whole groups.
            G = self.num_generations
            if batch_size % G:
                raise ValueError(
                    f"TD-Belief advantages are normalised per process: the per-process batch "
                    f"({batch_size}) must be a multiple of num_generations ({G})."
                )
            local_rewards = rewards[process_slice]
            per_token_adv = self._compute_belief_advantages(
                local_rewards, belief_results_meta, turn_lengths, completion_ids.size(1),
            )
            # Group-normalize across G rollouts per prompt.
            num_prompts = batch_size // G
            for p in range(num_prompts):
                sl = slice(p * G, (p + 1) * G)
                # In float64: the float32 mean of equal values is off by a rounding
                # error, which the division would turn into a signal of order one.
                group_adv = per_token_adv[sl].double()
                masked_vals = group_adv[completion_mask[sl].bool()]
                if masked_vals.numel() > 1:
                    std_a = masked_vals.std()
                    if std_a <= 1e-6 * masked_vals.abs().max():
                        # The rollouts are tied, so none is preferred.
                        per_token_adv[sl] = 0.0
                    else:
                        per_token_adv[sl] = ((group_adv - masked_vals.mean()) / (std_a + 1e-8)).float()
            advantages = per_token_adv
        else:
            # Standard GRPO: group-mean advantages
            mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
            std_grouped_rewards = rewards.view(-1, self.num_generations).std(dim=1)
            mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
            std_grouped_rewards = std_grouped_rewards.repeat_interleave(self.num_generations, dim=0)
            advantages = rewards - mean_grouped_rewards
            if self.scale_rewards:
                advantages = advantages / (std_grouped_rewards + 1e-4)
            advantages = advantages[process_slice]

        # Metrics. Gathered with gather, not gather_for_metrics: the latter trims the last
        # batch of an epoch to the dataset remainder, which counts prompts while a batch
        # holds rollouts.
        if mode == "train":
            self.state.num_input_tokens_seen += gather(attention_mask.sum()).sum().item()
        self._metrics[mode]["num_tokens"] = [self.state.num_input_tokens_seen]

        agg_completion_mask = gather(completion_mask.sum(1))
        self._metrics[mode]["completions/mean_length"].append(agg_completion_mask.float().mean().item())
        self._metrics[mode]["completions/min_length"].append(agg_completion_mask.float().min().item())
        self._metrics[mode]["completions/max_length"].append(agg_completion_mask.float().max().item())

        agg_terminated_with_eos = gather(~truncated)
        term_completion_mask = agg_completion_mask[agg_terminated_with_eos]
        clipped_ratio = 1 - len(term_completion_mask) / len(agg_completion_mask)
        self._metrics[mode]["completions/clipped_ratio"].append(clipped_ratio)
        if len(term_completion_mask) == 0:
            term_completion_mask = torch.zeros(1, device=device)
        self._metrics[mode]["completions/mean_terminated_length"].append(term_completion_mask.float().mean().item())

        for i, name in enumerate(self.reward_func_names):
            self._metrics[mode][f"rewards/{name}/mean"].append(torch.nanmean(rewards_per_func[:, i]).item())
            self._metrics[mode][f"rewards/{name}/std"].append(nanstd(rewards_per_func[:, i]).item())
        grouped_rewards = rewards.view(-1, self.num_generations)
        self._metrics[mode]["reward"].append(grouped_rewards.mean(dim=1).mean().item())
        self._metrics[mode]["reward_std"].append(grouped_rewards.std(dim=1).mean().item())

        # Belief-specific metrics
        if belief_results_meta is not None:
            initial_entropies = [r["initial_entropy"] for r in belief_results_meta]
            final_entropies = [r["final_entropy"] for r in belief_results_meta]
            turns = [r["turns"] for r in belief_results_meta]
            entropy_drops = [h0 - ht for h0, ht in zip(initial_entropies, final_entropies)]
            self._metrics[mode]["belief/initial_entropy_mean"].append(sum(initial_entropies) / max(len(initial_entropies), 1))
            self._metrics[mode]["belief/final_entropy_mean"].append(sum(final_entropies) / max(len(final_entropies), 1))
            self._metrics[mode]["belief/entropy_drop_mean"].append(sum(entropy_drops) / max(len(entropy_drops), 1))
            self._metrics[mode]["belief/turns_mean"].append(sum(turns) / max(len(turns), 1))
            concentrations = [r.get("final_concentration", 0.0) - r.get("initial_concentration", 0.0) for r in belief_results_meta]
            self._metrics[mode]["belief/concentration_gain_mean"].append(sum(concentrations) / max(len(concentrations), 1))
            calibrations = []
            for r in belief_results_meta:
                pti = r.get("per_turn_info", [])
                if pti:
                    calibrations.append(sum(1.0 if t["agree"] else 0.0 for t in pti) / len(pti))
            if calibrations:
                self._metrics[mode]["belief/calibration_mean"].append(sum(calibrations) / len(calibrations))
            p_maxes = [r.get("stopping_info", {}).get("p_max", 0.0) for r in belief_results_meta]
            self._metrics[mode]["belief/stopping_confidence_mean"].append(sum(p_maxes) / max(len(p_maxes), 1))

        self._textual_logs["prompt"].extend(gather_object(prompts_text))
        self._textual_logs["completion"].extend(gather_object(completions_text))
        for i, name in enumerate(self.reward_func_names):
            self._textual_logs["rewards"][name].extend(rewards_per_func[:, i].tolist())

        return {
            "prompt_ids": prompt_ids,
            "prompt_mask": prompt_mask,
            "completion_ids": completion_ids,
            "completion_mask": completion_mask,
            "advantages": advantages,
            "old_per_token_logps": old_per_token_logps,
            "multimodal_inputs": multimodal_inputs,
            "per_turn_data": per_turn_data if self.environment is not None else None,
        }

    def _compute_belief_advantages(self, rewards, belief_results_meta, turn_lengths, seq_len):
        """Per-token GAE advantages with the belief entropy as baseline.

        Returns a [batch, seq_len] tensor in which the tokens of reply t carry
        A_t. The answer reply shares the advantage of the last observation.
        A group whose rollouts all earn the same reward gets no advantage.
        """
        from belief_search.rewards import compute_gae_advantages

        # Normalized within the group first: a raw reward is small next to the
        # entropies, and the advantages would follow the number of turns instead.
        groups = rewards.double().view(-1, self.num_generations)
        normalized = (groups - groups.mean(dim=1, keepdim=True)) / (groups.std(dim=1, keepdim=True) + 1e-4)
        turn_advantages = compute_gae_advantages(
            normalized.flatten().tolist(), belief_results_meta,
            gae_lambda=self.gae_lambda,
            gae_gamma=self.gae_gamma,
        )

        per_token_adv = torch.zeros(len(turn_lengths), seq_len, device=rewards.device)
        for b, (lengths, advs) in enumerate(zip(turn_lengths, turn_advantages)):
            start = 0
            for t, length in enumerate(lengths):
                per_token_adv[b, start:start + length] = advs[min(t, len(advs) - 1)]
                start += length

        # Equal rewards prefer none of the rollouts, but the entropies alone would
        # still favour the short searches.
        tied = torch.isclose(groups, groups[:, :1]).all(dim=1)
        per_token_adv[tied.repeat_interleave(self.num_generations)] = 0.0
        return per_token_adv

    @profiling_decorator
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("BeliefGRPOTrainer does not support returning outputs")
        if self.use_liger_loss:
            unwrapped_model = self.accelerator.unwrap_model(model)
            return self._forward_redirection(model, unwrapped_model, self._compute_liger_loss, unwrapped_model, inputs)
        return self._compute_loss(model, inputs)

    def _compute_liger_loss(self, unwrapped_model, inputs):
        if inputs.get("per_turn_data"):
            raise NotImplementedError("Liger loss not supported with per-turn multimodal tokenization")
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)

        ref_per_token_logps = None
        if self.beta != 0.0:
            ref_per_token_logps = inputs["old_per_token_logps"]

        last_hidden_state = unwrapped_model.model(
            input_ids=input_ids, attention_mask=attention_mask,
        ).last_hidden_state
        last_hidden_state = last_hidden_state[:, :-1, :]
        if logits_to_keep is not None:
            last_hidden_state = last_hidden_state[:, -logits_to_keep:, :]

        adv = inputs["advantages"]
        if adv.dim() == 2:
            # Liger expects scalar advantages; use mean over masked tokens as fallback
            adv = (adv * completion_mask).sum(-1) / completion_mask.sum(-1).clamp(min=1.0)
        loss, metrics = self.liger_grpo_loss(
            _input=last_hidden_state,
            lin_weight=unwrapped_model.lm_head.weight,
            selected_token_ids=completion_ids,
            attention_mask=completion_mask,
            advantages=adv,
            bias=unwrapped_model.lm_head.bias,
            old_per_token_logps=inputs["old_per_token_logps"],
            ref_per_token_logps=ref_per_token_logps,
        )

        mode = "train" if self.model.training else "eval"
        mean_kl = metrics[0] if self.beta != 0.0 else None
        clip_ratio = metrics[-1]
        if self.beta != 0.0:
            self._metrics[mode]["kl"].append(gather(mean_kl).mean().item())
        self._metrics[mode]["clip_ratio"].append(gather(clip_ratio).mean().item())
        return loss

    def _compute_loss(self, model, inputs):
        prompt_ids, prompt_mask = inputs["prompt_ids"], inputs["prompt_mask"]
        completion_ids, completion_mask = inputs["completion_ids"], inputs["completion_mask"]
        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)
        logits_to_keep = completion_ids.size(1)

        per_turn_data = inputs.get("per_turn_data")
        if per_turn_data:
            per_token_logps = self._get_per_token_logps_multiturn(model, per_turn_data)
        else:
            per_token_logps = self._get_per_token_logps(
                model, input_ids, attention_mask,
                multimodal_inputs=inputs["multimodal_inputs"],
                logits_to_keep=logits_to_keep,
            )

        if self.beta != 0.0:
            ref_per_token_logps = inputs["old_per_token_logps"]
            if ref_per_token_logps is None:
                ref_per_token_logps = per_token_logps.detach()
            per_token_kl = (
                torch.exp(ref_per_token_logps - per_token_logps) -
                (ref_per_token_logps - per_token_logps) - 1
            )

        advantages = inputs["advantages"]
        if advantages.dim() == 1:
            advantages = advantages.unsqueeze(1)  # [batch, 1] for broadcasting
        old_per_token_logps = (
            per_token_logps.detach() if inputs["old_per_token_logps"] is None
            else inputs["old_per_token_logps"]
        )
        coef_1 = torch.exp(per_token_logps - old_per_token_logps)
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon_low, 1 + self.epsilon_high)
        per_token_loss1 = coef_1 * advantages
        per_token_loss2 = coef_2 * advantages
        per_token_loss = -torch.min(per_token_loss1, per_token_loss2)
        if self.beta != 0.0:
            per_token_loss = per_token_loss + self.beta * per_token_kl

        if self.loss_type == "grpo":
            loss = ((per_token_loss * completion_mask).sum(-1) / completion_mask.sum(-1).clamp(min=1.0)).mean()
        elif self.loss_type == "bnpo":
            loss = (per_token_loss * completion_mask).sum() / completion_mask.sum().clamp(min=1.0)
        elif self.loss_type == "dr_grpo":
            loss = (per_token_loss * completion_mask).sum() / (per_token_loss.size(0) * self.max_completion_length)
        else:
            raise ValueError(f"Unknown loss type: {self.loss_type}")

        mode = "train" if self.model.training else "eval"
        if self.beta != 0.0:
            mean_kl = (per_token_kl * completion_mask).sum() / completion_mask.sum().clamp(min=1.0)
            self._metrics[mode]["kl"].append(gather(mean_kl).nanmean().item())

        is_low_clipped = (coef_1 < 1 - self.epsilon_low) & (advantages < 0)
        is_high_clipped = (coef_1 > 1 + self.epsilon_high) & (advantages > 0)
        is_region_clipped = is_low_clipped | is_high_clipped
        clip_ratio = (is_region_clipped * completion_mask).sum() / completion_mask.sum().clamp(min=1.0)
        self._metrics[mode]["clip_ratio/region_mean"].append(
            gather(clip_ratio).nanmean().item()
        )
        return loss

    def prediction_step(self, model, inputs, prediction_loss_only, ignore_keys=None):
        inputs = self._prepare_inputs(inputs)
        with torch.no_grad():
            with self.compute_loss_context_manager():
                loss = self.compute_loss(model, inputs)
            loss = loss.mean().detach()
        return loss, None, None

    def log(self, logs, start_time=None):
        mode = "train" if self.model.training else "eval"
        metrics = {key: sum(val) / len(val) for key, val in self._metrics[mode].items()}
        if mode == "eval":
            metrics = {f"eval_{key}": val for key, val in metrics.items()}
        logs = {**logs, **metrics}
        if version.parse(transformers.__version__) >= version.parse("4.47.0.dev0"):
            super().log(logs, start_time)
        else:
            super().log(logs)
        self._metrics[mode].clear()

        if self.accelerator.is_main_process and self.log_completions:
            if is_rich_available():
                print_prompt_completions_sample(
                    self._textual_logs["prompt"],
                    self._textual_logs["completion"],
                    self._textual_logs["rewards"],
                    self.state.global_step,
                    self.num_completions_to_print,
                )
            if self.args.report_to and "wandb" in self.args.report_to and wandb.run is not None:
                import pandas as pd
                table = {
                    "step": [str(self.state.global_step)] * len(self._textual_logs["prompt"]),
                    "prompt": self._textual_logs["prompt"],
                    "completion": self._textual_logs["completion"],
                    **self._textual_logs["rewards"],
                }
                df = pd.DataFrame(table)
                if self.wandb_log_unique_prompts:
                    df = df.drop_duplicates(subset=["prompt"])
                wandb.log({"completions": wandb.Table(dataframe=df)})

    def create_model_card(self, model_name=None, dataset_name=None, tags=None):
        if not self.is_world_process_zero():
            return
        base_model = getattr(self.model.config, "_name_or_path", None)
        if base_model and os.path.isdir(base_model):
            base_model = None
        tags = tags or []
        if isinstance(tags, str):
            tags = [tags]
        citation = textwrap.dedent("""\
            @article{zhihong2024deepseekmath,
                title        = {{DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models}},
                author       = {Zhihong Shao et al.},
                year         = 2024,
                eprint       = {arXiv:2402.03300},
            }
        """)
        model_card = generate_model_card(
            base_model=base_model, model_name=model_name,
            hub_model_id=self.hub_model_id, dataset_name=dataset_name,
            tags=tags,
            wandb_url=wandb.run.get_url() if is_wandb_available() and wandb.run is not None else None,
            comet_url=get_comet_experiment_url(),
            trainer_name="BeliefGRPO", trainer_citation=citation,
            paper_title="DeepSeekMath", paper_id="2402.03300",
        )
        model_card.save(os.path.join(self.args.output_dir, "README.md"))
