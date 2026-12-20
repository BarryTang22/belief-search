"""SFT and GRPO training entry points for belief-search VLM."""

import functools
import logging
import os
import sys
from dataclasses import dataclass, field

import torch
import datasets
import transformers
from transformers import AutoModelForVision2Seq, AutoProcessor, set_seed
from transformers.trainer_utils import get_last_checkpoint
from trl import ModelConfig, SFTConfig, ScriptArguments, SFTTrainer, TrlParser
from trl.trainer.grpo_config import GRPOConfig
from trl.trainer.utils import get_peft_config, get_quantization_config

from belief_search.dataset import BeliefSFTDataset, PrebuiltSFTDataset
from belief_search.qwen_vl_utils import process_vision_info
from belief_search.belief import NLIScorer
from belief_search.video import SiglipEncoder

logger = logging.getLogger(__name__)


def _setup_logging(training_args):
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    datasets.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()
    logger.warning(
        f"Process rank: {training_args.local_rank}, device: {training_args.device}, "
        f"n_gpu: {training_args.n_gpu}, "
        f"distributed: {bool(training_args.local_rank != -1)}, "
        f"bf16: {training_args.bf16}"
    )


def _find_last_checkpoint(training_args):
    last_checkpoint = None
    if os.path.isdir(training_args.output_dir):
        last_checkpoint = get_last_checkpoint(training_args.output_dir)
    if last_checkpoint is not None and training_args.resume_from_checkpoint is None:
        logger.info(f"Checkpoint detected, resuming at {last_checkpoint}")
    return last_checkpoint


def _init_encoder_outside_deepspeed(**encoder_kwargs) -> SiglipEncoder:
    """Init SigLIP outside ZeRO-3 context (which partitions all from_pretrained params)."""
    from transformers.integrations.deepspeed import (
        unset_hf_deepspeed_config, set_hf_deepspeed_config,
        _hf_deepspeed_config_weak_ref,
    )
    saved = _hf_deepspeed_config_weak_ref() if _hf_deepspeed_config_weak_ref else None
    unset_hf_deepspeed_config()
    encoder = SiglipEncoder(**encoder_kwargs)
    if saved is not None:
        set_hf_deepspeed_config(saved)
    return encoder


@dataclass
class BeliefSFTArgs(ScriptArguments):
    train_data_path: str = field(
        default=None, metadata={"help": "Path to filtered traces JSONL."},
    )
    eval_data_path: str | None = field(
        default=None, metadata={"help": "Path to eval traces JSONL."},
    )
    video_root: str = field(
        default="workdir/datasets", metadata={"help": "Root dir for video files."},
    )
    preview_frames_per_chunk: int = field(
        default=2, metadata={"help": "Preview frames per chunk."},
    )
    search_frames_per_chunk: int = field(
        default=8, metadata={"help": "Search frames per chunk."},
    )
    min_pixels: int = field(
        default=4 * 28 * 28, metadata={"help": "Min pixels per image for VLM processor."},
    )
    max_pixels: int = field(
        default=768 * 28 * 28, metadata={"help": "Max pixels per image for VLM processor."},
    )


def compute_non_assistant_mask(input_ids: torch.Tensor,
                               id_im_start: int, id_assistant: int) -> torch.Tensor:
    """Return mask where 1 = NON-assistant token (to set labels=-100).

    Identifies <|im_start|>assistant regions and marks everything else as masked.
    Same approach as TimeSearch-R's compute_tool_response_mask but inverted:
    we mask non-assistant (system, user, tool) regions.
    """
    is_im_start = input_ids == id_im_start
    region_id = is_im_start.int().cumsum(dim=1)
    region_id = region_id.clamp(max=input_ids.shape[1] - 1)

    next_is_assistant = torch.zeros_like(input_ids, dtype=torch.bool)
    next_is_assistant[:, :-1] = is_im_start[:, :-1] & (input_ids[:, 1:] == id_assistant)

    region_flag = torch.zeros_like(region_id)
    region_flag = region_flag.scatter_add(
        dim=1, index=region_id,
        src=next_is_assistant.int().to(region_flag.dtype),
    )
    is_assistant_region = region_flag.gather(dim=1, index=region_id)

    # 1 = non-assistant (mask out), 0 = assistant (train on)
    return (~is_assistant_region.bool()).int()


def collate_fn(examples: list[dict | None], processor=None) -> dict:
    """Tokenize and build labels with assistant-only loss masking."""
    examples = [ex for ex in examples if ex is not None]
    if not examples:
        raise ValueError("All examples in batch failed (returned None)")

    all_messages = [ex["messages"] for ex in examples]
    prompts_text = [
        processor.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False,
        )
        for msgs in all_messages
    ]

    images, videos = process_vision_info(all_messages)

    batch = processor(
        text=list(prompts_text),
        images=images,
        videos=videos,
        padding=True,
        return_tensors="pt",
    )

    labels = batch["input_ids"].clone()
    im_start_id = processor.tokenizer.convert_tokens_to_ids("<|im_start|>")
    assistant_id = processor.tokenizer.convert_tokens_to_ids("assistant")

    non_assistant_mask = compute_non_assistant_mask(labels, im_start_id, assistant_id)
    labels[non_assistant_mask == 1] = -100
    labels[labels == processor.tokenizer.pad_token_id] = -100

    image_token_id = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
    labels[labels == image_token_id] = -100
    if hasattr(processor, "video_token") and processor.video_token:
        video_token_id = processor.tokenizer.convert_tokens_to_ids(processor.video_token)
        labels[labels == video_token_id] = -100

    batch["labels"] = labels
    return batch


def sft_main():
    parser = TrlParser((BeliefSFTArgs, SFTConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()

    set_seed(training_args.seed)
    _setup_logging(training_args)
    last_checkpoint = _find_last_checkpoint(training_args)

    processor = AutoProcessor.from_pretrained(
        model_args.model_name_or_path,
        trust_remote_code=model_args.trust_remote_code,
        min_pixels=script_args.min_pixels,
        max_pixels=script_args.max_pixels,
    )
    if hasattr(processor.tokenizer, "pad_token") and processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token

    def _load_dataset(path):
        if path.endswith("_prebuilt.jsonl") or path.endswith("_perturn.jsonl"):
            return PrebuiltSFTDataset(path)
        return BeliefSFTDataset(
            path, script_args.video_root,
            preview_frames_per_chunk=script_args.preview_frames_per_chunk,
            search_frames_per_chunk=script_args.search_frames_per_chunk,
        )

    train_dataset = _load_dataset(script_args.train_data_path)
    eval_dataset = None
    if script_args.eval_data_path:
        eval_dataset = _load_dataset(script_args.eval_data_path)

    quantization_config = get_quantization_config(model_args)
    peft_config = get_peft_config(model_args)

    model_init_kwargs = training_args.model_init_kwargs or {}
    model_init_kwargs["attn_implementation"] = "flash_attention_2"
    model_init_kwargs["torch_dtype"] = torch.bfloat16
    if quantization_config is not None:
        model_init_kwargs["quantization_config"] = quantization_config

    model = AutoModelForVision2Seq.from_pretrained(
        model_args.model_name_or_path, **model_init_kwargs,
    )
    if training_args.gradient_checkpointing:
        model.config.use_cache = False

    training_args.dataset_kwargs = {"skip_prepare_dataset": True}
    training_args.remove_unused_columns = False

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processor.tokenizer,
        data_collator=functools.partial(collate_fn, processor=processor),
        peft_config=peft_config,
    )

    checkpoint = None
    if training_args.resume_from_checkpoint is not None:
        checkpoint = training_args.resume_from_checkpoint
    elif last_checkpoint is not None:
        checkpoint = last_checkpoint

    logger.info("*** Train ***")
    train_result = trainer.train(resume_from_checkpoint=checkpoint)
    metrics = train_result.metrics
    metrics["train_samples"] = len(train_dataset)
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    logger.info("*** Save model ***")
    trainer.save_model(training_args.output_dir)
    processor.save_pretrained(training_args.output_dir)
    logger.info(f"Model saved to {training_args.output_dir}")

    if trainer.accelerator.is_main_process:
        trainer.model.config.use_cache = True
        trainer.model.config.save_pretrained(training_args.output_dir)


@dataclass
class BeliefGRPOArgs(ScriptArguments):
    train_data_path: str = field(
        default=None, metadata={"help": "QA annotation JSONL (id, video, question, options, answer)."},
    )
    video_root: str = field(
        default="workdir/datasets", metadata={"help": "Root dir for video files."},
    )
    use_belief_advantages: bool = field(
        default=True, metadata={"help": "Use belief entropy as per-turn GAE advantage baseline."},
    )
    gae_lambda: float = field(
        default=0.95, metadata={"help": "GAE lambda for TD-Belief advantages."},
    )
    gae_gamma: float = field(
        default=1.0, metadata={"help": "GAE gamma (discount factor)."},
    )
    judge_url: str = field(
        default="", metadata={"help": "URL for LLM judge server (e.g. http://node:8001/v1)."},
    )
    global_threshold: float = field(
        default=0.0, metadata={"help": "Global-routing threshold on coverage + 2*sim_mean "
                                       "(0 = search only; inference uses 0.63)."},
    )
    global_frames: int = field(
        default=32, metadata={"help": "Number of DPP frames for global path."},
    )


def grpo_main():
    from belief_search.environment import BeliefVideoInteraction
    from belief_search.grpo_trainer import BeliefGRPOTrainer
    from belief_search.rewards import reward_functions
    from belief_search.rewards import reward_weights as default_reward_weights

    parser = TrlParser((BeliefGRPOArgs, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()

    if training_args.reward_weights is None:
        training_args.reward_weights = default_reward_weights
    training_args.use_belief_advantages = script_args.use_belief_advantages
    training_args.gae_lambda = script_args.gae_lambda
    training_args.gae_gamma = script_args.gae_gamma

    if script_args.judge_url:
        from belief_search.rewards import Qwen3Judge, set_judge
        set_judge(Qwen3Judge(base_url=script_args.judge_url))
        logger.info("LLM judge initialized: %s", script_args.judge_url)

    set_seed(training_args.seed)
    _setup_logging(training_args)
    last_checkpoint = _find_last_checkpoint(training_args)

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = f"cuda:{local_rank}"
    encoder = _init_encoder_outside_deepspeed(device=device)
    scorer = NLIScorer(device=device)

    environment = BeliefVideoInteraction(
        encoder=encoder,
        scorer=scorer,
        max_turns=8,
        max_new_tokens_per_turn=512,
        preview_max_tokens=768,
        global_threshold=script_args.global_threshold,
        global_frames=script_args.global_frames,
    )

    train_dataset = datasets.load_dataset(
        "json", data_files=script_args.train_data_path, split="train",
    )

    training_args.remove_unused_columns = False
    training_args.dataloader_num_workers = 0

    trainer = BeliefGRPOTrainer(
        model=model_args.model_name_or_path,
        reward_funcs=reward_functions,
        args=training_args,
        train_dataset=train_dataset,
        environment=environment,
        video_root=script_args.video_root,
    )

    checkpoint = None
    if training_args.resume_from_checkpoint is not None:
        checkpoint = training_args.resume_from_checkpoint
    elif last_checkpoint is not None:
        checkpoint = last_checkpoint

    logger.info("*** GRPO Train ***")
    train_result = trainer.train(resume_from_checkpoint=checkpoint)
    metrics = train_result.metrics
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    logger.info("*** Save model ***")
    trainer.save_model(training_args.output_dir)
    logger.info(f"Model saved to {training_args.output_dir}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "grpo":
        sys.argv = sys.argv[:1] + sys.argv[2:]
        grpo_main()
    else:
        sft_main()
