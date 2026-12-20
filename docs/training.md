# Training

[Install the GPU environment](../README.md#install), then prepare `data/train.jsonl` in the [question format](inference.md#question-format). Run all commands from the repository root. The examples start with [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct).

| Stage | Input | Output |
| --- | --- | --- |
| [Teacher distillation](#1-distil-teacher-traces) | Videos and training questions | `data/filtered.jsonl` |
| [Supervised fine-tuning](#2-supervised-fine-tuning) | Base model and filtered traces | `out/sft` |
| [GRPO](#3-grpo) | SFT checkpoint and original questions | `out/grpo` |

The [trainers](../belief_search/train.py) resume automatically from checkpoints in `--output_dir`. Choose new directories for independent runs. Adjust batch sizes and memory budgets to your hardware. Full fine-tuning may require multiple GPUs. The [DeepSpeed ZeRO configurations](../configs/) work with `--deepspeed`.

## 1. Distil teacher traces

Set `OPENAI_BASE_URL` and `OPENAI_API_KEY` for an OpenAI-compatible server hosting [Qwen3-VL-235B-A22B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-235B-A22B-Instruct). Pass `--model` if the server uses a different name. The teacher receives video frames and, after the preview, a reference-answer hint. The saved system prompt omits the hint. SigLIP and the evidence scorer run locally.

> [!WARNING]
> `--stage all` replaces `data/filtered_prefiltered.jsonl`, `data/filtered_traces.jsonl`, and `data/filtered.jsonl` in this example. To resume, run individual stages with explicit input and output paths.

```bash
python -m distil.pipeline --stage all \
    --input data/train.jsonl \
    --output data/filtered.jsonl \
    --video-root data/videos \
    --concurrency 4
```

The [pipeline](../distil/pipeline.py) runs three stages.

- `prefilter` removes multiple-choice questions the teacher can answer from four uniformly sampled frames. Open-ended questions pass through. Use `--skip-prefilter` to bypass this stage.
- `generate` saves the teacher's conversation, chunk metadata, and evidence. The teacher also judges open-ended answers. A missing Yes or No verdict counts as an error.
- `postfilter` checks correctness, observation turns, evidence quality, and reply format. It replaces the final file only after filtering finishes.

The first two stages resume by ID when invoked separately and stop if every example raises an error. All stages require at least one readable input row.

## 2. Supervised fine-tuning

Keep the videos and their `.feature_cache` files from distillation. The [dataset loader](../belief_search/dataset.py) reconstructs each conversation with the frames the teacher saw, including the answer turn.

```bash
python -m belief_search.train \
    --model_name_or_path Qwen/Qwen3-VL-8B-Instruct \
    --train_data_path data/filtered.jsonl \
    --video_root data/videos \
    --output_dir out/sft \
    --num_train_epochs 3 --learning_rate 2e-5 \
    --lr_scheduler_type cosine --warmup_ratio 0.03 \
    --per_device_train_batch_size 1 --gradient_checkpointing true \
    --report_to none
```

For prebuilt conversations, use a filename ending in `_prebuilt.jsonl` or `_perturn.jsonl`. Each row holds `{"messages": [...]}` with images embedded as base64 data URIs. You can omit `--video_root`. The loader rebuilds its adjacent `.index` file when the file size or modification time changes.

## 3. GRPO

Group relative policy optimization (GRPO) starts from `out/sft` and generates new search trajectories on the original questions. The [reward](method.md#training-signal) combines answer accuracy, uncertainty reduction, and reply format.

```bash
torchrun --standalone --nproc-per-node=1 -m belief_search.train grpo \
    --model_name_or_path out/sft \
    --train_data_path data/train.jsonl \
    --video_root data/videos \
    --output_dir out/grpo \
    --use_vllm true --vllm_mode colocate --steps_per_generation 1 \
    --num_generations 4 --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 --gradient_checkpointing true \
    --max_prompt_length 16384 --max_completion_length 512 \
    --num_train_epochs 2 --learning_rate 5e-7 \
    --report_to none
```

- **Batch size.** Keep colocated vLLM and `--steps_per_generation 1`. Each process must hold whole groups of rollouts, so its batch size must be a multiple of `--num_generations`. This example accumulates four batches of four rollouts per optimizer step.
- **Memory.** The two length flags sum to the rollout context limit. Allow room for image tokens, text, and the preview response. Tune `--vllm_gpu_memory_utilization` (default `0.3`) to leave space for training.
- **Routing.** Rollouts use search only by default. Pass `--global_threshold 0.63 --global_frames 128` to match inference.
- **Scoring.** Use [`--judge_url`](inference.md#search-and-scoring) for open-ended questions. Unreadable videos earn zero reward. Training stops when an entire batch is unreadable.

Keep the [pinned TRL version](../pyproject.toml) because the custom trainer uses its internals. After training, [evaluate the checkpoint](inference.md#checkpoints) on held-out questions.
