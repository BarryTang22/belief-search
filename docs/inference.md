# Inference

Follow the [installation steps](../README.md#install) and run commands from the repository root. Each GPU runs a full model replica alongside [SigLIP](https://huggingface.co/google/siglip-so400m-patch14-384) and [DeBERTa](https://huggingface.co/cross-encoder/nli-deberta-v3-large). Make sure the model weights are accessible on Hugging Face or cached locally.

## Question format

Save one JSON object per line. Both examples below refer to `data/videos/jump.mp4` when you pass `--video_root data/videos`.

```jsonl
{"id":"1","video":"jump.mp4","question":"Which country does the jumper represent?","options":["USA","NZL"],"answer":"B"}
{"id":"2","video":"jump.mp4","question":"What sport is shown?","answer":"High jump"}
```

- Give each **question** a stable, unique string `id`. Inference defaults to the zero-based row index if omitted and rejects duplicate IDs.
- For **multiple choice**, list `options` in order without letter prefixes. Use the correct uppercase letter as `answer`. The scorer accepts predictions by letter or by exact option text.
- For **open-ended questions**, omit `options` and supply the reference text in `answer`. Pass `--judge_url` for semantic evaluation. Without a judge, inference uses a token-overlap placeholder.

All stages accept inline choices on consecutive lines starting with `A.`, `B.` or `A)`, `B)` in the question. Explicit `options` take precedence. For compatibility across stages, use a top-level string `answer`. Inference also accepts a string `target` or nested `target.answer`, and distillation accepts the nested form.

## Checkpoints

The [quickstart](../README.md#run-inference) uses the base Qwen model to check the pipeline. To evaluate a trained model, point `--model_base` at a merged Hugging Face checkpoint containing the model and processor. For example, after [training](training.md) run the following command.

```bash
torchrun --standalone --nproc-per-node=1 -m belief_search.inference \
    --input_path data/questions.jsonl \
    --video_root data/videos \
    --model_base out/grpo \
    --save_path out/eval-grpo \
    --use_vllm
```

Use `torchrun` even on one GPU. It sets the environment variables for vLLM's external launcher. The [inference script](../belief_search/inference.py) sets vLLM's GPU memory budget to 90%.

For a LoRA adapter, install `peft`, omit `--use_vllm`, and pass the base model and adapter separately with `--model_base` and `--lora_checkpoint`. The Transformers backend merges them at load time.

## Search and scoring

| Flag | Default | What it controls |
| --- | --- | --- |
| `--global_threshold` | `0.63` | Set to `0` to force multi-turn search. See [routing](method.md#routing) for the decision rule. |
| `--global_frames` | `128` | Limit on frames in a single pass. The target is two per second, with a minimum of 32 when available and within the limit. |
| `--max_turns` | `8` | Search turns after the preview, including the answer turn. |
| `--scene_threshold` | `0.5` | Scene cut threshold in standard deviations below mean adjacent-frame similarity. Higher values produce fewer cuts. |
| `--judge_url` | Unset | OpenAI-compatible base URL for an open-ended judge served as `default`. |

## Outputs and resuming

With `--save_path out/eval`, each process appends to `out/eval/rank<N>.jsonl`. The merged file **`out/eval.jsonl`** contains one record per question in input order.

| Fields | Meaning |
| --- | --- |
| `prediction`, `correct`, `target` | Model answer, verdict, and reference answer |
| `route`, `turns` | Global or search route and number of search turns. Global answers take zero search turns. |
| `evidence_log`, `conversation` | Observations and scores, plus the dialogue with image placeholders. Logs number chunks from zero and prompts from one. |
| `initial_entropy`, `final_entropy` | Uncertainty over chunks in bits before and after search |

Rerun with the same output directory to retry failures and skip completed IDs, even if the number of processes changes. Unreadable videos and missing judge verdicts count as incorrect until retried. An interrupted final record is discarded on resume. The merge stops if a question has no record.

**Use a fresh output directory for each dataset, checkpoint, or configuration.** Resume checks IDs only. Inference rejects output paths that would overwrite the input.

## Video cache and dependencies

- Keep the video directory writable. The [video loader](../belief_search/video.py) saves decoded frames in `<video>.frame_cache` and embeddings in `<video>.feature_cache`. Remove both before rerunning if you replace the video or change the sampling rate, resolution, or encoder.
- Match FlashAttention 2 to the installed PyTorch and CUDA versions. If your platform lacks a [Decord](https://github.com/dmlc/decord) wheel, build Decord before installing the [project dependencies](../pyproject.toml).
