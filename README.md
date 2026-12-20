# BeliefSearch

**[The VLM as Sensor: Bayesian Active Search for Long Video Understanding](https://openreview.net/forum?id=LVgNulVpKE)** · NeurIPS 2026

Chong Tang, Sannara Ek, Dirk Koch, Robert Mullins, Alex Weddell, Jagmohan Chauhan

BeliefSearch answers questions about long videos. A vision-language model (VLM) describes what it sees in a few frames. A Bayesian controller uses those descriptions to update a probability distribution over video segments and choose where to look next. When one pass offers enough coverage, the controller sends frames from the whole video to the VLM for a direct answer.

[Try the controller](#try-the-controller-on-cpu) · [Run inference](#run-inference) · [Train a model](#train-a-model) · [Implementation notes](#implementation-notes) · [Citation](#citation)

This repository contains the controller, video processing, teacher distillation, supervised fine-tuning (SFT), group relative policy optimization (GRPO), and evaluation code. **Videos, annotations, distilled traces, and trained weights are not bundled.** You can try the pipeline with the base Qwen model. Evaluating the trained method requires a fine-tuned checkpoint.

## Try the controller on CPU

From a fresh clone, use Python 3.10 or newer. This example needs only PyTorch and Pillow. It uses synthetic embeddings and two simulated evidence scores, so it downloads no model weights.

```bash
git clone https://github.com/BarryTang22/belief-search.git
cd belief-search
python -m pip install torch Pillow
```

```python
import torch
from belief_search.belief import condition_on_question

engine = condition_on_question(
    question_emb=torch.tensor([0.8, 0.6, 0.0]),
    chunk_embeddings=torch.eye(3),
    chunk_ranges=[(0, 10), (10, 20), (20, 30)],  # seconds
)

for score in (-2.0, 3.0):
    chunk = engine.select_next()
    engine.mark_searched(chunk.idx)
    engine.update([{"chunk": chunk.idx, "score": score}])
    print(chunk.idx, [round(c.belief, 3) for c in engine.chunks])

print(engine.get_nudge(consecutive_noise=0))
```

The first observation moves probability away from chunk 0. The controller then chooses chunk 1, where positive evidence concentrates the belief enough to request an answer.

```text
0 [0.16, 0.58, 0.259]
1 [0.013, 0.965, 0.021]
Belief has converged. Output <answer> now.
```

## How it works

[SigLIP](https://huggingface.co/google/siglip-so400m-patch14-384) embeds the question and video frames. The controller turns question–scene similarities into a probability distribution, then repeatedly merges the adjacent pair with the lowest combined probability. The target chunk count is `max(3, round(sqrt(N_eff)))`, where `N_eff` is the effective number of scenes under the prior.

With `n` scenes before merging and mean question–scene similarity `s`, the controller takes the global route when `min(1, 32 / n) + 2 * s > 0.63`. Both routes use a question-conditioned determinantal point process (DPP) to select relevant, diverse frames.

| Route | Frames shown to the VLM | Model response |
| --- | --- | --- |
| Global | Up to 128 frames across the video by default | One final answer |
| Search preview | Up to two frames per chunk | A declarative hypothesis and short chunk labels |
| Search turn | Up to eight frames from the highest-probability unvisited chunk | An observation or a final answer |

A frozen [DeBERTa](https://huggingface.co/cross-encoder/nli-deberta-v3-large) natural language inference (NLI) model compares each observation with the hypothesis. The scorer divides the logits by three and clips the entailment log odds to `[-5, 5]`. Positive evidence boosts only the observed chunk. Negative evidence also affects nearby or visually similar chunks. The controller renormalizes the distribution after every update.

[Search prompts](belief_search/prompts.py) carry the preview exchange and a text summary of previous observations. Preview images remain visible for the first search turn. The controller requests an answer after five consecutive non-positive scores or when entropy falls below 70% of its maximum. The model can still return an observation. See [implementation notes](#implementation-notes) for the practical consequences.

## Run inference

### Install the GPU environment

Use a separate Linux environment with Python 3.10+, an NVIDIA GPU, and a CUDA-compatible PyTorch build. Memory requirements depend on the checkpoint and image budget.

```bash
# From the repository root
python -m pip install -e .
python -m pip install flash-attn --no-build-isolation
```

[Project dependencies](pyproject.toml) include Transformers `>=4.57,<5`, TRL `==0.18.0`, and vLLM `>=0.11`. The custom trainer uses TRL internals. FlashAttention 2 must match the local PyTorch and CUDA build. If a Decord wheel is unavailable for your platform, build [Decord](https://github.com/dmlc/decord) first. Hugging Face model IDs require access to the weights or an existing local cache.

### Prepare questions

Save one JSON object per line in `data/questions.jsonl`. These two examples both resolve to `data/videos/kitchen.mp4` with the video root used below.

```jsonl
{"id":"kitchen-1","video":"kitchen.mp4","question":"What does the cook pick up first?","options":["A cup","A phone","A book","Keys"],"answer":"B"}
{"id":"kitchen-2","video":"kitchen.mp4","question":"What is the cook making?","answer":"A vegetable stir-fry"}
```

- Use a stable, unique string `id` for each **question**. Several questions may share a video. Inference falls back to the zero-based record index when the ID is missing and rejects an input with repeated IDs.
- Supply `options` in display order without letter prefixes. Use a single uppercase letter in `answer` for multiple choice. For open-ended questions, omit `options` and supply the reference text.
- Use explicit `options` and a top-level string `answer` across stages. Every stage also reads inline choices: at least two consecutive question lines labeled in order, such as `A. ...` then `B. ...`, or `A) ...` then `B) ...`, are taken out of the question and used as the options. Explicit `options` take precedence. A row with options is always scored as multiple choice. Inference also accepts a string `target` or nested `target.answer`, and distillation accepts the nested form.

The video directory must be writable. Decoded frames and SigLIP embeddings are stored beside each video as `<video>.frame_cache` and `<video>.feature_cache`. Regenerate **both** if you replace a video or change the sampling rate, resolution, or encoder. Cache filenames do not encode those settings.

### Evaluate a checkpoint

Run from the repository root. The example uses the base model to check the pipeline. For a trained model, set `MODEL` to a merged Hugging Face checkpoint containing the model and processor, such as `out/grpo`, and choose a new output directory.

```bash
MODEL=Qwen/Qwen3-VL-8B-Instruct
torchrun --standalone --nproc-per-node=1 -m belief_search.inference \
    --input_path data/questions.jsonl \
    --video_root data/videos \
    --model_base "$MODEL" \
    --save_path out/eval \
    --use_vllm
```

`torchrun` sets the rank and rendezvous variables for vLLM's external launcher. This example uses one GPU. vLLM reserves a 90% memory budget, and SigLIP and the NLI scorer also run on that GPU.

| Flag | Default | Effect |
| --- | --- | --- |
| `--global_threshold` | `0.63` | Set to `0` for search only. The routing formula always uses 32 as its coverage reference. |
| `--global_frames` | `128` | Maximum number of frames on the global path, which takes two per second of video and at least 32 where this limit allows. |
| `--max_turns` | `8` | Maximum search turns after the preview, including the answer turn. |
| `--scene_threshold` | `0.5` | Standard deviations below the video's mean adjacent-frame cosine similarity. |
| `--judge_url` | unset | OpenAI-compatible base URL for an open-ended judge served as `default`. |
| `--lora_checkpoint` | unset | Load and merge an adapter with `peft` on the Transformers path. Omit `--use_vllm` for this mode. |

**Open-ended scoring** uses token overlap when no judge is configured. The example above uses that placeholder for the second question. For meaningful open-ended evaluation, supply a judge and record its model and settings. Multiple-choice scoring compares option letters. A reply names an option by its letter or by that option's exact text.

### Inspect the output

Inference appends records to `out/eval/rank0.jsonl` and merges them into `out/eval.jsonl` in input order. The merged file contains one record per input ID. A successful record includes the prediction, correctness, route, turn count, initial and final entropy in bits, evidence log, and conversation with image placeholders. Global records have zero search turns. Chunk IDs in logs start at zero, while prompts number chunks from one.

Rerunning the command skips the IDs completed in the `rank<N>.jsonl` files of the output directory and retries records that ended in an error: an unreadable video, or a judge that failed to answer Yes or No. These count as incorrect until a rerun completes them. A record cut short by an interruption is discarded, and its question runs again. With several processes, each question runs on one of them, and a rerun may use a different number of processes. If an input ID still has no record after the merge, inference stops with an error instead of reporting accuracy. Use a fresh `--save_path` when changing data, checkpoints, or settings. Inference refuses a `--save_path` whose output files would include the input file.

To evaluate on a benchmark, convert its annotations to the schema above and use a separate output directory for each dataset.

## Train a model

The student starts from [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct). Prepare `data/train.jsonl` using the [question format](#prepare-questions). The [distillation pipeline](distil/pipeline.py) produces SFT examples. GRPO starts from the SFT checkpoint and takes the original questions as input. Both stages use the [training entry point](belief_search/train.py). Adapt the example batch sizes, memory budgets, and distributed settings to your hardware.

### 1. Distil teacher traces

Set `OPENAI_BASE_URL` and `OPENAI_API_KEY` for an OpenAI-compatible server hosting [Qwen3-VL-235B-A22B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-235B-A22B-Instruct). The teacher receives video frames and, after the initial preview, a reference-answer hint. The saved system prompt excludes the hint. Trace generation also runs SigLIP and the NLI scorer locally.

```bash
python -m distil.pipeline --stage all \
    --input data/train.jsonl \
    --output data/filtered.jsonl \
    --video-root data/videos \
    --concurrency 4
```

- `prefilter` removes multiple-choice questions the teacher can answer from four uniformly sampled frames. Open-ended questions skip this check. Use `--skip-prefilter` to bypass it entirely.
- `generate` runs teacher search and records the conversation, chunk metadata, and evidence. The teacher judges open-ended answer equivalence. An example whose check returns neither Yes nor No counts as an error.
- `postfilter` checks correctness, observation turns, evidence quality, and formatting. Each reply must consist of its tags only.

**The combined command replaces existing files** at `data/filtered_prefiltered.jsonl`, `data/filtered_traces.jsonl`, and the final output path. It refuses to start when the input is one of the files it would replace. Run `--stage prefilter` or `--stage generate` separately with explicit input and output paths to resume from saved IDs. Both stages count examples that raised an error separately from questions the teacher filtered or could not complete, and stop when every example raised an error. Every stage stops when its input has no readable row. The final output is replaced only once `postfilter` has finished. Use `--model` if your server exposes a different model name.

### 2. Fine-tune on the filtered traces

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

Raw traces require the videos and the `.feature_cache` files from distillation. Files ending in `_prebuilt.jsonl` or `_perturn.jsonl` instead supply one `{"messages": [...]}` object per line, with images embedded as base64 data URIs. These files need no video root. Their row offsets are kept in a `.index` file next to them, which is rebuilt when the file's size or modification time changes. The warmup fraction above is an example.

### 3. Train with GRPO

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

- Use colocated vLLM and one step per generation. Each process must hold whole groups of rollouts, so its batch size must be a multiple of `--num_generations`. The example accumulates four batches of four rollouts per optimizer step.
- The rollout context limit is the sum of the two length flags. Allow room for image tokens, text, and the preview response. Adjust `--vllm_gpu_memory_utilization` (default `0.3`) to leave room for training. Full fine-tuning may require multiple GPUs. [DeepSpeed ZeRO configurations](configs/) are available for `--deepspeed`.
- Rollouts use search only by default. Set `--global_threshold 0.63 --global_frames 128` to use the inference routing settings. Pass `--judge_url` for open-ended rewards. Validate video paths before training. Rollouts of an unreadable video are empty and earn no reward, and training stops when a batch has no readable video.
- Both trainers look for checkpoints in `--output_dir` and resume automatically. Use a new directory for independent runs. The examples disable external experiment reporting.

## Implementation notes

The [paper](https://openreview.net/forum?id=LVgNulVpKE) describes the method. These notes cover how the code behaves when you run or extend it.

| Component | Behavior |
| --- | --- |
| [Sampling and scenes](belief_search/video.py) | Sampling targets 2 fps with a 2,048-frame cap. A one-hour video averages about 0.57 fps. Scene detection uses a video-relative cutoff and four-frame minimum spacing between cuts. Preview and search use the same cached images at different sampling densities. |
| [Search and stopping](belief_search/environment.py) | Entropy and noise thresholds add instructions to the next prompt. They do not force termination. An observation that lacks only its closing tag still counts, and any other reply without a usable tag ends the search. If no final answer is emitted, [inference](belief_search/inference.py) takes the latest available tentative answer or returns `null`. Greedy decoding can still vary because the [controller](belief_search/belief.py) breaks probability ties randomly. |
| [Trace replay](belief_search/dataset.py) | The raw SFT loader rebuilds each trace as one full conversation with the current prompt templates. Every turn, including the answer turn, shows the chunk and frames the [teacher](distil/agent.py) saw. |
| [Reward](belief_search/rewards.py) | For initial entropy of at least `1e-6` bits, search reward is `0.2 × format + 2 × accuracy × max(0, 1 − H_final / H_initial)`. Global rollouts and searches below this threshold use the full accuracy term. The format term requires a preview reply, then observation replies, then one answer reply, or a single answer reply on the global path. Accuracy grades that final answer reply. |
| [TD-Belief learning](belief_search/grpo_trainer.py) | Each reward is normalized within its group of rollouts and enters generalized advantage estimation (GAE) at the last search turn. The value of a turn is its negative belief entropy in bits. The resulting token advantages are normalized within the group again. The final answer shares the last observation's advantage when both are present. A group whose rollouts all earn the same reward gets zero advantage. The loss covers the tokens sampled for each reply. |

## Citation

```bibtex
@inproceedings{tang2026beliefsearch,
  title     = {The {VLM} as Sensor: {B}ayesian Active Search for Long Video Understanding},
  author    = {Tang, Chong and Ek, Sannara and Koch, Dirk and Mullins, Robert and Weddell, Alex and Chauhan, Jagmohan},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/forum?id=LVgNulVpKE}
}
```

## Acknowledgements and license

The GRPO trainer builds on [TRL](https://github.com/huggingface/trl) and [TimeSearch-R](https://github.com/Time-Search/TimeSearch-R). The [vision utilities](belief_search/qwen_vl_utils.py) are adapted from [Qwen-VL](https://github.com/QwenLM/Qwen3-VL).

Released under the [Apache License 2.0](LICENSE).
