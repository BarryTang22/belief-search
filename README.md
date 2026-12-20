<h1 align="center">BeliefSearch</h1>

<p align="center">
  <strong><a href="https://openreview.net/forum?id=LVgNulVpKE">The VLM as Sensor: Bayesian Active Search for Long Video Understanding</a></strong><br>
  Chong Tang, Sannara Ek, Dirk Koch, Robert Mullins, Alex Weddell, Jagmohan Chauhan<br>
  <strong>NeurIPS 2026</strong>
</p>

<p align="center">
  <a href="#quickstart">Quickstart</a> ·
  <a href="docs/inference.md">Inference</a> ·
  <a href="docs/training.md">Training</a> ·
  <a href="docs/method.md">Method</a> ·
  <a href="#citation">Citation</a>
</p>

**BeliefSearch** answers questions about long videos in one pass or through a targeted search. During search, a vision-language model describes each clip. A Bayesian controller uses those observations to decide where to look next and when to ask for an answer.

![BeliefSearch uses a question about a high jumper to select video segments. The model spots NZL on the athlete’s jersey, and the controller updates the probability of each segment.](docs/overview.png)

## Data and checkpoints

Due to licensing and project constraints, the data and trained checkpoints are not included in this repository. To request access, please email [barrytang19@gmail.com](mailto:barrytang19@gmail.com).

## Quickstart

This example uses the base [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) model. To evaluate the trained method, supply a [fine-tuned checkpoint](docs/inference.md#checkpoints).

<details>
<summary><strong>CPU demo</strong> · Try the controller without a video or model weights</summary>

From the repository root, run `python -m pip install torch Pillow` with Python 3.10+. This example simulates three ten-second segments and two observations.

```python
import torch
from belief_search.belief import condition_on_question

engine = condition_on_question(
    question_emb=torch.tensor([0.8, 0.6, 0.0]),
    chunk_embeddings=torch.eye(3),
    chunk_ranges=[(0, 10), (10, 20), (20, 30)],
)

for score in (-2.0, 3.0):
    chunk = engine.select_next()
    engine.mark_searched(chunk.idx)
    engine.update([{"chunk": chunk.idx, "score": score}])
    print(chunk.idx, [round(c.belief, 3) for c in engine.chunks])

print(engine.get_nudge(consecutive_noise=0))
```

Negative evidence shifts the search from segment 0 to segment 1. Positive evidence there prompts the controller to request an answer.

```text
0 [0.16, 0.58, 0.259]
1 [0.013, 0.965, 0.021]
Belief has converged. Output <answer> now.
```

</details>

### Install

Use Linux, Python 3.10+, an NVIDIA GPU with BF16 support, and a CUDA-compatible PyTorch build.

```bash
git clone https://github.com/BarryTang22/belief-search.git
cd belief-search
python -m pip install -e .
python -m pip install flash-attn --no-build-isolation
mkdir -p data/videos
```

### Ask a question

Place your clip in `data/videos/` and adapt this example to match it. Save one question per line in `data/questions.jsonl`. BeliefSearch writes its cache beside the video.

```jsonl
{"id":"1","video":"jump.mp4","question":"Which team won?","options":["USA","NZL"],"answer":"B"}
```

### Run inference

```bash
torchrun --standalone --nproc-per-node=1 -m belief_search.inference \
    --input_path data/questions.jsonl \
    --video_root data/videos \
    --save_path out/eval \
    --use_vllm
```

Open `out/eval.jsonl` to inspect the prediction, route, and evidence for each question. Rerun the command to resume. Use a new `--save_path` when changing data, settings, or checkpoints.

See the [inference guide](docs/inference.md) for open-ended questions, scoring, and search settings.

## Training

[Distil search traces](docs/training.md#1-distil-teacher-traces) from a teacher model, [fine-tune the student](docs/training.md#2-supervised-fine-tuning) on filtered traces, then [train with GRPO](docs/training.md#3-grpo) on the original questions. The [reward](docs/method.md#training-signal) gives more credit to correct answers when the search reduces uncertainty.

## Citation

```bibtex
@inproceedings{tang2026beliefsearch,
  title     = {The {VLM} as Sensor: {B}ayesian Active Search for Long Video Understanding},
  author    = {Tang, Chong and Ek, Sannara and Koch, Dirk and
               Mullins, Robert and Weddell, Alex and Chauhan, Jagmohan},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://openreview.net/forum?id=LVgNulVpKE}
}
```

## Acknowledgements and license

The GRPO trainer builds on [TRL](https://github.com/huggingface/trl) and [TimeSearch-R](https://github.com/Time-Search/TimeSearch-R). The [vision utilities](belief_search/qwen_vl_utils.py) are adapted from [Qwen-VL](https://github.com/QwenLM/Qwen3-VL).

Released under the [Apache License 2.0](LICENSE).
