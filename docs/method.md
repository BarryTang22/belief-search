# How BeliefSearch works

The [paper](https://openreview.net/forum?id=LVgNulVpKE) treats the vision-language model (VLM) as a sensor. The controller maintains a **belief** over video segments, or chunks. Each chunk's probability estimates how likely it is to contain evidence for the answer.

In the [high-jump example](../README.md), a view of the track alone tells us little about the athlete's country. A close-up of the jersey showing “NZL” gives the model a reason to answer New Zealand. The controller uses descriptions of these frames to update its belief.

## From scenes to chunks

The [video loader](../belief_search/video.py) samples up to 2,048 frames at a target of two frames per second. For an hour of video, that works out to about 0.57 frames per second. It detects scene changes from drops in adjacent-frame similarity, with at least four frames between cuts.

[SigLIP](https://huggingface.co/google/siglip-so400m-patch14-384) embeds the question and frames. The [controller](../belief_search/belief.py) converts question–scene similarities into initial probabilities. It repeatedly merges the adjacent pair with the lowest combined probability until at most `max(3, round(sqrt(N_eff)))` chunks remain. `N_eff` is the effective number of scenes under the initial distribution.

## Routing

The [environment](../belief_search/environment.py) chooses a route before the first VLM call. With `n` scenes before merging and mean question–scene similarity `s`, the default rule for a global pass is `min(1, 32 / n) + 2 * s > 0.63`. The reference of 32 stays fixed when you change the [global frame budget](inference.md#search-and-scoring).

| Stage | Frames shown by default | VLM response |
| --- | --- | --- |
| Global pass | Up to 128 across the video | Final answer |
| Search preview | Up to two per chunk, sampled uniformly | A hypothesis describing visible evidence and a label for each chunk |
| Search turn | Up to eight from the most probable unvisited chunk | Observation or final answer |

The global pass and individual search turns use a question-conditioned determinantal point process (DPP) to select relevant, diverse frames. The preview and search turns sample the same cached images at different densities.

## Updating the belief

A frozen [DeBERTa](https://huggingface.co/cross-encoder/nli-deberta-v3-large) natural language inference model scores how well the observation supports the preview hypothesis. The scorer divides the logits by three and clips the entailment log odds to `[-5, 5]`.

Positive evidence boosts the observed chunk alone. Negative evidence also lowers the weights of nearby or visually similar chunks. After normalization, the controller selects the highest-probability unvisited chunk, breaking ties randomly even with greedy decoding.

The [search prompts](../belief_search/prompts.py) retain the preview exchange and a text summary of previous observations. Preview images remain visible for the first search turn only.

## Stopping

The controller asks for an answer after five consecutive non-positive scores or when belief entropy falls below 70% of its maximum. The model can still return an observation. Search ends on an answer, an unusable reply, exhaustion of chunks, or the turn limit.

The parser accepts an observation missing only its closing tag. If the model never emits a final answer, [inference](../belief_search/inference.py) uses the latest available tentative answer or returns `null`.

## Training signal

During [supervised fine-tuning](training.md#2-supervised-fine-tuning), the [dataset loader](../belief_search/dataset.py) replays the [teacher's](../distil/agent.py) full conversation with current prompt templates. Each turn uses the original chunk and frames.

During GRPO, a correct search earns more credit when it reduces uncertainty. The [reward function](../belief_search/rewards.py) uses initial and final belief entropy in bits.

```text
reward = 0.2 × format + 2 × accuracy × max(0, 1 − H_final / H_initial)
```

Global passes and searches with initial entropy below `1e-6` bits receive the full accuracy term. Format credit requires a preview, observation replies, and a final answer in the expected tags, or a single answer on the global route. Training grades only the final answer.

The [TD-Belief trainer](../belief_search/grpo_trainer.py) uses negative belief entropy as the value of each turn. It normalizes rewards within each rollout group and applies them at the final search turn in generalized advantage estimation (GAE). The final answer shares the last observation's advantage when both exist. The trainer normalizes token advantages within the group again and computes loss on the sampled reply tokens. Groups with identical rewards receive zero advantage.
