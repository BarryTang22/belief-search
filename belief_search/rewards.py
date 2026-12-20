"""Reward functions and GAE advantage computation for TD-Belief GRPO training.

Two rewards + per-turn GAE advantages from belief entropy baseline:
  format_reward                — valid tag structure (small gate, weight 0.2)
  evidence_grounded_accuracy   — accuracy × belief_alignment (primary signal, weight 2.0)

R_total = 0.2×format + 2.0×evidence_grounded

Model must search (reduce belief entropy) to get accuracy credit.
Preview-only correct ≈ 0.2, search correct (80% resolved) ≈ 1.8.

GAE advantages use V(s_t) = -H(beliefs_t) as per-turn value baseline.
TD errors δ_t = H(t) - H(t+1) = information gain per turn.
"""

import json
import logging
import re
from abc import ABC, abstractmethod

log = logging.getLogger(__name__)

from belief_search.prompts import (
    extract_tag_content, extract_answer_letter, make_equivalence_prompt, parse_yes_no, tag_block,
)


class LLMJudge(ABC):
    @abstractmethod
    def score(self, prediction: str, target: str, question: str) -> float | None:
        """Score an open-ended prediction against a target, in [0, 1].

        None means the judge gave no verdict, which is not a grade.
        """


class SimilarityJudge(LLMJudge):
    """Token-overlap placeholder judge, used when no judge endpoint is given."""

    def score(self, prediction: str, target: str, question: str) -> float:
        pred_tokens = set(prediction.lower().split())
        target_tokens = set(target.lower().split())
        if not target_tokens:
            return 0.0
        overlap = len(pred_tokens & target_tokens)
        return overlap / len(target_tokens)


class Qwen3Judge(LLMJudge):
    """LLM judge behind an OpenAI-compatible endpoint, for open-ended accuracy scoring."""

    def __init__(self, base_url: str, model: str = "default",
                 max_consecutive_failures: int = 10):
        from openai import OpenAI
        self.client = OpenAI(base_url=base_url, api_key="not-needed")
        self.model = model
        self._consecutive_failures = 0
        self._max_consecutive_failures = max_consecutive_failures

    def score(self, prediction: str, target: str, question: str) -> float | None:
        prompt = make_equivalence_prompt(question, target, prediction)
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=8,
                timeout=30,
            )
            reply = response.choices[0].message.content
            verdict = parse_yes_no(reply)
            if verdict is None:
                raise ValueError(f"reply is neither Yes nor No: {reply!r}")
            self._consecutive_failures = 0
            return float(verdict)
        except Exception as e:
            self._consecutive_failures += 1
            log.warning("Judge call failed (%d/%d): %s",
                        self._consecutive_failures, self._max_consecutive_failures, e)
            if self._consecutive_failures >= self._max_consecutive_failures:
                raise RuntimeError(
                    f"Judge failed {self._consecutive_failures} consecutive times, "
                    f"last error: {e}"
                ) from e
            return None


_judge: LLMJudge = SimilarityJudge()


def set_judge(judge: LLMJudge) -> None:
    global _judge
    _judge = judge


def get_judge() -> LLMJudge:
    return _judge


def _reply_pattern(*tags: str) -> re.Pattern:
    return re.compile(r"\s*".join(tag_block(tag) for tag in tags), re.DOTALL)


_PREVIEW_REPLY = _reply_pattern("think", "hypothesis", "summaries")
_OBSERVATION_REPLY = _reply_pattern("think", "observation")
_ANSWER_REPLY = _reply_pattern("think", "answer")


def _replies(messages: list[dict]) -> list[str]:
    return [m["content"].strip() for m in messages
            if m.get("role") == "assistant" and isinstance(m.get("content"), str)]


def _check_format_single(messages: list[dict], route: str = "search") -> float:
    """1.0 when the replies are the ones the route calls for, in order.

    Search: a preview reply, then observation replies, then one answer reply.
    Global: one answer reply. Each tag occurs once and the answer is not empty.
    """
    replies = _replies(messages)
    if not replies:
        return 0.0
    *before, last = replies
    answer = _ANSWER_REPLY.fullmatch(last)
    if not answer or not answer.group(2).strip():
        return 0.0
    if route == "global":
        return float(not before)
    return float(bool(before) and bool(_PREVIEW_REPLY.fullmatch(before[0]))
                 and all(_OBSERVATION_REPLY.fullmatch(r) for r in before[1:]))


def format_reward(messages_batch, belief_results_batch=None, **kwargs) -> list[float]:
    routes = [r.get("route", "search") for r in belief_results_batch or [{}] * len(messages_batch)]
    return [_check_format_single(msgs, route) for msgs, route in zip(messages_batch, routes)]


def _compute_iou(pred_intervals: list[list[float]],
                 gt_intervals: list[list[float]]) -> float:
    def merge(intervals):
        if not intervals:
            return []
        sorted_iv = sorted(intervals, key=lambda x: x[0])
        merged = [list(sorted_iv[0])]
        for cur in sorted_iv[1:]:
            if cur[0] <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], cur[1])
            else:
                merged.append(list(cur))
        return merged

    merged_a = merge(pred_intervals)
    merged_b = merge(gt_intervals)
    len_a = sum(e - s for s, e in merged_a)
    len_b = sum(e - s for s, e in merged_b)

    intersection = 0.0
    i = j = 0
    while i < len(merged_a) and j < len(merged_b):
        start = max(merged_a[i][0], merged_b[j][0])
        end = min(merged_a[i][1], merged_b[j][1])
        if start < end:
            intersection += end - start
        if merged_a[i][1] < merged_b[j][1]:
            i += 1
        else:
            j += 1

    union = len_a + len_b - intersection
    return intersection / union if union > 0 else 1.0


def _final_answer(messages: list[dict]) -> str | None:
    """Answer of the reply that ended the trajectory, the one inference reads.

    None when the trajectory ended without one (turns ran out, or the last
    reply had no usable tags): such a rollout earns no accuracy.
    """
    replies = _replies(messages)
    return extract_tag_content(replies[-1], "answer") if replies else None


def _score_single_accuracy(messages: list[dict], target: str, question: str,
                           question_type: str, options: list[str] | None = None) -> float:
    answer = _final_answer(messages)
    if not answer:
        return 0.0

    if question_type == "multiple_choice":
        pred = extract_answer_letter(answer, options)
        gt = extract_answer_letter(target, options)
        return 1.0 if pred is not None and pred == gt else 0.0

    elif question_type == "grounding":
        try:
            pred_time = json.loads(answer.strip().removeprefix("```json").removesuffix("```").strip())
            gt_time = json.loads(target)
            return _compute_iou(
                [[pred_time["start_time"], pred_time["end_time"]]],
                [[gt_time["start_time"], gt_time["end_time"]]],
            )
        except Exception:
            return 0.0

    else:
        judge = get_judge()
        if isinstance(judge, SimilarityJudge):
            log.warning("Using SimilarityJudge for open-ended scoring — results unreliable. "
                        "Set --judge_url to use Qwen3Judge.")
        # A rollout cannot be judged again later, so an unanswered request scores zero.
        return judge.score(answer, target, question) or 0.0


def evidence_grounded_accuracy(messages_batch, target, question, question_type,
                                belief_results_batch=None, options=None, **kwargs) -> list[float]:
    """Accuracy gated by search evidence quality: R = accuracy × belief_alignment.

    belief_alignment = 1 - H(chunk_beliefs_T) / H_0 = fraction of uncertainty resolved.
    Unified for MC and open-ended. Uses chunk beliefs which capture both positive and
    elimination evidence via kernel propagation.
    """
    if not belief_results_batch:
        return [0.0] * len(messages_batch)
    rewards = []
    for result, msgs, tgt, q, qt, opts in zip(
        belief_results_batch, messages_batch, target, question, question_type,
        options or [None] * len(messages_batch),
    ):
        acc = _score_single_accuracy(msgs, tgt, q, qt, opts)
        route = result.get("route", "search")
        if route == "global":
            # Global path: pure accuracy. belief_alignment is constant across
            # all G rollouts (same n_eff_ratio), so it cancels in group norm.
            belief_alignment = 1.0
        else:
            H_0 = result.get("initial_entropy", 0.0)
            H_T = result.get("final_entropy", 0.0)
            if H_0 < 1e-6:
                belief_alignment = 1.0
            else:
                belief_alignment = max(0.0, 1.0 - H_T / H_0)
        rewards.append(acc * belief_alignment)
    return rewards


def compute_gae_advantages(
    rewards: list[float],
    belief_results_meta: list[dict],
    gae_lambda: float = 0.95,
    gae_gamma: float = 1.0,
) -> list[list[float]]:
    """Per-turn GAE advantages using belief entropy as value baseline.

    rewards holds R_norm, the terminal reward of each rollout normalized
    within its group: on that scale it weighs against entropies in bits.

    V(s_t) = -H(chunk_beliefs_t) (negative entropy in bits).
    δ_t = H(t) - H(t+1) for intermediate turns (information gain).
    δ_T = R_norm - V(s_T) for the terminal turn.
    A_t = Σ λ^l δ_{t+l} via backward GAE pass.

    Returns list (per example) of lists (per assistant turn).
    The trainer maps these to token spans.
    """
    all_advantages = []
    for R_norm, meta in zip(rewards, belief_results_meta):
        if meta.get("route") == "global":
            all_advantages.append([R_norm])
            continue

        per_turn = meta.get("per_turn_info", [])
        H_0 = meta.get("initial_entropy", 0.0)

        # Build entropy trajectory: [H_0, H_1, ..., H_T]
        entropies = [H_0]
        for info in per_turn:
            entropies.append(info.get("entropy", entropies[-1]))

        T = len(per_turn)  # number of search turns
        if T == 0:
            # Only preview turn, no search — single advantage
            all_advantages.append([R_norm + H_0])
            continue

        # TD errors for T search turns:
        # δ_t = H(t) - H(t+1) for t = 0..T-2  (intermediate: information gain)
        # δ_{T-1} = (H_{T-1} - H_T) + R_norm + H_T = R_norm + H_{T-1}
        #           (last turn: info gain + terminal reward anchor, merged)
        #
        # Merging terminal into last delta ensures λ=0 still sees the reward.
        # With λ=1: Σ δ = (H_0-H_1) + ... + (R_norm + H_{T-1}) = R_norm + H_0. ✓
        deltas = []
        for t in range(T - 1):
            deltas.append(entropies[t] - entropies[t + 1])
        # Last search turn: info gain + terminal reward
        deltas.append(R_norm + entropies[T - 1])

        # GAE backward pass: A_t = δ_t + λγ × A_{t+1}
        advantages = [0.0] * T
        advantages[-1] = deltas[-1]
        for t in range(T - 2, -1, -1):
            advantages[t] = deltas[t] + gae_lambda * gae_gamma * advantages[t + 1]

        # Preview turn advantage: no belief change, credit from future
        preview_adv = gae_lambda * gae_gamma * advantages[0]
        all_advantages.append([preview_adv] + advantages)

    return all_advantages


reward_functions = [
    format_reward, evidence_grounded_accuracy,
]
reward_weights = [0.2, 2.0]
