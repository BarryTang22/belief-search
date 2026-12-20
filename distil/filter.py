"""Filtering for distillation traces.

Pre-filter: visual dependency check — skip examples the teacher model can solve from 4 frames.
Post-filter: search usefulness — reject wrong traces and traces without an observation turn;
answer diversity — per-option scoring only; trace quality — require informative evidence
and replies that hold their own tags and nothing else, with <think> in every observation turn.
"""

import logging
import re

import openai

from belief_search.prompts import extract_answer_letter, question_and_options, tag_block

logger = logging.getLogger(__name__)


async def visual_dependency_check(
    client: openai.AsyncOpenAI,
    example: dict,
    frames_b64: list[str],
    model: str = "Qwen/Qwen3-VL-235B-A22B-Instruct",
) -> bool:
    """Return True if the example PASSES (teacher model could NOT answer from frames alone)."""
    question, options = question_and_options(example)
    if options is None:
        return True  # skip visual dependency check for open-ended questions

    correct = example.get("target", {}).get("answer", "") or example.get("answer", "")
    option_lines = "\n".join(f"({chr(65 + i)}) {o}" for i, o in enumerate(options))

    content: list[dict] = []
    for uri in frames_b64:
        content.append({
            "type": "image_url",
            "image_url": {"url": uri},
        })
    content.append({
        "type": "text",
        "text": f"{question}\n{option_lines}\n\nAnswer with ONLY the option letter (e.g., A).",
    })

    resp = await client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "Answer the multiple-choice question about this video."},
            {"role": "user", "content": content},
        ],
        max_completion_tokens=16,
        temperature=0.0,
    )
    answer = extract_answer_letter(resp.choices[0].message.content, options)
    if answer is not None and answer == extract_answer_letter(correct, options):
        logger.debug(f"[{example['id']}] Visual dependency: teacher answered correctly, skipping")
        return False
    return True


def search_usefulness(trace: dict) -> bool:
    if not trace.get("correct"):
        return False
    if trace.get("turns", 0) < 1:
        return False
    conv = trace.get("conversation", [])
    has_observation = any(
        "<observation>" in (msg.get("content") or "")
        for msg in conv
        if msg.get("role") == "assistant" and isinstance(msg.get("content"), str)
    )
    if not has_observation:
        return False
    return True


def answer_diversity(trace: dict) -> bool:
    """Return True if the teacher's per-chunk answers show diversity (not all identical).

    With hypothesis-based scoring, the VLM's answer attribution reflects its
    genuine visual judgment — consistent attribution to the correct answer is
    expected and valid. Skip this check when hypothesis scoring was used.
    For per-option scoring, still require 2+ distinct answers.
    """
    if trace.get("hypothesis"):
        return True
    evidence_log = trace.get("evidence_log", [])
    if len(evidence_log) < 2:
        return True
    answers = {e.get("teacher_answer") for e in evidence_log}
    return len(answers) >= 2


MIN_SEARCH_TURNS = 1    # at least 1 observation (real search work)
MIN_MAX_SCORE = 0.5     # at least one observation above noise floor


def _reply(*blocks: str) -> re.Pattern:
    return re.compile(r"\s*".join(blocks), re.DOTALL)


def _optional(tag: str) -> str:
    return rf"(?:{tag_block(tag)})?"


# <think> is required of an observation only, and the preview may come without a hypothesis.
_PREVIEW_REPLY = _reply(_optional("think"), _optional("hypothesis"), tag_block("summaries"))
_OBSERVATION_REPLY = _reply(tag_block("think"), tag_block("observation"))
_ANSWER_REPLY = _reply(_optional("think"), tag_block("answer"))


def _one_kind_each(replies: list[str]) -> bool:
    """Whether every reply is of a single kind and the kinds come in order.

    The first reply labels the chunks, the last one answers and those between
    observe. A reply is its tags, each once, and nothing around them, so a
    second answer, an answer next to an observation or a remark after the
    closing tag cannot become a training target.
    """
    if len(replies) < 2:
        return False
    first, *observations, last = (text.strip() for text in replies)
    return bool(_PREVIEW_REPLY.fullmatch(first) and _ANSWER_REPLY.fullmatch(last)
                and all(_OBSERVATION_REPLY.fullmatch(text) for text in observations))


def trace_quality(trace: dict) -> bool:
    """Return True if trace has multi-turn search with informative evidence.

    Requires: (a) at least MIN_SEARCH_TURNS turns, (b) informative evidence,
    (c) replies of one kind each, in order, with <think> in every observation turn.

    For hypothesis scoring, all-negative scores are valid — they mean
    the system searched wrong chunks before finding the answer. Score diversity
    (not all identical) is checked instead of min_max_score.
    For per-option scoring, min_max_score > 0.5 is still required.
    """
    if trace.get("turns", 0) < MIN_SEARCH_TURNS:
        return False
    evidence_log = trace.get("evidence_log", [])
    if not evidence_log:
        return False

    scores = [e.get("score", -1.0) for e in evidence_log]
    if trace.get("hypothesis"):
        # Hypothesis scoring: any positive score = real evidence found
        # Only reject all-negative traces with no score diversity (collapse)
        if max(scores) <= 0 and len(set(round(s, 1) for s in scores)) < 2:
            return False
    else:
        # Per-option scoring: require at least one positive score
        if max(scores) <= MIN_MAX_SCORE:
            return False

    conv = trace.get("conversation", [])
    replies = [m["content"] if isinstance(m["content"], str) else ""
               for m in conv if m.get("role") == "assistant"]
    return _one_kind_each(replies)


def keyframe_alignment(trace: dict, keyframe_seconds: list[float]) -> bool:
    """Return True if the agent searched a chunk containing a keyframe."""
    if not keyframe_seconds:
        return True

    chunks = trace.get("chunks", [])
    snapshots = trace.get("belief_snapshots", [])

    # [start, end) matching; the last chunk uses [start, end]
    keyframe_chunk_idxs = set()
    n = len(chunks)
    for ks in keyframe_seconds:
        for i, c in enumerate(chunks):
            is_last = (i == n - 1)
            if is_last:
                match = c["start"] <= ks <= c["end"]
            else:
                match = c["start"] <= ks < c["end"]
            if match:
                keyframe_chunk_idxs.add(i)
                break

    if not keyframe_chunk_idxs:
        logger.debug(f"Keyframes {keyframe_seconds} fall outside all chunk ranges, passing by default")
        return True

    searched_chunks = set()
    for snap in snapshots:
        for idx in snap.get("searched", []):
            searched_chunks.add(idx)

    return bool(keyframe_chunk_idxs & searched_chunks)
