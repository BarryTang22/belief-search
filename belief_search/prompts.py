"""System/init/tool-response prompt templates and tag helpers."""

import json
import re

from PIL import Image

MAX_SEARCH_TURNS = 8

SYSTEM_PROMPT = (
    "You are the visual sensor in a Bayesian video search system.\n\n"
    "How the search loop works:\n"
    "1. Preview: you see low-res frames from all chunks and initial belief scores.\n"
    "2. Search: the system sends you the highest-belief unsearched chunk in high-res.\n"
    "3. You describe what you see — the system computes how relevant your "
    "description is and shifts beliefs accordingly.\n"
    "4. Repeat until you can answer.\n\n"
    "Always reason inside <think>...</think> first.\n\n"
    "Turn 1 (preview): You see low-res frames grouped by chunk. "
    "Output <think>your reasoning</think>, then rewrite the question as a short "
    "declarative statement: <hypothesis>statement</hypothesis>, then label each chunk with "
    '<summaries>{"1": "brief label", "2": "brief label", ...}</summaries>. '
    "Labels should be 2\u20135 words describing what you see. No observations.\n\n"
    "Turns 2+: Describe what you see in this chunk with "
    '<observation>{"description": "...", "answer": "LETTER"}</observation>.\n\n'
    '"description" is 1\u20132 sentences describing what you see relevant to the question. '
    "Be specific: mention objects, actions, settings, text, or people.\n"
    "Always describe what IS present, not what is absent \u2014 the scoring system "
    "cannot interpret negation correctly.\n"
    '"answer" is which option this chunk best supports. '
    "Include it when the chunk shows evidence for a specific option; omit if nothing relevant.\n\n"
    "Examples \u2014 Question: \"What did I cook?\" Options: (A) Pasta (B) Stir fry (C) Soup\n"
    '  Chunk shows stir frying \u2192 {"description": "A person stir-fries vegetables in a wok on a gas stove.", "answer": "B"}\n'
    '  Chunk shows pasta prep \u2192 {"description": "Pasta and tomato sauce ingredients laid out on a counter.", "answer": "A"}\n'
    '  Chunk shows a kitchen \u2192 {"description": "An empty kitchen counter with a microwave and cutting board."}\n'
    '  Chunk shows a living room \u2192 {"description": "Someone sitting on a couch watching TV."}\n\n'
    "When you are confident enough to answer: <answer>ANSWER</answer>.\n\n"
    "Valid output patterns:\n"
    "1. <think>...</think><hypothesis>...</hypothesis><summaries>{...}</summaries>  (Turn 1 only)\n"
    '2. <think>...</think><observation>{"description": "...", "answer": "X"}</observation>  (Turns 2+)\n'
    "3. <think>...</think><answer>ANSWER</answer>  (any turn after Turn 1)\n\n"
    f"You have a maximum of {MAX_SEARCH_TURNS} search turns."
)

_OPEN_ENDED_SYSTEM_PROMPT = (
    "You are the visual sensor in a Bayesian video search system.\n\n"
    "How the search loop works:\n"
    "1. Preview: you see low-res frames from all chunks and initial belief scores.\n"
    "2. Search: the system sends you the highest-belief unsearched chunk in high-res.\n"
    "3. You describe what you see — the system computes how relevant your "
    "description is and shifts beliefs accordingly.\n"
    "4. Repeat until you can answer.\n\n"
    "Always reason inside <think>...</think> first.\n\n"
    "Turn 1 (preview): You see low-res frames grouped by chunk. "
    "Output <think>your reasoning</think>, then rewrite the question as a short "
    "declarative statement: <hypothesis>statement</hypothesis>, then label each chunk with "
    '<summaries>{"1": "brief label", "2": "brief label", ...}</summaries>. '
    "Labels should be 2\u20135 words describing what you see. No observations.\n\n"
    "Turns 2+: Describe what you see in this chunk with "
    '<observation>{"description": "..."}</observation>.\n\n'
    '"description" is 1\u20132 sentences describing what you see relevant to the question. '
    "Be specific: mention objects, actions, settings, text, or people.\n"
    "Always describe what IS present, not what is absent \u2014 the scoring system "
    "cannot interpret negation correctly.\n\n"
    "When you are confident enough to answer: <answer>your answer</answer>.\n\n"
    "Valid output patterns:\n"
    "1. <think>...</think><hypothesis>...</hypothesis><summaries>{...}</summaries>  (Turn 1 only)\n"
    '2. <think>...</think><observation>{"description": "..."}</observation>  (Turns 2+)\n'
    "3. <think>...</think><answer>your answer</answer>  (any turn after Turn 1)\n\n"
    f"You have a maximum of {MAX_SEARCH_TURNS} search turns."
)


def system_prompt(options: list[str] | None) -> str:
    """Return the system prompt appropriate for the question type."""
    if options:
        return SYSTEM_PROMPT
    return _OPEN_ENDED_SYSTEM_PROMPT


def make_preview_prompt(question: str, options: list[str] | None,
                        preview_frames_by_chunk: list[list[tuple[float, str | Image.Image]]],
                        chunks: list[dict], priors: list[float],
                        duration: float) -> list[dict]:
    blocks: list[dict] = []

    if len(chunks) != len(priors) or len(chunks) != len(preview_frames_by_chunk):
        raise ValueError(
            f"Length mismatch: chunks={len(chunks)}, priors={len(priors)}, "
            f"preview_frames={len(preview_frames_by_chunk)}"
        )

    for i, (chunk, prior, chunk_frames) in enumerate(
        zip(chunks, priors, preview_frames_by_chunk)
    ):
        if not chunk_frames:
            continue
        blocks.append({"type": "text", "text":
            f"Chunk {i + 1} ({chunk['start']:.0f}\u2013{chunk['end']:.0f}s, "
            f"belief={prior:.2f}):"})
        for _ts, uri in chunk_frames:
            blocks.append({"type": "image", "image": uri})

    lines = [f"Question: {question}"]
    if options:
        for i, opt in enumerate(options):
            lines.append(f"  ({chr(65 + i)}) {opt}")
        lines.append("Answer with the option letter.")
    lines.append(f"Video duration: {duration:.1f}s")
    lines.append("")
    lines.append(
        "Also rewrite the question as a short declarative hypothesis "
        "describing what you would SEE if the answer were visible. "
        "Name ONLY the key object or action — never include locations, "
        "surfaces, furniture, clothing colors, or option-specific details.\n"
        "Output <hypothesis>statement</hypothesis> before <summaries>.\n"
        "Good: \"Where is the phone?\" \u2192 \"A phone is visible\"\n"
        "Bad:  \"Where is the phone?\" \u2192 \"A phone is on the table\" (copies option)\n"
        "Good: \"Where were the bowls?\" \u2192 \"Plastic bowls are visible\"\n"
        "Bad:  \"Where were the bowls?\" \u2192 \"Bowls resting on the brown cabinet\" (copies option)\n"
        "Good: \"Who did I talk to?\" \u2192 \"A person is interacting with the camera\"\n"
        "Bad:  \"Who did I talk to?\" \u2192 \"A man in a blue top is talking\" (copies option)\n"
        "Good: \"What did I cook?\" \u2192 \"Someone is cooking a dish\"\n"
        "Good: \"Where did I put the packet?\" \u2192 \"A packet is visible\""
    )
    lines.append("")
    lines.append(
        "Output <think>your reasoning</think> then "
        "<hypothesis>statement</hypothesis> then label each chunk: "
        '<summaries>{"1": "brief label", "2": "brief label", ...}</summaries>. '
        "Do not produce <observation> or <answer> on this turn."
    )

    blocks.append({"type": "text", "text": "\n".join(lines)})
    return blocks


def make_search_prompt(frames: list[str | Image.Image], timestamps: list[float],
                       belief_summary: str, chunk_idx: int,
                       turns_remaining: int,
                       chunk_start: float = 0.0,
                       chunk_end: float = 0.0,
                       question: str = "",
                       options: list[str] | None = None) -> list[dict]:
    blocks: list[dict] = []

    for uri in frames:
        blocks.append({"type": "image", "image": uri})

    ts_str = ", ".join(f"{t:.1f}s" for t in timestamps) if timestamps else ""
    lines = [
        f"Chunk {chunk_idx} ({chunk_start:.0f}s\u2013{chunk_end:.0f}s)"
        + (f"  frames at: {ts_str}" if ts_str else ""),
    ]

    if question:
        lines.append("")
        lines.append(f"Question: {question}")
        if options:
            for i, opt in enumerate(options):
                lines.append(f"  ({chr(65 + i)}) {opt}")

    lines.append("")
    lines.append(belief_summary)
    lines.append("")
    lines.append(f"Turns remaining: {turns_remaining}")
    lines.append("")
    lines.append(
        "Describe what IS present relevant to the question in 1\u20132 specific sentences. Do not describe what is absent."
    )
    lines.append("")
    if options:
        lines.append(
            "Output <think>reasoning</think> then either "
            '<observation>{"description": "...", "answer": "LETTER"}</observation> or '
            "<answer>ANSWER</answer>.",
        )
    else:
        lines.append(
            "Output <think>reasoning</think> then either "
            '<observation>{"description": "..."}</observation> or '
            "<answer>your answer</answer>.",
        )

    blocks.append({"type": "text", "text": "\n".join(lines)})
    return blocks


def global_system_prompt(options: list[str] | None, n_frames: int = 32,
                         duration: float = 0.0) -> str:
    base = (
        f"You are analyzing a video to answer a question.\n\n"
        f"You see {n_frames} representative frames sampled across the full "
        f"video ({duration:.0f}s). The frames are ordered chronologically "
        f"with timestamps.\n\n"
        f"Always reason inside <think>...</think> first.\n"
    )
    if options:
        base += "Then output your answer letter: <answer>LETTER</answer>.\n\n"
    else:
        base += "Then output your answer: <answer>your answer</answer>.\n\n"
    base += (
        "Valid output pattern:\n"
        "  <think>...</think><answer>ANSWER</answer>"
    )
    return base


def make_global_prompt(question: str, options: list[str] | None,
                       frames: list, timestamps: list[float],
                       duration: float) -> list[dict]:
    blocks: list[dict] = []

    for frame, ts in zip(frames, timestamps):
        blocks.append({"type": "image", "image": frame})
        blocks.append({"type": "text", "text": f"[{ts:.1f}s]"})

    lines = [f"Question: {question}"]
    if options:
        for i, opt in enumerate(options):
            lines.append(f"  ({chr(65 + i)}) {opt}")
        lines.append("Answer with the option letter.")
    lines.append(f"Video duration: {duration:.1f}s")
    lines.append("")
    lines.append(
        "Output <think>your reasoning</think> then <answer>ANSWER</answer>."
    )
    blocks.append({"type": "text", "text": "\n".join(lines)})
    return blocks


NOISE_FLOOR_PATIENCE = 5            # consecutive non-positive scores before the noise nudge
ENTROPY_CONVERGENCE_RATIO = 0.7     # H / log2(N) below this counts as converged
NUDGE_ENTROPY = "Belief has converged. Output <answer> now."
NUDGE_NOISE = "Recent chunks were uninformative. Consider answering with your best option."


REPLY_TAGS = ("think", "hypothesis", "summaries", "observation", "answer")


def tag_block(tag: str) -> str:
    """Regex of one <tag>...</tag> block, with its content as a group.

    The content holds none of the reply tags, so a block cannot swallow a second one.
    """
    return rf"<{tag}>((?:(?!</?(?:{'|'.join(REPLY_TAGS)})>).)*)</{tag}>"


def has_tag(text: str, tag: str) -> bool:
    return bool(re.search(rf"<{tag}>.*?</{tag}>", text, re.DOTALL))


def extract_tag_content(text: str, tag: str) -> str | None:
    m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
    return m.group(1).strip() if m else None


_CHOICE_LINE = re.compile(r"\s*([A-Z])[.)]\s*(.+)")


def parse_question_options(question_field: str) -> tuple[str, list[str] | None]:
    """Split 'What did I do?\\nA. opt1\\nB. opt2' into (question, [opt1, opt2]).

    The choices are a run of at least two lines labelled A, B, C, ... in order
    ('A.' or 'A)'). Every other line stays in the question, so 'Q. How many?'
    or a name such as 'A.J.' is not read as a choice.
    """
    lines = question_field.strip().split("\n")
    labels = [m.group(1) if (m := _CHOICE_LINE.match(line)) else None for line in lines]
    choices: list[int] = []
    for start, label in enumerate(labels):
        if label != "A":
            continue
        run = [start]
        for i in range(start + 1, len(lines)):
            if not lines[i].strip():
                continue
            if labels[i] != chr(ord("A") + len(run)):
                break
            run.append(i)
        if len(run) >= max(2, len(choices)):
            choices = run
    if not choices:
        return question_field.strip(), None
    question = "\n".join(line for i, line in enumerate(lines) if i not in choices).strip()
    return question, [_CHOICE_LINE.match(lines[i]).group(2).strip() for i in choices]


def normalize_options(raw) -> list[str] | None:
    """Normalize options from various formats (JSON string, dict, list) to a list of strings."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except json.JSONDecodeError:
            return None
    if isinstance(raw, dict):
        return [raw[k] for k in sorted(raw.keys())] if raw else None
    if isinstance(raw, (list, tuple)):
        return list(raw) if raw else None
    return None


def question_and_options(example: dict) -> tuple[str, list[str] | None]:
    """Question text and options of a data row, read the same way at every stage.

    Choices written inline in the question are split off it. An `options`
    field takes precedence over them.
    """
    question, inline_options = parse_question_options(example["question"])
    return question, normalize_options(example.get("options")) or inline_options


def make_equivalence_prompt(question: str, reference: str, prediction: str) -> str:
    """Yes/No prompt asking whether an open-ended prediction matches the reference answer."""
    return (
        f"Question: {question}\n"
        f"Reference answer: {reference}\n"
        f"Predicted answer: {prediction}\n\n"
        "Are these two answers consistent in meaning? "
        "Answer with only 'Yes' or 'No'."
    )


def parse_yes_no(text: str | None) -> bool | None:
    """Verdict of a reply to the equivalence prompt, or None when it gives neither word."""
    m = re.match(r"\W*(yes|no)\b", text or "", re.IGNORECASE)
    return m.group(1).lower() == "yes" if m else None


# Qwen models sometimes write an option letter in its full-width form: 'Ｂ' -> 'B'.
_FULL_WIDTH = {code: code - 0xFEE0 for code in range(0xFF01, 0xFF5F)}


def _plain(text) -> str:
    """Text without its case, spacing and outer punctuation, to compare an answer with an option."""
    return " ".join(str(text).translate(_FULL_WIDTH).split()).strip(" .,;:!?\"'()[]").casefold()


def extract_answer_letter(text: str | None, options: list | None = None) -> str | None:
    """Option letter that an MC answer or target names, or None.

    Read in this order: a lone letter ('B', '(b)'), the text of exactly one
    option, a leading label ('B. A dog'), 'the answer is B' or 'option B', and
    last the final capital that stands alone. The article and the pronoun open
    a phrase, so 'A phone' or 'I think so' names no option, while 'A is right'
    does. Letters run from A to F, or to the last option's letter when there
    are more than six options.
    """
    if not text:
        return None
    text = str(text).translate(_FULL_WIDTH).strip()
    last = chr(ord("A") + min(max(len(options or ()), 6), 26) - 1)
    upper, lower = f"A-{last}", f"a-{last.lower()}"
    m = re.fullmatch(rf"\W*([{upper}{lower}])\W*", text)       # "B", "(b)", "C."
    if m:
        return m.group(1).upper()
    plain = _plain(text)
    same = [i for i, option in enumerate(options or ()) if plain and _plain(option) == plain]
    if len(same) == 1:
        return chr(ord("A") + same[0])
    rules = (
        (re.match, rf"\W*([{upper}])\s*[).:\]]"),              # "B. A dog", "(B) a dog"
        (re.search, rf"(?i:answer)(?i:\s+is)?\W*([{upper}]\b|[{lower}](?=\W*$))"),           # "the answer is B"
        (re.search, rf"(?i:option|choice)(?i:\s+is)?\W*([{upper}]\b|[{lower}](?=\W*$))"),    # "option B"
    )
    for apply, pattern in rules:
        m = apply(pattern, text)
        if m:
            return m.group(1).upper()
    matches = re.findall(rf"(?<![\w/'])(?![AI][ \t]+(?!is\b)[a-z])([{upper}])(?![\w/'])", text)
    return matches[-1] if matches else None
