"""Belief agent: single-example multi-turn trace generation via OpenAI-compatible API."""

import asyncio
import json
import logging

import openai
import torch
import torchvision.transforms.functional as TF
from json_repair import loads as json_loads

from belief_search.belief import (
    BeliefEngine, Scorer, condition_on_question,
)
from belief_search.prompts import (
    MAX_SEARCH_TURNS,
    make_preview_prompt, make_search_prompt,
    make_equivalence_prompt, parse_yes_no,
    has_tag, extract_tag_content,
    extract_answer_letter, question_and_options,
    system_prompt,
)

from belief_search.video import (
    load_video, frames_to_base64, SiglipEncoder,
    detect_scene_boundaries, compute_chunk_embeddings, select_frames,
    smart_resize, select_preview_frames,
)
from belief_search.qwen_vl_utils import VIDEO_MAX_PIXELS, VIDEO_MIN_PIXELS

logger = logging.getLogger(__name__)


def _fix_tool_call_tag(text: str) -> str:
    """Qwen3 sometimes emits <tool_call>/<​/tool_call> instead of <think>/<​/think>."""
    # Replace proper closing tag first (before opening, so we don't double-match)
    text = text.replace("</tool_call>", "</think>")
    # Replace opening tags — first becomes <think>, any remaining become </think>
    text = text.replace("<tool_call>", "<think>", 1)
    text = text.replace("<tool_call>", "</think>")
    # Strip bare </think> at the start (model sometimes emits just the closing tag)
    stripped = text.lstrip()
    if stripped.startswith("</think>"):
        text = stripped[len("</think>"):].lstrip()
    return text


HIGH_RES_MAX_PIXELS = VIDEO_MAX_PIXELS  # 768 * 28 * 28


def qwen_blocks_to_openai(blocks: list[dict]) -> list[dict]:
    """Convert our Qwen-style content blocks to OpenAI chat API format.

    Qwen: {"type": "image", "image": "data:image/jpeg;base64,..."}
    OpenAI: {"type": "image_url", "image_url": {"url": ...}}
    """
    result = []
    for block in blocks:
        if block.get("type") == "image":
            result.append({
                "type": "image_url",
                "image_url": {"url": block["image"]},
            })
        elif block.get("type") == "text":
            result.append({"type": "text", "text": block["text"]})
        else:
            result.append(block)
    return result


def _resize_frame(frame: torch.Tensor, max_pixels: int) -> torch.Tensor:
    h, w = frame.shape[1], frame.shape[2]
    rh, rw = smart_resize(h, w, min_pixels=VIDEO_MIN_PIXELS, max_pixels=max_pixels)
    if (rh, rw) != (h, w):
        frame = TF.resize(frame.unsqueeze(0), [rh, rw],
                           interpolation=TF.InterpolationMode.BICUBIC,
                           antialias=True).squeeze(0)
    return frame


def _truncate_search_history(messages: list[dict]) -> None:
    """Drop old search turn pairs, keeping only system + preview pair + current turn.

    The belief summary in each search prompt already encodes full history, so
    old search user/assistant pairs are redundant and waste context tokens.
    Structure after truncation: [system, preview_user, preview_assistant, current_user].

    Also strips images from the preview user message (index 1) since preview
    frames are only needed on Turn 1.
    """
    if len(messages) <= 4:
        # Still strip preview images even on first search turn
        if len(messages) >= 2:
            content = messages[1].get("content")
            if isinstance(content, list) and any(b.get("type") == "image_url" for b in content):
                messages[1]["content"] = [b for b in content if b.get("type") != "image_url"]
        return
    # Keep first 3 (system + preview user + preview assistant) + last message (current search)
    messages[3:] = [messages[-1]]
    # Strip preview images
    content = messages[1].get("content")
    if isinstance(content, list) and any(b.get("type") == "image_url" for b in content):
        messages[1]["content"] = [b for b in content if b.get("type") != "image_url"]


def _synthetic_observation(chunk_idx: int, description: str, answer: str | None = None) -> str:
    """Well-formed observation reply rebuilt from a truncated or tag-less one."""
    obs = {"description": description}
    if answer:
        obs["answer"] = answer
    return (f"<think>Observing chunk {chunk_idx + 1}.</think>"
            f"<observation>{json.dumps(obs, ensure_ascii=False)}</observation>")


def _preview_with_labels(response: str, summaries_raw: str) -> str:
    """Well-formed preview reply rebuilt with the labels a follow-up call returned."""
    head = "".join(f"<{tag}>{extract_tag_content(response, tag)}</{tag}>"
                   for tag in ("think", "hypothesis") if has_tag(response, tag))
    return f"{head}<summaries>{summaries_raw}</summaries>"


class BeliefAgent:
    def __init__(self, model: str = "Qwen/Qwen3-VL-235B-A22B-Instruct", max_turns: int = MAX_SEARCH_TURNS,
                 temperature: float = 0.7, max_completion_tokens: int = 512,
                 preview_max_tokens: int = 768,
                 max_retries: int = 3, retry_delay: float = 1.0,
                 encoder: SiglipEncoder | None = None,
                 scorer: "Scorer | None" = None,
                 timeout: float = 300.0):
        self.client = openai.AsyncOpenAI(timeout=timeout)
        self.model = model
        self.max_turns = max_turns
        self.temperature = temperature
        self.max_completion_tokens = max_completion_tokens
        self.preview_max_tokens = preview_max_tokens
        self.max_retries = max_retries
        self.retry_delay = retry_delay
        self.encoder = encoder
        self.scorer = scorer

    async def close(self):
        await self.client.close()

    async def _call(self, messages: list[dict],
                    max_tokens: int | None = None) -> tuple[str, int]:
        """Call the model with retries. Returns (content, total_tokens).

        Retries on: API errors (rate limit, 5xx), None content, and
        empty/1-token responses (model produced EOS immediately).
        On retry, temperature is bumped slightly to perturb sampling.
        """
        n_images = sum(1 for m in messages for c in (m.get("content") or [])
                       if isinstance(c, dict) and c.get("type") == "image_url")
        n_text_chars = sum(len(c.get("text", "")) for m in messages
                          for c in (m.get("content") or []) if isinstance(c, dict) and c.get("type") == "text")
        if isinstance(messages[-1].get("content"), str):
            n_text_chars += len(messages[-1]["content"])
        est_vision_tokens = n_images * 1225
        logger.info(f"[_call] {len(messages)} msgs, {n_images} images (~{est_vision_tokens} vision tok), "
                    f"~{n_text_chars} text chars, max_tokens={max_tokens or self.max_completion_tokens}")
        last_error = None
        for attempt in range(self.max_retries):
            temp = min(1.0, self.temperature + attempt * 0.1)
            try:
                resp = await self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    max_completion_tokens=max_tokens or self.max_completion_tokens,
                    temperature=temp,
                )
                choice = resp.choices[0]
                content = choice.message.content
                usage = resp.usage
                finish_reason = choice.finish_reason
                prompt_tok = usage.prompt_tokens if usage else "?"
                completion_tok = usage.completion_tokens if usage else "?"
                total_tok = usage.total_tokens if usage else "?"

                # Retry on None content or empty/1-token responses
                if content is None or (isinstance(completion_tok, int) and completion_tok <= 1):
                    logger.warning(f"[_call] Empty response (attempt {attempt+1}/{self.max_retries}): "
                                   f"content={'None' if content is None else repr(content)} "
                                   f"finish_reason={finish_reason} prompt_tokens={prompt_tok} "
                                   f"completion_tokens={completion_tok} n_images={n_images}")
                    if attempt < self.max_retries - 1:
                        await asyncio.sleep(self.retry_delay)
                        continue
                    if content is None:
                        raise RuntimeError(
                            f"Model returned None content after {self.max_retries} attempts: "
                            f"finish_reason={finish_reason}, prompt_tokens={prompt_tok}")
                    # Last attempt with 1-token content — return it, caller handles format

                content = _fix_tool_call_tag(content)
                logger.info(f"[_call] OK: {prompt_tok} prompt + {completion_tok} completion = {total_tok} total, "
                            f"finish_reason={finish_reason}")
                return content, total_tok if isinstance(total_tok, int) else 0
            except (openai.RateLimitError, openai.APIStatusError,
                    openai.APIConnectionError, openai.APITimeoutError) as e:
                last_error = e
                status = getattr(e, "status_code", None)
                if status and status < 500 and not isinstance(e, openai.RateLimitError):
                    raise
                delay = self.retry_delay * (2 ** attempt)
                logger.warning(f"API error (attempt {attempt+1}/{self.max_retries}): {e}. Retry in {delay:.0f}s")
                await asyncio.sleep(delay)
        raise last_error

    @staticmethod
    def _select_preview_frames(engine: BeliefEngine, frames: torch.Tensor,
                                fps: float, n_per_chunk: int = 2
                                ) -> tuple[list[list[tuple[float, str]]], list[list[int]]]:
        import base64
        from io import BytesIO
        chunk_ranges = [(c.start, c.end) for c in engine.chunks]
        pil_result, all_indices = select_preview_frames(chunk_ranges, frames, fps, n_per_chunk)
        b64_result: list[list[tuple[float, str]]] = []
        for chunk_frames in pil_result:
            if not chunk_frames:
                b64_result.append([])
                continue
            converted = []
            for ts, img in chunk_frames:
                buf = BytesIO()
                img.save(buf, format="JPEG")
                b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
                converted.append((ts, f"data:image/jpeg;base64,{b64}"))
            b64_result.append(converted)
        return b64_result, all_indices

    def _resize_search_frame(self, frame: torch.Tensor) -> str:
        frame = _resize_frame(frame, HIGH_RES_MAX_PIXELS)
        return frames_to_base64(frame.unsqueeze(0))[0]

    async def _answers_match(self, question: str, reference: str, prediction: str) -> bool:
        """Ask the teacher whether an open-ended answer agrees with the ground truth.

        Raises when no attempt gives a verdict: an answer that could not be
        checked is not a wrong answer, and its example is run again on resume.
        """
        if not reference or not prediction:
            return False
        prompt = make_equivalence_prompt(question, reference, prediction)
        failure = None
        for attempt in range(self.max_retries):
            try:
                resp = await self.client.chat.completions.create(
                    model=self.model, temperature=0.0, max_completion_tokens=16,
                    messages=[{"role": "user", "content": prompt}],
                )
                verdict = parse_yes_no(resp.choices[0].message.content)
                if verdict is not None:
                    return verdict
                failure = f"reply is neither Yes nor No: {resp.choices[0].message.content!r}"
            except openai.OpenAIError as e:
                failure = e
            logger.warning(f"Answer check failed (attempt {attempt + 1}/{self.max_retries}): {failure}")
            if attempt < self.max_retries - 1:
                await asyncio.sleep(self.retry_delay * (2 ** attempt))
        raise RuntimeError(f"Answer check gave no verdict in {self.max_retries} attempts: {failure}")

    def _score_observation(self, response: str, chunk, engine: BeliefEngine,
                            options_list: list[str] | None, question: str,
                            turn: int, evidence_log: list[dict],
                            frame_indices: list[int] | None = None,
                            hypothesis: str | None = None) -> dict | None:
        """Parse observation, compute score, update engine and evidence_log.

        Scores as environment.score_and_update does: against the hypothesis
        (single NLI pair, no option attribution) when the preview gave one,
        else per option with the letter the observation names.
        Returns NLI debug dict (P(E/N/C)) when hypothesis scoring is used.
        """
        obs_raw = extract_tag_content(response, "observation")
        description, teacher_answer = self._parse_observation(obs_raw)

        nli_debug = None
        if hypothesis and self.scorer and description.strip():
            result = self.scorer.score(description, question, hypothesis=hypothesis)
            score = result.score
            nli_debug = result.debug
            best_letter = None
        elif self.scorer and description.strip():
            result = self.scorer.score(description, question, options=options_list,
                                       answer_letter=teacher_answer)
            score = result.score
            best_letter = chr(65 + result.best_option_idx) if result.best_option_idx is not None else None
        else:
            score, best_letter = -1.0, None

        answer_text = None
        answer_letter = None
        # Option evidence is tracked under per-option scoring only, as in
        # environment.score_and_update.
        if not hypothesis and best_letter is not None:
            letter = teacher_answer if teacher_answer is not None else best_letter
            answer_letter = extract_answer_letter(letter, options_list) if letter else None
        if answer_letter and options_list:
            idx = ord(answer_letter) - 65
            if 0 <= idx < len(options_list):
                answer_text = options_list[idx]

        ev = {"chunk": chunk.idx, "score": score, "reason": description}
        if answer_text is not None:
            ev["answer"] = answer_text
        engine.update([ev], turn=turn)
        log_entry = {
            "turn": turn, "chunk": chunk.idx, "score": score,
            "description": description, "answer_letter": answer_letter,
            "teacher_answer": (extract_answer_letter(teacher_answer, options_list)
                               if teacher_answer else None),
        }
        if frame_indices is not None:
            log_entry["frame_indices"] = frame_indices
        evidence_log.append(log_entry)
        return nli_debug

    async def generate_trace(self, example: dict, video_data: dict,
                              frame_embs: torch.Tensor,
                              question_emb: torch.Tensor) -> dict | None:
        """Generate a full belief-search trace for one QA example.

        Args:
            example: JSONL record with id, question, options, target, duration, keyframe_seconds
            video_data: output of load_video() with frames, fps, duration
            frame_embs: (T, D) SigLIP frame embeddings
            question_emb: (1, D) SigLIP question embedding

        Returns:
            Trace dict or None on unrecoverable failure.
        """
        frames = video_data["frames"]
        fps = video_data["fps"]
        duration = video_data["duration"]

        question_text, options_list = question_and_options(example)

        opt_str = "  ".join(f"({chr(65+i)}) {o}" for i, o in enumerate(options_list)) if options_list else "(open-ended)"
        correct_answer = example.get("target", {}).get("answer", "") or example.get("answer", "")
        logger.info(f"[{example['id']}] === START === Q: {question_text[:80]} | {opt_str} | GT: {correct_answer[:40]}")
        logger.info(f"[{example['id']}] Video: {example['video']} | {len(frames)} frames, {duration:.1f}s")

        boundaries = detect_scene_boundaries(frame_embs)
        chunk_embs, chunk_ranges = compute_chunk_embeddings(boundaries, frame_embs, fps)
        engine = condition_on_question(question_emb, chunk_embs, chunk_ranges,
                                       options=options_list)
        logger.info(f"[{example['id']}] Chunks: {len(engine.chunks)} (from {len(chunk_ranges)} scenes)")

        chunks_for_prompt = [
            {"start": c.start, "end": c.end, "desc": c.desc}
            for c in engine.chunks
        ]
        priors = [c.prior for c in engine.chunks]

        conversation: list[dict] = []
        belief_snapshots: list[dict] = []
        evidence_log: list[dict] = []
        total_tokens = 0

        conversation.append({"role": "system", "content": system_prompt(options_list)})

        # Phase 2: Turn 1 (preview) — record initial snapshot
        init_snap = {
            "turn": 0,
            "beliefs": [c.belief for c in engine.chunks],
            "searched": [c.idx for c in engine.chunks if c.searched],
        }
        if engine.options and engine.option_log_evidence:
            init_snap["option_beliefs"] = engine.option_beliefs()
            init_snap["option_entropy"] = engine.option_entropy()
        belief_snapshots.append(init_snap)

        preview_frames_by_chunk, preview_frame_indices = self._select_preview_frames(engine, frames, fps)

        preview_blocks = make_preview_prompt(
            question=question_text,
            options=options_list,
            preview_frames_by_chunk=preview_frames_by_chunk,
            chunks=chunks_for_prompt,
            priors=priors,
            duration=duration,
        )

        openai_preview = qwen_blocks_to_openai(preview_blocks)
        conversation.append({"role": "user", "content": preview_blocks})

        # Preview: no oracle — hypothesis should be based on question + frames only
        preview_system = system_prompt(options_list)
        openai_messages = [
            {"role": "system", "content": preview_system},
            {"role": "user", "content": openai_preview},
        ]

        response, tokens = await self._call(openai_messages, max_tokens=self.preview_max_tokens)
        total_tokens += tokens

        if not has_tag(response, "think"):
            logger.warning(f"[{example['id']}] Preview missing <think>, retrying. Response:\n{response}")
            openai_messages.append({"role": "assistant", "content": response})
            openai_messages.append({"role": "user", "content": [{"type": "text",
                "text": "Please wrap your reasoning in <think>...</think> tags, "
                'then label chunks with <summaries>{"1": "label", ...}</summaries>.'}]})
            response, tokens = await self._call(openai_messages, max_tokens=self.preview_max_tokens)
            total_tokens += tokens
            if not has_tag(response, "think"):
                logger.warning(f"[{example['id']}] Preview format failure after retry. Response:\n{response}")
                return None
            openai_messages.pop()
            openai_messages.pop()

        summaries_raw = extract_tag_content(response, "summaries")
        if not summaries_raw:
            logger.info(f"[{example['id']}] Preview missing <summaries>, retrying")
            openai_messages.append({"role": "assistant", "content": response})
            openai_messages.append({"role": "user", "content": [{"type": "text",
                "text": 'Now label each chunk with <summaries>{"1": "brief label", "2": "brief label", ...}</summaries>.'}]})
            retry_resp, extra_tokens = await self._call(openai_messages, max_tokens=256)
            total_tokens += extra_tokens
            summaries_raw = extract_tag_content(retry_resp, "summaries")
            if not summaries_raw:
                logger.warning(f"[{example['id']}] Preview has no <summaries> after retry. Response:\n{retry_resp}")
                return None
            response = _preview_with_labels(response, summaries_raw)
            openai_messages.pop()
            openai_messages.pop()
        summaries = json_loads(summaries_raw)
        if isinstance(summaries, dict):
            for key, desc in summaries.items():
                try:
                    idx = int(key) - 1  # 1-indexed in prompt
                except (ValueError, TypeError):
                    continue
                if 0 <= idx < len(engine.chunks):
                    engine.chunks[idx].desc = str(desc)

        # Inject oracle for search turns only (guides accurate descriptions)
        correct_letter = extract_answer_letter(correct_answer, options_list) if options_list else None
        oracle_hint = correct_letter if correct_letter else correct_answer
        if oracle_hint:
            oracle_suffix = (
                f"\n\n[Distillation oracle — not visible to the student model]\n"
                f"The correct answer is {oracle_hint}.\n"
                f"Use this to write accurate, honest visual descriptions. "
                f"Do NOT reveal or hint at the answer in your <think>, <observation>, "
                f"or any other output. Describe only what you actually see in the frames. "
                f"If nothing relevant is visible, describe what IS present instead. "
                f"Never write negation-framed descriptions like 'no X visible'."
            )
            openai_messages[0]["content"] = preview_system + oracle_suffix

        hypothesis = extract_tag_content(response, "hypothesis")
        think = extract_tag_content(response, "think")
        logger.info(f"[{example['id']}] PREVIEW\n"
                     f"  Think: {(think or '(none)')[:200]}\n"
                     f"  Hypothesis: {hypothesis or '(none)'}\n"
                     f"  Labels: {', '.join(f'c{c.idx}={c.desc}' for c in engine.chunks)}")

        conversation.append({"role": "assistant", "content": response})
        openai_messages.append({"role": "assistant", "content": response})

        model_answer = None
        consecutive_noise = 0
        for turn in range(1, self.max_turns + 1):
            chunk = engine.select_next()
            if chunk is None:
                break
            engine.mark_searched(chunk.idx)

            # Skip zero-duration chunks
            if chunk.end - chunk.start < 1e-3:
                belief_snapshots.append({
                    "turn": turn,
                    "beliefs": [c.belief for c in engine.chunks],
                    "searched": [c.idx for c in engine.chunks if c.searched],
                })
                continue

            sel_frames, timestamps = select_frames(
                question_emb, frame_embs, frames,
                chunk.start, chunk.end, fps, k=8,
            )
            search_frame_indices = [round(ts * fps) for ts in timestamps]
            hi_res_b64 = []
            for f in sel_frames:
                hi_res_b64.append(self._resize_search_frame(f))

            turns_remaining = self.max_turns - turn

            search_blocks = make_search_prompt(
                frames=hi_res_b64,
                timestamps=timestamps,
                belief_summary=engine.format_summary(),
                chunk_idx=chunk.idx + 1,
                turns_remaining=turns_remaining,
                chunk_start=chunk.start,
                chunk_end=chunk.end,
                question=question_text,
                options=options_list,
            )

            nudge = engine.get_nudge(consecutive_noise)
            if nudge:
                search_blocks.append({"type": "text", "text": nudge})

            openai_search = qwen_blocks_to_openai(search_blocks)
            conversation.append({"role": "user", "content": search_blocks})
            openai_messages.append({"role": "user", "content": openai_search})

            # Drop old search turns — belief summary has full history
            _truncate_search_history(openai_messages)

            pre_snapshot = {
                "turn": turn,
                "phase": "pre",
                "beliefs": [c.belief for c in engine.chunks],
                "searched": [c.idx for c in engine.chunks if c.searched],
            }
            if engine.options and engine.option_log_evidence:
                pre_snapshot["option_beliefs"] = engine.option_beliefs()
                pre_snapshot["option_entropy"] = engine.option_entropy()

            response, tokens = await self._call(openai_messages)
            total_tokens += tokens

            # Retry if observation without <think> (format compliance)
            if (has_tag(response, "observation") and not has_tag(response, "think")
                    and not has_tag(response, "answer")):
                logger.info(f"[{example['id']}] Observation missing <think>, retrying with higher temp")
                openai_messages.append({"role": "assistant", "content": response})
                openai_messages.append({"role": "user", "content": [{"type": "text",
                    "text": "Wrap your reasoning in <think>...</think> before the <observation>."}]})
                response, extra_tokens = await self._call(openai_messages)
                total_tokens += extra_tokens
                openai_messages.pop()
                openai_messages.pop()

            if has_tag(response, "answer"):
                model_answer = extract_tag_content(response, "answer")
                think = extract_tag_content(response, "think")
                conversation.append({"role": "assistant", "content": response})
                belief_snapshots.append(pre_snapshot)
                beliefs_str = " ".join(f"c{c.idx}={'%.2f' % c.belief}{'*' if c.searched else ''}"
                                       for c in engine.chunks)
                logger.info(f"[{example['id']}] TURN {turn} c{chunk.idx} "
                            f"({chunk.start:.0f}-{chunk.end:.0f}s) -> ANSWER: {model_answer}\n"
                            f"  Think: {(think or '(none)')[:300]}\n"
                            f"  Beliefs: {beliefs_str}")
                break

            # Try complete observation tag first, then partial extraction
            has_obs = has_tag(response, "observation")
            if not has_obs:
                partial = self._extract_partial_observation(response)
                if partial:
                    desc, ans = partial
                    logger.info(f"[{example['id']}] Partial observation extracted: desc=\"{desc}\" ans={ans}")
                    response = _synthetic_observation(chunk.idx, desc, ans)
                    has_obs = True

            if has_obs:
                nli_debug = self._score_observation(
                    response, chunk, engine, options_list, question_text,
                    turn, evidence_log,
                    frame_indices=search_frame_indices, hypothesis=hypothesis)
                ev = evidence_log[-1]
                last_score = ev["score"]
                consecutive_noise = consecutive_noise + 1 if last_score <= 0 else 0
                import math as _math
                n = len(engine.chunks)
                max_ent = _math.log2(n) if n > 1 else 1.0
                cur_ent = engine.entropy()
                beliefs_str = " ".join(f"c{c.idx}={'%.2f' % c.belief}{'*' if c.searched else ''}"
                                       for c in engine.chunks)
                nli_str = ""
                if nli_debug:
                    nli_str = (f"  NLI: P(E)={nli_debug['p_entail']:.3f} "
                               f"P(N)={nli_debug['p_neutral']:.3f} "
                               f"P(C)={nli_debug['p_contra']:.3f}\n")
                opt_str = ""
                if engine.options and engine.option_log_evidence:
                    ob = engine.option_beliefs()
                    opt_str = ("  Options: " +
                               " ".join(f"({k}){v:.0%}" for k, v in ob.items()) + "\n")
                logger.info(f"[{example['id']}] TURN {turn} c{chunk.idx} "
                            f"({chunk.start:.0f}-{chunk.end:.0f}s)\n"
                            f"  Desc: \"{ev['description']}\"\n"
                            f"  Score: {last_score:+.1f}  "
                            f"Entropy: {cur_ent:.2f}/{max_ent:.2f} ({cur_ent/max_ent:.2f})\n"
                            f"{nli_str}{opt_str}"
                            f"  Beliefs: {beliefs_str}")

                conversation.append({"role": "assistant", "content": response})
                openai_messages.append({"role": "assistant", "content": response})

                belief_snapshots.append(pre_snapshot)
                post_snapshot = {
                    "turn": turn,
                    "phase": "post",
                    "beliefs": [c.belief for c in engine.chunks],
                    "searched": [c.idx for c in engine.chunks if c.searched],
                }
                if engine.options and engine.option_log_evidence:
                    post_snapshot["option_beliefs"] = engine.option_beliefs()
                    post_snapshot["option_entropy"] = engine.option_entropy()
                belief_snapshots.append(post_snapshot)
            else:
                # Neither answer nor observation — retry once
                openai_messages.append({"role": "assistant", "content": response})
                if options_list:
                    retry_text = (
                        "Invalid format. Output <think>reasoning</think> then either "
                        '<observation>{"description": "...", "answer": "LETTER"}</observation> or '
                        "<answer>ANSWER</answer>."
                    )
                else:
                    retry_text = (
                        "Invalid format. Output <think>reasoning</think> then either "
                        '<observation>{"description": "..."}</observation> or '
                        "<answer>your answer</answer>."
                    )
                openai_messages.append({"role": "user", "content": [{"type": "text", "text": retry_text}]})
                response, tokens = await self._call(openai_messages)
                total_tokens += tokens
                openai_messages.pop()
                openai_messages.pop()

                if has_tag(response, "answer"):
                    model_answer = extract_tag_content(response, "answer")
                    conversation.append({"role": "assistant", "content": response})
                    belief_snapshots.append(pre_snapshot)
                    break

                has_obs2 = has_tag(response, "observation")
                if not has_obs2:
                    partial = self._extract_partial_observation(response)
                    if partial:
                        desc, ans = partial
                        response = _synthetic_observation(chunk.idx, desc, ans)
                        has_obs2 = True

                if has_obs2:
                    self._score_observation(response, chunk, engine,
                                             options_list, question_text,
                                             turn, evidence_log,
                                             frame_indices=search_frame_indices,
                                             hypothesis=hypothesis)
                    last_score = evidence_log[-1]["score"]
                    consecutive_noise = consecutive_noise + 1 if last_score <= 0 else 0

                    conversation.append({"role": "assistant", "content": response})
                    openai_messages.append({"role": "assistant", "content": response})
                    belief_snapshots.append(pre_snapshot)
                    post_snapshot = {
                        "turn": turn,
                        "phase": "post",
                        "beliefs": [c.belief for c in engine.chunks],
                        "searched": [c.idx for c in engine.chunks if c.searched],
                    }
                    if engine.options and engine.option_log_evidence:
                        post_snapshot["option_beliefs"] = engine.option_beliefs()
                        post_snapshot["option_entropy"] = engine.option_entropy()
                    belief_snapshots.append(post_snapshot)
                else:
                    logger.warning(f"[{example['id']}] Format failure at turn {turn}, skipping")
                    return None

        if model_answer is None:
            logger.warning(f"[{example['id']}] No answer produced after {len(evidence_log)} observations")
            return None
        # The loop ended on the answer turn: keep what the teacher saw there.
        answer_turn = {"turn": turn, "chunk": chunk.idx, "frame_indices": search_frame_indices}

        if options_list:
            model_letter = extract_answer_letter(model_answer, options_list)
            correct = model_letter is not None and model_letter == correct_letter
        else:
            correct = await self._answers_match(question_text, correct_answer, model_answer)

        scores = [e["score"] for e in evidence_log]
        scores_str = ", ".join(f"{s:+.1f}" for s in scores)
        gt_display = correct_letter or correct_answer[:40]
        logger.info(f"[{example['id']}] {'CORRECT' if correct else 'WRONG'}  "
                    f"answer={model_answer}  GT={gt_display}  "
                    f"turns={len(evidence_log)}  scores=[{scores_str}]  "
                    f"tokens={total_tokens}  hypothesis={hypothesis or '(none)'}")

        # Compute keyframe alignment metadata
        keyframe_seconds = example.get("keyframe_seconds", [])
        keyframe_chunks = []
        for ks in keyframe_seconds:
            for c in engine.chunks:
                if c.start <= ks < c.end or (c.start <= ks <= c.end and c is engine.chunks[-1]):
                    if c.idx not in keyframe_chunks:
                        keyframe_chunks.append(c.idx)
                    break

        keyframe_max_belief = max(
            (engine.chunks[i].belief for i in keyframe_chunks), default=None
        )

        # Serialize conversation (strip image data for storage)
        conv_serializable = []
        for msg in conversation:
            if isinstance(msg.get("content"), list):
                text_blocks = [b for b in msg["content"] if b.get("type") == "text"]
                image_count = sum(1 for b in msg["content"]
                                  if b.get("type") in ("image", "image_url"))
                if image_count > 0:
                    text_blocks.insert(0, {"type": "text",
                                           "text": f"[{image_count} images]"})
                conv_serializable.append({"role": msg["role"], "content": text_blocks})
            else:
                conv_serializable.append(msg)

        return {
            "id": example["id"],
            "video": example["video"],
            "question": example["question"],
            "options": options_list,
            "answer": correct_answer,
            "model_answer": model_answer,
            "correct": correct,
            "turns": len([s for s in belief_snapshots if s.get("turn", 0) > 0 and s.get("phase") != "post"]),
            "conversation": conv_serializable,
            "belief_snapshots": belief_snapshots,
            "chunks": [
                {"start": c.start, "end": c.end, "desc": c.desc, "prior": c.prior}
                for c in engine.chunks
            ],
            "evidence_log": evidence_log,
            "hypothesis": hypothesis,
            "preview_frame_indices": preview_frame_indices,
            "answer_turn": answer_turn,
            "distil_meta": {
                "keyframe_seconds": keyframe_seconds,
                "keyframe_chunks": keyframe_chunks,
                "keyframe_max_belief": keyframe_max_belief,
                "total_tokens": total_tokens,
                "model": self.model,
            },
        }

    @staticmethod
    def _parse_observation(obs_raw: str | None) -> tuple[str, str | None]:
        """Parse observation JSON. Returns (description, answer_letter_or_None)."""
        if obs_raw is None:
            return "", None
        obs = json_loads(obs_raw)
        if isinstance(obs, dict):
            return str(obs.get("description", "")), obs.get("answer")
        return str(obs_raw), None

    @staticmethod
    def _extract_partial_observation(response: str) -> tuple[str, str | None] | None:
        """Try to extract observation from a truncated response (missing closing tag).

        Handles cases where the model hit the token limit mid-JSON, e.g.:
          <observation>{"description": "A hand holding a phone", "answer": "D
        """
        import re
        m = re.search(r"<observation>(.*)", response, re.DOTALL)
        if not m:
            return None
        fragment = m.group(1).strip()
        if not fragment:
            return None
        obs = json_loads(fragment)
        if isinstance(obs, dict):
            desc = str(obs.get("description", ""))
            if desc:
                return desc, obs.get("answer")
        # Last resort: extract "description" value with regex
        m2 = re.search(r'"description"\s*:\s*"([^"]+)"', fragment)
        if m2:
            desc = m2.group(1)
            m3 = re.search(r'"answer"\s*:\s*"([A-Z])"', fragment)
            answer = m3.group(1) if m3 else None
            return desc, answer
        return None

