"""Multi-turn belief-search loop for student model (Qwen3-VL) inference."""

import copy
import logging

import torch
from json_repair import loads as json_loads
from PIL import Image

from belief_search.belief import BeliefEngine, Chunk, Scorer, condition_on_question
from belief_search.prompts import (
    MAX_SEARCH_TURNS,
    make_preview_prompt, make_search_prompt,
    make_global_prompt, global_system_prompt,
    has_tag, extract_tag_content, extract_answer_letter,
    system_prompt,
)
from belief_search.video import (
    detect_scene_boundaries, compute_chunk_embeddings,
    select_frames, prepare_frames_for_vlm,
    select_preview_frames, SiglipEncoder,
)
from belief_search.qwen_vl_utils import process_vision_info

logger = logging.getLogger(__name__)

NOISE_FLOOR_SCORE = -1.0


def parse_belief_response(text: str) -> dict:
    """Parse model response into structured output."""
    if has_tag(text, "answer"):
        content = extract_tag_content(text, "answer")
        return {"type": "answer", "content": content or ""}

    if has_tag(text, "observation"):
        obs_raw = extract_tag_content(text, "observation")
        if obs_raw is None:
            return {"type": "observation", "description": "", "answer": None}
        try:
            obs = json_loads(obs_raw)
            return {
                "type": "observation",
                "description": str(obs.get("description", "")),
                "answer": obs.get("answer"),
            }
        except Exception:
            return {"type": "observation", "description": str(obs_raw), "answer": None}

    if has_tag(text, "summaries"):
        raw = extract_tag_content(text, "summaries")
        if raw is None:
            return {"type": "summaries", "content": {}}
        try:
            content = json_loads(raw)
            return {"type": "summaries", "content": content if isinstance(content, dict) else {}}
        except Exception:
            return {"type": "summaries", "content": {}}

    # The model sometimes stops right after the JSON, without </observation>.
    _, opened, rest = text.rpartition("<observation>")
    if opened and rest.rstrip().endswith("}"):
        return parse_belief_response(f"<observation>{rest}</observation>")

    return {"type": "invalid"}


def score_and_update(
    description: str,
    answer_letter: str | None,
    chunk: Chunk,
    engine: BeliefEngine,
    options: list[str] | None,
    question: str,
    scorer: "Scorer | None",
    turn: int,
    hypothesis: str | None = None,
) -> tuple[float, str | None]:
    """Score an observation via Scorer and update the engine.

    Returns (score, best_letter) where best_letter is the scorer's
    independently determined best option (None for open-ended/hypothesis).
    """
    if scorer and description.strip():
        if hypothesis:
            result = scorer.score(description, question, hypothesis=hypothesis)
        else:
            result = scorer.score(description, question, options=options,
                                  answer_letter=answer_letter)
        score = result.score
        best_idx = result.best_option_idx
        best_letter = chr(65 + best_idx) if best_idx is not None else None
    else:
        score, best_letter = NOISE_FLOOR_SCORE, None

    answer_text = None
    if not hypothesis:
        if best_letter is not None:
            final_letter = answer_letter if answer_letter is not None else best_letter
            final_letter = extract_answer_letter(final_letter, options) if final_letter else None
        else:
            final_letter = None

        if final_letter and options:
            idx = ord(final_letter) - 65
            if 0 <= idx < len(options):
                answer_text = options[idx]

    ev = {"chunk": chunk.idx, "score": score, "reason": description}
    if answer_text is not None:
        ev["answer"] = answer_text
    engine.update([ev], turn=turn)
    return score, best_letter


def _compute_agree(
    model_answer: str | None,
    scorer_letter: str | None,
    options: list[str] | None,
    score: float,
) -> bool:
    """Model-scorer agreement for one turn, logged as belief/calibration_mean."""
    if options is not None:
        if model_answer is None or scorer_letter is None:
            return False
        model_letter = extract_answer_letter(str(model_answer), options)
        return model_letter is not None and model_letter == scorer_letter
    return score > NOISE_FLOOR_SCORE


def _truncated_for_generation(messages: list[dict]) -> list[dict]:
    """Return system + preview pair + current search turn for model input.

    The belief summary in each search prompt encodes full history, so old
    search turns are dropped. Preview images stay for the first search turn
    and are stripped afterwards; grpo_trainer._build_per_turn_views mirrors
    this. The original messages list is NOT mutated.
    """
    if len(messages) <= 4:
        return messages
    # system + preview_user + preview_assistant + current_user
    preview_user = messages[1]
    content = preview_user.get("content")
    if isinstance(content, list) and any(b.get("type") == "image" for b in content):
        preview_user = dict(preview_user)
        preview_user["content"] = [b for b in content if b.get("type") != "image"]
    return [messages[0], preview_user, messages[2], messages[-1]]


class BeliefVideoInteraction:
    def __init__(
        self,
        processor=None,
        model=None,
        encoder: SiglipEncoder | None = None,
        scorer: "Scorer | None" = None,
        max_turns: int = MAX_SEARCH_TURNS,
        max_new_tokens_per_turn: int = 512,
        preview_max_tokens: int = 768,
        generate_fn=None,
        global_threshold: float = 0.63,  # 0 disables the global path
        global_frames: int = 128,
        scene_threshold: float = 0.5,
    ):
        self.processor = processor
        self.model = model
        self.encoder = encoder
        self.scorer = scorer
        self.max_turns = max_turns
        self.max_new_tokens_per_turn = max_new_tokens_per_turn
        self.preview_max_tokens = preview_max_tokens
        self.generate_fn = generate_fn
        self.global_threshold = global_threshold
        self.global_frames = global_frames
        self.scene_threshold = scene_threshold

    def update_model_and_processor(self, model=None, processor=None):
        if model is not None:
            self.model = model
        if processor is not None:
            self.processor = processor

    def generate(self, messages_batch: list, multimodal_cache: list[dict],
                 **kwargs) -> list[dict]:
        """Run belief-search loop for each example.

        Args:
            messages_batch: Unused, accepted for GRPO trainer API compatibility.
            multimodal_cache: List of cache dicts with video, embedding, fps,
                duration, question, and options. A None entry (unreadable
                video) yields an empty trajectory.

        Returns:
            List of result dicts, each containing 'messages' (conversation),
            'sampled' (per reply, the token ids and finish reason vLLM
            returned, else None), 'engine' (BeliefEngine), 'evidence_log'
            and 'turns'.
        """
        return [
            self._empty_result() if cache is None else self._run_single(cache, **kwargs)
            for cache in multimodal_cache
        ]

    def _run_single(self, cache: dict, **kwargs) -> dict:
        frames = cache["video"]
        embeddings = cache["embedding"]
        fps = cache["fps"]
        duration = cache["duration"]
        question = cache["question"]
        options = cache.get("options")

        boundaries = detect_scene_boundaries(embeddings, threshold=self.scene_threshold)
        chunk_embs, chunk_ranges = compute_chunk_embeddings(boundaries, embeddings, fps)

        if not chunk_ranges:
            return self._empty_result()

        question_emb = cache.get("question_emb")
        if question_emb is None and self.encoder is not None:
            question_emb = self.encoder.encode_text([question])
        if question_emb is None:
            raise ValueError("question_emb must be in cache or encoder must be provided")

        engine = condition_on_question(question_emb, chunk_embs, chunk_ranges,
                                       options=options)

        if engine.n_eff is not None and engine.n_raw_chunks is not None:
            n_eff = engine.n_eff
            n_raw = engine.n_raw_chunks
            n_eff_ratio = n_eff / max(n_raw, 1)
        else:
            n_eff = 0.0
            n_raw = 0
            n_eff_ratio = 0.0

        sim_mean = engine.sim_mean if engine.sim_mean is not None else 0.0

        if self.global_threshold > 0:
            # Routing uses fixed reference (32) so the decision is independent
            # of global_frames.  global_frames only controls how many DPP frames
            # the global path actually selects.
            _ROUTING_REF = 32
            coverage = min(1.0, _ROUTING_REF / max(n_raw, 1))

            if (coverage + 2 * sim_mean) > self.global_threshold:
                return self._run_global(
                    frames, embeddings, fps, duration,
                    question, options, question_emb,
                    n_eff, n_eff_ratio, sim_mean=sim_mean,
                    video_path=cache.get("video_path"), **kwargs,
                )

        return self._run_search(
            frames, embeddings, fps, duration,
            question, options, question_emb,
            engine, n_eff, n_eff_ratio, sim_mean=sim_mean, **kwargs,
        )

    def _run_global(self, frames, embeddings, fps, duration,
                    question, options, question_emb,
                    n_eff, n_eff_ratio, sim_mean=0.0,
                    video_path: str | None = None, **kwargs) -> dict:
        hires_loaded = False
        if video_path is not None:
            try:
                import decord
                from belief_search.video import smart_resize as _smart_resize
                target_n = min(self.global_frames, max(32, int(duration * 2)))
                vr = decord.VideoReader(video_path, num_threads=1)
                total = len(vr)
                video_fps = vr.get_avg_fps()
                probe = vr[0].asnumpy()
                h0, w0 = probe.shape[0], probe.shape[1]
                del vr, probe
                n_load = max(1, min(target_n, total))
                TOKEN_BUDGET = 120_000
                FACTOR_SQ = 32 * 32
                max_tokens_per_frame = max(128, min(768, TOKEN_BUDGET // n_load))
                frame_max_pixels = max_tokens_per_frame * FACTOR_SQ
                rh, rw = _smart_resize(h0, w0,
                                       min_pixels=4 * FACTOR_SQ,
                                       max_pixels=frame_max_pixels)
                if (rh, rw) != (h0, w0):
                    vr = decord.VideoReader(video_path, num_threads=1, width=rw, height=rh)
                else:
                    vr = decord.VideoReader(video_path, num_threads=1)
                idx = self._select_dpp_frames(
                    question_emb, embeddings, frames, duration, fps, n_load, total,
                )
                frames_np = vr.get_batch(idx).asnumpy()
                del vr
                hires_frames = torch.from_numpy(frames_np).permute(0, 3, 1, 2)
                timestamps = [i / video_fps for i in idx]
                frames_pil = prepare_frames_for_vlm(hires_frames)
                sys_prompt = global_system_prompt(options, n_frames=n_load, duration=duration)
                user_blocks = make_global_prompt(
                    question=question, options=options,
                    frames=frames_pil, timestamps=timestamps,
                    duration=duration,
                )
                hires_loaded = True
            except Exception as e:
                logger.warning(f"Global path: hi-res load failed ({e}); "
                               f"falling back to cached frames")

        if not hires_loaded:
            # Fallback: DPP from cached frames (used by GRPO trainer and
            # when fresh loading fails on corrupted videos).
            k = min(self.global_frames, len(frames), max(32, int(duration * 2)))
            sel_frames, timestamps = select_frames(
                question_emb, embeddings, frames,
                0.0, duration, fps, k=k,
            )
            frames_pil = prepare_frames_for_vlm(sel_frames)
            sys_prompt = global_system_prompt(options, n_frames=len(frames_pil), duration=duration)
            user_blocks = make_global_prompt(
                question=question, options=options,
                frames=frames_pil, timestamps=timestamps,
                duration=duration,
            )

        messages: list[dict] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_blocks},
        ]
        response, sample = self._generate(messages, max_tokens=self.max_new_tokens_per_turn,
                                          **kwargs)
        messages.append({"role": "assistant", "content": response})

        return {
            "messages": messages,
            "sampled": [sample],
            "engine": None,
            "evidence_log": [],
            "turns": 0,
            "initial_entropy": 0.0,
            "final_entropy": 0.0,
            "per_turn_info": [],
            "stopping_info": {"p_max": 1.0, "turns": 0, "max_turns": 0},
            "initial_max_belief": 0.0,
            "initial_concentration": 0.0,
            "final_concentration": 0.0,
            "route": "global",
            "n_eff": n_eff,
            "n_eff_ratio": n_eff_ratio,
            "sim_mean": sim_mean,
        }

    def _run_search(self, frames, embeddings, fps, duration,
                    question, options, question_emb,
                    engine, n_eff, n_eff_ratio, sim_mean=0.0, **kwargs) -> dict:
        # Beliefs start from the question-conditioned prior set by condition_on_question.
        n_chunks = len(engine.chunks)
        initial_entropy = engine.entropy()
        initial_max_belief = max(c.belief for c in engine.chunks)
        # Concentration is over options for MC (flat until evidence arrives), else over chunks.
        initial_concentration = 0.0 if options else initial_max_belief - 1.0 / n_chunks

        chunks_for_prompt = [
            {"start": c.start, "end": c.end, "desc": c.desc}
            for c in engine.chunks
        ]
        priors = [c.prior for c in engine.chunks]

        messages: list[dict] = []
        evidence_log: list[dict] = []
        messages.append({"role": "system", "content": system_prompt(options)})

        if self.scorer is None:
            logger.warning("No scorer — all observations will score as noise floor")

        preview_frames_by_chunk = self._select_preview_frames(engine, frames, fps)
        preview_blocks = make_preview_prompt(
            question=question,
            options=options,
            preview_frames_by_chunk=preview_frames_by_chunk,
            chunks=chunks_for_prompt,
            priors=priors,
            duration=duration,
        )
        messages.append({"role": "user", "content": preview_blocks})

        response, sample = self._generate(messages, max_tokens=self.preview_max_tokens, **kwargs)
        sampled = [sample]
        parsed = parse_belief_response(response)
        if parsed["type"] == "summaries":
            for key, desc in parsed["content"].items():
                try:
                    idx = int(key) - 1
                    if 0 <= idx < len(engine.chunks):
                        engine.chunks[idx].desc = str(desc)
                except (ValueError, TypeError):
                    continue
        hypothesis = extract_tag_content(response, "hypothesis")
        messages.append({"role": "assistant", "content": response})

        per_turn_info: list[dict] = []
        consecutive_noise = 0
        search_turn = 0
        turn = 0
        while turn < self.max_turns:
            turn += 1
            chunk = engine.select_next()
            if chunk is None:
                break

            if chunk.end - chunk.start < 1e-3:
                engine.mark_searched(chunk.idx)
                turn -= 1
                continue

            engine.mark_searched(chunk.idx)
            search_turn += 1
            sel_frames, timestamps = select_frames(
                question_emb, embeddings, frames,
                chunk.start, chunk.end, fps, k=8,
            )
            frames_pil = prepare_frames_for_vlm(sel_frames)
            turns_remaining = self.max_turns - turn

            search_blocks = make_search_prompt(
                frames=frames_pil,
                timestamps=timestamps,
                belief_summary=engine.format_summary(),
                chunk_idx=chunk.idx + 1,
                turns_remaining=turns_remaining,
                chunk_start=chunk.start,
                chunk_end=chunk.end,
                question=question,
                options=options,
            )

            nudge = engine.get_nudge(consecutive_noise)
            if nudge:
                search_blocks.append({"type": "text", "text": nudge})

            messages.append({"role": "user", "content": search_blocks})

            response, sample = self._generate(_truncated_for_generation(messages), **kwargs)
            messages.append({"role": "assistant", "content": response})
            sampled.append(sample)
            parsed = parse_belief_response(response)
            if parsed["type"] != "observation":
                # An answer, or a reply with no usable tags, ends the trajectory.
                break

            score, best_letter = score_and_update(
                parsed["description"], parsed["answer"],
                chunk, engine, options, question,
                self.scorer, search_turn,
                hypothesis=hypothesis,
            )
            consecutive_noise = consecutive_noise + 1 if score <= 0 else 0
            evidence_log.append({
                "turn": search_turn, "chunk": chunk.idx,
                "score": score, "description": parsed["description"],
            })

            ob = engine.option_beliefs()
            per_turn_info.append({
                "option_belief_list": [ob[o] for o in engine.options] if ob else [],
                "max_chunk_belief": max(c.belief for c in engine.chunks),
                "entropy": engine.entropy(),
                "model_letter": parsed["answer"],
                "scorer_letter": best_letter,
                "agree": _compute_agree(parsed["answer"], best_letter, options, score),
                "score": score,
            })

        ob = engine.option_beliefs()
        final_p_max = max(ob.values()) if ob else (
            max(c.belief for c in engine.chunks) if engine.chunks else 0.0
        )
        if options:
            n_opt = len(options)
            final_concentration = (max(ob.values()) - 1.0 / n_opt) if ob and n_opt > 0 else 0.0
        else:
            final_concentration = (
                max(c.belief for c in engine.chunks) - 1.0 / n_chunks
                if n_chunks > 0 else 0.0
            )

        return {
            "messages": messages,
            "sampled": sampled,
            "engine": engine,
            "evidence_log": evidence_log,
            "turns": search_turn,
            "initial_entropy": initial_entropy,
            "final_entropy": engine.entropy(),
            "per_turn_info": per_turn_info,
            "stopping_info": {
                "p_max": final_p_max,
                "turns": search_turn,
                "max_turns": self.max_turns,
            },
            "initial_max_belief": initial_max_belief,
            "initial_concentration": initial_concentration,
            "final_concentration": final_concentration,
            "route": "search",
            "n_eff": n_eff,
            "n_eff_ratio": n_eff_ratio,
            "sim_mean": sim_mean,
        }

    @staticmethod
    def _empty_result() -> dict:
        """Trajectory for a video with no usable frames: no model call and no answer."""
        return {
            "messages": [{"role": "system", "content": ""}],
            "sampled": [], "engine": None, "evidence_log": [],
            "initial_entropy": 0.0, "final_entropy": 0.0, "turns": 0,
            "per_turn_info": [], "stopping_info": {"p_max": 1.0, "turns": 0, "max_turns": 0},
            "initial_max_belief": 0.0, "initial_concentration": 0.0, "final_concentration": 0.0,
            "route": "search", "n_eff": 0.0, "n_eff_ratio": 0.0, "sim_mean": 0.0,
        }

    @staticmethod
    def _select_preview_frames(
        engine: BeliefEngine, frames: torch.Tensor, fps: float,
        n_per_chunk: int = 2,
    ) -> list[list[tuple[float, Image.Image]]]:
        chunk_ranges = [(c.start, c.end) for c in engine.chunks]
        result, _ = select_preview_frames(chunk_ranges, frames, fps, n_per_chunk)
        return result

    @staticmethod
    def _select_dpp_frames(question_emb, embeddings, frames, duration, fps,
                           n_load, total):
        """Source-video indices of the n_load frames the global path decodes.

        DPP selects among the cached frames, and the cache holds the source
        frames at linspace(0, total - 1, T) (see load_video). When DPP returns
        fewer than n_load frames (a video with fewer cached frames, or
        near-duplicate frames), the rest are spread evenly over the video.
        """
        uniform = torch.linspace(0, max(0, total - 1), n_load).round().long().tolist()
        try:
            _, timestamps = select_frames(
                question_emb, embeddings, frames,
                0.0, duration, fps, k=n_load,
            )
        except Exception as e:
            logger.warning(f"DPP selection failed ({e}); falling back to uniform")
            return uniform
        source = torch.linspace(0, max(0, total - 1), len(frames)).round().long().tolist()
        chosen = {source[round(t * fps)] for t in timestamps}
        if len(chosen) < n_load:
            spare = [i for i in uniform if i not in chosen]
            fill = torch.linspace(0, len(spare) - 1, n_load - len(chosen)).round().long().tolist()
            chosen.update(spare[i] for i in fill)
        return sorted(chosen)

    def _generate(self, messages: list[dict], max_tokens: int | None = None,
                  **kwargs) -> tuple[str, dict | None]:
        """Dispatch to external generate_fn, vLLM, or internal HF generation.

        Returns the reply text and, from vLLM, the sampled token ids and finish reason.
        """
        if self.generate_fn is not None:
            return self.generate_fn(messages, max_tokens=max_tokens, **kwargs), None
        sampling_params = kwargs.get("sampling_params")
        if sampling_params is not None:
            if max_tokens is not None:
                sampling_params = copy.copy(sampling_params)
                sampling_params.max_tokens = max_tokens
            return self._vllm_generate(messages, sampling_params=sampling_params)
        return self._single_turn_generate(messages, max_tokens=max_tokens), None

    def _vllm_generate(self, messages: list[dict], sampling_params=None) -> tuple[str, dict]:
        """Generate a single model response via vLLM LLM instance."""
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        image_inputs, video_inputs, video_kwargs = process_vision_info(
            messages, return_video_kwargs=True,
        )
        mm_data = {}
        if image_inputs:
            mm_data["image"] = image_inputs
        if video_inputs:
            mm_data["video"] = video_inputs

        llm_input = {"prompt": text}
        if mm_data:
            llm_input["multi_modal_data"] = mm_data
        # Pass fps metadata so Qwen3-VL's video processor can build
        # temporal position encoding. Without this, vLLM errors with
        # "Video metadata is required but not found in mm input".
        if video_inputs and video_kwargs:
            llm_input["mm_processor_kwargs"] = video_kwargs

        outputs = self.model.generate([llm_input], sampling_params=sampling_params, use_tqdm=False)
        output = outputs[0].outputs[0]
        # The ids end with the stop token unless the reply ran into the token limit.
        return output.text, {"token_ids": list(output.token_ids),
                             "finish_reason": output.finish_reason}

    @torch.inference_mode()
    def _single_turn_generate(self, messages: list[dict],
                               max_tokens: int | None = None) -> str:
        """Generate a single model response from HF model."""
        max_tokens = max_tokens or self.max_new_tokens_per_turn
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text], images=image_inputs, videos=video_inputs,
            return_tensors="pt",
        )
        if hasattr(self.model, "device"):
            inputs = inputs.to(self.model.device)

        # Greedy, like the vLLM path (temperature 0): the checkpoint's own
        # generation config samples.
        output_ids = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        prompt_len = inputs["input_ids"].shape[1]
        generated = output_ids[:, prompt_len:]
        return self.processor.batch_decode(generated, skip_special_tokens=True)[0]
