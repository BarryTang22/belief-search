"""BeliefSFTDataset and PrebuiltSFTDataset for belief-search SFT training."""

import base64
import json
import logging
import os
import re
from collections import OrderedDict
from io import BytesIO
from pathlib import Path

import torch
import torch.nn.functional as F
from json_repair import loads as json_loads

from belief_search.belief import BeliefEngine
from belief_search.prompts import (
    MAX_SEARCH_TURNS,
    make_preview_prompt, make_search_prompt,
    extract_tag_content, question_and_options,
    system_prompt,
)
from belief_search.video import (
    load_video, frames_to_base64, SiglipEncoder,
    prepare_frames_for_vlm, select_preview_frames, frame_span,
    MAX_CACHE_FRAMES,
)

logger = logging.getLogger(__name__)


def _pil_to_data_uris(images) -> list[str]:
    """Convert PIL images to base64 data URI strings."""
    result = []
    for img in images:
        buf = BytesIO()
        img.save(buf, format="JPEG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        result.append(f"data:image/jpeg;base64,{b64}")
    return result


class _VideoCache:
    """LRU cache for video data + embeddings, loading directly from cache files."""

    def __init__(self, maxsize: int = 8):
        self._cache: OrderedDict[str, tuple[dict, torch.Tensor]] = OrderedDict()
        self._maxsize = maxsize

    def get(self, path: str, encoder: SiglipEncoder | None = None) -> tuple[dict, torch.Tensor]:
        if path in self._cache:
            self._cache.move_to_end(path)
            return self._cache[path]

        video_data = load_video(path)

        feature_cache_path = path + ".feature_cache"
        if Path(feature_cache_path).exists():
            embeds = torch.load(feature_cache_path, map_location="cpu", weights_only=True)
            if len(embeds) > MAX_CACHE_FRAMES:
                idx = torch.linspace(0, len(embeds) - 1, MAX_CACHE_FRAMES).round().long()
                embeds = embeds[idx]
            frame_embs = F.normalize(embeds.float(), dim=-1)
        elif encoder is not None:
            frame_embs = encoder.encode_video(path)
        else:
            raise FileNotFoundError(
                f"No .feature_cache for {path} and no SiglipEncoder provided"
            )

        self._cache[path] = (video_data, frame_embs)
        if len(self._cache) > self._maxsize:
            self._cache.popitem(last=False)
        return video_data, frame_embs


class BeliefSFTDataset(torch.utils.data.Dataset):
    def __init__(self, trace_path: str, video_root: str,
                 encoder: SiglipEncoder | None = None,
                 preview_frames_per_chunk: int = 2,
                 search_frames_per_chunk: int = 8):
        self.traces: list[dict] = []
        with open(trace_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    self.traces.append(json.loads(line))
        self.video_root = Path(video_root)
        self._encoder = encoder
        self.preview_frames_per_chunk = preview_frames_per_chunk
        self.search_frames_per_chunk = search_frames_per_chunk
        self._video_cache = _VideoCache()

    def __len__(self) -> int:
        return len(self.traces)

    def __getitem__(self, idx: int) -> dict | None:
        trace = self.traces[idx]
        video_path = str(self.video_root / trace["video"])

        video_data, frame_embs = self._video_cache.get(video_path, self._encoder)

        frames = video_data["frames"]
        fps = video_data["fps"]
        duration = video_data["duration"]

        question, options_list = question_and_options(trace)

        engine = BeliefEngine.from_chunks_and_embeddings(
            trace["chunks"], frame_embs, fps, options=options_list,
        )
        # The beliefs the teacher's engine held after each observation. The engine
        # rebuilt here has a slightly different kernel, so its own updates would
        # drift from the summaries and nudges the teacher was shown.
        teacher_beliefs = {
            snap["turn"]: snap["beliefs"] for snap in trace.get("belief_snapshots", [])
            if snap.get("phase") == "post" and len(snap["beliefs"]) == len(engine.chunks)
        }

        messages: list[dict] = []
        messages.append({"role": "system", "content": system_prompt(options_list)})

        trace_conv = trace["conversation"]
        evidence_log = trace.get("evidence_log", [])

        # Turn 0: Preview
        stored_preview_indices = trace.get("preview_frame_indices")
        if stored_preview_indices is not None:
            preview_frames_by_chunk = self._frames_from_indices(
                stored_preview_indices, frames, fps,
            )
        else:
            preview_frames_by_chunk = self._select_preview_frames(
                engine, frames, fps, self.preview_frames_per_chunk,
            )
        priors = [c.prior for c in engine.chunks]
        chunks_for_prompt = [
            {"start": c.start, "end": c.end, "desc": c.desc}
            for c in engine.chunks
        ]

        preview_blocks = make_preview_prompt(
            question=question,
            options=options_list,
            preview_frames_by_chunk=preview_frames_by_chunk,
            chunks=chunks_for_prompt,
            priors=priors,
            duration=duration,
        )
        messages.append({"role": "user", "content": preview_blocks})

        preview_response = self._get_assistant_text(trace_conv, 0)
        if preview_response is None:
            logger.warning(f"[{trace.get('id', idx)}] No preview response in trace")
            return None
        messages.append({"role": "assistant", "content": preview_response})

        summaries_raw = extract_tag_content(preview_response, "summaries")
        if summaries_raw:
            summaries = json_loads(summaries_raw)
            if isinstance(summaries, dict):
                for key, desc in summaries.items():
                    try:
                        cidx = int(key) - 1
                    except (ValueError, TypeError):
                        continue
                    if 0 <= cidx < len(engine.chunks):
                        engine.chunks[cidx].desc = str(desc)

        # Search turns — iterate over evidence entries (contiguous numbering)
        consecutive_noise = 0
        assistant_turn_idx = 1  # index into assistant responses (0 = preview)
        for ev in evidence_log:
            chunk_idx = ev["chunk"]
            if chunk_idx < 0 or chunk_idx >= len(engine.chunks):
                logger.warning(f"[{trace.get('id', idx)}] chunk index {chunk_idx} out of bounds")
                continue

            chunk = engine.chunks[chunk_idx]
            engine.mark_searched(chunk.idx)

            stored_indices = ev.get("frame_indices")
            if stored_indices is not None:
                sel_frames, timestamps = self._frames_from_stored_indices(
                    stored_indices, frames, fps, chunk, self.search_frames_per_chunk,
                )
            else:
                sel_frames, timestamps = self._uniform_frames(
                    frames, fps, chunk.start, chunk.end, self.search_frames_per_chunk,
                )
            frames_b64 = _pil_to_data_uris(prepare_frames_for_vlm(sel_frames))

            turn = ev["turn"]
            turns_remaining = MAX_SEARCH_TURNS - turn
            search_blocks = make_search_prompt(
                frames=frames_b64,
                timestamps=timestamps,
                belief_summary=engine.format_summary(),
                chunk_idx=chunk.idx + 1,
                turns_remaining=turns_remaining,
                chunk_start=chunk.start,
                chunk_end=chunk.end,
                question=question,
                options=options_list,
            )

            nudge = engine.get_nudge(consecutive_noise)
            if nudge:
                search_blocks.append({"type": "text", "text": nudge})

            messages.append({"role": "user", "content": search_blocks})

            response = self._get_assistant_text(trace_conv, assistant_turn_idx)
            if response is None:
                break
            messages.append({"role": "assistant", "content": response})
            assistant_turn_idx += 1

            # Option evidence is tracked under per-option scoring only, as in
            # environment.score_and_update.
            answer_text = None
            answer_letter = None if trace.get("hypothesis") else ev.get("answer_letter")
            if answer_letter and options_list:
                aidx = ord(answer_letter) - 65
                if 0 <= aidx < len(options_list):
                    answer_text = options_list[aidx]
            ev_dict = {"chunk": ev["chunk"], "score": ev["score"],
                       "reason": ev.get("description", "")}
            if answer_text is not None:
                ev_dict["answer"] = answer_text
            engine.update([ev_dict], turn=turn)
            for c, belief in zip(engine.chunks, teacher_beliefs.get(turn, ())):
                c.belief = belief

            consecutive_noise = consecutive_noise + 1 if ev["score"] <= 0 else 0

        # Answer turn: pair the answer with the chunk and frames the teacher saw.
        answer_response = self._get_assistant_text(trace_conv, assistant_turn_idx)
        if answer_response is not None:
            answer = trace.get("answer_turn") or self._answer_turn_from_prompt(trace_conv, fps)
            if answer is None or not 0 <= answer["chunk"] < len(engine.chunks):
                logger.warning(f"[{trace.get('id', idx)}] No record of the answer turn")
                return None
            chunk = engine.chunks[answer["chunk"]]
            engine.mark_searched(chunk.idx)
            sel_frames, timestamps = self._frames_from_stored_indices(
                answer["frame_indices"], frames, fps, chunk, self.search_frames_per_chunk,
            )
            frames_b64 = _pil_to_data_uris(prepare_frames_for_vlm(sel_frames))
            search_blocks = make_search_prompt(
                frames=frames_b64,
                timestamps=timestamps,
                belief_summary=engine.format_summary(),
                chunk_idx=chunk.idx + 1,
                turns_remaining=MAX_SEARCH_TURNS - answer["turn"],
                chunk_start=chunk.start,
                chunk_end=chunk.end,
                question=question,
                options=options_list,
            )
            nudge = engine.get_nudge(consecutive_noise)
            if nudge:
                search_blocks.append({"type": "text", "text": nudge})
            messages.append({"role": "user", "content": search_blocks})
            messages.append({"role": "assistant", "content": answer_response})

        return {"messages": messages}

    @staticmethod
    def _answer_turn_from_prompt(conversation: list[dict], fps: float) -> dict | None:
        """Read the answer turn from the teacher's last prompt, for traces saved without it.

        The prompt prints frame times to 0.1 s, which identifies a frame at the
        cache's sampling rate (at most 2 fps).
        """
        prompt = next((m for m in reversed(conversation) if m["role"] == "user"), None)
        content = prompt["content"] if prompt else ""
        text = content if isinstance(content, str) else "\n".join(
            b.get("text", "") for b in content if b.get("type") == "text"
        )
        header = re.search(r"^Chunk (\d+) \(.*?\)(?:  frames at: (.*))?$", text, re.M)
        remaining = re.search(r"^Turns remaining: (\d+)$", text, re.M)
        if not (header and remaining):
            return None
        times = re.findall(r"([\d.]+)s", header.group(2) or "")
        return {
            "turn": MAX_SEARCH_TURNS - int(remaining.group(1)),
            "chunk": int(header.group(1)) - 1,
            "frame_indices": [round(float(t) * fps) for t in times],
        }

    @staticmethod
    def _frames_from_stored_indices(
        stored_indices: list[int], frames: torch.Tensor, fps: float,
        chunk, k: int,
    ) -> tuple[torch.Tensor, list[float]]:
        T = len(frames)
        valid = [i for i in stored_indices if 0 <= i < T]
        if valid:
            return frames[valid], [i / fps for i in valid]
        return BeliefSFTDataset._uniform_frames(frames, fps, chunk.start, chunk.end, k)

    @staticmethod
    def _uniform_frames(
        frames: torch.Tensor, fps: float,
        start: float, end: float, k: int,
    ) -> tuple[torch.Tensor, list[float]]:
        """Select k uniformly spaced frames from the chunk [start, end)."""
        first, last = frame_span(start, end, fps, len(frames))
        first = min(first, len(frames) - 1)
        last = max(last, first + 1)
        indices = torch.linspace(first, last - 1, min(k, last - first)).round().long().tolist()
        return frames[indices], [i / fps for i in indices]

    @staticmethod
    def _frames_from_indices(
        indices_per_chunk: list[list[int]], frames: torch.Tensor, fps: float,
    ) -> list[list[tuple[float, str]]]:
        """Build preview frame list from stored indices."""
        result: list[list[tuple[float, str]]] = []
        T = len(frames)
        for indices in indices_per_chunk:
            if not indices:
                result.append([])
                continue
            valid = [i for i in indices if 0 <= i < T]
            if not valid:
                result.append([])
                continue
            selected = frames[valid]
            b64_list = frames_to_base64(selected)
            chunk_frames = [(idx / fps, b64) for idx, b64 in zip(valid, b64_list)]
            result.append(chunk_frames)
        return result

    @staticmethod
    def _select_preview_frames(
        engine: BeliefEngine, frames: torch.Tensor,
        fps: float, n_per_chunk: int,
    ) -> list[list[tuple[float, str]]]:
        """Select uniform preview frames per chunk, returning base64 strings."""
        chunk_ranges = [(c.start, c.end) for c in engine.chunks]
        pil_result, _ = select_preview_frames(chunk_ranges, frames, fps, n_per_chunk)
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
        return b64_result

    @staticmethod
    def _get_assistant_text(conversation: list[dict], assistant_idx: int) -> str | None:
        """Get the Nth assistant message text from the trace conversation."""
        count = 0
        for msg in conversation:
            if msg["role"] == "assistant":
                if count == assistant_idx:
                    content = msg["content"]
                    if isinstance(content, str):
                        return content
                    if isinstance(content, list):
                        return " ".join(
                            b.get("text", "") for b in content
                            if b.get("type") == "text"
                        )
                    return str(content)
                count += 1
        return None


class PrebuiltSFTDataset(torch.utils.data.Dataset):
    """Lightweight dataset that loads pre-built messages with base64 images inline.

    Byte offsets of the rows are kept in a .index file for instant startup.
    The index records the size and modification time of the JSONL it was built
    from and is rebuilt when either has changed.
    """

    def __init__(self, path: str):
        self.path = path
        index_path = Path(path + ".index")
        stat = os.stat(path)
        stamp = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        try:
            index = json.loads(index_path.read_text())
        except (OSError, ValueError):
            index = None
        if isinstance(index, dict) and all(index.get(key) == value for key, value in stamp.items()):
            self._offsets = index["offsets"]
        else:
            self._offsets = self._build_index(path)
            try:
                index_path.write_text(json.dumps({**stamp, "offsets": self._offsets}))
            except OSError as e:
                logger.warning(f"Could not save {index_path}: {e}")

    @staticmethod
    def _build_index(path: str) -> list[int]:
        offsets: list[int] = []
        with open(path, "rb") as f:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                if line.strip():
                    offsets.append(offset)
        return offsets

    def __len__(self) -> int:
        return len(self._offsets)

    def __getitem__(self, idx: int) -> dict:
        with open(self.path, "rb") as f:
            f.seek(self._offsets[idx])
            line = f.readline()
        item = json.loads(line)
        return {"messages": item["messages"]}
