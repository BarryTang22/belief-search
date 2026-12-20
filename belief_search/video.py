"""Video I/O, SigLIP encoding, scene detection, DPP frame selection."""

import base64
import os
import pickle
import uuid
from io import BytesIO
from pathlib import Path

import decord
import torch
import torch.nn.functional as F
from PIL import Image

from belief_search.qwen_vl_utils import (
    IMAGE_FACTOR, VIDEO_MIN_PIXELS, VIDEO_MAX_PIXELS,
    smart_resize as _smart_resize,
)

FPS = 2.0
MAX_CACHE_FRAMES = 2048
SIGLIP_MODEL = "google/siglip-so400m-patch14-384"
SIGLIP_DIM = 1152
SIGLIP_TEXT_LENGTH = 64   # SigLIP is trained on text padded to this length
DEFAULT_DPP_K = 8
DEFAULT_DPP_THETA = -1.0
ENCODE_BATCH_SIZE = 32

CACHE_MIN_PIXELS = VIDEO_MIN_PIXELS
CACHE_MAX_PIXELS = 256 * 28 * 28


def smart_resize(
    height: int, width: int, factor: int = IMAGE_FACTOR,
    min_pixels: int = CACHE_MIN_PIXELS, max_pixels: int = CACHE_MAX_PIXELS,
) -> tuple[int, int]:
    return _smart_resize(height, width, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels)


def load_video(path: str, fps: float = FPS, max_frames: int = MAX_CACHE_FRAMES,
               min_pixels: int = CACHE_MIN_PIXELS,
               max_pixels: int = CACHE_MAX_PIXELS) -> dict:
    """Load video frames at target fps with .frame_cache sidecar support.

    Returns {"frames": Tensor(T,3,H,W), "fps": float, "duration": float}.
    Frames are resized to fit within [min_pixels, max_pixels] per frame before caching.
    """
    cache_path = path + ".frame_cache"
    if Path(cache_path).exists():
        try:
            cache = torch.load(cache_path, map_location="cpu", weights_only=True)
            frames = cache["frame_tensor"]
            cached_fps = cache["fps"]
            duration = len(frames) / cached_fps
            if len(frames) > max_frames:
                idx = torch.linspace(0, len(frames) - 1, max_frames).round().long()
                frames = frames[idx]
                cached_fps = max_frames / duration
            return {"frames": frames, "fps": cached_fps, "duration": duration}
        except (EOFError, RuntimeError, pickle.UnpicklingError, KeyError):
            Path(cache_path).unlink(missing_ok=True)

    # Probe resolution first, then re-open with decode-time resize to avoid
    # materializing full 4K frames (3840x2160x3 = 25 MB each) in memory.
    vr = decord.VideoReader(path, num_threads=1)
    total_frames = len(vr)
    if total_frames == 0:
        del vr
        raise ValueError(f"Video has 0 frames: {path}")
    video_fps = vr.get_avg_fps()
    duration = total_frames / video_fps
    probe_frame = vr[0].asnumpy()
    h, w = probe_frame.shape[0], probe_frame.shape[1]
    del vr, probe_frame

    rh, rw = smart_resize(h, w, min_pixels=min_pixels, max_pixels=max_pixels)
    if (rh, rw) != (h, w):
        vr = decord.VideoReader(path, num_threads=1, width=rw, height=rh)
    else:
        vr = decord.VideoReader(path, num_threads=1)

    nframes = int(duration * fps)
    nframes = max(1, min(nframes, total_frames, max_frames))
    idx = torch.linspace(0, total_frames - 1, nframes).round().long().tolist()
    frames = vr.get_batch(idx).asnumpy()
    del vr
    frames = torch.from_numpy(frames).permute(0, 3, 1, 2)  # THWC -> TCHW

    sample_fps = nframes / duration
    _atomic_save({"frame_tensor": frames, "fps": sample_fps}, cache_path)
    return {"frames": frames, "fps": sample_fps, "duration": duration}


def _atomic_save(obj, path: str) -> None:
    """torch.save through a per-writer temp file, so concurrent ranks cannot corrupt a cache."""
    tmp_path = f"{path}.{uuid.uuid4().hex}.tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, path)


def frames_to_base64(frames: torch.Tensor) -> list[str]:
    """Convert (N,3,H,W) tensor (uint8 or float32) to list of data URI base64 JPEG strings."""
    result = []
    for i in range(len(frames)):
        f = frames[i]
        if f.is_floating_point():
            if f.max() <= 1.0:
                f = f * 255
            f = f.clamp(0, 255)
        frame = f.byte().cpu().numpy()
        if frame.shape[0] == 3:
            frame = frame.transpose(1, 2, 0)  # CHW -> HWC
        img = Image.fromarray(frame, mode="RGB")
        buf = BytesIO()
        img.save(buf, format="JPEG")
        b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
        result.append(f"data:image/jpeg;base64,{b64}")
    return result


class SiglipEncoder:
    """Local SigLIP encoder replacing TimeSearch-R's gRPC client."""

    def __init__(self, model_name: str = SIGLIP_MODEL, device: str = "cuda",
                 dtype=torch.float16, attn_implementation: str = "flash_attention_2"):
        from transformers import AutoModel, AutoProcessor
        self.device = device
        self.dtype = dtype
        self.model = AutoModel.from_pretrained(
            model_name, attn_implementation=attn_implementation,
            dtype=dtype,
        ).to(device).eval()
        self.processor = AutoProcessor.from_pretrained(model_name)

    def to(self, device: str) -> "SiglipEncoder":
        self.device = device
        self.model = self.model.to(device)
        return self

    @torch.no_grad()
    def encode_frames(self, frames: torch.Tensor) -> torch.Tensor:
        """Encode (T,3,H,W) frames to (T, SIGLIP_DIM) L2-normalized embeddings."""
        pil_images = []
        for i in range(len(frames)):
            f = frames[i]
            if f.is_floating_point() and f.max() <= 1.0:
                f = f * 255
            f = f.clamp(0, 255).byte().cpu().numpy()
            if f.shape[0] == 3:
                f = f.transpose(1, 2, 0)
            pil_images.append(Image.fromarray(f, mode="RGB"))

        all_embeds = []
        for start in range(0, len(pil_images), ENCODE_BATCH_SIZE):
            batch = pil_images[start:start + ENCODE_BATCH_SIZE]
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            embeds = self.model.get_image_features(**inputs)
            all_embeds.append(embeds.float())

        embeds = torch.cat(all_embeds, dim=0)
        return F.normalize(embeds, dim=-1)

    def _text_features(self, texts: list[str]) -> torch.Tensor:
        # Fixed-length padding: with dynamic padding the embedding of a text
        # depends on its own length and on the other texts in the batch.
        inputs = self.processor(
            text=texts, padding="max_length", max_length=SIGLIP_TEXT_LENGTH,
            truncation=True, return_tensors="pt",
        ).to(self.device)
        return self.model.get_text_features(**inputs).float()

    @torch.no_grad()
    def encode_text(self, texts: list[str]) -> torch.Tensor:
        """Encode text queries to (1, SIGLIP_DIM) L2-normalized embedding (mean across texts)."""
        if not texts:
            raise ValueError("encode_text requires at least one text string")
        mean_emb = self._text_features(texts).mean(dim=0, keepdim=True)
        return F.normalize(mean_emb, dim=-1)

    @torch.no_grad()
    def encode_texts(self, texts: list[str]) -> torch.Tensor:
        """Encode text queries to (N, SIGLIP_DIM) L2-normalized embeddings (one per text)."""
        return F.normalize(self._text_features(texts), dim=-1)

    def encode_video(self, path: str, fps: float = FPS,
                     max_frames: int = MAX_CACHE_FRAMES) -> torch.Tensor:
        """Load video and return L2-normalized frame embeddings with .feature_cache support."""
        feature_cache_path = path + ".feature_cache"
        if Path(feature_cache_path).exists():
            try:
                embeds = torch.load(feature_cache_path, map_location="cpu", weights_only=True)
                if len(embeds) > max_frames:
                    idx = torch.linspace(0, len(embeds) - 1, max_frames).round().long()
                    embeds = embeds[idx]
                return F.normalize(embeds.float(), dim=-1)
            except (EOFError, RuntimeError, pickle.UnpicklingError):
                Path(feature_cache_path).unlink(missing_ok=True)

        video = load_video(path, fps=fps, max_frames=max_frames)
        embeds = self.encode_frames(video["frames"])
        _atomic_save(embeds.cpu(), feature_cache_path)
        return embeds.cpu()


def detect_scene_boundaries(embeddings: torch.Tensor, threshold: float = 0.5,
                            min_segment_frames: int = 4) -> list[int]:
    """Detect scene boundaries from L2-normalized frame embeddings.

    A boundary is placed where the cosine similarity of consecutive frames
    drops below the video's own mean - threshold * std, with boundaries at
    least min_segment_frames apart. Returns the frame index starting each
    new scene.
    """
    if len(embeddings) < 3:
        return []
    sims = (embeddings[:-1] * embeddings[1:]).sum(dim=-1)
    mean_sim = sims.mean()
    std_sim = sims.std()
    cutoff = mean_sim - threshold * std_sim

    candidates = (sims < cutoff).nonzero(as_tuple=True)[0].tolist()
    # boundary at index i means scene changes between frame i and i+1
    # convert to frame index of new scene start
    candidates = [c + 1 for c in candidates]

    boundaries = []
    for c in candidates:
        if not boundaries or (c - boundaries[-1]) >= min_segment_frames:
            boundaries.append(c)
    return boundaries


def chunk_count_for_duration(duration: float) -> tuple[int, int]:
    """Return (min_chunks, max_chunks) based on video duration in seconds."""
    if duration < 120:
        return (3, 5)
    elif duration < 600:
        return (5, 8)
    elif duration < 1800:
        return (6, 10)
    elif duration < 3600:
        return (8, 12)
    else:
        return (10, 15)


def compute_chunk_embeddings(boundaries: list[int], embeddings: torch.Tensor,
                             fps: float) -> tuple[torch.Tensor, list[tuple]]:
    """Compute per-chunk mean embeddings and time ranges from scene boundaries.

    Returns (chunk_embeddings (C, D), chunk_ranges [(start_sec, end_sec), ...]).
    """
    T = len(embeddings)
    if T == 0:
        D = embeddings.shape[-1] if embeddings.ndim == 2 else 0
        return torch.zeros(0, D), []
    split_points = [0] + [min(b, T) for b in boundaries] + [T]
    chunk_embeds = []
    chunk_ranges = []

    for i in range(len(split_points) - 1):
        start_idx = split_points[i]
        end_idx = split_points[i + 1]
        if start_idx >= end_idx:
            continue
        chunk_emb = embeddings[start_idx:end_idx].mean(dim=0)
        chunk_embeds.append(F.normalize(chunk_emb, dim=0))
        chunk_ranges.append((start_idx / fps, end_idx / fps))

    if not chunk_embeds:
        D = embeddings.shape[-1] if embeddings.ndim == 2 else 0
        return torch.zeros(0, D), []
    return torch.stack(chunk_embeds), chunk_ranges


def frame_span(start: float, end: float, fps: float, n_frames: int) -> tuple[int, int]:
    """Half-open frame index range [first, last) of the time window [start, end).

    Chunk bounds are frame indices divided by fps. Rounding recovers them
    exactly, whereas truncating can land one frame before the boundary.
    """
    return max(0, round(start * fps)), min(n_frames, round(end * fps))


def dpp_greedy_selection(kernel: torch.Tensor, k: int) -> list[int]:
    """Greedy DPP MAP inference via Gram-Schmidt orthogonalization."""
    N = kernel.shape[0]
    k = min(k, N)
    device = kernel.device
    cis = torch.zeros((k, N), device=device)
    di2s = torch.diag(kernel).clone()
    selected = torch.empty(k, dtype=torch.long, device=device)

    for i in range(k):
        j = torch.argmax(di2s)
        selected[i] = j
        if di2s[j] <= 0:
            selected = selected[:i]
            break
        eis = (kernel[j, :] - cis[:i, j] @ cis[:i, :]) / torch.sqrt(di2s[j])
        cis[i, :] = eis
        di2s -= torch.square(eis)
        di2s[j] = -float("inf")

    return sorted(selected.tolist())


def select_frames(query_emb: torch.Tensor, frame_embs: torch.Tensor,
                  frames: torch.Tensor, start: float, end: float, fps: float,
                  k: int = DEFAULT_DPP_K,
                  theta: float = DEFAULT_DPP_THETA) -> tuple[torch.Tensor, list[float]]:
    """Select diverse, query-relevant frames from a time window using DPP.

    Returns (selected_frames (K,3,H,W), timestamps [float]).
    """
    if start > end:
        start, end = end, start
    if fps <= 0:
        raise ValueError(f"fps must be positive, got {fps}")
    start_idx, end_idx = frame_span(start, end, fps, len(frames))

    window_frames = frames[start_idx:end_idx]
    window_embs = frame_embs[start_idx:end_idx]

    if len(window_frames) <= k:
        timestamps = [(start_idx + i) / fps for i in range(len(window_frames))]
        return window_frames, timestamps

    relevance = (query_emb.to(window_embs.device) @ window_embs.T).squeeze(0)
    r_min, r_max = relevance.min(), relevance.max()
    relevance = (relevance - r_min) / (r_max - r_min + 1e-8)
    relevance = relevance.clamp(min=0.01)

    if theta >= 0:
        theta = min(theta, 0.999)
        alpha = theta / (2 * (1 - theta))
        relevance = torch.exp((alpha * relevance).clamp(max=20.0))

    rel_diag = torch.diag(relevance)
    similarity = window_embs @ window_embs.T
    kernel = rel_diag @ similarity @ rel_diag

    sel_idx = dpp_greedy_selection(kernel, k)
    selected_frames = window_frames[sel_idx]
    timestamps = [(start_idx + i) / fps for i in sel_idx]
    return selected_frames, timestamps


def select_preview_frames(
    chunk_ranges: list[tuple[float, float]],
    frames: torch.Tensor,
    fps: float,
    n_per_chunk: int = 2,
) -> tuple[list[list[tuple[float, Image.Image]]], list[list[int]]]:
    """Select uniform preview frames per chunk.

    Returns (frames_by_chunk, indices_by_chunk) where each chunk entry is a list
    of (timestamp, PIL.Image) pairs and corresponding frame indices.
    """
    result: list[list[tuple[float, Image.Image]]] = []
    all_indices: list[list[int]] = []
    for start, end in chunk_ranges:
        start_idx, end_idx = frame_span(start, end, fps, len(frames))
        n_available = end_idx - start_idx
        if n_available <= 0:
            result.append([])
            all_indices.append([])
            continue
        k = min(n_per_chunk, n_available)
        indices = torch.linspace(start_idx, end_idx - 1, k).round().long().tolist()
        selected = frames[indices]
        pil_list = prepare_frames_for_vlm(selected)
        chunk_frames = [(idx / fps, pil_list[i]) for i, idx in enumerate(indices)]
        result.append(chunk_frames)
        all_indices.append(indices)
    return result, all_indices


def prepare_frames_for_vlm(
    frames: torch.Tensor,
    min_pixels: int = VIDEO_MIN_PIXELS,
    max_pixels: int = VIDEO_MAX_PIXELS,
) -> list[Image.Image]:
    """Convert (N,3,H,W) uint8 tensor to list of PIL images resized for Qwen VLM input."""
    result = []
    for i in range(len(frames)):
        f = frames[i]
        if f.is_floating_point():
            if f.max() <= 1.0:
                f = f * 255
            f = f.clamp(0, 255)
        f = f.byte().cpu().numpy()
        if f.shape[0] == 3:
            f = f.transpose(1, 2, 0)  # CHW -> HWC
        img = Image.fromarray(f, mode="RGB")
        h, w = img.height, img.width
        rh, rw = _smart_resize(h, w, factor=IMAGE_FACTOR,
                                min_pixels=min_pixels, max_pixels=max_pixels)
        if (rh, rw) != (h, w):
            img = img.resize((rw, rh), Image.BICUBIC)
        result.append(img)
    return result
