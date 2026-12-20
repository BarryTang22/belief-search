"""BeliefEngine: Bayesian update, kernel, chunk selection, question conditioning.

Evidence multiplier: score → exp(β·score), where β = evidence_temperature.

Three axioms on f: score → multiplier uniquely determine this form:
  1. Neutrality:    f(0) = 1          (zero evidence changes nothing)
  2. Monotonicity:  f continuous, increasing
  3. Composability: f(s₁)·f(s₂) = f(s₁+s₂)  (independent evidence composes)

Unique solution (Cauchy's functional equation, Aczél 1966): f(s) = exp(β·s), β > 0.
Same structure as SPRT (Wald 1945), virtual evidence (Pearl 1988), log-linear models.
Score clamped to [-5, 5]; β=1.0 default.

Kernel propagation uses power (exponential) form:
  L_j = L_obs^{k(j,obs)}   equivalently: log L_j = k(j,obs) · log L_obs

This is log-linear in the kernel weight, giving natural distance scaling:
  - k=1 (self):  L_j = L_obs       (full evidence)
  - k=0 (uncorrelated): L_j = 1.0  (neutral)
  - Negative evidence decays properly (0.368^0.58 = 0.607 vs linear 0.631)
  - Positive evidence doesn't over-inflate neighbors (20.1^0.58 = 7.7 vs linear 12.2)

Question conditioning: SigLIP cross-modal similarity → dim-scaled centering → softmax priors
→ sqrt(N_eff) merge target → focused BeliefEngine. System-only, no model call.

Dim-scaled centering:
  logits = (sims - mean(sims)) · √d / τ

  For unit vectors in d dimensions, random cosine similarity has std ≈ 1/√d (the
  "noise floor"). Multiplying centered sims by √d expresses the spread in units of
  this noise floor, so logit_std ≈ raw_std / noise_floor = signal-to-noise ratio.

  Z-norm (dividing by per-question std) would force every question to unit std,
  erasing the selectivity signal. Dim-scaling preserves it:
    - Selective question (raw_std ≫ 1/√d): peaked softmax → low N_eff → few chunks
    - Diffuse question  (raw_std ≈ 1/√d): flat softmax   → high N_eff → more chunks

  Merge target: max(3, round(√N_eff)), where N_eff = exp(H) from softmax entropy.
  √N_eff is naturally bounded (max √N ≈ 10 for 96 chunks) so no cap is needed.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch
import torch.nn.functional as F

from belief_search.prompts import (
    NOISE_FLOOR_PATIENCE, ENTROPY_CONVERGENCE_RATIO,
    NUDGE_ENTROPY, NUDGE_NOISE, extract_answer_letter,
)


@dataclass
class ScoringResult:
    score: float
    best_option_idx: int | None = None
    per_option_scores: list[float] | None = None
    debug: dict | None = None


@runtime_checkable
class Scorer(Protocol):
    def score(self, description: str, question: str,
              options: list[str] | None = None,
              answer_letter: str | None = None,
              hypothesis: str | None = None) -> ScoringResult: ...


@dataclass
class Chunk:
    idx: int
    start: float
    end: float
    desc: str
    embedding: torch.Tensor
    prior: float
    belief: float = 0.0
    searched: bool = False
    evidence_score: float | None = None
    evidence_reason: str = ""
    belief_before_update: float | None = None
    evidence_turn: int | None = None


class BeliefEngine:
    def __init__(self, chunks: list[Chunk], alpha: float = 0.5,
                 evidence_temperature: float = 1.0,
                 options: list[str] | None = None,
                 n_eff: float | None = None,
                 n_raw_chunks: int | None = None,
                 sim_mean: float | None = None):
        self.chunks = chunks
        self.alpha = alpha
        self.evidence_temperature = evidence_temperature
        self.options = options
        self.n_eff = n_eff
        self.n_raw_chunks = n_raw_chunks
        self.sim_mean = sim_mean
        self.option_log_evidence: dict[str, float] = {}
        self._init_beliefs()
        self.kernel = self._build_kernel()

    def _init_beliefs(self):
        if not self.chunks:
            return
        total = sum(c.prior for c in self.chunks)
        if total <= 0:
            for c in self.chunks:
                c.belief = 1.0 / len(self.chunks)
        else:
            for c in self.chunks:
                c.belief = c.prior / total

    def _build_kernel(self) -> torch.Tensor:
        n = len(self.chunks)
        if n == 0:
            return torch.zeros(0, 0)

        centers = torch.tensor([(c.start + c.end) / 2 for c in self.chunks])
        duration = self.chunks[-1].end - self.chunks[0].start
        bandwidth = max(duration / n, 1e-8)

        dists = (centers.unsqueeze(1) - centers.unsqueeze(0)).abs()
        temporal = torch.exp(-dists / bandwidth)

        embs = F.normalize(torch.stack([c.embedding for c in self.chunks]), dim=-1)
        semantic = embs @ embs.T

        kernel = self.alpha * temporal + (1 - self.alpha) * semantic
        kernel.fill_diagonal_(1.0)
        return kernel

    def update(self, evidence: list[dict], turn: int | None = None) -> None:
        if not evidence:
            return

        n = len(self.chunks)
        mentioned = {}
        scores_raw = {}
        seen_options: dict[str, float] = {}
        for e in evidence:
            idx = e.get("chunk")
            if idx is None or idx < 0 or idx >= n:
                continue
            raw = float(e.get("score", 0))
            if math.isnan(raw) or math.isinf(raw):
                raw = 0.0
            score = max(-5.0, min(5.0, raw))
            mentioned[idx] = math.exp(self.evidence_temperature * score)
            scores_raw[idx] = score
            self.chunks[idx].belief_before_update = self.chunks[idx].belief
            self.chunks[idx].evidence_score = score
            self.chunks[idx].evidence_reason = e.get("reason", "")
            self.chunks[idx].evidence_turn = turn
            # Option accumulation: only when score > 0 (chunk is relevant,
            # so VLM's answer attribution is trustworthy). Negative score
            # means irrelevant chunk where VLM attribution is noise.
            answer = e.get("answer")
            if (answer is not None and self.options is not None
                    and answer in self.options and score > 0):
                seen_options[answer] = self.evidence_temperature * score

        for answer, log_ev in seen_options.items():
            self.option_log_evidence[answer] = (
                self.option_log_evidence.get(answer, 0.0) + log_ev
            )

        if not mentioned:
            return

        # Asymmetric propagation: non-positive evidence spreads to related chunks
        # through the kernel, positive evidence stays on the observed chunk.
        likelihoods = torch.ones(n, dtype=torch.float32)
        for idx, L in mentioned.items():
            if scores_raw[idx] <= 0:
                kernel_col = self.kernel[:, idx].clamp(min=0)
                log_L = kernel_col * math.log(L)
                likelihoods *= log_L.exp()
            else:
                likelihoods[idx] *= L

        beliefs = torch.tensor([c.belief for c in self.chunks], dtype=torch.float64)
        likelihoods = likelihoods.double()
        posterior = beliefs * likelihoods
        total = posterior.sum()
        if total > 0:
            posterior = posterior / total
        else:
            posterior = torch.ones(n, dtype=torch.float64) / n
        posterior = posterior.clamp(min=1e-30)
        posterior = posterior / posterior.sum()

        for i, c in enumerate(self.chunks):
            c.belief = posterior[i].item()

    def entropy(self) -> float:
        """Shannon entropy of current beliefs in bits."""
        return -sum(c.belief * math.log2(max(c.belief, 1e-30)) for c in self.chunks)

    def option_beliefs(self) -> dict[str, float]:
        if not self.options:
            return {}
        log_ev = [self.option_log_evidence.get(o, 0.0) for o in self.options]
        max_le = max(log_ev)
        exps = [math.exp(le - max_le) for le in log_ev]
        total = sum(exps)
        return {o: e / total for o, e in zip(self.options, exps)}

    def option_entropy(self) -> float:
        beliefs = self.option_beliefs()
        if not beliefs:
            return 0.0
        return -sum(b * math.log2(max(b, 1e-30)) for b in beliefs.values())

    def get_nudge(self, consecutive_noise: int) -> str | None:
        """Stopping check, run before each search turn.

        Returns the nudge to append to the next search prompt when a completion
        condition holds, else None. The two conditions are noise patience
        (NOISE_FLOOR_PATIENCE consecutive non-positive scores) and entropy
        convergence (H / log2(N) < ENTROPY_CONVERGENCE_RATIO). Noise patience
        is the common exit: negative evidence spreads through the kernel and
        lowers entropy only slowly.
        """
        if consecutive_noise >= NOISE_FLOOR_PATIENCE:
            return NUDGE_NOISE
        n = len(self.chunks)
        if n > 0:
            max_entropy = math.log2(n) if n > 1 else 1.0
            if self.entropy() / max_entropy < ENTROPY_CONVERGENCE_RATIO:
                return NUDGE_ENTROPY
        return None

    def select_next(self) -> "Chunk | None":
        """Return the unsearched chunk with the highest belief, ties broken at random."""
        candidates = [c for c in self.chunks if not c.searched]
        if not candidates:
            return None
        max_belief = max(c.belief for c in candidates)
        tied = [c for c in candidates if abs(c.belief - max_belief) < 1e-9]
        return random.choice(tied)

    def mark_searched(self, chunk_idx: int) -> None:
        if 0 <= chunk_idx < len(self.chunks):
            self.chunks[chunk_idx].searched = True

    def format_summary(self) -> str:
        searched = [c for c in self.chunks if c.evidence_score is not None]
        searched.sort(key=lambda c: (c.evidence_turn if c.evidence_turn is not None else float('inf')))

        lines = []
        if searched:
            lines.append("Search history:")
            for c in searched:
                sign = "+" if c.evidence_score > 0 else ""
                before = c.belief_before_update
                before_str = f"{before:.2f}" if before is not None else "?"
                reason_str = f' "{c.evidence_reason}"' if c.evidence_reason else ""
                turn_str = f"Turn {c.evidence_turn}: " if c.evidence_turn is not None else ""
                desc_str = f' "{c.desc}"' if c.desc and not re.fullmatch(r"(chunk \d+)( \+ chunk \d+)*", c.desc) else ""
                lines.append(
                    f"  {turn_str}Chunk {c.idx + 1}{desc_str} ({c.start:.0f}-{c.end:.0f}s)"
                    f" \u2192 score={sign}{c.evidence_score:.0f}{reason_str}"
                    f" \u2192 belief {before_str}\u2192{c.belief:.2f}"
                )

        unsearched = [(c.belief, c.idx, c) for c in self.chunks if not c.searched]
        unsearched.sort(reverse=True)
        if unsearched:
            parts = []
            for _, _, c in unsearched:
                desc_str = f' "{c.desc}"' if c.desc and not re.fullmatch(r"(chunk \d+)( \+ chunk \d+)*", c.desc) else ""
                parts.append(f"Chunk {c.idx + 1}{desc_str} ({c.belief:.2f})")
            lines.append(f"Unsearched: {', '.join(parts)}")

        if self.options and self.option_log_evidence:
            ob = self.option_beliefs()
            parts = [f"({o}) {b:.0%}" for o, b in ob.items() if b > 0.05]
            if parts:
                lines.append(f"Answer beliefs: {', '.join(parts)}")

        return "\n".join(lines)

    def get_snapshot(self) -> dict:
        return {
            "alpha": self.alpha,
            "evidence_temperature": self.evidence_temperature,
            "chunks": [
                {
                    "idx": c.idx, "start": c.start, "end": c.end,
                    "desc": c.desc, "prior": c.prior, "belief": c.belief,
                    "searched": c.searched,
                    "evidence_score": c.evidence_score,
                    "evidence_reason": c.evidence_reason,
                    "belief_before_update": c.belief_before_update,
                    "evidence_turn": c.evidence_turn,
                }
                for c in self.chunks
            ],
            "kernel": self.kernel.tolist(),
            "options": self.options,
            "option_log_evidence": dict(self.option_log_evidence),
            "n_eff": self.n_eff,
            "n_raw_chunks": self.n_raw_chunks,
            "sim_mean": self.sim_mean,
        }

    @classmethod
    def from_chunks_and_embeddings(
        cls, chunks_json: list[dict], embeddings: torch.Tensor,
        fps: float, alpha: float = 0.5, evidence_temperature: float = 1.0,
        options: list[str] | None = None,
    ) -> "BeliefEngine":
        embeddings = embeddings.cpu().float()
        T = len(embeddings)
        chunks = []
        for i, cj in enumerate(chunks_json):
            start_idx = max(0, min(round(cj["start"] * fps), T - 1))
            end_idx = max(start_idx + 1, min(T, round(cj["end"] * fps)))
            chunk_emb = embeddings[start_idx:end_idx].mean(dim=0)
            chunk_emb = F.normalize(chunk_emb, dim=0)
            chunks.append(Chunk(
                idx=i,
                start=cj["start"],
                end=cj["end"],
                desc=cj.get("desc", ""),
                embedding=chunk_emb,
                prior=cj.get("prior", 1.0 / len(chunks_json)),
            ))
        return cls(chunks, alpha=alpha, evidence_temperature=evidence_temperature,
                   options=options)

    @classmethod
    def from_snapshot(cls, snapshot: dict) -> "BeliefEngine":
        """Reconstruct a BeliefEngine from get_snapshot() output.

        Loads the kernel directly from the snapshot, skipping _build_kernel().
        Chunk embeddings are set to zero vectors (kernel is already provided).
        """
        chunk_data = snapshot["chunks"]
        n = len(chunk_data)
        dim = 1  # placeholder; kernel is loaded directly
        chunks = []
        for cd in chunk_data:
            chunks.append(Chunk(
                idx=cd["idx"], start=cd["start"], end=cd["end"],
                desc=cd.get("desc", ""),
                embedding=torch.zeros(dim),
                prior=cd["prior"], belief=cd["belief"],
                searched=cd.get("searched", False),
                evidence_score=cd.get("evidence_score"),
                evidence_reason=cd.get("evidence_reason", ""),
                belief_before_update=cd.get("belief_before_update"),
                evidence_turn=cd.get("evidence_turn"),
            ))
        engine = object.__new__(cls)
        engine.chunks = chunks
        engine.alpha = snapshot["alpha"]
        engine.evidence_temperature = snapshot["evidence_temperature"]
        engine.kernel = torch.tensor(snapshot["kernel"], dtype=torch.float32) if n > 0 else torch.zeros(0, 0)
        engine.options = snapshot.get("options")
        engine.option_log_evidence = dict(snapshot.get("option_log_evidence", {}))
        engine.n_eff = snapshot.get("n_eff")
        engine.n_raw_chunks = snapshot.get("n_raw_chunks")
        engine.sim_mean = snapshot.get("sim_mean")
        return engine


def _merge_pair(a: Chunk, b: Chunk, idx: int = 0) -> Chunk:
    """Merge two adjacent chunks into one (does not mutate originals)."""
    total_prior = a.prior + b.prior
    descs = [d for d in [a.desc, b.desc] if d]
    durations = torch.tensor([a.end - a.start, b.end - b.start]).clamp(min=1e-6)
    weights = durations / durations.sum()
    emb = F.normalize(weights[0] * a.embedding + weights[1] * b.embedding, dim=0)
    return Chunk(
        idx=idx, start=a.start, end=b.end,
        desc=" + ".join(descs) if descs else "",
        embedding=emb, prior=total_prior,
    )


def merge_chunks(chunks: list[Chunk], max_chunks: int | None = None,
                 threshold: float | None = None) -> list[Chunk]:
    """Merge adjacent chunks to reduce count.

    If max_chunks is given, iteratively merge the lowest-combined-prior adjacent
    pair until chunk count <= max_chunks.
    Otherwise, use single-pass threshold merge (default threshold: 1/(2*N)).

    Merged chunks get combined time range, duration-weighted embedding average
    (L2-normalized), and summed priors. Originals are not mutated.
    """
    if len(chunks) <= 1:
        return [Chunk(idx=0, start=c.start, end=c.end, desc=c.desc,
                       embedding=c.embedding.clone(), prior=c.prior) for c in chunks]

    # Deep copy so we don't mutate originals
    working = [Chunk(idx=c.idx, start=c.start, end=c.end, desc=c.desc,
                      embedding=c.embedding.clone(), prior=c.prior) for c in chunks]

    if max_chunks is not None:
        max_chunks = max(1, max_chunks)
        while len(working) > max_chunks:
            # Find adjacent pair with lowest combined prior
            best = min(range(len(working) - 1),
                       key=lambda i: working[i].prior + working[i + 1].prior)
            merged = _merge_pair(working[best], working[best + 1], idx=best)
            working = working[:best] + [merged] + working[best + 2:]
    else:
        n = len(chunks)
        if threshold is None:
            threshold = 1.0 / (2 * n)
        groups: list[list[Chunk]] = [[working[0]]]
        for c in working[1:]:
            prev_group = groups[-1]
            all_prev_low = all(g.prior < threshold for g in prev_group)
            if all_prev_low and c.prior < threshold:
                prev_group.append(c)
            else:
                groups.append([c])
        working = []
        for group in groups:
            if len(group) == 1:
                working.append(group[0])
            else:
                start = group[0].start
                end = group[-1].end
                total_prior = sum(g.prior for g in group)
                descs = [g.desc for g in group if g.desc]
                desc = " + ".join(descs) if descs else ""
                durations = torch.tensor([g.end - g.start for g in group]).clamp(min=1e-6)
                weights = durations / durations.sum()
                emb = sum(w * g.embedding for w, g in zip(weights, group))
                emb = F.normalize(emb, dim=0)
                working.append(Chunk(
                    idx=0, start=start, end=end, desc=desc,
                    embedding=emb, prior=total_prior,
                ))

    # Re-index
    for i, c in enumerate(working):
        c.idx = i
    return working


def condition_on_question(
    question_emb: torch.Tensor,
    chunk_embeddings: torch.Tensor,
    chunk_ranges: list[tuple[float, float]],
    chunk_descs: list[str] | None = None,
    tau: float = 1.0,
    max_chunks: int | None = None,
    alpha: float = 0.5,
    evidence_temperature: float = 1.0,
    options: list[str] | None = None,
) -> BeliefEngine:
    """Build a question-conditioned BeliefEngine from SigLIP cross-modal similarity.

    1. Cosine similarity between question embedding and chunk embeddings
    2. Dim-scaled centering → softmax with temperature τ → initial priors
    3. Entropy-adaptive merge target: sqrt(N_eff) from softmax entropy
    4. Iteratively merge lowest-prior adjacent pairs → re-normalize → build BeliefEngine

    Args:
        question_emb: (1, D) or (D,) L2-normalized question embedding
        chunk_embeddings: (C, D) L2-normalized chunk embeddings
        chunk_ranges: [(start_sec, end_sec), ...] per chunk
        chunk_descs: optional descriptions per chunk
        tau: softmax temperature (lower = more peaked)
        max_chunks: target chunk count after merge (default: auto from duration)
        alpha: temporal vs semantic kernel weight
        evidence_temperature: β for evidence mapping
    """
    question_emb = question_emb.flatten().to(chunk_embeddings.device)
    sims = chunk_embeddings @ question_emb
    sim_mean_val = sims.mean().item()
    dim = chunk_embeddings.shape[-1]
    tau = max(tau, 1e-8)
    logits = (sims - sims.mean()) * math.sqrt(dim) / tau
    priors = torch.softmax(logits, dim=0)

    n = len(chunk_ranges)
    if chunk_descs is None:
        chunk_descs = [""] * n

    log_Z = torch.logsumexp(logits, dim=0)
    H = log_Z - (logits * priors).sum()
    n_eff = math.exp(H.item())
    n_raw = len(chunk_ranges)

    chunks = []
    for i in range(n):
        start, end = chunk_ranges[i]
        chunks.append(Chunk(
            idx=i, start=start, end=end, desc=chunk_descs[i],
            embedding=chunk_embeddings[i].clone(),
            prior=priors[i].item(),
        ))

    if max_chunks is None:
        max_chunks = max(3, round(math.sqrt(n_eff)))

    merged = merge_chunks(chunks, max_chunks=max_chunks)

    total_prior = sum(c.prior for c in merged)
    if total_prior > 0:
        for c in merged:
            c.prior = c.prior / total_prior

    return BeliefEngine(merged, alpha=alpha, evidence_temperature=evidence_temperature,
                        options=options, n_eff=n_eff, n_raw_chunks=n_raw,
                        sim_mean=sim_mean_val)


class NLIScorer:
    """NLI cross-encoder for observation scoring (0.8GB, ~150ms per description).

    Implements the Scorer protocol.
    """

    def __init__(self, model_id: str = "cross-encoder/nli-deberta-v3-large",
                 device: str = "cuda", temperature: float = 3.0):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.device = device
        self.temperature = temperature
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_id).to(device).eval()
        label2idx = {v.lower(): int(k) for k, v in self.model.config.id2label.items()}
        self._entail_idx = label2idx["entailment"]
        self._contra_idx = label2idx["contradiction"]
        self._neutral_idx = label2idx["neutral"]

    def to(self, device: str) -> "NLIScorer":
        self.device = device
        self.model = self.model.to(device)
        return self

    @torch.no_grad()
    def score_options(self, description: str, question: str,
                      options: list[str]) -> list[float]:
        """Return direction [-1,+1] per option. Batched single forward pass.

        Uses the option text alone as the hypothesis: NLI handles synonyms,
        negation and paraphrases with this formulation.
        """
        pairs = [(description, opt) for opt in options]
        inputs = self.tokenizer(
            [p[0] for p in pairs], [p[1] for p in pairs],
            padding=True, truncation=True, max_length=512,
            return_tensors="pt",
        ).to(self.device)
        logits = self.model(**inputs).logits
        probs = F.softmax(logits, dim=-1)
        return (probs[:, self._entail_idx] - probs[:, self._contra_idx]).tolist()

    @torch.no_grad()
    def score_relevance(self, description: str, hypothesis: str) -> tuple[float, dict]:
        """Temperature-scaled logit of entailment probability.

        Applies temperature scaling to raw NLI logits before softmax to
        reduce DeBERTa's overconfidence, then returns the entailment logit
        log(P_e / (1 - P_e)) and a debug dict with all three probabilities.
        """
        if not description.strip() or not hypothesis.strip():
            return 0.0, {"p_entail": 0.0, "p_neutral": 1.0, "p_contra": 0.0}
        inputs = self.tokenizer(
            [description], [hypothesis],
            padding=True, truncation=True, max_length=512,
            return_tensors="pt",
        ).to(self.device)
        logits = self.model(**inputs).logits
        probs = F.softmax(logits / self.temperature, dim=-1)
        p_e = probs[0, self._entail_idx].clamp(min=1e-6, max=1 - 1e-6)
        p_n = probs[0, self._neutral_idx].item()
        p_c = probs[0, self._contra_idx].item()
        score = (p_e / (1 - p_e)).log().item()
        return score, {"p_entail": p_e.item(), "p_neutral": p_n, "p_contra": p_c}

    def score(self, description: str, question: str,
              options: list[str] | None = None,
              answer_letter: str | None = None,
              hypothesis: str | None = None) -> ScoringResult:
        """Scorer protocol implementation.

        Hypothesis path: temperature-scaled entailment logit, clamped to
        [-5, +5]. Temperature reduces DeBERTa overconfidence; debug dict
        carries raw P(E/N/C) for diagnostics.

        Per-option path: NLI direction × 5.0.
        """
        if not description.strip():
            return ScoringResult(score=-1.0)

        if hypothesis:
            log_lr, debug = self.score_relevance(description, hypothesis)
            sc = max(-5.0, min(5.0, log_lr))
            return ScoringResult(score=sc, best_option_idx=None, debug=debug)

        if not options:
            return ScoringResult(score=-1.0)

        directions = self.score_options(description, question, options)
        best_idx = max(range(len(directions)), key=lambda i: directions[i])
        per_option = [max(-5.0, min(5.0, d * 5.0)) for d in directions]

        # All negative = irrelevant to every option → noise floor, no option attribution
        if directions[best_idx] <= 0:
            return ScoringResult(score=-1.0, best_option_idx=None,
                                 per_option_scores=per_option)

        letter = extract_answer_letter(answer_letter, options)
        if letter:
            idx = ord(letter) - 65
            if 0 <= idx < len(options):
                sc = per_option[idx]
                return ScoringResult(score=sc, best_option_idx=best_idx,
                                     per_option_scores=per_option)

        return ScoringResult(score=per_option[best_idx], best_option_idx=best_idx,
                             per_option_scores=per_option)
