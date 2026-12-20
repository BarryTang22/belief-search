"""Async orchestration for distillation: prefilter, generate traces, postfilter.

Usage:
    python -m distil.pipeline --stage prefilter --input train.jsonl --output prefiltered.jsonl
    python -m distil.pipeline --stage generate --input prefiltered.jsonl --output traces.jsonl --video-root workdir/datasets
    python -m distil.pipeline --stage postfilter --input traces.jsonl --output filtered.jsonl
    python -m distil.pipeline --stage all --input train.jsonl --output filtered.jsonl --video-root workdir/datasets
"""

import argparse
import asyncio
import collections
import json
import logging
import os

import openai
import torch
from tqdm import tqdm

from belief_search.belief import NLIScorer
from belief_search.jsonl import repair_tail, replace_file
from belief_search.prompts import question_and_options
from belief_search.video import (
    load_video, frames_to_base64, SiglipEncoder,
)
from distil.agent import BeliefAgent
from distil.filter import visual_dependency_check, search_usefulness, answer_diversity, trace_quality

logger = logging.getLogger(__name__)

MAX_VIDEO_CACHE = 32


def _load_jsonl(path: str) -> list[dict]:
    results = []
    with open(path) as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            try:
                results.append(json.loads(line))
            except json.JSONDecodeError:
                logger.warning(f"Skipping corrupt line {i+1} in {path}")
    return results


def _load_input(path: str) -> list[dict]:
    """Rows a stage works on.

    A stage with nothing to read stops, so an empty or unreadable input is
    never taken for a stage that filtered everything out.
    """
    rows = _load_jsonl(path)
    if not rows:
        raise RuntimeError(f"{path} has no readable row")
    return rows


def _load_existing_ids(path: str) -> set[str]:
    """Ids already written to a file a stage appends to, after repairing its tail."""
    if not os.path.exists(path):
        return set()
    repair_tail(path)
    ids = set()
    with open(path) as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            try:
                ids.add(json.loads(line)["id"])
            except (json.JSONDecodeError, KeyError):
                logger.warning(f"Skipping corrupt line {i+1} in {path}")
    return ids


def _raise_if_all_failed(stage: str, errors: int, attempted: int) -> None:
    """Stop when every example raised an error, so nothing is built on an empty stage."""
    if attempted and errors == attempted:
        raise RuntimeError(
            f"{stage}: all {attempted} examples raised an error (see the log above). "
            f"Check --video-root and the teacher endpoint."
        )


async def run_prefilter(input_jsonl: str, output_jsonl: str,
                         concurrency: int = 8, model: str = "Qwen/Qwen3-VL-235B-A22B-Instruct",
                         video_root: str = "workdir/datasets") -> dict:
    examples = _load_input(input_jsonl)
    done_ids = _load_existing_ids(output_jsonl)
    remaining = [e for e in examples if e["id"] not in done_ids]

    client = openai.AsyncOpenAI()
    sem = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()
    stats = {"total": len(examples), "skipped_existing": len(done_ids),
             "passed": 0, "filtered": 0, "error": 0}

    pbar = tqdm(total=len(remaining), desc="prefilter")

    async def _write_line(outfile, data):
        async with write_lock:
            outfile.write(json.dumps(data, ensure_ascii=False) + "\n")
            outfile.flush()

    async def process(example, outfile):
        async with sem:
            video_path = os.path.join(video_root, example["video"])
            video_data = load_video(video_path)
            T = len(video_data["frames"])
            indices = torch.linspace(0, T - 1, min(4, T)).round().long().tolist()
            preview = video_data["frames"][indices]
            b64 = frames_to_base64(preview)

            passed = await visual_dependency_check(client, example, b64, model=model)
            if passed:
                stats["passed"] += 1
                await _write_line(outfile, example)
            else:
                stats["filtered"] += 1
            pbar.update(1)

    with open(output_jsonl, "a") as outfile:
        tasks = [process(e, outfile) for e in remaining]
        results = await asyncio.gather(*tasks, return_exceptions=True)
    pbar.close()
    await client.close()

    for ex, result in zip(remaining, results):
        if isinstance(result, BaseException):
            stats["error"] += 1
            logger.error(f"[{ex['id']}] Prefilter error: {result}")

    logger.info(f"Prefilter: {stats['passed']} passed, {stats['filtered']} filtered, {stats['error']} errors")
    _raise_if_all_failed("Prefilter", stats["error"], len(remaining))
    return stats


async def run_generate(input_jsonl: str, output_jsonl: str,
                        video_root: str = "workdir/datasets",
                        concurrency: int = 8,
                        model: str = "Qwen/Qwen3-VL-235B-A22B-Instruct") -> dict:
    examples = _load_input(input_jsonl)
    done_ids = _load_existing_ids(output_jsonl)
    remaining = [e for e in examples if e["id"] not in done_ids]

    logger.info(f"Generate: {len(remaining)} examples ({len(done_ids)} already done), "
                f"model={model}, concurrency={concurrency}")

    encoder = SiglipEncoder()
    scorer = NLIScorer(device="cuda")
    agent = BeliefAgent(model=model, encoder=encoder, scorer=scorer)
    sem = asyncio.Semaphore(concurrency)
    # failed: the teacher gave no usable trace. error: the example could not be run.
    stats = {"total": len(examples), "skipped_existing": len(done_ids),
             "generated": 0, "failed": 0, "error": 0}

    pbar = tqdm(total=len(remaining), desc="generate")

    video_cache: collections.OrderedDict[str, tuple] = collections.OrderedDict()
    video_locks: dict[str, asyncio.Lock] = {}
    write_lock = asyncio.Lock()

    async def _get_video_data(video_rel: str):
        if video_rel not in video_locks:
            video_locks[video_rel] = asyncio.Lock()
        async with video_locks[video_rel]:
            if video_rel in video_cache:
                video_cache.move_to_end(video_rel)
                return video_cache[video_rel]

            video_path = os.path.join(video_root, video_rel)
            video_data = load_video(video_path)
            frame_embs = encoder.encode_video(video_path)
            T = min(len(video_data["frames"]), len(frame_embs))
            if T != len(video_data["frames"]) or T != len(frame_embs):
                logger.warning(f"Frame/embedding count mismatch for {video_rel}: "
                              f"frames={len(video_data['frames'])}, embs={len(frame_embs)}, using {T}")
            cached_data = {
                "frames": video_data["frames"][:T].clone(),
                "fps": video_data["fps"],
                "duration": video_data["duration"],
            }
            cached_embs = frame_embs[:T].clone()
            video_cache[video_rel] = (cached_data, cached_embs)

            while len(video_cache) > MAX_VIDEO_CACHE:
                video_cache.popitem(last=False)

            return video_cache[video_rel]

    async def process(example, outfile):
        async with sem:
            video_data, frame_embs = await _get_video_data(example["video"])
            question_emb = encoder.encode_text([question_and_options(example)[0]])

            trace = await agent.generate_trace(
                example, video_data, frame_embs, question_emb)

            if trace is not None:
                stats["generated"] += 1
                async with write_lock:
                    outfile.write(json.dumps(trace, ensure_ascii=False) + "\n")
                    outfile.flush()
            else:
                stats["failed"] += 1
            pbar.update(1)

    with open(output_jsonl, "a") as outfile:
        tasks = [process(e, outfile) for e in remaining]
        results = await asyncio.gather(*tasks, return_exceptions=True)
    pbar.close()
    await agent.close()

    for ex, result in zip(remaining, results):
        if isinstance(result, BaseException):
            stats["error"] += 1
            logger.error(f"[{ex['id']}] Generate error: {result}")

    logger.info(f"Generate: {stats['generated']} traces, {stats['failed']} without a usable trace, "
                f"{stats['error']} errors")
    _raise_if_all_failed("Generate", stats["error"], len(remaining))
    return stats


async def run_postfilter(input_jsonl: str, output_jsonl: str) -> dict:
    traces = _load_input(input_jsonl)
    stats = {"total": len(traces), "passed": 0,
             "failed_usefulness": 0, "failed_diversity": 0, "failed_quality": 0}

    logger.info(f"Postfilter: checking {len(traces)} traces")

    with replace_file(output_jsonl) as f:
        for trace in traces:
            tid = trace.get("id", "?")
            scores = [e["score"] for e in trace.get("evidence_log", [])]
            turns = trace.get("turns", 0)
            correct = trace.get("correct", False)

            if not search_usefulness(trace):
                stats["failed_usefulness"] += 1
                logger.info(f"  [{tid}] REJECT usefulness: correct={correct} turns={turns} "
                            f"(need correct + observation)")
                continue
            if not answer_diversity(trace):
                stats["failed_diversity"] += 1
                answers = [e.get("teacher_answer") for e in trace.get("evidence_log", [])]
                logger.info(f"  [{tid}] REJECT diversity: answers={answers}")
                continue
            if not trace_quality(trace):
                stats["failed_quality"] += 1
                max_score = max(scores) if scores else None
                logger.info(f"  [{tid}] REJECT quality: turns={turns} max_score={max_score} "
                            f"scores={scores}")
                continue
            stats["passed"] += 1
            logger.info(f"  [{tid}] PASS: correct={correct} turns={turns} scores={scores}")
            f.write(json.dumps(trace, ensure_ascii=False) + "\n")

    logger.info(f"Postfilter: {stats['passed']} passed, "
                f"{stats['failed_usefulness']} failed usefulness, "
                f"{stats['failed_diversity']} failed diversity, "
                f"{stats['failed_quality']} failed quality")
    return stats


def main():
    parser = argparse.ArgumentParser(description="Distillation pipeline")
    parser.add_argument("--stage", required=True,
                        choices=["prefilter", "generate", "postfilter", "all"])
    parser.add_argument("--input", required=True, help="Input JSONL path")
    parser.add_argument("--output", required=True, help="Output JSONL path")
    parser.add_argument("--video-root", default="workdir/datasets",
                        help="Root directory for video files")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--model", default="Qwen/Qwen3-VL-235B-A22B-Instruct")
    parser.add_argument("--skip-prefilter", action="store_true",
                        help="Skip visual dependency prefilter (saves API calls)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if args.stage == "prefilter":
        asyncio.run(run_prefilter(args.input, args.output, args.concurrency,
                                   args.model, args.video_root))
    elif args.stage == "generate":
        asyncio.run(run_generate(args.input, args.output, args.video_root,
                                  args.concurrency, args.model))
    elif args.stage == "postfilter":
        asyncio.run(run_postfilter(args.input, args.output))
    elif args.stage == "all":
        base = os.path.splitext(args.output)[0]
        traces = base + "_traces.jsonl"
        prefiltered = base + "_prefiltered.jsonl"

        # This stage replaces these files, so none of them may be the input.
        replaced = [traces, args.output] + ([] if args.skip_prefilter else [prefiltered])
        for path in replaced:
            if os.path.exists(path) and os.path.samefile(args.input, path):
                parser.error(f"--stage all replaces {path}, so it cannot be --input")

        if args.skip_prefilter:
            generate_input = args.input
        else:
            if os.path.exists(prefiltered):
                logger.info(f"Removing stale intermediate file: {prefiltered}")
                os.remove(prefiltered)
            asyncio.run(run_prefilter(args.input, prefiltered, args.concurrency,
                                       args.model, args.video_root))
            generate_input = prefiltered

        if os.path.exists(traces):
            logger.info(f"Removing stale intermediate file: {traces}")
            os.remove(traces)

        asyncio.run(run_generate(generate_input, traces, args.video_root,
                                  args.concurrency, args.model))
        asyncio.run(run_postfilter(traces, args.output))

        # Final summary
        if os.path.exists(traces):
            raw = _load_jsonl(traces)
            correct = sum(1 for t in raw if t.get("correct"))
            all_scores = [e["score"] for t in raw for e in t.get("evidence_log", [])]
            avg_turns = sum(t.get("turns", 0) for t in raw) / max(len(raw), 1)
            logger.info("=" * 60)
            logger.info("PIPELINE SUMMARY")
            logger.info(f"  Traces generated: {len(raw)}")
            logger.info(f"  Correct: {correct}/{len(raw)}")
            logger.info(f"  Avg turns: {avg_turns:.1f}")
            if all_scores:
                logger.info(f"  Scores: min={min(all_scores):.1f} max={max(all_scores):.1f} "
                            f"unique={len(set(round(s, 1) for s in all_scores))}")
        if os.path.exists(args.output):
            filtered = _load_jsonl(args.output)
            logger.info(f"  Filtered (SFT-ready): {len(filtered)}")
        logger.info("=" * 60)


if __name__ == "__main__":
    main()
