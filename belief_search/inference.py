"""DDP inference for belief-search on multiple-choice or open-ended video QA."""

import argparse
import collections
import datetime
import json
import logging
import os
import re

import torch
import torch.distributed as dist
from transformers import AutoModelForVision2Seq, AutoProcessor

from belief_search.belief import NLIScorer
from belief_search.environment import BeliefVideoInteraction, parse_belief_response
from belief_search.jsonl import read_records, repair_tail, replace_file
from belief_search.prompts import extract_answer_letter, question_and_options
from belief_search.rewards import Qwen3Judge, get_judge, set_judge
from belief_search.video import SiglipEncoder, load_video

logger = logging.getLogger(__name__)


def setup_ddp():
    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if world_size > 1:
        dist.init_process_group(
            "nccl", rank=rank, world_size=world_size,
            timeout=datetime.timedelta(minutes=60),
        )
    torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def rank_files(save_dir: str) -> list[str]:
    """The rank files of the run in save_dir: rank<N>.jsonl in that directory and no other file."""
    if not os.path.isdir(save_dir):
        return []
    return sorted(os.path.join(save_dir, name) for name in os.listdir(save_dir)
                  if re.fullmatch(r"rank\d+\.jsonl", name))


def merge_results(save_dir: str, ids: list[str]) -> None:
    """Merge the rank files into one JSONL with one record per example id.

    A resumed run retries failed examples, so an id can occur several times:
    its first completed record is kept, a failed one only until then, and the
    output follows dataset order. Raises if an id has no record, so accuracy
    is never reported over a subset.
    """
    result_files = rank_files(save_dir)
    records: dict[str, dict] = {}
    for path in result_files:
        for rec in read_records(path):
            kept = records.get(rec.get("id"))
            if kept is None or kept.get("error"):
                records[rec.get("id")] = rec
    missing = [i for i in ids if i not in records]
    if missing:
        raise RuntimeError(
            f"{len(missing)} of {len(ids)} examples have no record in {save_dir}/rank*.jsonl "
            f"(first: {missing[0]!r}). Rerun the command to complete them."
        )
    with replace_file(f"{save_dir}.jsonl") as out:
        for i in ids:
            out.write(json.dumps(records[i]) + "\n")
    logger.info(f"Merged {len(result_files)} rank files -> {save_dir}.jsonl ({len(ids)} examples)")


def setup_model(model_base, lora_checkpoint=None):
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    model = AutoModelForVision2Seq.from_pretrained(
        model_base,
        attn_implementation="flash_attention_2",
        torch_dtype=torch.bfloat16,
        device_map=f"cuda:{local_rank}",
    )
    if lora_checkpoint:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_checkpoint)
        model = model.merge_and_unload()
    model.eval()
    processor = AutoProcessor.from_pretrained(model_base)
    return model, processor


def setup_vllm(model_base, max_tokens=512):
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    os.environ["CUDA_VISIBLE_DEVICES"] = str(local_rank)
    from vllm import LLM, SamplingParams
    model = LLM(
        model=model_base,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.9,
        dtype="bfloat16",
        distributed_executor_backend="external_launcher",
        limit_mm_per_prompt={"image": 1024, "video": 10},
    )
    processor = AutoProcessor.from_pretrained(model_base)
    sampling_params = SamplingParams(
        max_tokens=max_tokens, temperature=0.0, top_p=1.0,
    )
    return model, processor, sampling_params


def build_cache(example: dict, video_root: str, encoder: SiglipEncoder | None = None) -> dict:
    video_path = os.path.join(video_root, example.get("video_path") or example["video"])
    video_data = load_video(video_path)
    question, options = question_and_options(example)
    cache = {
        "video": video_data["frames"],
        "video_path": video_path,
        "fps": video_data["fps"],
        "duration": video_data["duration"],
        "question": question,
        "options": options,
    }
    if encoder is not None:
        cache["embedding"] = encoder.encode_video(video_path)
    return cache


def extract_prediction(result: dict, options: list[str] | None = None) -> str | None:
    """Final <answer>, else the tentative answer of the latest observation."""
    replies = [m["content"] for m in result.get("messages", [])
               if m.get("role") == "assistant" and isinstance(m.get("content"), str)]
    answer = None
    for text in reversed(replies):
        parsed = parse_belief_response(text)
        if parsed["type"] == "answer":
            answer = parsed["content"]
        elif parsed["type"] == "observation":
            answer = parsed["answer"]
        if answer:
            break
    if not answer:
        return None
    return extract_answer_letter(str(answer), options) if options else str(answer).strip()


def replace_images(messages: list[dict]) -> list[dict]:
    clean = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, list):
            new_blocks = []
            for block in content:
                if block.get("type") == "image":
                    new_blocks.append({"type": "text", "text": "[image]"})
                else:
                    new_blocks.append(block)
            clean.append({**msg, "content": new_blocks})
        else:
            clean.append(msg)
    return clean


def main():
    parser = argparse.ArgumentParser(description="Belief-search inference")
    parser.add_argument("--input_path", required=True, help="Input JSONL path")
    parser.add_argument("--save_path", required=True, help="Output directory")
    parser.add_argument("--video_root", default="workdir/datasets")
    parser.add_argument("--model_base", default="Qwen/Qwen3-VL-8B-Instruct")
    parser.add_argument("--lora_checkpoint", default=None)
    parser.add_argument("--use_vllm", action="store_true")
    parser.add_argument("--max_turns", type=int, default=8)
    parser.add_argument("--global_threshold", type=float, default=0.63,
                        help="Routing threshold on coverage + 2*sim_mean; "
                             "0 disables the global path (search only)")
    parser.add_argument("--global_frames", type=int, default=128,
                        help="Max frames for the global path, which takes 2 per second "
                             "of video and at least 32 where this allows")
    parser.add_argument("--scene_threshold", type=float, default=0.5,
                        help="Scene boundary detection threshold (mean - t*std). "
                             "Higher = fewer scene changes = bigger chunks. "
                             "Default 0.5.")
    parser.add_argument("--judge_url", default=None,
                        help="OpenAI-compatible judge endpoint for open-ended answers. "
                             "Without it a token-overlap placeholder scores them.")
    args = parser.parse_args()
    save_path = os.path.normpath(args.save_path)

    if args.use_vllm and args.lora_checkpoint:
        parser.error("--use_vllm cannot load --lora_checkpoint: pass a merged checkpoint as --model_base")
    if args.judge_url:
        set_judge(Qwen3Judge(args.judge_url))

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    rank, local_rank, world_size = setup_ddp()

    # The run writes or resumes from these files, so none of them may be the questions.
    for path in [f"{save_path}.jsonl", *rank_files(save_path)] + [
            os.path.join(save_path, f"rank{r}.jsonl") for r in range(world_size)]:
        if os.path.realpath(path) == os.path.realpath(args.input_path) or (
                os.path.exists(path) and os.path.samefile(path, args.input_path)):
            parser.error(f"--save_path {args.save_path} makes {path} an output file of the run, "
                         f"and that is --input_path")

    # Read the questions before any model is loaded, so a bad input fails early.
    print(f"[rank{rank}] Loading dataset...", flush=True)
    with open(args.input_path) as f:
        dataset = [json.loads(line) for line in f if line.strip()]
    for i, ex in enumerate(dataset):
        ex.setdefault("id", str(i))
    ids = [ex["id"] for ex in dataset]
    # Resume and merge are keyed by id, so a repeated id would drop a question.
    repeated = [i for i, n in collections.Counter(ids).items() if n > 1]
    if repeated:
        raise ValueError(f"{args.input_path}: {len(repeated)} ids occur more than once "
                         f"(first: {repeated[0]!r})")

    if args.use_vllm:
        model, processor, sampling_params = setup_vllm(args.model_base)
    else:
        model, processor = setup_model(args.model_base, args.lora_checkpoint)
        sampling_params = None

    print(f"[rank{rank}] Loading SigLIP encoder...", flush=True)
    encoder = SiglipEncoder()
    print(f"[rank{rank}] Loading scorer...", flush=True)
    scorer = NLIScorer()
    print(f"[rank{rank}] Creating environment...", flush=True)

    env = BeliefVideoInteraction(
        processor=processor,
        model=model,
        encoder=encoder,
        scorer=scorer,
        max_turns=args.max_turns,
        global_threshold=args.global_threshold,
        global_frames=args.global_frames,
        scene_threshold=args.scene_threshold,
    )

    # Every question goes to exactly one rank.
    shard = dataset[rank::world_size]

    os.makedirs(save_path, exist_ok=True)
    out_file = os.path.join(save_path, f"rank{rank}.jsonl")

    # Resume: an id with a completed record in any rank file is skipped, also
    # after a change of world size. Examples recorded with an error are retried.
    if os.path.exists(out_file):
        repair_tail(out_file)
    done: dict[str, bool] = {}
    for path in rank_files(save_path):
        for d in read_records(path):
            if not d.get("error"):
                done.setdefault(d.get("id"), bool(d.get("correct")))
    finished = [done[ex["id"]] for ex in shard if ex["id"] in done]
    correct, total = sum(finished), len(finished)
    if total:
        print(f"[rank{rank}] Resuming: {total} already done, acc={correct / total:.3f}", flush=True)

    print(f"[rank{rank}] Starting inference loop ({len(shard)} examples)...", flush=True)
    with open(out_file, "a") as writer:
        for example in shard:
            eid = example["id"]
            if eid in done:
                continue
            print(f"[rank{rank}] Processing {eid}...", flush=True)
            try:
                cache = build_cache(example, args.video_root, encoder=encoder)
                print(f"[rank{rank}] Cache built for {eid}", flush=True)
            except Exception as e:
                # Recorded as incorrect so the example stays in the denominator.
                logger.error(f"Failed to load {eid}: {e}")
                writer.write(json.dumps({
                    "id": eid, "video": example.get("video", ""),
                    "prediction": None, "correct": False,
                    "error": f"{type(e).__name__}: {e}",
                }) + "\n")
                writer.flush()
                total += 1
                continue

            target_raw = example.get("target") or example.get("answer")
            # target_for_compare is the bare letter/text used for correctness check;
            # target_for_save is the full dict when available so downstream judges
            # can access gold answer_text for OE benchmarks.
            if isinstance(target_raw, dict):
                target = target_raw.get("answer", "")
                target_for_save = target_raw
            else:
                target = target_raw
                target_for_save = target_raw

            gen_kwargs = {}
            if sampling_params is not None:
                gen_kwargs["sampling_params"] = sampling_params
            results = env.generate([None], [cache], **gen_kwargs)
            result = results[0]

            options = cache.get("options")
            prediction = extract_prediction(result, options=options)
            error = None
            if options:
                gt = extract_answer_letter(target, options)
                is_correct = prediction is not None and prediction == gt
            elif prediction and target:
                score = get_judge().score(prediction, str(target), cache["question"])
                if score is None:
                    # Not a grade: the record keeps the prediction and is retried on resume.
                    error = "no verdict from the judge"
                is_correct = score is not None and score > 0.5
            else:
                is_correct = False
            correct += int(is_correct)
            total += 1

            record = {
                "id": eid,
                "video": example.get("video", ""),
                "question": cache["question"],
                "target": target_for_save,
                "prediction": prediction,
                "correct": is_correct,
                "turns": result.get("turns", 0),
                "initial_entropy": result.get("initial_entropy", 0.0),
                "final_entropy": result.get("final_entropy", 0.0),
                "evidence_log": result.get("evidence_log", []),
                "conversation": replace_images(result.get("messages", [])),
                "route": result.get("route", "search"),
                "n_eff": result.get("n_eff", 0.0),
                "n_eff_ratio": result.get("n_eff_ratio", 0.0),
                "sim_mean": result.get("sim_mean", 0.0),
            }
            if error:
                record["error"] = error
            writer.write(json.dumps(record) + "\n")
            writer.flush()

            if total % 10 == 0:
                logger.info(f"[rank {rank}] {total} done, acc={correct / total:.3f}")

    if total:
        logger.info(f"[rank {rank}] Finished: {correct}/{total} = {correct / total:.3f}")
    else:
        logger.info(f"[rank {rank}] No examples processed")

    if world_size > 1:
        dist.barrier()
    if rank == 0:
        merge_results(save_path, ids)
        all_results = list(read_records(f"{save_path}.jsonl"))
        n_correct = sum(1 for r in all_results if r["correct"])
        n_total = len(all_results)
        n_failed = sum(1 for r in all_results if r.get("error"))
        acc = n_correct / n_total * 100 if n_total else 0
        print(f"\n=== Results: {n_correct}/{n_total} ({acc:.1f}%) ===")
        if n_failed:
            print(f"{n_failed} examples ended in an error (unreadable video or no verdict from "
                  f"the judge) and count as incorrect. Rerun the command to retry them.")

    cleanup_ddp()


if __name__ == "__main__":
    main()
