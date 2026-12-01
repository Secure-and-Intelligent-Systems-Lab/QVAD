#!/usr/bin/env python3
"""QVAD: local, question-driven video anomaly detection in one entry point."""

import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time

import cv2
import numpy as np
from PIL import Image


VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v", ".mpeg", ".mpg"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
DEFAULT_PROMPTS = Path(__file__).resolve().parent / "prompts" / "ucf_crime.json"


@dataclass
class Sequence:
    name: str
    kind: str
    files: list[Path]


def natural_key(value):
    """Sort frame2 before frame10, with a stable tie breaker."""
    text = str(value)
    return (tuple((1, int(p)) if p.isdigit() else (0, p.casefold())
                  for p in re.split(r"(\d+)", text)), text)


def discover_sequences(path: Path, layout: str) -> list[Sequence]:
    path = path.expanduser().resolve()
    if not path.exists():
        raise ValueError(f"Input does not exist: {path}")
    if layout == "video":
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError("--layout video requires one supported video file")
        return [Sequence(path.name, "video", [path])]
    if layout == "images" and path.is_file():
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError("--layout images requires a supported image or directory")
        return [Sequence(path.name, "images", [path])]
    if not path.is_dir():
        raise ValueError(f"--layout {layout} requires a directory")
    if layout == "frames":
        files = sorted((p for p in path.iterdir() if p.is_file()
                        and p.suffix.lower() in IMAGE_EXTENSIONS), key=natural_key)
        sequences = [Sequence(path.name, "frames", files)] if files else []
    else:
        extensions = VIDEO_EXTENSIONS if layout in {"videos", "clips"} else IMAGE_EXTENSIONS
        files = sorted((p for p in path.rglob("*") if p.is_file()
                        and p.suffix.lower() in extensions), key=natural_key)
        if layout in {"videos", "images"}:
            kind = "video" if layout == "videos" else "images"
            sequences = [Sequence(p.relative_to(path).as_posix(), kind, [p]) for p in files]
        else:
            # Use full relative paths: classA/video1 and classB/video1 are distinct.
            groups = {}
            for file in files:
                name = file.parent.relative_to(path).as_posix()
                groups.setdefault(name, []).append(file)
            kind = "video" if layout == "clips" else "frames"
            sequences = [Sequence(name, kind, group) for name, group in groups.items()]
    if not sequences:
        raise ValueError(f"No supported files found for --layout {layout} in {path}")
    return sequences


def iter_frames(sequence: Sequence, max_side: int):
    """Decode all frames in order, keeping only a window in memory downstream."""
    for path in sequence.files:
        if sequence.kind == "video":
            cap = cv2.VideoCapture(str(path))
            try:
                if not cap.isOpened():
                    raise ValueError(f"Cannot open video: {path}")
                expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                count = 0
                while True:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    count += 1
                    yield resize_frame(frame, max_side)
                if count == 0:
                    raise ValueError(f"Video contains no decodable frames: {path}")
                # Some containers do not expose a frame count (0). When available,
                # use it to avoid silently reporting a truncated decode as complete.
                if expected > 0 and count < expected:
                    raise ValueError(f"Incomplete video decode: {path} ({count}/{expected} frames)")
            finally:
                cap.release()
        else:
            frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"Cannot decode image: {path}")
            yield resize_frame(frame, max_side)


def resize_frame(frame, max_side):
    height, width = frame.shape[:2]
    if max(height, width) > max_side:
        scale = max_side / max(height, width)
        frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                           interpolation=cv2.INTER_AREA)
    return frame


def iter_windows(frames, window_size: int, stride: int):
    """Yield [start, end) windows, including short inputs and the final tail."""
    buffer = deque()
    start = 0
    exhausted = False
    try:
        while True:
            while len(buffer) < window_size and not exhausted:
                try:
                    buffer.append(next(frames))
                except StopIteration:
                    exhausted = True
            if not buffer:
                break
            yield start, list(buffer)
            # One partial tail is sufficient to cover all remaining frames.
            if exhausted:
                break
            advance = min(stride, len(buffer))
            for _ in range(advance):
                buffer.popleft()
            start += advance
    finally:
        frames.close()


def select_frames(frames, uniform_count=32, motion_count=8):
    """Uniform sampling followed by motion ranking, retaining both endpoints."""
    indices = np.linspace(0, len(frames) - 1, min(len(frames), uniform_count), dtype=int)
    if len(indices) <= motion_count:
        chosen = indices.tolist()
    else:
        # Fixed-size grayscale thumbnails allow mixed image resolutions.
        gray = [cv2.GaussianBlur(cv2.resize(cv2.cvtColor(frames[i], cv2.COLOR_BGR2GRAY),
                                          (224, 224)), (21, 21), 0) for i in indices]
        scores = [float(np.mean(cv2.absdiff(a, b) > 25)) for a, b in zip(gray, gray[1:])]
        scores.append(scores[-1])
        selected = {0, len(indices) - 1}
        for index in sorted(range(len(scores)), key=lambda i: (-scores[i], i)):
            if len(selected) >= motion_count:
                break
            selected.add(index)
        chosen = [int(indices[i]) for i in sorted(selected)]
    images = [Image.fromarray(cv2.cvtColor(frames[i], cv2.COLOR_BGR2RGB)) for i in chosen]
    return images, chosen


def load_prompts(path: Path):
    prompts = json.loads(path.read_text(encoding="utf-8"))
    examples = {
        "initial_caption": None,
        "focused_answer": {"question": "What is visible?"},
        "scoring_system": None,
        "scoring_user": {"caption": "A scene."},
        "question_system": None,
        "question_user": {"caption": "A scene.", "anomaly_score": 0, "confidence": 0.5,
                          "reasoning": "Unclear.", "crime_type": "none", "turn": 1,
                          "threshold": 0.7},
    }
    if not isinstance(prompts, dict) or set(prompts) != set(examples):
        raise ValueError(f"Prompt JSON must contain exactly: {', '.join(examples)}")
    for key, values in examples.items():
        if not isinstance(prompts[key], str) or not prompts[key].strip():
            raise ValueError(f"Prompt {key} must be a nonempty string")
        if values is not None:
            try:
                prompts[key].format(**values)
            except (KeyError, ValueError, IndexError, AttributeError) as exc:
                raise ValueError(f"Invalid placeholder in prompt {key}: {exc}") from exc
    return prompts


def parse_assessment(text):
    """Require valid model output; never turn an inference error into 'normal'."""
    text = text.split("</think>")[-1].strip()
    start, end = text.find("{"), text.rfind("}")
    try:
        result = json.loads(text[start:end + 1]) if start >= 0 else None
        if not isinstance(result, dict):
            raise ValueError("Expected a JSON object")
        if type(result.get("anomaly_score")) is not int or result["anomaly_score"] not in (0, 1):
            raise ValueError("anomaly_score must be integer 0 or 1")
        confidence = result.get("confidence")
        if (type(confidence) not in (int, float) or not math.isfinite(confidence)
                or not 0 <= confidence <= 1):
            raise ValueError("confidence must be a number in [0, 1]")
        for key in ("reasoning", "crime_type"):
            if not isinstance(result.get(key), str) or not result[key].strip():
                raise ValueError(f"{key} must be a nonempty string")
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid LLM assessment ({exc}). Raw response: {text}") from exc
    return {key: result[key] for key in ("anomaly_score", "confidence", "reasoning", "crime_type")}


class LocalModels:
    def __init__(self, args):
        # Keep --help and --dry-run usable without the model dependencies.
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoModelForImageTextToText
            from transformers import AutoProcessor, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError("Install model dependencies: python -m pip install -r requirements.txt") from exc
        self.torch = torch
        torch.set_num_threads(args.cpu_threads)
        torch.manual_seed(args.seed)
        device = args.device
        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("CUDA requested but unavailable; use --device cpu or fix the NVIDIA driver")
        dtype = args.dtype
        if dtype == "auto":
            dtype = ("bfloat16" if torch.cuda.is_bf16_supported() else "float16") if device.startswith("cuda") else "float32"
        self.device = device
        self.dtype = dtype
        print(f"Loading models on {device} ({dtype}); CPU inference can be slow.", flush=True)
        options = {"torch_dtype": getattr(torch, dtype), "device_map": device,
                   "local_files_only": args.local_files_only}
        self.processor = AutoProcessor.from_pretrained(args.vlm_model, local_files_only=args.local_files_only)
        # Bound the number of image tokens using Qwen3-VL's processor settings.
        self.processor.image_processor.size = {"shortest_edge": 65536,
                                                "longest_edge": args.max_pixels}
        self.vlm = AutoModelForImageTextToText.from_pretrained(args.vlm_model, **options).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(args.llm_model, local_files_only=args.local_files_only)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.llm = AutoModelForCausalLM.from_pretrained(args.llm_model, **options).eval()
        self.max_new_tokens = args.max_new_tokens
        self.question_tokens = args.question_tokens
        self.encoder = None
        if args.memory == "semantic":
            from sentence_transformers import SentenceTransformer
            self.encoder = SentenceTransformer(args.memory_model, device="cpu",
                                               local_files_only=args.local_files_only)

    def describe(self, images, prompt):
        messages = [{"role": "user", "content": [
            *({"type": "image", "image": image} for image in images),
            {"type": "text", "text": prompt}]}]
        inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                    return_dict=True, return_tensors="pt").to(self.vlm.device)
        with self.torch.inference_mode():
            output = self.vlm.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        text = self.processor.batch_decode(output[:, inputs.input_ids.shape[1]:],
                                           skip_special_tokens=True)[0].strip()
        if not text:
            raise ValueError("VLM returned an empty response")
        return text

    def text(self, system, user, question=False):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.llm.device)
        with self.torch.inference_mode():
            output = self.llm.generate(**inputs, do_sample=False,
                                       max_new_tokens=self.question_tokens if question else self.max_new_tokens,
                                       pad_token_id=self.tokenizer.pad_token_id)
        text = self.tokenizer.decode(output[0, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        text = text.split("</think>")[-1].strip()
        if not text:
            raise ValueError("LLM returned an empty response")
        return text


class SceneMemory:
    """Bounded semantic memory, newly created for every input sequence."""
    def __init__(self, encoder, budget=512, capacity=200):
        self.encoder = encoder
        self.budget = budget
        self.entries = deque(maxlen=capacity)

    def add(self, window_id, caption, assessment):
        if self.encoder is not None:
            text = f"[Window {window_id} | Score {assessment['anomaly_score']}] {caption[:600]}"
            vector = self.encoder.encode(text, normalize_embeddings=True)
            self.entries.append((window_id, text, vector))

    def retrieve(self, question):
        keywords = ("previous", "before", "earlier", "past", "similar", "other", "recent",
                    "lately", "history", "pattern", "trend", "compare", "different", "same",
                    "usual", "typical", "normally", "generally", "commonly")
        if not self.entries or not any(word in question.lower() for word in keywords):
            return "", []
        query = self.encoder.encode(question, normalize_embeddings=True)
        ranked = sorted(self.entries, key=lambda entry: float(np.dot(query, entry[2])), reverse=True)[:3]
        text, ids = "", []
        for window_id, caption, _ in ranked:
            remaining = self.budget * 4 - len(text)
            if remaining <= 1:
                break
            text += caption[:remaining - 1] + "\n"
            ids.append(window_id)
        return text.rstrip(), ids


def analyze_window(images, models, prompts, args, memory, window_id):
    caption = models.describe(images, prompts["initial_caption"])[:1200]
    history = [{"type": "vlm_caption", "content": caption}]
    qa_pairs = []
    context = ""
    retrieved_ids = []
    enriched = caption
    for turn in range(args.max_turns + 1):
        assessment = parse_assessment(models.text(prompts["scoring_system"],
                                                  prompts["scoring_user"].format(caption=enriched)))
        history.append({"type": "llm_scoring", "turn": turn, **assessment})
        print(f"  Window {window_id}, turn {turn}: label={assessment['anomaly_score']}, "
              f"confidence={assessment['confidence']:.2f}", flush=True)
        if assessment["confidence"] >= args.confidence_threshold or turn == args.max_turns:
            break
        question = models.text(prompts["question_system"], prompts["question_user"].format(
            caption=caption, **assessment, threshold=args.confidence_threshold, turn=turn + 1), question=True)
        history.append({"type": "llm_question", "content": question})
        found_context, found_ids = memory.retrieve(question)
        if found_context:
            context = found_context
            retrieved_ids.extend(found_ids)
            history.append({"type": "memory", "content": context, "window_ids": found_ids})
        answer = models.describe(images, prompts["focused_answer"].format(question=question))[:600]
        history.append({"type": "vlm_answer", "content": answer})
        qa_pairs.append({"question": question, "answer": answer})
        enriched = f"Initial observation: {caption}" + "".join(
            f"\nQuestion: {pair['question']}\nAnswer: {pair['answer']}" for pair in qa_pairs)
        if context:
            enriched += f"\nRelevant past observations:\n{context}"
        enriched = enriched[:args.context_budget * 4]
    memory.add(window_id, enriched, assessment)
    return {"initial_caption": caption, "final_caption": enriched, "qa_pairs": qa_pairs,
            "follow_up_turns": len(qa_pairs), "conversation_history": history,
            "retrieved_memory_windows": sorted(set(retrieved_ids)), "assessment": assessment}


def write_json(path, data):
    # Atomic replacement prevents half-written JSON if a run is interrupted.
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--input", type=Path, required=True, help="Video, image, or dataset path")
    parser.add_argument("--layout", required=True,
                        choices=["video", "videos", "clips", "frames", "frame-folders", "images"],
                        help="How files are grouped into independent sequences (see README)")
    parser.add_argument("--output", type=Path, default=Path("results"), help="Parent of a unique run directory")
    parser.add_argument("--prompts", type=Path, default=DEFAULT_PROMPTS)
    parser.add_argument("--vlm-model", default="Qwen/Qwen3-VL-4B-Instruct", help="Hugging Face ID or local directory")
    parser.add_argument("--llm-model", default="Qwen/Qwen3-4B", help="Hugging Face ID or local directory")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--dtype", choices=["auto", "float32", "float16", "bfloat16"], default="auto")
    parser.add_argument("--local-files-only", action="store_true", help="Never download model files")
    parser.add_argument("--window-size", type=int, default=128)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--uniform-frames", type=int, default=32)
    parser.add_argument("--motion-frames", type=int, default=8)
    parser.add_argument("--max-side", type=int, default=640, help="Maximum decoded image dimension")
    parser.add_argument("--max-pixels", type=int, default=262144, help="Maximum VLM pixels per selected image")
    parser.add_argument("--max-turns", type=int, default=2, help="Maximum follow-up questions per window")
    parser.add_argument("--confidence-threshold", type=float, default=0.7)
    parser.add_argument("--max-new-tokens", type=int, default=512, help="Caption/assessment generation limit")
    parser.add_argument("--question-tokens", type=int, default=150)
    parser.add_argument("--context-budget", type=int, default=2048, help="Approximate enriched-caption token budget")
    parser.add_argument("--memory", choices=["semantic", "none"], default="semantic")
    parser.add_argument("--memory-model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--memory-budget", type=int, default=512, help="Approximate retrieved-context token budget")
    parser.add_argument("--cpu-threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, help="Process only the first N naturally sorted sequences")
    parser.add_argument("--max-windows", type=int, help="Process at most N windows per sequence; results marked limited")
    parser.add_argument("--dry-run", action="store_true", help="Decode and sample real inputs without model inference")
    return parser


def validate_args(args):
    for key in ("window_size", "stride", "uniform_frames", "motion_frames", "max_side", "max_pixels",
                "max_new_tokens", "question_tokens", "context_budget", "memory_budget", "cpu_threads"):
        if getattr(args, key) <= 0:
            raise ValueError(f"--{key.replace('_', '-')} must be positive")
    for key in ("limit", "max_windows"):
        if getattr(args, key) is not None and getattr(args, key) <= 0:
            raise ValueError(f"--{key.replace('_', '-')} must be positive")
    if args.stride > args.window_size:
        raise ValueError("--stride must be <= --window-size so no frames are skipped")
    if not 2 <= args.motion_frames <= args.uniform_frames:
        raise ValueError("Require 2 <= --motion-frames <= --uniform-frames")
    if args.max_turns < 0 or not 0 <= args.confidence_threshold <= 1:
        raise ValueError("--max-turns must be >= 0 and --confidence-threshold must be in [0, 1]")
    if args.max_pixels < 65536:
        raise ValueError("--max-pixels must be >= 65536 for the default Qwen3-VL processor")
    if not re.fullmatch(r"auto|cpu|cuda(?::\d+)?", args.device):
        raise ValueError("--device must be auto, cpu, cuda, or cuda:N")


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        validate_args(args)
        prompts = load_prompts(args.prompts)
        sequences = discover_sequences(args.input, args.layout)
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    discovered = len(sequences)
    sequences = sequences[:args.limit]
    run_dir = args.output / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run_dir.mkdir(parents=True, exist_ok=False)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    manifest = {"status": "running", "mode": "decode_only" if args.dry_run else "inference",
                "config": config, "prompts": prompts, "discovered_sequences": discovered, "sequences": []}
    write_json(run_dir / "run.json", manifest)
    print(f"Processing {len(sequences)} sequence(s). Results: {run_dir.resolve()}", flush=True)
    models = None
    failed = False
    for sequence in sequences:
        print(f"Sequence: {sequence.name} ({len(sequence.files)} file(s))", flush=True)
        digest = hashlib.sha256(sequence.name.encode()).hexdigest()[:10]
        filename = re.sub(r"[^A-Za-z0-9_.-]", "_", sequence.name)[:100] + f"_{digest}.json"
        result = {"sequence": sequence.name, "files": [str(p) for p in sequence.files],
                  "kind": sequence.kind, "mode": manifest["mode"], "status": "running",
                  "frame_index_convention": "zero-based, start inclusive, end exclusive; concatenated for clips",
                  "window_limit": args.max_windows, "frames_covered": 0, "windows": []}
        started = time.monotonic()
        windows = iter_windows(iter_frames(sequence, args.max_side), args.window_size, args.stride)
        try:
            memory = None
            for window_id, (start, frames) in enumerate(windows):
                images, selected = select_frames(frames, args.uniform_frames, args.motion_frames)
                window = {"window_id": window_id, "frame_start": start, "frame_end": start + len(frames),
                          "selected_frame_indices": [start + index for index in selected]}
                if not args.dry_run:
                    if models is None:
                        models = LocalModels(args)
                        manifest["resolved_device"] = models.device
                        manifest["resolved_dtype"] = models.dtype
                    if memory is None:
                        memory = SceneMemory(models.encoder, args.memory_budget)
                    window.update(analyze_window(images, models, prompts, args, memory, window_id))
                result["windows"].append(window)
                result["frames_covered"] = start + len(frames)
                write_json(run_dir / filename, result)
                if args.max_windows and window_id + 1 >= args.max_windows:
                    break
            result["status"] = "limited" if args.max_windows else "complete"
        except Exception as exc:
            failed = True
            result["status"] = "error"
            result["error"] = f"{type(exc).__name__}: {exc}"
            print(f"Error in {sequence.name}: {exc}", file=sys.stderr, flush=True)
        finally:
            windows.close()
        result["elapsed_seconds"] = round(time.monotonic() - started, 3)
        write_json(run_dir / filename, result)
        manifest["sequences"].append({"name": sequence.name, "result": filename, "status": result["status"],
                                      "windows": len(result["windows"])})
        write_json(run_dir / "run.json", manifest)
        # Model setup failures should not cause a dataset-sized retry loop.
        if failed and models is None and not args.dry_run:
            break
    manifest["status"] = "error" if failed else ("limited" if args.max_windows or len(sequences) < discovered else "complete")
    write_json(run_dir / "run.json", manifest)
    print(f"Run {manifest['status']}. Results: {run_dir.resolve()}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
