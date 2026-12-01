# QVAD

Question-driven video anomaly detection using a vision-language model (VLM) and a language model (LLM). The VLM describes a sequence, the LLM assesses it, and low-confidence assessments trigger focused follow-up questions. The default models are **Qwen3-VL-4B-Instruct** and **Qwen3-4B**.

Run everything through **`run.py`**. It supports videos, pre-cut clips, extracted frames, and independent images. The original research scripts are preserved in `legacy/` for reference.

## Install

Use Python 3.10 or newer. A CUDA-capable GPU is recommended; CPU inference is supported but slow. Both models remain loaded together, so allow room for their weights and inference memory. Model weights download from Hugging Face on the first run; datasets are not included.

```bash
git clone https://github.com/Secure-and-Intelligent-Systems-Lab/QVAD.git
cd QVAD
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

For GPU use, install the PyTorch build appropriate for your CUDA setup before installing the requirements.

## Run

One video:

```bash
python run.py --input /path/to/video.mp4 --layout video
```

Choose the layout that matches your dataset. Files are sorted naturally (`frame2` before `frame10`), and memory is reset between sequences.

| `--layout` | `--input` | What counts as one sequence |
| --- | --- | --- |
| `video` | One video file | The entire video |
| `videos` | Directory of videos, optionally nested | Each file is independent |
| `clips` | Directory containing ordered video clips, optionally nested | All clips in each directory form one video |
| `frames` | Directory containing ordered images directly | All images form one video |
| `frame-folders` | Dataset containing frame directories, optionally nested | Each directory containing images forms one video |
| `images` | One image or directory of images, optionally nested | Each image is independent |

For example:

```text
clips_dataset/                 frames_dataset/
  video_01/                      video_01/
    clip0000.mp4                   frame0001.jpg
    clip0001.mp4                   frame0002.jpg
  video_02/                      video_02/
    clip0000.mp4                   frame0001.jpg
```

```bash
python run.py --input /path/to/clips_dataset --layout clips
python run.py --input /path/to/frames_dataset --layout frame-folders
python run.py --input /path/to/video_01_frames --layout frames
python run.py --input /path/to/image.jpg --layout images
```

Use `videos` when files are unrelated videos; use `clips` only when files in the same directory belong to one ordered sequence. Names must encode chronological order. Images use their file order, with no assumed frame rate. Supported formats include MP4/AVI/MOV/MKV/WebM and JPG/PNG/BMP/TIFF/WebP, subject to OpenCV codec support.

Useful options:

```bash
# Check real decoding, grouping, and frame selection without loading models.
python run.py --input /path/to/video.mp4 --layout video --dry-run

# Limit a dataset trial to one sequence and one temporal window.
python run.py --input /path/to/dataset --layout clips --limit 1 --max-windows 1

# Use downloaded checkpoints, with no network access.
python run.py --input /path/to/video.mp4 --layout video \
  --vlm-model /path/to/Qwen3-VL-4B-Instruct \
  --llm-model /path/to/Qwen3-4B --local-files-only --memory none
```

`--device auto` selects CUDA when available, otherwise CPU. Override with `--device cpu` or `--device cuda:0`. `--dtype auto` uses FP32 on CPU and BF16/FP16 on CUDA; `--dtype bfloat16` can reduce CPU memory on hardware with BF16 support. `--memory semantic` (default) also needs the MiniLM embedding model; cache it for offline use, pass `--memory-model /path/to/model`, or disable retrieval with `--memory none`.

Default processing uses 128-frame windows with stride 64, uniform sampling to 32 frames, then motion selection to 8 frames including the endpoints. Short inputs use the available frames. Video decoding covers the full source, and only a window is kept in memory. Frames are resized to a maximum side of 640 pixels; motion is measured on grayscale thumbnails. The LLM can ask up to two follow-up questions when confidence is below 0.7. Semantic memory supplies previous observations to the LLM when a follow-up requests historical context.

Run `python run.py --help` for all options, including window sizes, frame budgets, confidence threshold, and generation limits.

## Edit the prompts

[`prompts/ucf_crime.json`](prompts/ucf_crime.json) preserves the UCF-Crime prompts from the supplied code. They are editable defaults, **not an exact transcription of the paper's prompts**. In particular, the supplied scoring prompt contains additional persistence/obstruction rules. To use the paper's prompts (Appendix B.4–B.5) or your own definitions, copy the file, edit it, and select it:

```bash
cp prompts/ucf_crime.json prompts/custom.json
python run.py --input /path/to/video.mp4 --layout video --prompts prompts/custom.json
```

| Key | Purpose / supported placeholders |
| --- | --- |
| `initial_caption` | Initial VLM instruction; plain text |
| `focused_answer` | VLM answer instruction; `{question}` |
| `scoring_system` | Anomaly definitions and JSON output contract; plain text |
| `scoring_user` | LLM scoring request; `{caption}` |
| `question_system` | LLM question-generation instruction; plain text |
| `question_user` | `{caption}`, `{anomaly_score}`, `{confidence}`, `{reasoning}`, `{crime_type}`, `{threshold}`, `{turn}` |

Keep all six keys. In the three templates with placeholders, escape literal braces as `{{` and `}}`. The scoring model must return `anomaly_score` (integer 0 or 1), `confidence` (number from 0 to 1), `reasoning` (text), and `crime_type` (text). Invalid model responses fail explicitly rather than becoming normal predictions.

## Results and tests

Each invocation creates `results/<UTC-run-id>/` with a `run.json` manifest and one JSON file per sequence. Results include source paths, selected frame indices, captions, questions and answers, retrieved memory, final assessments, and errors. The manifest records settings and a complete prompt snapshot. Frame ranges are zero-based and end-exclusive; clips use concatenated frame indices. A run with `--max-windows` is marked `limited`, and `--dry-run` produces no anomaly predictions. Failures return a nonzero exit code.

These are window-level model predictions, not calibrated probabilities or a reproduction of the paper's benchmark metrics. Benchmark frame-score mapping, smoothing, ground-truth evaluation, and the memory-optimized model-offloading implementation are outside this runner.

Run the automated tests without downloading models:

```bash
python -m unittest discover -s tests -v
```

Tests exercise real video/image decoding and the reasoning loop with scripted responses. For a local decoding check only, the minimal dependencies are `numpy`, `opencv-python-headless`, and `Pillow`. Dataset files, checkpoints, generated results, and the local manuscript are excluded from Git.

A real inference smoke test passed on `ucf_crime/Abuse028/Abuse028_x264_clip0000.mp4` (32 frames), using both default 4B checkpoints on CPU with BF16, `--memory none`, and `--max-new-tokens 256`. It completed in 209 seconds. The [saved example result](examples/ucf_crime_smoke_result.json) records the model outputs and environment. This clip needed no follow-up questions; the follow-up loop is covered by the automated tests. Real MiniLM retrieval was checked separately. CUDA execution has not been tested in this environment.
