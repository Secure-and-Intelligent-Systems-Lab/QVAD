"""Small real-media fixtures plus a scripted model for offline pipeline checks."""

import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

import run


class InputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def image(self, name, value=0, shape=(48, 64, 3)):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        self.assertTrue(cv2.imwrite(str(path), np.full(shape, value, dtype=np.uint8)))
        return path

    def video(self, name, count=150):
        path = self.root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48))
        self.assertTrue(writer.isOpened())
        for index in range(count):
            writer.write(np.full((48, 64, 3), index % 256, dtype=np.uint8))
        writer.release()
        return path

    def invoke(self, *arguments):
        output = self.root / "results"
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            status = run.main([*map(str, arguments), "--output", str(output)])
        manifests = sorted(output.glob("*/run.json"))
        if not manifests:
            return status, None, []
        path = manifests[-1]
        manifest = json.loads(path.read_text())
        results = [json.loads((path.parent / item["result"]).read_text()) for item in manifest["sequences"]]
        return status, manifest, results

    def test_single_video_decodes_beyond_first_32_frames_and_covers_tail(self):
        path = self.video("sample.avi", 150)
        status, manifest, results = self.invoke("--input", path, "--layout", "video", "--dry-run")
        self.assertEqual(status, 0)
        self.assertEqual(manifest["mode"], "decode_only")
        self.assertEqual(results[0]["frames_covered"], 150)
        self.assertEqual([(w["frame_start"], w["frame_end"]) for w in results[0]["windows"]],
                         [(0, 128), (64, 150)])
        for window in results[0]["windows"]:
            self.assertNotIn("assessment", window)
            self.assertEqual(window["selected_frame_indices"][0], window["frame_start"])
            self.assertEqual(window["selected_frame_indices"][-1], window["frame_end"] - 1)

    def test_video_layouts_distinguish_independent_files_and_ordered_clips(self):
        self.video("classA/video1/clip10.avi", 3)
        self.video("classA/video1/clip2.avi", 4)
        self.video("classB/video1/clip1.avi", 2)
        videos = run.discover_sequences(self.root, "videos")
        clips = run.discover_sequences(self.root, "clips")
        self.assertEqual(len(videos), 3)
        self.assertEqual([s.name for s in clips], ["classA/video1", "classB/video1"])
        self.assertEqual([p.name for p in clips[0].files], ["clip2.avi", "clip10.avi"])
        self.assertEqual(len(list(run.iter_frames(clips[0], 640))), 7)

    def test_frames_natural_order_mixed_sizes_and_uppercase_extensions(self):
        self.image("frames/frame10.PNG", 100, (70, 30, 3))
        self.image("frames/frame2.jpg", 20)
        status, _, results = self.invoke("--input", self.root / "frames", "--layout", "frames", "--dry-run")
        self.assertEqual(status, 0)
        self.assertEqual([Path(p).name for p in results[0]["files"]], ["frame2.jpg", "frame10.PNG"])
        self.assertEqual(results[0]["frames_covered"], 2)

    def test_frame_folders_do_not_merge_matching_parent_names(self):
        self.image("a/video1/1.jpg")
        self.image("b/video1/1.jpg")
        sequences = run.discover_sequences(self.root, "frame-folders")
        self.assertEqual([s.name for s in sequences], ["a/video1", "b/video1"])

    def test_images_are_independent_and_single_image_is_supported(self):
        first = self.image("1.jpg")
        self.image("nested/2.png")
        sequences = run.discover_sequences(self.root, "images")
        self.assertEqual(len(sequences), 2)
        status, _, results = self.invoke("--input", first, "--layout", "images", "--dry-run")
        self.assertEqual(status, 0)
        self.assertEqual(results[0]["windows"][0]["selected_frame_indices"], [0])

    def test_empty_or_incorrect_layout_fails_before_loading_models(self):
        with self.assertRaisesRegex(ValueError, "No supported files"):
            run.discover_sequences(self.root, "frames")
        with self.assertRaisesRegex(ValueError, "one supported video"):
            run.discover_sequences(self.root, "video")
        status, _, _ = self.invoke("--input", self.root, "--layout", "frames", "--dry-run")
        self.assertEqual(status, 2)

    def test_corrupt_media_is_an_error_not_a_normal_prediction(self):
        path = self.root / "broken.jpg"
        path.write_text("not an image")
        status, manifest, results = self.invoke("--input", path, "--layout", "images", "--dry-run")
        self.assertEqual(status, 1)
        self.assertEqual(manifest["status"], "error")
        self.assertEqual(results[0]["status"], "error")
        self.assertEqual(results[0]["windows"], [])

    def test_limits_are_explicit_and_runs_never_overwrite(self):
        path = self.video("sample.avi")
        for _ in range(2):
            status, manifest, results = self.invoke("--input", path, "--layout", "video", "--dry-run",
                                                  "--max-windows", 1)
            self.assertEqual(status, 0)
            self.assertEqual(manifest["status"], "limited")
            self.assertEqual(len(results[0]["windows"]), 1)
        self.assertEqual(len(list((self.root / "results").glob("*/run.json"))), 2)

    def test_stride_cannot_skip_frames(self):
        args = run.build_parser().parse_args(["--input", str(self.root), "--layout", "frames", "--stride", "129"])
        with self.assertRaisesRegex(ValueError, "no frames are skipped"):
            run.validate_args(args)

    def test_motion_sampler_keeps_endpoints_and_handles_different_sizes(self):
        frames = [np.full((30 + index, 60, 3), (index % 3) * 100, np.uint8) for index in range(40)]
        images, indices = run.select_frames(frames)
        self.assertEqual(len(images), 8)
        self.assertEqual(indices, sorted(set(indices)))
        self.assertEqual((indices[0], indices[-1]), (0, 39))


def assessment(confidence):
    return {"anomaly_score": 0, "confidence": confidence, "reasoning": "A person walks.", "crime_type": "none"}


class FakeEncoder:
    def encode(self, text, normalize_embeddings=True):
        return np.array([1.0, 0.0])


class ScriptedModels:
    def __init__(self, confidences):
        self.confidences = iter(confidences)
        self.scoring_inputs = []
        self.visual_prompts = []

    def describe(self, images, prompt):
        self.visual_prompts.append(prompt)
        return "A person walks near a door."

    def text(self, system, user, question=False):
        if question:
            return "Was this person visible in previous observations?"
        self.scoring_inputs.append(user)
        return json.dumps(assessment(next(self.confidences)))


class ReasoningTests(unittest.TestCase):
    def setUp(self):
        self.prompts = run.load_prompts(run.DEFAULT_PROMPTS)
        self.args = run.build_parser().parse_args(["--input", ".", "--layout", "frames"])

    def analyze(self, models, memory):
        with contextlib.redirect_stdout(io.StringIO()):
            return run.analyze_window([], models, self.prompts, self.args, memory, 1)

    def test_follow_up_enriches_scoring_and_memory_never_reaches_vlm(self):
        memory = run.SceneMemory(FakeEncoder())
        memory.add(0, "UNIQUE_PAST_OBSERVATION", assessment(0.9))
        models = ScriptedModels([0.4, 0.9])
        result = self.analyze(models, memory)
        self.assertEqual(result["follow_up_turns"], 1)
        self.assertEqual(result["retrieved_memory_windows"], [0])
        self.assertNotIn("UNIQUE_PAST_OBSERVATION", models.scoring_inputs[0])
        self.assertIn("UNIQUE_PAST_OBSERVATION", models.scoring_inputs[1])
        self.assertIn("Answer:", models.scoring_inputs[1])
        self.assertTrue(all("UNIQUE_PAST_OBSERVATION" not in prompt for prompt in models.visual_prompts))

    def test_high_confidence_stops_without_question(self):
        result = self.analyze(ScriptedModels([0.9]), run.SceneMemory(None))
        self.assertEqual(result["follow_up_turns"], 0)

    def test_low_confidence_respects_turn_limit(self):
        result = self.analyze(ScriptedModels([0.2, 0.3, 0.4]), run.SceneMemory(None))
        self.assertEqual(result["follow_up_turns"], 2)

    def test_memory_is_isolated_bounded_and_budgeted(self):
        first = run.SceneMemory(FakeEncoder(), budget=10, capacity=2)
        second = run.SceneMemory(FakeEncoder())
        for index in range(4):
            first.add(index, "a" * 900, assessment(0.9))
        self.assertEqual(len(first.entries), 2)
        text, ids = first.retrieve("previous scene")
        self.assertLessEqual(len(text), 40)
        self.assertTrue(ids)
        self.assertEqual(second.retrieve("previous scene"), ("", []))

    def test_valid_fenced_model_json(self):
        self.assertEqual(run.parse_assessment("```json\n" + json.dumps(assessment(0.9)) + "\n```"), assessment(0.9))

    def test_malformed_assessments_never_become_normal_predictions(self):
        invalid = ["normal", "{}", json.dumps({**assessment(0.9), "anomaly_score": "0"}),
                   json.dumps({**assessment(0.9), "anomaly_score": True}),
                   json.dumps(assessment(float("nan"))), json.dumps(assessment(1.1)),
                   json.dumps({**assessment(0.9), "reasoning": ""})]
        for text in invalid:
            with self.subTest(text=text), self.assertRaises(ValueError):
                run.parse_assessment(text)

    def test_custom_prompts_and_unknown_placeholders(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "custom.json"
            custom = {**self.prompts, "initial_caption": "Describe visible motion."}
            path.write_text(json.dumps(custom))
            self.assertEqual(run.load_prompts(path)["initial_caption"], "Describe visible motion.")
            custom["scoring_user"] = "{unknown}"
            path.write_text(json.dumps(custom))
            with self.assertRaisesRegex(ValueError, "Invalid placeholder"):
                run.load_prompts(path)


if __name__ == "__main__":
    unittest.main()
