"""Contract and failure-path tests use fictional fixtures, not test.csv metrics."""
import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from http.server import ThreadingHTTPServer

import joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dataset import LABELS, assert_disjoint, load_partition
from evaluate import evaluate
from quality_gate import MINIMUM_MACRO_RECALL, METRIC_PATH, gate_decision, register_if_eligible
from serve import InferenceHandler, classify
from train import select_routing_policy, train
from action import MINIMUM_ROUTING_SCORE, decide


def import_script(name):
    spec = importlib.util.spec_from_file_location(name.replace("-", "_"), ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Contracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scratch = tempfile.TemporaryDirectory()
        cls.base = Path(cls.scratch.name)
        import_script("local-check").write_fixture_partitions(cls.base / "fixtures")
        cls.train_path = cls.base / "fixtures/train/train.csv"
        cls.val_path = cls.base / "fixtures/validation/validation.csv"
        cls.eval_path = cls.base / "fixtures/test/test.csv"
        cls.good_dir, cls.bad_dir = cls.base / "good", cls.base / "bad"
        cls.good = train(cls.train_path, cls.val_path, cls.good_dir, "fixture-good")
        train(cls.train_path, cls.val_path, cls.bad_dir, "fixture-bad", failure_demo=True)
        package = import_script("package-model").package_model
        cls.good_archive, cls.bad_archive = package(cls.good_dir), package(cls.bad_dir)
        cls.good_report = evaluate(cls.good_archive, cls.eval_path)
        cls.bad_report = evaluate(cls.bad_archive, cls.eval_path)

    @classmethod
    def tearDownClass(cls):
        cls.scratch.cleanup()

    def test_real_development_counts_and_overlap(self):
        training = load_partition(ROOT / "data/tickets/train.csv")
        validation = load_partition(ROOT / "data/tickets/validation.csv")
        self.assertEqual((len(training), len(validation)), (140, 30))
        assert_disjoint(training, validation)
        with self.assertRaises(ValueError):
            assert_disjoint(training, training)

    def test_gate_passes_only_at_or_above_boundary(self):
        for metric, passed in ((0.7999, False), (0.80, True), (1.0, True)):
            report = json.loads(json.dumps(self.good_report))
            report["multiclass_classification_metrics"]["macro_recall"]["value"] = metric
            self.assertEqual(gate_decision(report)["gate_passed"], passed)

    def test_gate_rejects_invalid_or_missing_metrics(self):
        for metric in (float("nan"), float("inf"), -0.1, 1.1, True, "0.9"):
            report = json.loads(json.dumps(self.good_report))
            report["multiclass_classification_metrics"]["macro_recall"]["value"] = metric
            with self.assertRaises(ValueError):
                gate_decision(report)
        report = json.loads(json.dumps(self.good_report))
        del report["class_support"]["network"]
        with self.assertRaises(ValueError):
            gate_decision(report)

    def test_bad_model_does_not_call_registration(self):
        register = Mock()
        self.assertEqual(self.bad_report["multiclass_classification_metrics"]["macro_recall"]["value"], 0.25)
        decision = register_if_eligible(self.bad_report, register)
        self.assertFalse(decision["registration_eligible"])
        register.assert_not_called()
        register_if_eligible(self.good_report, register)
        register.assert_called_once()

    def test_gate_cli_returns_nonzero_for_failed_model(self):
        report_path = self.base / "failed-report.json"
        report_path.write_text(json.dumps(self.bad_report), encoding="utf-8")
        result = subprocess.run([sys.executable, str(ROOT / "src/quality_gate.py"), str(report_path)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 3, result.stderr)
        self.assertFalse(json.loads(result.stdout)["registration_performed"])

    def test_evaluation_rejects_development_data(self):
        for path in (self.train_path, self.val_path):
            with self.assertRaisesRegex(ValueError, "overlaps"):
                evaluate(self.good_archive, path)

    def test_all_four_class_metrics_are_reported(self):
        self.assertEqual(self.good_report["labels"], list(LABELS))
        self.assertEqual(set(self.good_report["per_class"]), set(LABELS))
        self.assertEqual(len(self.good_report["confusion_matrix"]), 4)
        self.assertEqual(len(self.good_report["predictions"]), 12)

    def test_policy_handles_ties_and_no_qualifying_threshold(self):
        policy = select_routing_policy(["a", "b"], ["a", "a"], [0.6, 0.6], min_accepted=1)
        self.assertTrue(policy["all_manual_review"])
        policy = select_routing_policy(["a", "b"], ["a", "b"], [0.3, 0.4], min_accepted=1)
        self.assertEqual(policy["minimum_score"], MINIMUM_ROUTING_SCORE)
        self.assertEqual(policy["accepted_count"], 1)

    def test_policy_sends_all_to_review_if_scores_are_below_floor(self):
        policy = select_routing_policy(["a"] * 6, ["a"] * 6, [0.39] * 6)
        self.assertTrue(policy["all_manual_review"])
        self.assertEqual(policy["accepted_count"], 0)
        self.assertIsNone(policy["minimum_score"])

    def test_old_policy_cannot_bypass_floor_and_boundary_is_inclusive(self):
        for score, expected in ((0.3999, "manual_triage"), (0.40, "suggest_route_for_staff_review")):
            insight = {"category": "network", "score": score, "modelVersion": "fixture"}
            result = decide(insight, 0.283)
            self.assertEqual(result["simulatedAction"], expected)
            self.assertEqual(result["effectiveMinimumScore"], 0.40)
            self.assertTrue(result["staffConfirmationRequired"])

    def test_vague_inputs_go_to_manual_triage(self):
        model = joblib.load(self.good_dir / "complaint_classifier.joblib")
        for message in ("It is not working.", "Help please"):
            result = classify(model, "fixture-good", {"message": message}, self.good["routing_policy"])
            self.assertEqual(result["routing"]["simulatedAction"], "manual_triage")

    def test_shell_and_python_sources_use_lf_and_git_enforces_it(self):
        paths = list((ROOT / "scripts").glob("*.sh"))
        self.assertTrue(paths)
        for folder in ("src", "scripts", "tests"):
            paths.extend((ROOT / folder).rglob("*.py"))
        for path in paths:
            self.assertNotIn(b"\r", path.read_bytes(), str(path))
        attributes = (ROOT / ".gitattributes").read_text(encoding="utf-8")
        self.assertIn("*.sh text eol=lf", attributes)
        self.assertIn("*.py text eol=lf", attributes)

    def test_pipeline_channels_gate_and_approval(self):
        argv = [sys.executable, str(ROOT / "scripts/pipeline-definition.py"), "example-bucket", "s3://example-bucket/training-data/digest", "train-image", "serve-image", "role", "group", "version", "ml.m5.large", "ml.m5.large", "ml.m5.large"]
        definition = json.loads(subprocess.check_output(argv, text=True))
        training, evaluation, gate = definition["Steps"]
        channels = training["Arguments"]["InputDataConfig"]
        self.assertEqual([c["ChannelName"] for c in channels], ["train", "validation"])
        self.assertNotIn("test.csv", json.dumps(training))
        self.assertIn("/test.csv", json.dumps(evaluation))
        self.assertNotIn("/train.csv", json.dumps(evaluation))
        condition = gate["Arguments"]["Conditions"][0]
        self.assertEqual(condition["LeftValue"]["Std:JsonGet"]["Path"], METRIC_PATH)
        self.assertEqual(definition["Parameters"][0]["DefaultValue"], MINIMUM_MACRO_RECALL)
        self.assertEqual(gate["Arguments"]["IfSteps"][0]["Arguments"]["ModelApprovalStatus"], "PendingManualApproval")
        self.assertEqual([s["Type"] for s in gate["Arguments"]["ElseSteps"]], ["Fail"])

    def test_inference_requires_human_confirmation(self):
        model = joblib.load(self.good_dir / "complaint_classifier.joblib")
        insight = classify(model, "fixture-good", {"message": "password authentication permission"}, self.good["routing_policy"])
        self.assertIn(insight["category"], LABELS)
        self.assertTrue(insight["routing"]["staffConfirmationRequired"])
        for bad in ({}, {"message": " "}, [], {"message": "x" * 4001}):
            with self.assertRaises(ValueError):
                classify(model, "fixture-good", bad)

    def test_http_health_inference_and_input_rejection(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), InferenceHandler)
        server.model = joblib.load(self.good_dir / "complaint_classifier.joblib")
        server.model_version = "fixture-good"
        server.routing_policy = self.good["routing_policy"]
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        base = f"http://127.0.0.1:{server.server_port}"
        try:
            with urlopen(base + "/ping", timeout=5) as response:
                self.assertEqual(json.load(response), {"status": "ok"})
            request = Request(base + "/invocations", json.dumps({"message": "wifi dns connection"}).encode(), {"Content-Type": "application/json"})
            with urlopen(request, timeout=5) as response:
                self.assertEqual(json.load(response)["modelVersion"], "fixture-good")
            request = Request(base + "/invocations", b'{}', {"Content-Type": "application/json"})
            with self.assertRaises(HTTPError) as error:
                urlopen(request, timeout=5)
            self.assertEqual(error.exception.code, 400)
        finally:
            server.shutdown()
            server.server_close()
            worker.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
