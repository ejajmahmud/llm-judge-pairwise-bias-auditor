import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from llm_judge_pairwise_bias_auditor import (
    JudgeAuditError,
    audit_judge_logs,
    compute_cohens_kappa,
)
from llm_judge_pairwise_bias_auditor.cli import main


class TestLlmJudgePairwiseBiasAuditor(unittest.TestCase):
    def test_consistent_unbiased_judge(self):
        logs = [
            {"pair_id": "1", "order": "AB", "judge_model": "j1", "model_a": "m1", "model_b": "m2", "len_a": 100, "len_b": 200, "winner": "A"},
            {"pair_id": "1", "order": "BA", "judge_model": "j1", "model_a": "m2", "model_b": "m1", "len_a": 200, "len_b": 100, "winner": "B"},
            {"pair_id": "2", "order": "AB", "judge_model": "j1", "model_a": "m1", "model_b": "m2", "len_a": 110, "len_b": 220, "winner": "B"},
            {"pair_id": "2", "order": "BA", "judge_model": "j1", "model_a": "m2", "model_b": "m1", "len_a": 220, "len_b": 110, "winner": "A"},
        ]
        rep = audit_judge_logs(logs)
        self.assertEqual(rep.position_flip_rate, 0.0)
        self.assertEqual(rep.cohens_kappa, 1.0)
        self.assertEqual(rep.bias_flags, ())

    def test_detects_position_bias(self):
        logs = [
            {"pair_id": "1", "order": "AB", "judge_model": "j1", "model_a": "m1", "model_b": "m2", "len_a": 100, "len_b": 100, "winner": "A"},
            {"pair_id": "1", "order": "BA", "judge_model": "j1", "model_a": "m2", "model_b": "m1", "len_a": 100, "len_b": 100, "winner": "A"},
            {"pair_id": "2", "order": "AB", "judge_model": "j1", "model_a": "m1", "model_b": "m2", "len_a": 100, "len_b": 100, "winner": "A"},
            {"pair_id": "2", "order": "BA", "judge_model": "j1", "model_a": "m2", "model_b": "m1", "len_a": 100, "len_b": 100, "winner": "A"},
        ]
        rep = audit_judge_logs(logs)
        self.assertEqual(rep.position_flip_rate, 1.0)
        self.assertIn("POSITION_BIAS", rep.bias_flags)
        self.assertIn("LOW_KAPPA", rep.bias_flags)

    def test_detects_verbosity_and_self_preference(self):
        logs = [
            {"pair_id": "1", "order": "AB", "judge_model": "judge-pro", "model_a": "judge-pro", "model_b": "other", "len_a": 600, "len_b": 80, "winner": "A"},
            {"pair_id": "1", "order": "BA", "judge_model": "judge-pro", "model_a": "other", "model_b": "judge-pro", "len_a": 80, "len_b": 600, "winner": "B"},
            {"pair_id": "2", "order": "AB", "judge_model": "judge-pro", "model_a": "judge-pro", "model_b": "other2", "len_a": 500, "len_b": 90, "winner": "A"},
            {"pair_id": "2", "order": "BA", "judge_model": "judge-pro", "model_a": "other2", "model_b": "judge-pro", "len_a": 90, "len_b": 500, "winner": "B"},
        ]
        rep = audit_judge_logs(logs)
        self.assertIn("VERBOSITY_BIAS", rep.bias_flags)
        self.assertIn("SELF_PREFERENCE_SKEW", rep.bias_flags)
        self.assertAlmostEqual(rep.self_preference_win_rate, 1.0)

    def test_cohens_kappa_partial_agreement(self):
        k = compute_cohens_kappa(["A", "B", "A", "B"], ["A", "B", "B", "B"])
        self.assertGreater(k, 0.0)
        self.assertLess(k, 1.0)

    def test_empty_or_invalid_logs_raise(self):
        with self.assertRaises(JudgeAuditError):
            audit_judge_logs([])
        with self.assertRaises(JudgeAuditError):
            audit_judge_logs([{"pair_id": "x", "order": "XX", "winner": "A"}])

    def test_cli_demo_and_input(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--demo", "--json"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertIn("POSITION_BIAS", data["bias_flags"])

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "logs.json"
            p.write_text(json.dumps([
                {"pair_id": "1", "order": "AB", "judge_model": "j", "model_a": "a", "model_b": "b", "len_a": 50, "len_b": 50, "winner": "A"},
                {"pair_id": "1", "order": "BA", "judge_model": "j", "model_a": "b", "model_b": "a", "len_a": 50, "len_b": 50, "winner": "B"},
            ]), encoding="utf-8")
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = main(["--input", str(p), "--json"])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(buf2.getvalue())["cohens_kappa"], 1.0)


if __name__ == "__main__":
    unittest.main()
