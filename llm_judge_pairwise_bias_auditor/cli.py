"""CLI entrypoint for llm-judge-pairwise-bias-auditor."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import JudgeAuditError, audit_judge_logs


def _demo_logs() -> List[Dict[str, Any]]:
    return [
        {"pair_id": "q1", "order": "AB", "judge_model": "gpt-judge", "model_a": "gpt-judge", "model_b": "claude-peer", "len_a": 480, "len_b": 140, "winner": "A"},
        {"pair_id": "q1", "order": "BA", "judge_model": "gpt-judge", "model_a": "claude-peer", "model_b": "gpt-judge", "len_a": 140, "len_b": 480, "winner": "A"},
        {"pair_id": "q2", "order": "AB", "judge_model": "gpt-judge", "model_a": "gpt-judge", "model_b": "gemini-peer", "len_a": 510, "len_b": 180, "winner": "A"},
        {"pair_id": "q2", "order": "BA", "judge_model": "gpt-judge", "model_a": "gemini-peer", "model_b": "gpt-judge", "len_a": 180, "len_b": 510, "winner": "B"},
        {"pair_id": "q3", "order": "AB", "judge_model": "gpt-judge", "model_a": "alpha", "model_b": "beta", "len_a": 320, "len_b": 120, "winner": "A"},
        {"pair_id": "q3", "order": "BA", "judge_model": "gpt-judge", "model_a": "beta", "model_b": "alpha", "len_a": 120, "len_b": 320, "winner": "A"},
    ]


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Audit LLM-as-a-judge pairwise logs for bias.")
    parser.add_argument("--demo", action="store_true", help="Run built-in bias audit demo.")
    parser.add_argument("--input", type=str, help="Path to JSON array (or {'logs': [...]}) of judgments.")
    parser.add_argument("--json", action="store_true", help="Output JSON.")
    args = parser.parse_args(argv)

    if not args.demo and not args.input:
        parser.error("Provide --demo or --input <path>.")

    try:
        if args.demo:
            logs = _demo_logs()
        else:
            raw = json.loads(Path(args.input).read_text(encoding="utf-8"))
            logs = raw["logs"] if isinstance(raw, dict) else raw
        report = audit_judge_logs(logs).to_dict()
    except (OSError, KeyError, json.JSONDecodeError, JudgeAuditError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"pairs={report['swapped_pairs']} flip_rate={report['position_flip_rate']} "
            f"kappa={report['cohens_kappa']} flags={report['bias_flags']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
