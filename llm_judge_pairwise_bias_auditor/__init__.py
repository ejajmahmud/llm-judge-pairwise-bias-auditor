"""Audits LLM-as-a-judge pairwise logs for position, verbosity, and self-preference bias."""
from .core import (
    BiasFinding,
    JudgeAuditError,
    JudgeBiasReport,
    PairwiseJudgment,
    audit_judge_logs,
    compute_cohens_kappa,
)

__version__ = "0.1.0"
__all__ = [
    "BiasFinding",
    "JudgeAuditError",
    "JudgeBiasReport",
    "PairwiseJudgment",
    "audit_judge_logs",
    "compute_cohens_kappa",
]
