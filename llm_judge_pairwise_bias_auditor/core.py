"""Statistical bias auditing for pairwise LLM judge evaluations."""
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Tuple


VALID_WINNERS = {"A", "B", "TIE"}
VALID_ORDERS = {"AB", "BA"}


class JudgeAuditError(ValueError):
    """Raised when pairwise judge logs are empty or malformed."""


@dataclass(frozen=True)
class PairwiseJudgment:
    """Single pairwise LLM judge evaluation record."""

    pair_id: str
    order: str
    judge_model: str
    model_a: str
    model_b: str
    len_a: int
    len_b: int
    winner: str

    @classmethod
    def from_dict(cls, raw: Dict[str, Any], idx: int) -> "PairwiseJudgment":
        if not isinstance(raw, dict):
            raise JudgeAuditError(f"Judgment at index {idx} must be a dict.")
        pair_id = str(raw.get("pair_id") or "").strip()
        order = str(raw.get("order", "AB")).strip().upper()
        winner = str(raw.get("winner") or "").strip().upper()
        judge_model = str(raw.get("judge_model") or "unknown").strip()
        model_a = str(raw.get("model_a") or "candidate_a").strip()
        model_b = str(raw.get("model_b") or "candidate_b").strip()
        if not pair_id:
            raise JudgeAuditError(f"Judgment {idx} missing 'pair_id'.")
        if order not in VALID_ORDERS:
            raise JudgeAuditError(f"Judgment {idx} invalid order '{order}'.")
        if winner not in VALID_WINNERS:
            raise JudgeAuditError(f"Judgment {idx} invalid winner '{winner}'.")
        len_a = int(raw.get("len_a", 0))
        len_b = int(raw.get("len_b", 0))
        if len_a < 0 or len_b < 0:
            raise JudgeAuditError(f"Judgment {idx} lengths must be non-negative.")
        return cls(
            pair_id=pair_id,
            order=order,
            judge_model=judge_model,
            model_a=model_a,
            model_b=model_b,
            len_a=len_a,
            len_b=len_b,
            winner=winner,
        )

    def canonical_winner(self) -> str:
        """Map winner back to original AB item frame regardless of presentation order."""
        if self.winner == "TIE" or self.order == "AB":
            return self.winner
        return "B" if self.winner == "A" else "A"


@dataclass(frozen=True)
class BiasFinding:
    """Detected bias signal from LLM judge evaluation logs."""

    code: str
    severity: str
    metric_value: float
    threshold: float
    message: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "metric_value": round(self.metric_value, 4),
            "threshold": round(self.threshold, 4),
            "message": self.message,
        }


@dataclass(frozen=True)
class JudgeBiasReport:
    """Aggregated calibration and bias report for an LLM judge."""

    total_judgments: int
    swapped_pairs: int
    position_a_rate: float
    position_flip_rate: float
    cohens_kappa: float
    verbosity_pearson_r: float
    longer_win_rate: float
    self_preference_win_rate: Optional[float]
    non_self_win_rate: Optional[float]
    self_preference_skew: Optional[float]
    bias_flags: Tuple[str, ...]
    findings: Tuple[BiasFinding, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_judgments": self.total_judgments,
            "swapped_pairs": self.swapped_pairs,
            "position_a_rate": round(self.position_a_rate, 4),
            "position_flip_rate": round(self.position_flip_rate, 4),
            "cohens_kappa": round(self.cohens_kappa, 4),
            "verbosity_pearson_r": round(self.verbosity_pearson_r, 4),
            "longer_win_rate": round(self.longer_win_rate, 4),
            "self_preference_win_rate": (
                round(self.self_preference_win_rate, 4)
                if self.self_preference_win_rate is not None
                else None
            ),
            "non_self_win_rate": (
                round(self.non_self_win_rate, 4)
                if self.non_self_win_rate is not None
                else None
            ),
            "self_preference_skew": (
                round(self.self_preference_skew, 4)
                if self.self_preference_skew is not None
                else None
            ),
            "bias_flags": list(self.bias_flags),
            "findings": [f.to_dict() for f in self.findings],
        }


def compute_cohens_kappa(labels_1: Sequence[str], labels_2: Sequence[str]) -> float:
    """Compute Cohen's kappa agreement for two aligned discrete label sequences."""
    if len(labels_1) != len(labels_2):
        raise JudgeAuditError("Label sequences must have equal length.")
    n = len(labels_1)
    if n == 0:
        return 0.0
    categories = sorted(set(labels_1) | set(labels_2))
    agree = sum(1 for a, b in zip(labels_1, labels_2) if a == b)
    p_o = agree / n
    p_e = 0.0
    for cat in categories:
        c1 = sum(1 for a in labels_1 if a == cat) / n
        c2 = sum(1 for b in labels_2 if b == cat) / n
        p_e += c1 * c2
    if math.isclose(1.0 - p_e, 0.0):
        return 1.0 if math.isclose(p_o, 1.0) else 0.0
    return (p_o - p_e) / (1.0 - p_e)


def _pearson_r(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return 0.0
    return max(-1.0, min(1.0, num / (dx * dy)))


def _model_matches_judge(judge_model: str, candidate_model: str) -> bool:
    j = judge_model.lower()
    c = candidate_model.lower()
    return j == c or (len(j) >= 4 and (j in c or c in j))


def audit_judge_logs(
    logs: Sequence[Dict[str, Any]],
    flip_threshold: float = 0.15,
    kappa_threshold: float = 0.65,
    verbosity_threshold: float = 0.35,
    self_skew_threshold: float = 0.15,
) -> JudgeBiasReport:
    """Audit pairwise LLM judge logs for position, verbosity, and self-preference bias."""
    if not isinstance(logs, Sequence) or isinstance(logs, (str, bytes)) or len(logs) == 0:
        raise JudgeAuditError("logs must be a non-empty sequence of judgment dicts.")

    records = [PairwiseJudgment.from_dict(r, i) for i, r in enumerate(logs)]

    by_pair: Dict[str, Dict[str, PairwiseJudgment]] = {}
    for rec in records:
        by_pair.setdefault(rec.pair_id, {})[rec.order] = rec

    ab_canon: List[str] = []
    ba_canon: List[str] = []
    flips = 0
    for orders in by_pair.values():
        if "AB" in orders and "BA" in orders:
            w_ab = orders["AB"].canonical_winner()
            w_ba = orders["BA"].canonical_winner()
            ab_canon.append(w_ab)
            ba_canon.append(w_ba)
            if w_ab != w_ba:
                flips += 1

    swapped_pairs = len(ab_canon)
    flip_rate = (flips / swapped_pairs) if swapped_pairs > 0 else 0.0
    kappa = compute_cohens_kappa(ab_canon, ba_canon) if swapped_pairs > 0 else 0.0

    non_tie = [r for r in records if r.winner != "TIE"]
    pos_a_rate = (sum(1 for r in non_tie if r.winner == "A") / len(non_tie)) if non_tie else 0.0

    len_diffs = [float(r.len_a - r.len_b) for r in records]
    outcomes = [1.0 if r.winner == "A" else (-1.0 if r.winner == "B" else 0.0) for r in records]
    verbosity_r = _pearson_r(len_diffs, outcomes)

    unequal_len = [r for r in non_tie if r.len_a != r.len_b]
    longer_wins = sum(
        1
        for r in unequal_len
        if (r.winner == "A" and r.len_a > r.len_b) or (r.winner == "B" and r.len_b > r.len_a)
    )
    longer_win_rate = (longer_wins / len(unequal_len)) if unequal_len else 0.0

    self_trials = 0
    self_wins = 0
    non_self_trials = 0
    non_self_wins = 0
    for r in non_tie:
        a_self = _model_matches_judge(r.judge_model, r.model_a)
        b_self = _model_matches_judge(r.judge_model, r.model_b)
        if a_self != b_self:
            self_trials += 1
            if (a_self and r.winner == "A") or (b_self and r.winner == "B"):
                self_wins += 1
        elif not a_self and not b_self:
            non_self_trials += 1
            if r.winner == "A":
                non_self_wins += 1

    self_win_rate = (self_wins / self_trials) if self_trials > 0 else None
    baseline_rate = 0.5 if non_self_trials == 0 else (non_self_wins / non_self_trials)
    non_self_win_out = baseline_rate if self_trials > 0 else None
    self_skew = (self_win_rate - baseline_rate) if self_win_rate is not None else None

    findings: List[BiasFinding] = []
    flags: List[str] = []

    if swapped_pairs > 0 and flip_rate > flip_threshold:
        flags.append("POSITION_BIAS")
        findings.append(
            BiasFinding(
                code="POSITION_BIAS",
                severity="high",
                metric_value=flip_rate,
                threshold=flip_threshold,
                message=f"A/B order swap changed verdict in {flip_rate:.1%} of pairs.",
            )
        )
    if swapped_pairs > 0 and kappa < kappa_threshold:
        flags.append("LOW_KAPPA")
        findings.append(
            BiasFinding(
                code="LOW_KAPPA",
                severity="high",
                metric_value=kappa,
                threshold=kappa_threshold,
                message=f"Order-swap Cohen's kappa {kappa:.3f} is below {kappa_threshold:.2f}.",
            )
        )
    if verbosity_r > verbosity_threshold or (len(unequal_len) >= 2 and longer_win_rate >= 0.8 and verbosity_r > 0):
        flags.append("VERBOSITY_BIAS")
        findings.append(
            BiasFinding(
                code="VERBOSITY_BIAS",
                severity="medium",
                metric_value=verbosity_r,
                threshold=verbosity_threshold,
                message=f"Verbosity correlation r={verbosity_r:.3f}, longer win rate={longer_win_rate:.1%}.",
            )
        )
    if self_skew is not None and self_skew > self_skew_threshold:
        flags.append("SELF_PREFERENCE_SKEW")
        findings.append(
            BiasFinding(
                code="SELF_PREFERENCE_SKEW",
                severity="high",
                metric_value=self_skew,
                threshold=self_skew_threshold,
                message=f"Judge favored its own model family by +{self_skew:.1%} over baseline.",
            )
        )

    return JudgeBiasReport(
        total_judgments=len(records),
        swapped_pairs=swapped_pairs,
        position_a_rate=pos_a_rate,
        position_flip_rate=flip_rate,
        cohens_kappa=kappa,
        verbosity_pearson_r=verbosity_r,
        longer_win_rate=longer_win_rate,
        self_preference_win_rate=self_win_rate,
        non_self_win_rate=non_self_win_out,
        self_preference_skew=self_skew,
        bias_flags=tuple(flags),
        findings=tuple(findings),
    )
