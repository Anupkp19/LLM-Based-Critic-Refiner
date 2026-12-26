"""Weighted, anchored rubric.

Every score band is anchored, each criterion is linked to the exact
requirement IDs it covers, and hard caps apply: a single disqualifying flaw
limits the score no matter how polished the rest is.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

SCORE_SCALE: tuple[tuple[str, str], ...] = (
    ("1-2", "Missing, or hand-waved with no mechanism."),
    ("3-4", "Technologies are named but the mechanism is not explained; key requirements unaddressed."),
    ("5-6", "Concrete mechanisms for the happy path; failure modes and linked requirements partly unaddressed."),
    ("7-8", "Concrete, quantified mechanisms covering most failure modes and every linked requirement."),
    ("9", "Everything in 7-8, plus explicit quantified trade-offs and a credible answer for every failure mode."),
    ("10", "Reserved: would survive an expert design review with no material findings."),
)

GLOBAL_RULES: tuple[str, ...] = (
    "Score only what the design actually says. Do not give credit for what a competent team 'would obviously do'.",
    "Every score must cite evidence: a section heading or a short quote from the design.",
    "If any requirement linked to a criterion is not addressed, that criterion is capped at 6.",
    "Scores of 9 or 10 require explicit evidence for every linked requirement ID.",
    "Apply every hard cap that matches, even if the rest of the section is excellent.",
)


@dataclass(frozen=True)
class Criterion:
    key: str
    name: str
    weight: float
    requirement_ids: tuple[str, ...]
    looks_like_excellent: str
    hard_caps: tuple[str, ...]

    def render(self) -> str:
        caps = "\n".join(f"    - {c}" for c in self.hard_caps)
        return (
            f"- **{self.key}** — {self.name} (weight {self.weight:.2f}; covers {', '.join(self.requirement_ids)})\n"
            f"  - Excellent looks like: {self.looks_like_excellent}\n"
            f"  - Hard caps:\n{caps}"
        )


@dataclass(frozen=True)
class Rubric:
    criteria: tuple[Criterion, ...]

    def __post_init__(self) -> None:
        keys = [c.key for c in self.criteria]
        if len(keys) != len(set(keys)):
            raise ValueError("criterion keys must be unique")
        total = sum(c.weight for c in self.criteria)
        if not math.isclose(total, 1.0, abs_tol=1e-9):
            raise ValueError(f"criterion weights must sum to 1.0, got {total}")

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(c.key for c in self.criteria)

    def get(self, key: str) -> Criterion:
        for criterion in self.criteria:
            if criterion.key == key:
                return criterion
        raise KeyError(key)

    def subset(self, keys: Iterable[str]) -> tuple[Criterion, ...]:
        return tuple(self.get(k) for k in keys)

    def requirement_map(self, keys: Iterable[str] | None = None) -> dict[str, list[str]]:
        chosen = self.criteria if keys is None else self.subset(keys)
        return {c.key: list(c.requirement_ids) for c in chosen}

    def weighted(self, scores: Mapping[str, float]) -> float:
        """Weighted mean over all criteria. Every criterion must be scored."""
        missing = set(self.keys) - set(scores)
        if missing:
            raise KeyError(f"missing scores for {sorted(missing)}")
        return round(sum(c.weight * float(scores[c.key]) for c in self.criteria), 2)

    def weighted_partial(self, scores: Mapping[str, float]) -> float:
        """Weighted mean renormalised over the criteria that were scored."""
        present = [c for c in self.criteria if c.key in scores]
        if not present:
            raise ValueError("no scored criteria")
        total = sum(c.weight for c in present)
        return round(sum(c.weight * float(scores[c.key]) for c in present) / total, 2)

    def render(self, keys: Iterable[str] | None = None) -> str:
        chosen = self.criteria if keys is None else self.subset(keys)
        scale = "\n".join(f"- **{band}**: {text}" for band, text in SCORE_SCALE)
        rules = "\n".join(f"- {r}" for r in GLOBAL_RULES)
        body = "\n".join(c.render() for c in chosen)
        return f"### Score scale\n{scale}\n\n### Rules\n{rules}\n\n### Criteria\n{body}\n"


DEFAULT_RUBRIC = Rubric(
    criteria=(
        Criterion(
            "ledger_consistency", "Ledger correctness and consistency", 0.16, ("FR-1", "FR-5", "FR-8", "C-3"),
            "Balanced-posting invariant enforced at write time; immutable postings; explicit state machine for "
            "sagas; ordering that never depends on wall clocks; efficient point-in-time balances (snapshots plus replay).",
            ("No enforced double-entry invariant or mutable postings: max 3.",
             "Orders cross-region postings by wall-clock timestamp: max 5."),
        ),
        Criterion(
            "idempotency", "Idempotency and delivery semantics", 0.12, ("FR-2", "FR-6", "C-1"),
            "Durable, globally consistent idempotency records with request fingerprints and stored responses; "
            "outbox-based webhooks with per-payment ordering and per-merchant isolation; a dedupe layer in front of "
            "the non-idempotent SOAP acquirer.",
            ("Idempotency keys kept only in a cache without durable dedupe: max 4.",
             "No answer for a retry that lands in another region: max 6."),
        ),
        Criterion(
            "scalability", "Scalability and hot partitions", 0.12, ("NFR-1", "C-4", "FR-3"),
            "Capacity maths for 50k and 250k/s; partitioning scheme; a concrete hot-merchant strategy (sub-ledgers, "
            "write sharding, pre-warmed capacity); FX quote caching that survives provider outages.",
            ("No strategy for the 30% hot merchant: max 5.", "No capacity numbers: max 5."),
        ),
        Criterion(
            "resilience", "Multi-region resilience and disaster recovery", 0.15, ("NFR-3", "NFR-4"),
            "Synchronous quorum replication for ledger writes within residency boundaries; tested regional failover "
            "with RTO maths; behaviour during partitions; availability budget broken down per dependency.",
            ("Claims RPO = 0 with asynchronous cross-region ledger replication: max 4.",
             "No failover procedure or RTO estimate: max 5."),
        ),
        Criterion(
            "security_compliance", "Security, PCI and data residency", 0.15, ("NFR-5", "NFR-6"),
            "Regional cells that keep EU and Indian data in-region including backups, logs and DR; tokenization vault "
            "with HSM-backed keys and online rotation; anonymised cross-region aggregates; failover that respects residency.",
            ("PII or Indian payment data replicated, backed up or logged outside its region: max 3.",
             "Raw PANs outside a vault: max 3."),
        ),
        Criterion(
            "latency_fraud", "Latency budget and fraud path", 0.10, ("NFR-2", "FR-4"),
            "Per-hop latency budget that sums under 300 ms p99; fraud scoring with timeouts, a fallback model and a "
            "documented degrade policy; no silent fail-open.",
            ("No explicit per-hop latency budget: max 5.", "Fraud degradation fails open silently: max 4."),
        ),
        Criterion(
            "operability", "Operability, reconciliation and change safety", 0.10, ("FR-7", "NFR-8"),
            "Reconciliation engine that handles late, duplicate and corrected files; expand-contract migrations; "
            "API versioning; SLOs, alerts and runbooks for the top failure modes.",
            ("No handling of late, duplicate or corrected settlement files: max 5.",
             "Schema changes that need downtime or table rewrites under load: max 5."),
        ),
        Criterion(
            "cost_delivery", "Cost and delivery feasibility", 0.10, ("NFR-7", "C-2"),
            "Per-authorization cost model with the main cost drivers; a phased 9-month plan for 12 engineers with "
            "explicit scope cuts and rollout gates.",
            ("No per-authorization cost estimate: max 4.", "Plan clearly exceeds 12 engineers or 9 months: max 5."),
        ),
    )
)
