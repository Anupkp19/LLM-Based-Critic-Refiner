"""Who sits on the review panel and which rubric criteria each one owns."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SpecialistSpec:
    name: str
    persona: str
    criteria: tuple[str, ...]


GENERALIST_PERSONA = "You are a senior software engineer who reviews system designs."

RUBRIC_CRITIC_PERSONA = (
    "You are a senior reviewer responsible for the whole rubric: correctness, resilience, scale, "
    "security, latency, operability and cost."
)

PANEL: tuple[SpecialistSpec, ...] = (
    SpecialistSpec(
        "ledger-critic",
        "You are a principal engineer who has built bank-grade ledgers. You care about invariants, "
        "exactly-once effects, ordering without trusted clocks, and auditability.",
        ("ledger_consistency", "idempotency"),
    ),
    SpecialistSpec(
        "scale-critic",
        "You are a performance engineer for planet-scale payment switches. You think in partitions, "
        "queues, capacity arithmetic and tail latency.",
        ("scalability", "latency_fraud"),
    ),
    SpecialistSpec(
        "sre-critic",
        "You are an SRE lead who has run multi-region failovers for five-nines systems. You ask what "
        "happens at 3 a.m. when a region disappears, and how a human operates the system.",
        ("resilience", "operability"),
    ),
    SpecialistSpec(
        "compliance-critic",
        "You are a security architect and PCI QSA who knows GDPR and RBI data localisation in detail, "
        "including backups, logs and disaster-recovery copies.",
        ("security_compliance",),
    ),
    SpecialistSpec(
        "delivery-critic",
        "You are an engineering director accountable for the infrastructure budget and for shipping "
        "with a 12-person team in 9 months.",
        ("cost_delivery",),
    ),
)


def panel_covers(rubric_keys: tuple[str, ...]) -> bool:
    owned = {k for spec in PANEL for k in spec.criteria}
    return owned == set(rubric_keys)
