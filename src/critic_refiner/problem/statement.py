"""The design problem the agents work on.

``hidden_scenarios`` are never shown to the refiner, the critics or the red
team. Only the blind judge sees them, so a design can't be tuned to the test.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Requirement:
    id: str
    category: str
    text: str


@dataclass(frozen=True)
class HiddenScenario:
    id: str
    text: str
    requirement_ids: tuple[str, ...]


@dataclass(frozen=True)
class ProblemStatement:
    key: str
    title: str
    context: str
    requirements: tuple[Requirement, ...]
    deliverable_sections: tuple[str, ...]
    hidden_scenarios: tuple[HiddenScenario, ...]

    def __post_init__(self) -> None:
        ids = [r.id for r in self.requirements]
        if len(ids) != len(set(ids)):
            raise ValueError("requirement ids must be unique")
        for scenario in self.hidden_scenarios:
            missing = set(scenario.requirement_ids) - set(ids)
            if missing:
                raise ValueError(f"{scenario.id} references unknown requirements {missing}")

    @property
    def requirement_ids(self) -> tuple[str, ...]:
        return tuple(r.id for r in self.requirements)

    def requirement(self, req_id: str) -> Requirement:
        for req in self.requirements:
            if req.id == req_id:
                return req
        raise KeyError(req_id)

    def render(self, *, include_hidden: bool = False) -> str:
        lines = [f"# {self.title}", "", self.context.strip(), ""]
        categories: dict[str, list[Requirement]] = {}
        for req in self.requirements:
            categories.setdefault(req.category, []).append(req)
        for category, reqs in categories.items():
            lines.append(f"## {category}")
            lines.extend(f"- **{r.id}**: {r.text}" for r in reqs)
            lines.append("")
        lines.append("## Required deliverable sections (use these exact headings, in order)")
        lines.extend(f"{i}. {s}" for i, s in enumerate(self.deliverable_sections, 1))
        if include_hidden:
            lines.extend(["", "## Hidden evaluation scenarios (judge only)"])
            lines.extend(
                f"- **{s.id}** [{', '.join(s.requirement_ids)}]: {s.text}" for s in self.hidden_scenarios
            )
        return "\n".join(lines).rstrip() + "\n"


ATLAS_PAY = ProblemStatement(
    key="atlas-pay",
    title="Atlas Pay: a global, multi-region real-time payments ledger",
    context="""
Atlas Pay is a card-acquiring and payments platform for 40,000 merchants across
the US, the EU and India. You are the lead architect. Produce a complete system
design that the platform team can build. Every requirement below is mandatory;
several pull against each other (strict consistency vs. latency, residency vs.
global failover, five-nines vs. a fixed cost ceiling). Say explicitly which
trade-offs you make and why. Quantify capacity, latency and cost; name
concrete technologies and justify them; describe failure behaviour, not only
the happy path.
""",
    requirements=(
        Requirement("FR-1", "Functional requirements",
                    "Double-entry, append-only ledger: every money movement is a balanced set of postings "
                    "(debits equal credits per currency). Postings are immutable; corrections are compensating entries."),
        Requirement("FR-2", "Functional requirements",
                    "Authorize / capture / void / refund APIs are idempotent: a client retrying with the same "
                    "Idempotency-Key within 72 h observes exactly one effect and the original response, even when "
                    "the first attempt timed out mid-flight or the retry lands in another region."),
        Requirement("FR-3", "Functional requirements",
                    "Multi-currency across 40 currencies. FX quotes are locked for 30 s at authorization and captures "
                    "inside the lock use the locked rate. The FX provider can be unavailable."),
        Requirement("FR-4", "Functional requirements",
                    "Inline fraud scoring on every authorization within 40 ms p99. When the fraud model or its feature "
                    "store degrades, the system follows a documented risk policy and never fails open silently."),
        Requirement("FR-5", "Functional requirements",
                    "Partial captures, multi-step refunds and chargebacks that span days are modelled as a long-running "
                    "saga with an explicit per-payment state machine and compensation steps."),
        Requirement("FR-6", "Functional requirements",
                    "Merchant webhooks: at-least-once delivery, per-payment ordering, signed payloads, exponential "
                    "back-off, and isolation so one slow or failing merchant endpoint cannot delay others."),
        Requirement("FR-7", "Functional requirements",
                    "Daily settlement and reconciliation against acquiring banks whose files arrive up to 36 h late, "
                    "duplicated, or with corrected amounts. Mismatches open cases for an operations team."),
        Requirement("FR-8", "Functional requirements",
                    "Point-in-time audit: the balance of any account as of any past timestamp is answerable in under "
                    "2 s, for regulators."),
        Requirement("NFR-1", "Non-functional requirements",
                    "Throughput: 50,000 authorizations/s steady state and 250,000/s during 15-minute flash-sale peaks "
                    "announced 10 minutes ahead."),
        Requirement("NFR-2", "Non-functional requirements",
                    "Latency: p99 authorization under 300 ms end to end, including fraud scoring and the acquirer call "
                    "(the acquirer alone is 180 ms p99)."),
        Requirement("NFR-3", "Non-functional requirements",
                    "Durability and recovery: RPO = 0 for ledger postings; RTO under 60 s for authorization after the "
                    "total loss of one region."),
        Requirement("NFR-4", "Non-functional requirements",
                    "Availability: 99.999% monthly for authorization; 99.9% for reporting and analytics."),
        Requirement("NFR-5", "Non-functional requirements",
                    "Data residency: EU cardholder PII never leaves the EU; Indian payment data is stored and processed "
                    "only in India (RBI); the US is the default region; cross-region aggregates use anonymized data only."),
        Requirement("NFR-6", "Non-functional requirements",
                    "PCI-DSS: minimise cardholder-data scope; raw PANs exist only inside a tokenization vault; keys "
                    "rotate without downtime."),
        Requirement("NFR-7", "Non-functional requirements",
                    "Cost: infrastructure stays under USD 0.0008 per authorization at steady state."),
        Requirement("NFR-8", "Non-functional requirements",
                    "Change safety: zero-downtime schema migrations and at least two public API versions supported at once."),
        Requirement("C-1", "Constraints",
                    "One legacy acquiring bank offers only a SOAP batch API with two settlement windows a day and no "
                    "idempotency support."),
        Requirement("C-2", "Constraints",
                    "The platform team is 12 engineers. The design must be buildable in 9 months with a staged rollout."),
        Requirement("C-3", "Constraints",
                    "Clock skew between regions can reach 500 ms, so wall-clock ordering across regions cannot be trusted."),
        Requirement("C-4", "Constraints",
                    "One marketplace merchant can generate 30% of all traffic (a hot partition) and runs flash sales."),
    ),
    deliverable_sections=(
        "Executive summary and key trade-offs",
        "Architecture overview",
        "Data model and ledger",
        "Payment flow and state machine",
        "Consistency, idempotency and ordering",
        "Multi-region topology and disaster recovery",
        "Scalability and hot-partition strategy",
        "Security, PCI and data residency",
        "Fraud and latency budget",
        "Webhooks, settlement and reconciliation",
        "Operations: observability, migrations and runbooks",
        "Cost model and delivery plan",
        "Requirement traceability matrix",
        "Risks and open questions",
    ),
    hidden_scenarios=(
        HiddenScenario("HS-1", "A network partition isolates eu-west from us-east for 7 minutes while an EU merchant "
                       "captures payments that were authorized in us-east.", ("NFR-3", "NFR-5", "FR-1", "C-3")),
        HiddenScenario("HS-2", "The acquirer answers after the client's 300 ms timeout; the client retries with the "
                       "same Idempotency-Key and the retry is routed to a different region.", ("FR-2", "NFR-2", "C-3")),
        HiddenScenario("HS-3", "The FX provider is down for 20 minutes during the hot merchant's flash sale.",
                       ("FR-3", "C-4", "NFR-1")),
        HiddenScenario("HS-4", "The fraud feature store's p99 latency rises to 120 ms for an hour.", ("FR-4", "NFR-2")),
        HiddenScenario("HS-5", "One merchant's webhook endpoint returns HTTP 500 for 6 hours, then recovers.", ("FR-6",)),
        HiddenScenario("HS-6", "The legacy SOAP acquirer sends yesterday's settlement file twice; the second copy "
                       "corrects three amounts.", ("FR-7", "C-1", "FR-1")),
        HiddenScenario("HS-7", "A regulator asks for the balances of 10,000 merchant accounts as of 23:59:59 UTC on a "
                       "date 14 months ago, including EU merchants.", ("FR-8", "NFR-5")),
        HiddenScenario("HS-8", "An engineer must add a non-null column to the postings table during peak traffic.",
                       ("NFR-8", "NFR-4")),
    ),
)

PROBLEMS: dict[str, ProblemStatement] = {ATLAS_PAY.key: ATLAS_PAY}
