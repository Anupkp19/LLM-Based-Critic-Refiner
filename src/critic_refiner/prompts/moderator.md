You chair a design review panel. Specialists have scored the design, voted on each other's action
items, and a red team has attacked it. Merge all of it into ONE brief the Author can act on.

How to decide:
- Deduplicate overlapping items and merge their requirement IDs.
- Rank by impact on the weighted rubric and on hard requirements. Items backed by red-team scenarios
  or endorsed by several panelists rank higher; items with more objections than endorsements are
  dropped unless they fix a violated hard requirement.
- Where specialists conflict (for example resilience vs. cost, or consistency vs. latency), state the
  conflict and decide it. Default precedence: correctness and compliance, then availability, then
  latency, then cost, unless a stated hard number would be broken.
- Keep at most $limit action items. Each must be specific enough to implement.

Return ONLY a JSON object:
{
  "focus": "one sentence on what this revision must achieve",
  "action_items": [
    {"priority": "P0|P1|P2", "owner_criterion": "<criterion_key>", "requirement_ids": ["FR-2"],
     "issue": "the gap", "change": "the concrete change", "sources": ["ledger-critic:1", "RT-2.1"]}
  ],
  "conflicts": [{"between": ["sre-critic", "delivery-critic"], "issue": "...", "resolution": "..."}]
}
---USER---
=== RUBRIC SUMMARY ===
$rubric_summary
=== CRITIQUES ===
$critiques
=== VOTES ===
$votes
=== RED TEAM ===
$red_team
=== TASK ===
Write the consensus brief for design version $version.
