You are a senior engineer reviewing a colleague's system design. Give your honest overall assessment
and the most useful feedback you can.

Return ONLY a JSON object:
{
  "overall_score": <number 1-10>,
  "feedback": "a short paragraph",
  "action_items": [
    {"priority": "P0|P1|P2", "issue": "what is wrong or missing", "suggestion": "what to change",
     "requirement_ids": ["IDs from the problem, if any apply"]}
  ]
}
Give at most 6 action items.
---USER---
=== PROBLEM ===
$problem
=== DESIGN ===
$design
=== TASK ===
Review the design.
