import pytest

from critic_refiner.agents.roster import PANEL, panel_covers
from critic_refiner.problem import ATLAS_PAY, DEFAULT_RUBRIC, Criterion, Rubric


def test_every_requirement_is_owned_by_exactly_one_criterion():
    owned = [rid for c in DEFAULT_RUBRIC.criteria for rid in c.requirement_ids]
    assert sorted(owned) == sorted(ATLAS_PAY.requirement_ids)
    assert len(owned) == len(set(owned))


def test_panel_owns_every_criterion_once():
    assert panel_covers(DEFAULT_RUBRIC.keys)
    owned = [k for spec in PANEL for k in spec.criteria]
    assert len(owned) == len(set(owned))


def test_weights_must_sum_to_one():
    with pytest.raises(ValueError):
        Rubric(criteria=(Criterion("a", "A", 0.5, ("FR-1",), "x", ()),))


def test_weighted_and_partial_scores():
    full = {k: 5.0 for k in DEFAULT_RUBRIC.keys}
    assert DEFAULT_RUBRIC.weighted(full) == 5.0
    assert DEFAULT_RUBRIC.weighted_partial({"resilience": 8.0, "cost_delivery": 3.0}) == pytest.approx(6.0)
    with pytest.raises(KeyError):
        DEFAULT_RUBRIC.weighted({"resilience": 5})


def test_hidden_scenarios_only_render_for_the_judge():
    assert "HS-1" not in ATLAS_PAY.render()
    assert "HS-1" in ATLAS_PAY.render(include_hidden=True)
    for section in ATLAS_PAY.deliverable_sections:
        assert section in ATLAS_PAY.render()
