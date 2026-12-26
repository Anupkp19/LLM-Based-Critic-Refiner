import json

from critic_refiner.orchestration import Blackboard, PostKind


def test_publish_query_and_subscribe(tmp_path):
    seen = []
    bb = Blackboard()
    bb.subscribe(seen.append)
    a = bb.publish(PostKind.DESIGN, author="refiner", condition="shared", round=1, content="v1")
    b = bb.publish(PostKind.CRITIQUE, author="c", condition="panel", round=1, content="x", refs=[a.id])
    bb.publish(PostKind.CRITIQUE, author="c", condition="rubric", round=1, content="y")
    assert len(bb) == 3 and seen[1] is b and b.refs == (a.id,)
    assert [p.content for p in bb.query(kind=PostKind.CRITIQUE, condition="panel")] == ["x"]
    assert len(bb.query(condition="panel")) == 2  # shared posts are visible to every condition
    path = tmp_path / "t.jsonl"
    bb.write_jsonl(path)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[0]["kind"] == "design" and rows[1]["refs"] == [a.id]
