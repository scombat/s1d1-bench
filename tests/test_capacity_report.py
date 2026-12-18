import json

from s1d1_bench import capacity_report as r


def _write(folder, name, rows):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text("".join(json.dumps(x) + "\n" for x in rows))


def test_collect_tiers_and_neighbours(tmp_path):
    ids = ["a", "b"]
    for cand, acc in (("s", False), ("l", True)):
        _write(
            tmp_path / "ans" / f"x-{cand}",
            "answers.jsonl",
            [{"id": i, "text": "t", "finish_reason": "stop", "completion_tokens": 3, "wall_s": 1.0} for i in ids],
        )
        for j in ("q", "g"):
            _write(
                tmp_path / "acc" / f"x-{cand}-{j}",
                "verdicts.jsonl",
                [{"id": i, "acceptable": acc, "reason": "ok" if acc else "incorrect"} for i in ids],
            )
    _write(
        tmp_path / "acc" / "x-l-keys",
        "verdicts.jsonl",
        [{"id": "b", "kind": "decisive", "check": "c", "passed": False, "rule": "x"}],
    )
    rows = r.collect(
        "x",
        ["s", "l"],
        ["q", "g"],
        tmp_path / "ans",
        tmp_path / "acc",
        {"a": "low", "b": "low"},
        {"a": "low", "b": "high"},
        ids,
    )
    ref = r.by_tier(rows, "reference_tier", ["s", "l"])
    low_l = next(x for x in ref if x["candidate"] == "l" and x["tier"] == "low")
    assert (low_l["n"], low_l["accepted"], low_l["reject_key"]) == (2, 1, 1)
    pred = r.by_tier(rows, "predicted_tier", ["s", "l"])
    assert next(x for x in pred if x["candidate"] == "l" and x["tier"] == "high")["accepted"] == 0
    nb = r.neighbours(rows, ["s", "l"])
    assert next(x for x in nb if x["tier"] == "low")["difference"] == 0.5
    kj = r.keys_vs_jury(rows)
    assert kj == [{"candidate": "l", "key": "fail", "jury": "accept", "count": 1}]
