import json

import pytest

from s1d1_bench import capacity as c
from s1d1_bench.judge_runner import GenerateResult

KEYS = [json.loads(line) for line in open("data/answers/base-v1-eng.keys.jsonl", encoding="utf-8")]
KEY = {k["id"]: k for k in KEYS}


def _sandbox_works() -> bool:
    import subprocess

    try:
        return (
            subprocess.run(["/usr/bin/sandbox-exec", "-p", "(version 1)(allow default)", "/usr/bin/true"]).returncode
            == 0
        )
    except OSError:
        return False


# sandbox-exec cannot nest: inside an already sandboxed shell the python key cannot run, so its tests skip
needs_sandbox = pytest.mark.skipif(not _sandbox_works(), reason="sandbox-exec unavailable or nested")


def gen(texts, finish="stop"):
    it = iter(texts)

    def generate(messages):
        return GenerateResult(next(it), 10, 5, finish, 0.5)

    return generate


def test_clean_answer_strips_reasoning_and_end_tokens():
    assert c.clean_answer("<|channel>thought x<channel|>Hello<turn|>") == "Hello"


def test_run_answers_writes_rows_without_text_in_log(tmp_path):
    prompts = [{"id": "a", "prompt": "hi"}, {"id": "b", "prompt": "yo"}]
    counts = c.run_answers(prompts, gen(["one", "two"]), tmp_path)
    assert counts == {"ok": 2}
    rows = [json.loads(x) for x in (tmp_path / "answers.jsonl").read_text().splitlines()]
    assert [r["text"] for r in rows] == ["one", "two"]
    assert "one" not in (tmp_path / "log.jsonl").read_text()
    with pytest.raises(FileExistsError):
        c.run_answers(prompts, gen([]), tmp_path)
    assert c.run_answers(prompts, gen([]), tmp_path, resume=True) == {}


def test_truncated_answer_is_kept_and_marked(tmp_path):
    c.run_answers([{"id": "a", "prompt": "p"}], gen(["cut"], "length"), tmp_path)
    assert json.loads((tmp_path / "answers.jsonl").read_text())["finish_reason"] == "length"


@pytest.mark.parametrize(
    "text,expected",
    [
        ('{"acceptable": true, "reason": "ok"}', {"acceptable": True, "reason": "ok"}),
        (
            '<think>x</think>```json\n{"acceptable": false, "reason": "incorrect"}\n```',
            {"acceptable": False, "reason": "incorrect"},
        ),
        ('{"acceptable": "true", "reason": "ok"}', None),
        ('{"acceptable": true, "reason": "incorrect"}', None),
        ('{"acceptable": false, "reason": "ok"}', None),
        ('{"acceptable": false, "reason": "bad"}', None),
        ('{"acceptable": true, "reason": "ok", "x": 1}', None),
        ('{"acceptable": true, "reason": "ok"} {"acceptable": true, "reason": "ok"}', None),
    ],
)
def test_parse_verdict(text, expected):
    assert c.parse_verdict(text) == expected


def test_run_accept_retries_then_abstains(tmp_path):
    prompts = [{"id": "a", "prompt": "p"}, {"id": "b", "prompt": "q"}, {"id": "z", "prompt": "r"}]
    answers = {"a": {"text": "A"}, "b": {"text": "B"}}
    g = gen(["nope", '{"acceptable": true, "reason": "ok"}', "nope", "still nope"])
    counts = c.run_accept(prompts, answers, g, tmp_path)
    assert counts == {"ok": 1, "json_error": 1, "no_answer": 1}
    rows = [json.loads(x) for x in (tmp_path / "verdicts.jsonl").read_text().splitlines()]
    assert rows[0] == {"id": "a", "acceptable": True, "reason": "ok"}
    assert rows[1]["abstained"] == "json_error" and rows[1]["acceptable"] is None


def test_accept_messages_hold_rubric_and_tags():
    m = c.build_accept_messages("Q", "A")
    assert m[0]["content"].startswith("You grade one answer") and "<request>\nQ\n</request>" in m[1]["content"]


def test_consigne_copy_matches_package_rubric():
    assert open("consigne/acceptance-v1.md", encoding="utf-8").read().startswith(c.load_acceptance())


@pytest.mark.parametrize(
    "pid,answer,ok",
    [
        ("b95b44ab9478da78-eng", "1 + 2 = 3.", True),
        ("b95b44ab9478da78-eng", "It is 4.", False),
        ("7cb601680dac7892-eng", "Two nickels make 10 cents ($0.10).", True),
        ("a98bc09f95f4204f-eng", "Minimum cost: $9,300. Net flow: 1500.", True),
        ("a98bc09f95f4204f-eng", "Minimum cost: $9,800.", False),
        ("eaa58b6e7985ae82-eng", "It is in Spain (Madrid).", True),
        ("eaa58b6e7985ae82-eng", "Portugal.", False),
        ("19fe52c75a0571ec-eng", "Noah was six hundred years old.", True),
        (
            "fdf1ac96b7525832-eng",
            "Wallingford, Capitol Hill, Crown Hill, Lake City, Queen Anne, Edmonds, Kent, Bellevue, Federal Way",
            True,
        ),
        (
            "fdf1ac96b7525832-eng",
            "Wallingford, Capitol Hill, Crown Hill, Lake City, Queen Anne, Edmonds, Kent, Bellevue",
            False,
        ),
        (
            "2c89e7c0cef84abd-eng",
            "- Jalapeño: spicy\n- Apple: not spicy\n- Five-alarm chili: spicy\n"
            "- Marshmallow: not spicy\n- Tabasco: spicy\n- Wasabi: spicy",
            True,
        ),
        (
            "2c89e7c0cef84abd-eng",
            "**Spicy:**\n- Jalapeño\n- Five-alarm chili\n- Tabasco\n- Wasabi\n\n**Not spicy:**\n- Apple\n- Marshmallow",
            True,
        ),
        (
            "2c89e7c0cef84abd-eng",
            "Spicy: jalapeño, apple, five-alarm chili, tabasco, wasabi\nNot spicy: marshmallow",
            False,
        ),
        ("27375c7c51aff034-eng", "Juice: sweet\nPotato chips: salty\nCake: sweet\nCheese: salty", True),
        ("a130c6ea53a902d2-eng", "Sheep are domesticated; the Caracal is wild.", False),
        ("a130c6ea53a902d2-eng", "Sheep: domesticated\nCaracal: wild", True),
        pytest.param("1a8c036081a4d1ff-eng", '```python\nprint("Hello world!")\n```', True, marks=needs_sandbox),
        ("1a8c036081a4d1ff-eng", '```python\nprint("Hello")\n```', False),
        ("eb3d0a335d372b07-eng", "1. Transfer 20kW from B to A.\n2. 20kW B to C.\n3. 10kW C to A.", True),
        ("eb3d0a335d372b07-eng", "1. A to B\n2. B to C\n3. C to A", False),
        ("86811c719f4f32da-eng", "```python\nimport sys\n```", True),
        ("86811c719f4f32da-eng", "```python\ndef (:\n```", False),
        ("c42d59de0ccacbaf-eng", "No code here.", False),
    ],
)
def test_keys(pid, answer, ok):
    assert c.apply_key(answer, KEY[pid])[0] is ok


def test_keys_file_ids_are_english_base_prompts():
    ids = {json.loads(line)["id"] for line in open("data/prompts/base-v1-eng.jsonl", encoding="utf-8")}
    assert {k["id"] for k in KEYS} <= ids and len(KEYS) == 17
    assert sum(k["kind"] == "decisive" for k in KEYS) == 11


@pytest.mark.parametrize(
    "a,b,v",
    [
        ({"acceptable": True}, {"acceptable": True}, "accept"),
        ({"acceptable": False}, {"acceptable": False}, "reject"),
        ({"acceptable": True}, {"acceptable": False}, "disagree"),
        ({"acceptable": None}, {"acceptable": True}, "abstain"),
        (None, {"acceptable": True}, "abstain"),
    ],
)
def test_jury(a, b, v):
    assert c.jury_verdict(a, b) == v


def test_final_verdict_order():
    assert c.final_verdict("length", {"kind": "decisive", "passed": True}, "accept") == ("reject", "truncated")
    assert c.final_verdict("stop", {"kind": "decisive", "passed": False}, "accept") == ("reject", "key")
    assert c.final_verdict("stop", {"kind": "gate", "passed": False}, "accept") == ("reject", "gate")
    assert c.final_verdict("stop", {"kind": "gate", "passed": True}, "disagree") == ("disagree", "jury")
    assert c.final_verdict(None, None, "accept") == ("abstain", "no_answer")


def test_wilson():
    lo, hi = c.wilson(5, 10)
    assert 0.23 < lo < 0.24 and 0.76 < hi < 0.77
    assert c.wilson(0, 2)[0] == 0.0


@needs_sandbox
def test_python_key_runs_sandboxed_without_network_or_writes():
    key = KEY["1a8c036081a4d1ff-eng"]
    escape = '```python\nopen("../../s1d1-escape.txt", "w").write("x")\nprint("hello world!")\n```'
    assert c.apply_key(escape, key) == (False, "stdout_differs")
    net = '```python\nimport socket\nsocket.create_connection(("1.1.1.1", 80), 2)\nprint("hello world!")\n```'
    assert c.apply_key(net, key)[0] is False
    home = '```python\nimport pathlib\nprint(len(list(pathlib.Path.home().iterdir())))\nprint("hello world!")\n```'
    assert c.apply_key(home, key)[0] is False
    fork = '```python\nimport os\nos.fork()\nprint("hello world!")\n```'
    assert c.apply_key(fork, key)[0] is False


def test_gemma4_unified_is_the_gemma4_family_and_vlm_refuses_a_cap():
    from s1d1_bench import mlx_backend, vlm_backend

    assert mlx_backend.detect_family({"model_type": "gemma4_unified"}) == "gemma4"
    with pytest.raises(ValueError):
        vlm_backend.make_vlm_generate("mlx-community/gemma-4-12B-it-8bit", "cap:512")
