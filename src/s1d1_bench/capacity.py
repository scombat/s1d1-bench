"""The answers bench (docs/44 of the model repository): capacity curves.

Three steps, each a folder of files, each resumable like `bench judge`:

- `bench answer`: a candidate model answers a prompts file -> `answers/<name>/` (`meta.json`, `answers.jsonl`,
  `log.jsonl`). The prompt is the only (user) message, greedy decoding, reasoning off by default, `--max-tokens 4096`.
  The answer text lives in `answers.jsonl` only; the log has statuses and counters, never text.
- `bench accept`: a judge grades every answer of an answers folder with the frozen acceptance rubric
  (`consigne/acceptance-v1.md`) -> `acceptance/<name>/` (`meta.json`, `verdicts.jsonl`, `log.jsonl`). A verdict is
  `{"acceptable": bool, "reason": code}`; an unreadable output after one retry is an abstention row,
  as in `bench judge`.
- `bench keycheck`: the deterministic keys of `data/answers/<set>.keys.jsonl` applied to an answers folder ->
  `acceptance/<name>/verdicts.jsonl` with `pass` / `fail` per keyed id. No model.

`final_verdict` combines them (docs/44 § 4.4); `bench capacity` (module `capacity_report`) reads them all.
"""

import ast
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
from pathlib import Path

from s1d1_bench.judge_runner import GenerateFn, GenerateResult
from s1d1_bench.runfile import find_json_objects, read_done, repair_log, strip_reasoning, write_atomic

ACCEPTANCE_PATH = ("rubric", "acceptance-v1.txt")
ACCEPTANCE_INSTRUCTIONS = "acceptance-v1"
REASONS = ["ok", "off_request", "incorrect", "incomplete", "fabricated", "needless_refusal", "truncated", "other"]
INSTRUCTION = "Grade the answer. Return the JSON object now."
RETRY_SUFFIX = "\nOutput only the JSON object."
RAW_MAX_CHARS = 2000
_FENCE_MARK = re.compile(r"```[A-Za-z0-9_-]*")
# end-of-turn tokens a decoded answer may keep (the stream stops on end-of-sequence, which is excluded already)
_TRAILING_SPECIALS = re.compile(r"(?:\s*(?:<turn\|>|<end_of_turn>|<eos>|<\|return\|>|<\|end\|>|<\|im_end\|>))+\s*$")


def load_acceptance() -> str:
    from importlib import resources

    return resources.files("s1d1_bench").joinpath(*ACCEPTANCE_PATH).read_bytes().decode("utf-8")


# ------------------------------------------------------------------------------------------------ the answers


def clean_answer(text: str) -> str:
    """The answer a user would read: reasoning blocks and trailing end-of-turn tokens removed."""
    return _TRAILING_SPECIALS.sub("", strip_reasoning(text)).strip()


def _check_prompts(prompts: list[dict]) -> None:
    ids = [p["id"] for p in prompts]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"duplicate prompt id(s): {', '.join(map(repr, duplicates))}")


def _prepare(out_dir: Path, names: list[str], resume: bool, ids: list[str], main: str) -> dict[str, dict]:
    paths = [out_dir / n for n in names]
    if not resume:
        existing = [p.name for p in paths if p.exists()]
        if existing:
            raise FileExistsError(f"{out_dir}: {', '.join(existing)} already exist; use a new folder, or resume")
    out_dir.mkdir(parents=True, exist_ok=True)
    done = read_done(out_dir / main) if resume else {}
    foreign = [i for i in done if i not in set(ids)]
    if foreign:
        raise ValueError(f"{out_dir / main}: id(s) not in the prompts: {', '.join(map(repr, foreign))}")
    if resume:
        repair_log(out_dir / "log.jsonl")
    if done or (out_dir / main).exists():
        write_atomic(out_dir / main, list(done.values()))
    return done


def run_answers(prompts: list[dict], generate: GenerateFn, out_dir: Path, resume: bool = False) -> dict[str, int]:
    """Answer `prompts` ({"id", "prompt"}) into `out_dir/answers.jsonl` (one row per answered id: id, text,
    finish_reason, prompt_tokens, completion_tokens, wall_s) and `out_dir/log.jsonl` (status and counters, no text).
    Statuses: `ok`, `truncated` (max tokens reached: the row is kept), `empty` (nothing left after cleaning: kept),
    `error` (backend exception: no row, `--resume` asks again)."""
    _check_prompts(prompts)
    out_dir = Path(out_dir)
    ids = [p["id"] for p in prompts]
    done = _prepare(out_dir, ["answers.jsonl", "log.jsonl"], resume, ids, "answers.jsonl")
    counts: dict[str, int] = {}
    with (
        open(out_dir / "answers.jsonl", "a", encoding="utf-8", newline="\n") as ans_f,
        open(out_dir / "log.jsonl", "a", encoding="utf-8", newline="\n") as log_f,
    ):
        for item in prompts:
            if item["id"] in done:
                continue
            started = time.perf_counter()
            try:
                res = generate([{"role": "user", "content": item["prompt"]}])
            except Exception as exc:
                wall = round(time.perf_counter() - started, 3)
                counts["error"] = counts.get("error", 0) + 1
                log_f.write(
                    json.dumps({"id": item["id"], "status": "error", "wall_s": wall, "error": type(exc).__name__})
                    + "\n"
                )
                log_f.flush()
                continue
            text = clean_answer(res.text)
            status = "truncated" if res.finish_reason == "length" else ("empty" if not text else "ok")
            counts[status] = counts.get(status, 0) + 1
            fields = {
                "finish_reason": res.finish_reason,
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "wall_s": res.wall_s,
            }
            log_f.write(json.dumps({"id": item["id"], "status": status, **fields}) + "\n")
            log_f.flush()
            row = {"id": item["id"], "text": text, **fields}
            ans_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            ans_f.flush()
            done[item["id"]] = row
    write_atomic(out_dir / "answers.jsonl", [done[i] for i in ids if i in done])
    return counts


# ------------------------------------------------------------------------------------------------ the jury


def build_accept_messages(prompt: str, answer: str, retry: bool = False) -> list[dict]:
    user = "<request>\n" + prompt + "\n</request>\n\n<answer>\n" + answer + "\n</answer>\n\n" + INSTRUCTION
    if retry:
        user += RETRY_SUFFIX
    return [{"role": "system", "content": load_acceptance()}, {"role": "user", "content": user}]


def parse_verdict(text: str) -> dict | None:
    """The verdict in a judge output, or None: exactly one JSON object with exactly `acceptable` (a JSON boolean)
    and `reason` (one of REASONS, `ok` if and only if acceptable)."""
    found = find_json_objects(_FENCE_MARK.sub(" ", strip_reasoning(text)))
    if len(found) != 1:
        return None
    obj = found[0]
    if sorted(obj) != ["acceptable", "reason"] or type(obj["acceptable"]) is not bool:
        return None
    if obj["reason"] not in REASONS or (obj["reason"] == "ok") != obj["acceptable"]:
        return None
    return {"acceptable": obj["acceptable"], "reason": obj["reason"]}


def _accept_one(prompt: str, answer: str, generate: GenerateFn) -> tuple[str, dict | None, dict]:
    totals = {"retries": 0, "wall_s": 0.0, "prompt_tokens": 0, "completion_tokens": 0}
    raw, status, verdict = "", "json_error", None
    for retry in (False, True):
        started = time.perf_counter()
        try:
            res = generate(build_accept_messages(prompt, answer, retry=retry))
        except Exception as exc:
            totals["wall_s"] = round(totals["wall_s"] + time.perf_counter() - started, 3)
            totals["retries"] = int(retry)
            return "error", None, {**totals, "raw": repr(exc)[:RAW_MAX_CHARS]}
        totals["wall_s"] += res.wall_s
        totals["prompt_tokens"] += res.prompt_tokens
        totals["completion_tokens"] += res.completion_tokens
        totals["retries"] = int(retry)
        raw = res.text
        verdict = parse_verdict(res.text)
        if verdict is not None:
            status = "ok"
            break
        if res.finish_reason == "length":
            status = "truncated"
            break
    totals["wall_s"] = round(totals["wall_s"], 3)
    # the raw output of an unreadable verdict is kept (truncated), as `bench judge` does; never for an `ok` one
    return status, verdict, totals if status == "ok" else {**totals, "raw": strip_reasoning(raw)[:RAW_MAX_CHARS]}


def run_accept(
    prompts: list[dict], answers: dict[str, dict], generate: GenerateFn, out_dir: Path, resume: bool = False
) -> dict[str, int]:
    """Grade every answered id of `prompts` into `out_dir/verdicts.jsonl` and `out_dir/log.jsonl`. An id without an
    answer row is skipped (and counted `no_answer`); `json_error`/`truncated` give an abstention row."""
    _check_prompts(prompts)
    out_dir = Path(out_dir)
    ids = [p["id"] for p in prompts]
    done = _prepare(out_dir, ["verdicts.jsonl", "log.jsonl"], resume, ids, "verdicts.jsonl")
    counts: dict[str, int] = {}
    with (
        open(out_dir / "verdicts.jsonl", "a", encoding="utf-8", newline="\n") as ver_f,
        open(out_dir / "log.jsonl", "a", encoding="utf-8", newline="\n") as log_f,
    ):
        for item in prompts:
            if item["id"] in done:
                continue
            if item["id"] not in answers:
                counts["no_answer"] = counts.get("no_answer", 0) + 1
                continue
            status, verdict, fields = _accept_one(item["prompt"], answers[item["id"]]["text"], generate)
            counts[status] = counts.get(status, 0) + 1
            log_f.write(json.dumps({"id": item["id"], "status": status, **fields}, ensure_ascii=False) + "\n")
            log_f.flush()
            if status == "ok":
                row = {"id": item["id"], **verdict}
            elif status in ("json_error", "truncated"):
                row = {"id": item["id"], "acceptable": None, "reason": None, "abstained": status}
            else:
                continue
            ver_f.write(json.dumps(row) + "\n")
            ver_f.flush()
            done[item["id"]] = row
    write_atomic(out_dir / "verdicts.jsonl", [done[i] for i in ids if i in done])
    return counts


# ------------------------------------------------------------------------------------------------ the keys


def _norm(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if not unicodedata.combining(c)).lower()


_NUMBER = re.compile(r"(?<![\w.])[-−]?\$?\d[\d,]*(?:\.\d+)?")


def numbers_in(text: str) -> list[float]:
    out = []
    for m in _NUMBER.finditer(text):
        raw = m.group(0).replace("$", "").replace(",", "").replace("−", "-")
        try:
            out.append(float(raw))
        except ValueError:
            continue
    return out


def _number_present(answer: str, key: dict) -> tuple[bool, str]:
    target = float(key["value"])
    tol = max(abs(target) * 1e-3, 1e-9)
    ok = any(abs(n - target) <= tol for n in numbers_in(answer))
    return ok, "number_found" if ok else "number_missing"


def _all_present(answer: str, key: dict) -> tuple[bool, str]:
    text = _norm(answer)
    for options in key["values"]:
        if not any(_norm(o) in text for o in options):
            return False, f"missing:{options[0]}"
    for word in key.get("forbidden", []):
        if re.search(r"\b" + re.escape(_norm(word)) + r"\b", text):
            return False, f"forbidden:{word}"
    return True, "all_found"


def _side(segment: str, key: dict) -> bool | None:
    """True / False when the segment names one side only (negative phrases checked first, then removed)."""
    seg = _norm(segment)
    neg = any(re.search(r"\b" + re.escape(_norm(w)) + r"\b", seg) for w in key["negative"])
    for w in key["negative"]:
        seg = re.sub(r"\b" + re.escape(_norm(w)) + r"\b", " ", seg)
    pos = any(re.search(r"\b" + re.escape(_norm(w)) + r"\b", seg) for w in key["positive"])
    if pos == neg:
        return None
    return pos


def _labels(answer: str, key: dict) -> tuple[bool, str]:
    """Each item gets the expected side: read on the item's own line if that line names a side, else under the
    last heading line above it that names one."""
    lines = [ln for ln in answer.splitlines() if ln.strip()]
    for item, expected in key["labels"].items():
        target = _norm(item)
        found = None
        for number, line in enumerate(lines):
            if target in _norm(line):
                side = _side(line.replace(item, " ").replace(item.capitalize(), " "), key)
                if side is None:
                    for above in reversed(lines[:number]):
                        side = _side(above, key)
                        if side is not None:
                            break
                found = side
                break
        if found is None:
            return False, f"unread:{item}"
        if found != expected:
            return False, f"wrong:{item}"
    return True, "all_labels"


_BLOCK = re.compile(r"```([^\n`]*)\n(.*?)```", re.DOTALL)


def code_blocks(answer: str) -> list[tuple[str, str]]:
    """(language tag, lowercased; code) of every fenced block."""
    return [(m.group(1).strip().lower(), m.group(2)) for m in _BLOCK.finditer(answer)]


def _code_block(answer: str, key: dict) -> tuple[bool, str]:
    wanted = set(key["languages"])
    blocks = [code for lang, code in code_blocks(answer) if lang in wanted]
    if not blocks:
        return False, "no_block"
    if key.get("parse") == "python":
        for code in blocks:
            try:
                ast.parse(code)
                return True, "parses"
            except SyntaxError:
                continue
        return False, "syntax_error"
    return True, "block_found"


_SANDBOX = "/usr/bin/sandbox-exec"
_PROFILE = (
    "(version 1)(allow default)(deny network*)"
    "(deny file-write*)"
    '(allow file-write* (subpath "{tmp}") (literal "/dev/null"))'
    '(deny file-read* (subpath "{home}"))'
    '(allow file-read* (subpath "{tmp}") (subpath "{prefix}") (subpath "{base}"))'
    "(deny process-fork)(deny appleevent-send)"
    '(deny mach-lookup (global-name-prefix "com.apple.lsd") (global-name "com.apple.coreservices.launchservicesd"))'
)


def sandbox_profile(tmp: str) -> str:
    """No network, no write outside `tmp`, no read of the home folder except the Python install, no fork."""
    real = os.path.realpath
    return _PROFILE.format(tmp=tmp, home=real(Path.home()), prefix=real(sys.prefix), base=real(sys.base_prefix))


def _limits() -> None:  # in the child, before exec: 10 s of CPU, 512 MB of memory, no new files above 1 MB
    import resource

    resource.setrlimit(resource.RLIMIT_CPU, (10, 10))
    resource.setrlimit(resource.RLIMIT_FSIZE, (1 << 20, 1 << 20))
    try:
        resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
    except (ValueError, OSError):  # macOS may refuse RLIMIT_AS
        pass


def _python_stdout(answer: str, key: dict) -> tuple[bool, str]:
    """Run the first Python block of a model answer. Model output is untrusted: it runs only under macOS
    sandbox-exec (no network, no write outside its temporary folder), with CPU, file and memory limits, an empty
    environment and a 10 s timeout. Without sandbox-exec the check refuses to run (rule `no_sandbox`, a fail)."""
    blocks = [code for lang, code in code_blocks(answer) if lang in ("python", "py", "python3")]
    if not blocks:
        return False, "no_block"
    if not Path(_SANDBOX).is_file():
        return False, "no_sandbox"
    with tempfile.TemporaryDirectory() as tmp:
        tmp = os.path.realpath(tmp)
        path = Path(tmp) / "answer.py"
        path.write_text(blocks[0], encoding="utf-8")
        command = [_SANDBOX, "-p", sandbox_profile(tmp), os.path.realpath(sys.executable), "-I", "-S", str(path)]
        child = subprocess.Popen(
            command,
            cwd=tmp,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env={"PATH": os.defpath},
            preexec_fn=_limits,
            start_new_session=True,
        )
        try:
            stdout, _ = child.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, 9)
            child.communicate()
            return False, "timeout"
    squash = lambda s: re.sub(r"\s+", "", s.lower())  # noqa: E731
    ok = child.returncode == 0 and squash(stdout) == squash(key["value"])
    return ok, "stdout_matches" if ok else "stdout_differs"


_MOVE = re.compile(r"\b([ABC])\b\s*(?:to|->|→|⇒|=>)\s*\b([ABC])\b", re.IGNORECASE)


def _generators(answer: str, key: dict) -> tuple[bool, str]:
    """The transfers named in the answer, in order (`A to B`, `A -> B`, `A→B`), only the allowed ones kept; passes
    if some run of `steps` consecutive ones reaches the target for all, never passing the limit."""
    allowed = {(a, b): amount for a, b, amount in key["moves"]}
    seq = [(m.group(1).upper(), m.group(2).upper()) for m in _MOVE.finditer(answer)]
    seq = [s for s in seq if s in allowed]
    n = key["steps"]
    for start in range(0, max(len(seq) - n + 1, 0)):
        state = dict(key["start"])
        ok = True
        for a, b in seq[start : start + n]:
            state[a] -= allowed[(a, b)]
            state[b] += allowed[(a, b)]
            if state[a] < 0 or state[b] > key["limit"]:
                ok = False
                break
        if ok and all(v == key["target"] for v in state.values()):
            return True, "solution_found"
    return False, "no_solution"


CHECKS = {
    "number_present": _number_present,
    "all_present": _all_present,
    "labels": _labels,
    "code_block": _code_block,
    "python_stdout": _python_stdout,
    "generators": _generators,
}


def apply_key(answer: str, key: dict) -> tuple[bool, str]:
    return CHECKS[key["check"]](answer, key)


def run_keycheck(keys: list[dict], answers: dict[str, dict], out_dir: Path) -> dict[str, int]:
    """One verdict row per key whose id was answered: id, kind (decisive/gate), check, passed, rule."""
    out_dir = Path(out_dir)
    if (out_dir / "verdicts.jsonl").exists():
        raise FileExistsError(f"{out_dir}: verdicts.jsonl already exists; key verdicts are immutable")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, counts = [], {}
    for key in keys:
        if key["id"] not in answers:
            continue
        passed, rule = apply_key(answers[key["id"]]["text"], key)
        rows.append({"id": key["id"], "kind": key["kind"], "check": key["check"], "passed": passed, "rule": rule})
        counts["pass" if passed else "fail"] = counts.get("pass" if passed else "fail", 0) + 1
    write_atomic(out_dir / "verdicts.jsonl", rows)
    return counts


# ------------------------------------------------------------------------------------------------ the verdict


def jury_verdict(a: dict | None, b: dict | None) -> str:
    """docs/44 § 4.3: accept, reject, disagree, abstain (a missing or abstained verdict)."""
    if a is None or b is None or a.get("acceptable") is None or b.get("acceptable") is None:
        return "abstain"
    if a["acceptable"] and b["acceptable"]:
        return "accept"
    if not a["acceptable"] and not b["acceptable"]:
        return "reject"
    return "disagree"


def final_verdict(finish_reason: str | None, key: dict | None, jury: str) -> tuple[str, str]:
    """(verdict, source) per docs/44 § 4.4: truncated -> reject; decisive key decides; failed gate -> reject; else
    the jury. `finish_reason` None means no answer row (counted `abstain`)."""
    if finish_reason is None:
        return "abstain", "no_answer"
    if finish_reason == "length":
        return "reject", "truncated"
    if key is not None and key["kind"] == "decisive":
        return ("accept" if key["passed"] else "reject"), "key"
    if key is not None and key["kind"] == "gate" and not key["passed"]:
        return "reject", "gate"
    return jury, "jury"


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """95 % Wilson interval of k successes out of n (nan, nan for n = 0)."""
    if n == 0:
        return math.nan, math.nan
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


# ------------------------------------------------------------------------------------------------ the commands


def _meta_common(backend: dict, digest: str, args, kind: str) -> dict:
    import datetime

    from s1d1_bench.judge_runner import _COMMIT

    replayable = bool(_COMMIT.fullmatch(backend["revision"]))
    notes = [backend["behaviour"]] + ([args.notes] if getattr(args, "notes", None) else [])
    return {
        kind: args.name or Path(args.out).name,
        "model": backend["model"],
        "provider": "local",
        "revision": backend["revision"],
        "date": datetime.date.today().isoformat(),
        "temperature": backend["temperature"],
        "thinking": backend["thinking"],
        "prompts_sha256": digest,
        "author": args.author,
        "replayable": replayable,
        "licence": "CC-BY-4.0",
        "notes": " ".join(notes),
        "quantization": backend["quantization"],
        "mlx_lm_version": backend["mlx_lm_version"],
        "max_tokens": args.max_tokens,
    }


def _load_prompts(path: Path, ids_path: Path | None) -> tuple[list[dict], str]:
    import hashlib

    from s1d1_bench.jsonl import read_jsonl

    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    prompts = read_jsonl(path)
    if ids_path is not None:
        wanted = [ln.strip() for ln in Path(ids_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
        by_id = {p["id"]: p for p in prompts}
        missing = [i for i in wanted if i not in by_id]
        if missing:
            raise ValueError(f"{ids_path}: id(s) not in {path}: {', '.join(missing)}")
        prompts = [by_id[i] for i in wanted]
    return prompts, digest


def _start(args, kind: str, files: list[str]):
    """Shared start of `answer` and `accept`: refuse an existing folder without --resume, load the model, write
    meta.json (or check it against the one being resumed). Returns (generate, meta) or an error message."""
    from s1d1_bench import mlx_backend
    from s1d1_bench.judge_runner import RESUME_KEYS, local_path_keys, resume_conflicts

    out = Path(args.out)
    existing = [n for n in ["meta.json", *files] if (out / n).exists()]
    if existing and not args.resume:
        return None, f"{out}: {', '.join(existing)} already exist; use a new --out or --resume"
    started = time.perf_counter()
    try:
        if getattr(args, "runtime", "mlx-lm") == "mlx-vlm":
            from s1d1_bench import vlm_backend

            generate, backend = vlm_backend.make_vlm_generate(args.model, args.thinking, max_tokens=args.max_tokens)
        else:
            generate, backend = mlx_backend.make_mlx_generate(args.model, args.thinking, max_tokens=args.max_tokens)
    except (FileNotFoundError, ValueError, ModuleNotFoundError) as exc:
        return None, str(exc)
    print(f"model loaded in {time.perf_counter() - started:.1f} s")
    meta = _meta_common(backend, args._digest, args, kind)
    meta.update(args._extra_meta)
    for extra in ("runtime", "mlx_vlm_version"):
        if extra in backend:
            meta[extra] = backend[extra]
    if local_path_keys(meta):
        return None, "meta.json would hold a local path"
    meta_path = out / "meta.json"
    if meta_path.is_file():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        conflicts = resume_conflicts(old, meta, RESUME_KEYS + list(args._extra_meta))
        if conflicts:
            return None, f"{meta_path}: cannot resume a run with other settings: {'; '.join(conflicts)}"
    else:
        out.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return generate, meta


def _report_counts(counts: dict[str, int], rates: list[float], walls: list[float]) -> None:
    import statistics

    print(", ".join(f"{s} {n}" for s, n in sorted(counts.items())) or "nothing left to do")
    if walls:
        print(
            f"wall per generation: median {statistics.median(walls):.1f} s, max {max(walls):.1f} s, "
            f"total {sum(walls) / 60:.1f} min; median {statistics.median(rates):.1f} tokens/s"
        )


def _timed(generate: GenerateFn, rates: list[float], walls: list[float]) -> GenerateFn:
    def timed(messages: list[dict]) -> GenerateResult:
        res = generate(messages)
        walls.append(res.wall_s)
        if res.wall_s > 0:
            rates.append(res.completion_tokens / res.wall_s)
        return res

    return timed


def run_answer_cmd(args) -> int:
    def fail(message: str) -> int:
        print(f"bench answer: {message}", file=sys.stderr)
        return 1

    try:
        prompts, args._digest = _load_prompts(args.prompts, args.ids)
    except ValueError as exc:
        return fail(str(exc))
    args._extra_meta = {"instructions": "none (the prompt is the only message)"}
    generate, meta = _start(args, "candidate", ["answers.jsonl", "log.jsonl"])
    if generate is None:
        return fail(meta)
    rates, walls = [], []
    try:
        counts = run_answers(prompts, _timed(generate, rates, walls), Path(args.out), resume=args.resume)
    except (FileExistsError, ValueError) as exc:
        return fail(str(exc))
    _report_counts(counts, rates, walls)
    return 0


def read_rows(path: Path, name: str) -> dict[str, dict]:
    from s1d1_bench.jsonl import read_jsonl

    return {row["id"]: row for row in read_jsonl(Path(path) / name)}


def run_accept_cmd(args) -> int:
    import hashlib

    def fail(message: str) -> int:
        print(f"bench accept: {message}", file=sys.stderr)
        return 1

    try:
        prompts, args._digest = _load_prompts(args.prompts, args.ids)
    except ValueError as exc:
        return fail(str(exc))
    answers_meta = json.loads((Path(args.answers) / "meta.json").read_text(encoding="utf-8"))
    if answers_meta["prompts_sha256"] != args._digest:
        return fail(f"{args.answers}: answers of another prompts file")
    answers = read_rows(args.answers, "answers.jsonl")
    args._extra_meta = {
        "instructions": ACCEPTANCE_INSTRUCTIONS,
        "instructions_sha256": hashlib.sha256(load_acceptance().encode("utf-8")).hexdigest(),
        "answers": Path(args.answers).name,
        "answers_sha256": hashlib.sha256((Path(args.answers) / "answers.jsonl").read_bytes()).hexdigest(),
    }
    generate, meta = _start(args, "judge", ["verdicts.jsonl", "log.jsonl"])
    if generate is None:
        return fail(meta)
    rates, walls = [], []
    try:
        counts = run_accept(prompts, answers, _timed(generate, rates, walls), Path(args.out), resume=args.resume)
    except (FileExistsError, ValueError) as exc:
        return fail(str(exc))
    _report_counts(counts, rates, walls)
    return 0


def run_keycheck_cmd(args) -> int:
    from s1d1_bench.jsonl import read_jsonl

    keys = read_jsonl(args.keys)
    unknown = sorted({k["check"] for k in keys} - set(CHECKS))
    if unknown:
        print(f"bench keycheck: unknown check(s) {', '.join(unknown)}", file=sys.stderr)
        return 1
    try:
        counts = run_keycheck(keys, read_rows(args.answers, "answers.jsonl"), Path(args.out))
    except FileExistsError as exc:
        print(f"bench keycheck: {exc}", file=sys.stderr)
        return 1
    print(", ".join(f"{s} {n}" for s, n in sorted(counts.items())) or "no keyed id answered")
    return 0
