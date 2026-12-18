"""`bench capacity`: the capacity curves of an answers run (docs/44 § 3.4, § 4.4, § 4.5).

Reads, for each candidate `<c>` of `--candidates`, the folders `answers/<set>-<c>/`, `acceptance/<set>-<c>-<judge>/`
(one per judge of `--judges`) and `acceptance/<set>-<c>-keys/`, the reference tier (`truth_all.complexity` of the
results table of `bench run`) and the predicted tier (a classifier folder). Writes under `--out`:

- `tables/rows.csv`: one row per (candidate, id), every verdict and its source, no text;
- `tables/by_reference_tier.csv`, `tables/by_predicted_tier.csv`: per (candidate, tier) n, accepted, strict share
  with its Wilson interval, wide share (disagreements counted acceptable) with its interval, disagreements,
  abstentions, rejections by source;
- `tables/neighbours.csv`: paired difference of strict shares between neighbouring candidates, per reference tier,
  bootstrap over ids (1,000 draws, seed 0);
- `tables/keys_vs_jury.csv`: where a decisive key decides, how the jury voted;
- `tables/cost.csv`: tokens and wall time per candidate;
- `figures/curves-reference.svg`, `figures/curves-predicted.svg` (and their CSV);
- `index.md`.

No threshold and no routing sentence is written: that reading belongs to the reader.
"""

import csv
import json
import math
import random
import statistics
import sys
from pathlib import Path

from s1d1_bench.capacity import final_verdict, jury_verdict, wilson
from s1d1_bench.jsonl import read_jsonl
from s1d1_bench.rubric import LEVELS

DEFAULT_CANDIDATES = ["gemma4-e2b", "gemma4-e4b", "gemma4-12b", "gemma4-31b"]
DEFAULT_JUDGES = ["qwen3", "gptoss"]


def _rows(path: Path, name: str) -> dict[str, dict]:
    file = path / name
    return {r["id"]: r for r in read_jsonl(file)} if file.is_file() else {}


def collect(
    set_name: str,
    candidates: list[str],
    judges: list[str],
    answers_dir: Path,
    acceptance_dir: Path,
    reference: dict[str, str | None],
    predicted: dict[str, str | None],
    ids: list[str],
) -> list[dict]:
    rows = []
    for cand in candidates:
        answers = _rows(answers_dir / f"{set_name}-{cand}", "answers.jsonl")
        jury = {j: _rows(acceptance_dir / f"{set_name}-{cand}-{j}", "verdicts.jsonl") for j in judges}
        keys = _rows(acceptance_dir / f"{set_name}-{cand}-keys", "verdicts.jsonl")
        for pid in ids:
            ans = answers.get(pid)
            votes = [jury[j].get(pid) for j in judges]
            jv = jury_verdict(*votes) if len(votes) == 2 else "abstain"
            verdict, source = final_verdict(ans["finish_reason"] if ans else None, keys.get(pid), jv)
            row = {
                "candidate": cand,
                "id": pid,
                "reference_tier": reference.get(pid),
                "predicted_tier": predicted.get(pid),
                "finish_reason": ans["finish_reason"] if ans else None,
                "completion_tokens": ans["completion_tokens"] if ans else None,
                "wall_s": ans["wall_s"] if ans else None,
            }
            for j, v in zip(judges, votes, strict=True):
                row[f"{j}.acceptable"] = None if v is None else v.get("acceptable")
                row[f"{j}.reason"] = None if v is None else (v.get("reason") or v.get("abstained"))
            key = keys.get(pid)
            row.update(
                {
                    "key.kind": key["kind"] if key else None,
                    "key.passed": key["passed"] if key else None,
                    "key.rule": key["rule"] if key else None,
                    "jury": jv,
                    "verdict": verdict,
                    "source": source,
                }
            )
            rows.append(row)
    return rows


def by_tier(rows: list[dict], tier_col: str, candidates: list[str]) -> list[dict]:
    out = []
    for cand in candidates:
        for tier in LEVELS:
            sub = [r for r in rows if r["candidate"] == cand and r[tier_col] == tier]
            n = len(sub)
            acc = sum(r["verdict"] == "accept" for r in sub)
            dis = sum(r["verdict"] == "disagree" for r in sub)
            lo, hi = wilson(acc, n)
            wlo, whi = wilson(acc + dis, n)
            out.append(
                {
                    "candidate": cand,
                    "tier": tier,
                    "n": n,
                    "accepted": acc,
                    "share": acc / n if n else math.nan,
                    "ci_low": lo,
                    "ci_high": hi,
                    "share_wide": (acc + dis) / n if n else math.nan,
                    "wide_ci_low": wlo,
                    "wide_ci_high": whi,
                    "disagree": dis,
                    "abstain": sum(r["verdict"] == "abstain" for r in sub),
                    "reject_jury": sum(r["verdict"] == "reject" and r["source"] == "jury" for r in sub),
                    "reject_key": sum(r["verdict"] == "reject" and r["source"] == "key" for r in sub),
                    "reject_gate": sum(r["source"] == "gate" for r in sub),
                    "reject_truncated": sum(r["source"] == "truncated" for r in sub),
                }
            )
    return out


def neighbours(rows: list[dict], candidates: list[str], draws: int = 1000, seed: int = 0) -> list[dict]:
    """Paired difference of strict shares (bigger minus smaller neighbour) per reference tier, on the same ids."""
    accept = {(r["candidate"], r["id"]): r["verdict"] == "accept" for r in rows}
    tiers = {r["id"]: r["reference_tier"] for r in rows}
    out = []
    for small, big in zip(candidates, candidates[1:], strict=False):
        for tier in [*LEVELS, "all"]:
            ids = sorted(i for i, t in tiers.items() if tier == "all" or t == tier)
            if not ids:
                continue
            diffs = [accept[(big, i)] - accept[(small, i)] for i in ids]
            rng = random.Random(seed)
            boot = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs))) for _ in range(draws))
            out.append(
                {
                    "smaller": small,
                    "bigger": big,
                    "tier": tier,
                    "n": len(ids),
                    "difference": statistics.fmean(diffs),
                    "ci_low": boot[int(0.025 * draws)],
                    "ci_high": boot[int(0.975 * draws) - 1],
                }
            )
    return out


def keys_vs_jury(rows: list[dict]) -> list[dict]:
    out: dict[tuple, int] = {}
    for r in rows:
        if r["key.kind"] == "decisive" and r["source"] == "key":
            k = (r["candidate"], "pass" if r["key.passed"] else "fail", r["jury"])
            out[k] = out.get(k, 0) + 1
    return [{"candidate": c, "key": k, "jury": j, "count": n} for (c, k, j), n in sorted(out.items())]


def cost(rows: list[dict], candidates: list[str]) -> list[dict]:
    out = []
    for cand in candidates:
        sub = [r for r in rows if r["candidate"] == cand and r["wall_s"] is not None]
        if not sub:
            continue
        out.append(
            {
                "candidate": cand,
                "answers": len(sub),
                "median_completion_tokens": statistics.median(r["completion_tokens"] for r in sub),
                "median_wall_s": statistics.median(r["wall_s"] for r in sub),
                "total_wall_min": sum(r["wall_s"] for r in sub) / 60,
                "truncated": sum(r["finish_reason"] == "length" for r in sub),
            }
        )
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        if not rows:
            return
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    k: (
                        round(v, 4)
                        if isinstance(v, float) and not math.isnan(v)
                        else ("" if isinstance(v, float) else v)
                    )
                    for k, v in r.items()
                }
            )


def figure(table: list[dict], candidates: list[str], title: str, subtitle: str, path: Path) -> None:
    """Strict share per tier, one line per candidate (one hue, lighter = smaller), Wilson bars; the wide share as
    a faint band. English only, no date in the SVG."""
    import matplotlib

    matplotlib.rcParams.update({"svg.hashsalt": "s1d1-capacity", "svg.fonttype": "none"})
    from matplotlib.figure import Figure

    fig = Figure(figsize=(8, 5))
    ax = fig.add_subplot(1, 1, 1)
    shades = ["#9ecae1", "#6baed6", "#3182bd", "#08519c"]
    x = list(range(len(LEVELS)))
    for k, cand in enumerate(candidates):
        rows = {r["tier"]: r for r in table if r["candidate"] == cand}
        colour = shades[min(k, len(shades) - 1)] if len(candidates) <= 4 else None
        offset = (k - (len(candidates) - 1) / 2) * 0.06
        xs = [i + offset for i in x]
        ys = [rows[t]["share"] for t in LEVELS]
        lo = [rows[t]["share"] - rows[t]["ci_low"] if rows[t]["n"] else math.nan for t in LEVELS]
        hi = [rows[t]["ci_high"] - rows[t]["share"] if rows[t]["n"] else math.nan for t in LEVELS]
        ax.errorbar(xs, ys, yerr=[lo, hi], marker="o", color=colour, capsize=3, linewidth=1.8, label=cand)
        wide = [rows[t]["share_wide"] for t in LEVELS]
        ax.fill_between(xs, ys, wide, color=colour, alpha=0.15, linewidth=0)
        ax.annotate(cand, (xs[-2], ys[-2]), textcoords="offset points", xytext=(6, 0), fontsize=8, color=colour)
    ns = {r["tier"]: r["n"] for r in table if r["candidate"] == candidates[0]}
    ax.set_xticks(x, [f"{t}\n(n={ns[t]})" for t in LEVELS])
    ax.set_ylim(-0.02, 1.02)
    ax.set_ylabel("share of acceptable answers (strict)")
    ax.text(
        1.0,
        1.0,
        "higher is better →",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        color="grey",
        fontsize=8,
        rotation=0,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.97, title, fontweight="bold", fontsize=12, va="top")
    fig.text(0.01, 0.92, subtitle, color="grey", fontsize=9, va="top")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=len(candidates), frameon=False)
    fig.subplots_adjust(top=0.84, bottom=0.24)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, format="svg", metadata={"Date": None})


def _pct(v: float) -> str:
    return "–" if isinstance(v, float) and math.isnan(v) else f"{100 * v:.0f} %"


def markdown_table(table: list[dict], candidates: list[str]) -> str:
    head = "| palier | n | " + " | ".join(candidates) + " |\n|---|---|" + "---|" * len(candidates) + "\n"
    lines = []
    for tier in LEVELS:
        cells = []
        for cand in candidates:
            r = next(r for r in table if r["candidate"] == cand and r["tier"] == tier)
            cells.append(
                "–"
                if not r["n"]
                else f"{_pct(r['share'])} [{_pct(r['ci_low'])}, {_pct(r['ci_high'])}] (large {_pct(r['share_wide'])})"
            )
        n = next(r["n"] for r in table if r["tier"] == tier)
        lines.append(f"| {tier} | {n} | " + " | ".join(cells) + " |")
    return head + "\n".join(lines) + "\n"


def run_capacity_cmd(args) -> int:
    import pyarrow.parquet as pq

    set_name, out = args.set, Path(args.out)
    candidates = args.candidates.split(",")
    judges = args.judges.split(",")
    prompts = read_jsonl(args.prompts)
    ids = [p["id"] for p in prompts]
    if args.ids is not None:
        wanted = {ln.strip() for ln in Path(args.ids).read_text(encoding="utf-8").splitlines() if ln.strip()}
        ids = [i for i in ids if i in wanted]
    results = pq.read_table(args.results, columns=["id", "truth_all.complexity"]).to_pylist()
    reference = {r["id"]: r["truth_all.complexity"] for r in results}
    predicted = {r["id"]: r["complexity"] for r in read_jsonl(Path(args.predicted) / "labels.jsonl")}
    missing = [i for i in ids if i not in reference or i not in predicted]
    if missing:
        print(f"bench capacity: id(s) without a reference or predicted tier: {', '.join(missing[:5])}", file=sys.stderr)
        return 1
    rows = collect(
        set_name, candidates, judges, Path(args.answers_dir), Path(args.acceptance_dir), reference, predicted, ids
    )
    ref, pred = by_tier(rows, "reference_tier", candidates), by_tier(rows, "predicted_tier", candidates)
    write_csv(out / "tables/rows.csv", rows)
    write_csv(out / "tables/by_reference_tier.csv", ref)
    write_csv(out / "tables/by_predicted_tier.csv", pred)
    write_csv(out / "tables/neighbours.csv", neighbours(rows, candidates))
    write_csv(out / "tables/keys_vs_jury.csv", keys_vs_jury(rows))
    write_csv(out / "tables/cost.csv", cost(rows, candidates))
    sub = f"strict share (both judges accept), 95% Wilson CI; band: disagreements counted acceptable; {len(ids)} ids"
    figure(ref, candidates, "Acceptable answers by reference tier", sub, out / "figures/curves-reference.svg")
    figure(pred, candidates, "Acceptable answers by tier predicted by s1d1", sub, out / "figures/curves-predicted.svg")
    write_csv(out / "figures/curves-reference.csv", ref)
    write_csv(out / "figures/curves-predicted.csv", pred)
    (out / "tables/summary.json").write_text(
        json.dumps(
            {
                "set": set_name,
                "candidates": candidates,
                "judges": judges,
                "ids": len(ids),
                "verdicts": {
                    c: {
                        v: sum(r["candidate"] == c and r["verdict"] == v for r in rows)
                        for v in ("accept", "reject", "disagree", "abstain")
                    }
                    for c in candidates
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {out}")
    return 0
