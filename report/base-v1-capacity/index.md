# base-v1 capacity curves: Gemma 4 ladder (2026-12-18)

What share of the 90 English `base-v1` prompts does each rung of a local Gemma 4 ladder answer acceptably, per complexity tier? Decision note: `s1d1-model-router/docs/44-capacity-curves.md`. Rubric: `consigne/acceptance-v1.md`. Replay: `answers/README.md`.

This report derives **no quality threshold and no routing policy**.

## Setup

- **Candidates** (MLX, 8-bit, greedy decoding, thinking off, max 4096 tokens): `gemma-4-e2b-it`, `gemma-4-e4b-it`, `gemma-4-12B-it` (via mlx-vlm), `gemma-4-31b-it`.
- **Jury:** Qwen3.8 27B and gpt-oss-20b. An answer counts as acceptable only when **both** judges accept it.
- **Order of decision:**
  1. a truncated answer is rejected;
  2. otherwise a decisive deterministic key (11 prompts) decides;
  3. otherwise a failed code-block gate (6 prompts) rejects;
  4. otherwise the jury decides.
- **Strict share:** judge disagreement and abstention count as not acceptable. This is the main curve, with 95% Wilson intervals.
- **Wide share:** disagreement counts as acceptable. It is shown as the band.

## Overall (n = 90)

| candidate | acceptable (strict) | 95% CI | jury disagree | abstain | median wall / answer |
|---|---|---|---|---|---|
| e2b | 50.0% | 39.9–60.1 | 16 | 1 | 5.6 s |
| e4b | 55.6% | 45.3–65.4 | 17 | 1 | 10.3 s |
| 12B | 58.9% | 48.6–68.5 | 20 | 2 | 22.7 s |
| 31B | 70.0% | 59.9–78.5 | 14 | 2 | 49.5 s |

Paired bootstrap of the difference between neighbouring rungs (all tiers):

| step | difference | 95% CI |
|---|---|---|
| e2b → e4b | +5.6 pts | −3.3 to +15.6 |
| e4b → 12B | +3.3 pts | −5.6 to +12.2 |
| 12B → 31B | +11.1 pts | +4.4 to +18.9 |

Only the 12B → 31B step excludes zero.

## Reading 1: by reference tier

![](figures/curves-reference.svg)

Strict share, with the 95% CI in brackets:

| tier (n) | e2b | e4b | 12B | 31B |
|---|---|---|---|---|
| trivial (17) | 88 [66–97] | 88 [66–97] | 94 [73–99] | 100 [82–100] |
| low (29) | 55 [38–72] | 55 [38–72] | 55 [38–72] | 79 [62–90] |
| medium (29) | 45 [28–62] | 62 [44–77] | 62 [44–77] | 66 [47–80] |
| high (13) | 8 [1–33] | 8 [1–33] | 23 [8–50] | 31 [13–58] |
| expert (2) | 0 [0–66] | 0 [0–66] | 0 [0–66] | 0 [0–66] |

## Reading 2: by tier predicted by S1D1 (`s1d1-full-int8`)

![](figures/curves-predicted.svg)

S1D1 never predicts `expert`.

| tier (n) | e2b | e4b | 12B | 31B |
|---|---|---|---|---|
| trivial (13) | 77 [50–92] | 85 [58–96] | 92 [67–99] | 100 [77–100] |
| low (40) | 73 [57–84] | 70 [55–82] | 65 [50–78] | 83 [68–91] |
| medium (21) | 19 [8–40] | 43 [24–63] | 62 [41–79] | 62 [41–79] |
| high (16) | 13 [4–36] | 13 [4–36] | 13 [4–36] | 25 [10–50] |

## Keys versus jury

On the 11 prompts with a decisive key, the jury and the key agree on 37 of the 44 key-and-candidate cells. There are 4 cells where the key fails but the jury accepts: a wrong value accepted by both judges, so the jury is lenient on exact facts. See `tables/keys_vs_jury.csv`.

## What the curves show

- Acceptable share falls with complexity tier for every rung, in both readings.
- Over the whole set, the 31B is ahead of the 12B, with an interval that excludes zero.
- At tier level, only two steps clear zero: e2b → e4b on reference `medium`, and 12B → 31B on reference `low`.
- On the `high` tier no candidate reaches one acceptable answer in three.
- S1D1's `medium` predictions separate e2b (19%) from the larger rungs (43–62%) more sharply than the reference `medium` tier does.
- Disagreement between the two judges is large: 14 to 20 answers per candidate. The wide band sits 10 to 35 points above the strict curve.

## What they do not show

- **No threshold and no policy.** Nothing here says which model to route a tier to.
- **Wide intervals.** With 13 `high` prompts and 2 `expert` prompts, most tier-level differences are within noise. The `expert` column carries no information.
- **The 31B is graded by smaller judges** (27B and 20B). Its high-tier answers may be beyond what they can check. In particular, the jury accepted wrong values that the keys caught.
- **Judge disagreement is large.** The strict and wide readings can differ by 30 points on a tier, so the curves depend on the conjunction rule.
- **Gemma 4 labelled S1D1's training data.** The predicted-tier reading is not independent of the Gemma family.
- **A local Gemma 4 ladder is not a commercial catalogue.** Rungs differ in size within one family, so these curves do not transfer to other providers.
- **The 12B has a different architecture and runtime** (`gemma4_unified`, mlx-vlm). Its position on the ladder mixes size with those differences.
- **The scope is narrow.** No tools were available: prompts that need tools were graded on criterion A4 only. The set is single-turn and English only. Thinking was off for all candidates.
- **Latencies are from one M4 Max**, measured while other light work was running. They are not throughput figures.

## Files

- `tables/`:
  - `rows.csv`: one verdict per prompt and candidate;
  - per-tier tables for both readings;
  - `neighbours.csv`, `keys_vs_jury.csv`, `cost.csv`, `summary.json`.
- `figures/`: the two curve SVGs and their data in CSV.
- Raw data: `answers/base-v1-eng-*`, `acceptance/base-v1-eng-*-{keys,qwen3,gptoss}`.
- The trial folders `*/trial10-eng-*` are the 10-prompt trial run beforehand. They do not enter this report.
