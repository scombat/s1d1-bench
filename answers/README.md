# Le banc des réponses : courbes de capacité

Décisions : docs/44 du dépôt du modèle (`44-capacity-curves.md`, validé le 2026-12-18). Ce banc mesure, pour une échelle
de quatre Gemma 4 servis en local, la part de réponses acceptables par palier ; il ne dit pas quel modèle « suffit » :
aucun seuil n'est fixé ici.

## Les candidats (révisions figées)

| dossier `answers/<set>-<candidat>` | `--model` | révision |
|---|---|---|
| `gemma4-e2b` | `mlx-community/gemma-4-e2b-it-8bit` | `03dcf209f3f549b4075e7191e77cf69b3d48e1b2` |
| `gemma4-e4b` | `mlx-community/gemma-4-e4b-it-8bit` | celle de `classifiers/llm4b-gemma4-e4b-off` |
| `gemma4-12b` | `mlx-community/gemma-4-12B-it-8bit` | `200bb6db075e137a4deb08838865ac4ddb86292e` |
| `gemma4-31b` | `mlx-community/gemma-4-31b-it-8bit` | `f5f3dc92ab4af76724c36c21eb6bedadb3a851be` |

Chaque `meta.json` enregistre modèle, révision, quantification, version de `mlx-lm`, réflexion (`off`), température
(0), `max_tokens` (4096) et l'empreinte du fichier de prompts.

## Les fichiers

- `answers/<set>-<candidat>/` : `meta.json`, `answers.jsonl` (id, texte de la réponse, `finish_reason`, compteurs),
  `log.jsonl` (état et compteurs, jamais de texte).
- `acceptance/<set>-<candidat>-<juge>/` (`qwen3`, `gptoss`) : `meta.json` (dont l'empreinte de la consigne
  `consigne/acceptance-v1.md` et celle de `answers.jsonl`), `verdicts.jsonl` (`acceptable`, `reason`, ou une ligne
  d'abstention), `log.jsonl`.
- `acceptance/<set>-<candidat>-keys/verdicts.jsonl` : les clés déterministes de `data/answers/base-v1-eng.keys.jsonl`.

## Rejouer

```
uv run --group judge bench answer --model <repo> --prompts data/prompts/base-v1-eng.jsonl --out answers/base-v1-eng-<c>
uv run bench keycheck --keys data/answers/base-v1-eng.keys.jsonl --answers answers/base-v1-eng-<c> \
    --out acceptance/base-v1-eng-<c>-keys
uv run --group judge bench accept --model mlx-community/Qwen3.8-27B-8bit --answers answers/base-v1-eng-<c> \
    --prompts data/prompts/base-v1-eng.jsonl --out acceptance/base-v1-eng-<c>-qwen3
uv run --group judge bench accept --model mlx-community/gpt-oss-20b-MXFP4-Q8 --answers answers/base-v1-eng-<c> \
    --prompts data/prompts/base-v1-eng.jsonl --out acceptance/base-v1-eng-<c>-gptoss
uv run --group report bench capacity --out report/base-v1-capacity
```

L'essai de dix prompts (deux par palier de référence, tirés avec la graine 0) : `data/answers/trial-10.ids`, ensemble
`trial10-eng`.
