# Audio Quality Review

## Current Result

Status: approved

The complete 13-case corpus generated on the target Apple Silicon Mac was
manually reviewed and accepted on August 14, 2026. No listening issues were
reported. This approval covers the required Ryan, Aiden, Vivian, and Serena
voices, the Aiden style-control comparison, the long robustness paragraph, and
the Japanese Ono_Anna case.

Generate or replace the review set:

```console
uv run python scripts/quality_review.py --force
```

Generated WAVs and the machine-readable review manifest are written to
`artifacts/quality-review/`. These files are intentionally ignored by Git.

Play all cases in filename order:

```console
for file in artifacts/quality-review/*.wav; do
  printf '\n%s\n' "$file"
  afplay "$file"
done
```

For a focused style comparison:

```console
afplay artifacts/quality-review/style-neutral-aiden.wav
afplay artifacts/quality-review/style-warm-aiden.wav
```

## Review Criteria

For each case, listen for:

- intelligibility and complete requested text
- naturalness and appropriate pauses
- correct pronunciation, punctuation, and numbers
- no skipped, repeated, or truncated words
- no robotic artifacts, crackle, clipping, or excessive silence
- stable identity for Ryan, Aiden, Vivian, and Serena
- warm/reassuring delivery in the instructed Aiden case relative to baseline
- credible Japanese pronunciation and Ono_Anna identity in the Japanese case

Use a 1-5 score where 1 is unusable and 5 is excellent. Record concrete issues
instead of relying only on the numeric score.

## Review Worksheet

The table remains available for future dependency or model regression reviews.
The initial approval did not assign per-case numeric scores.

| Case | Focus | Naturalness | Pronunciation | Voice | Style | Issues |
|---|---|---:|---:|---:|---:|---|
| `flower-ryan` | canonical sentence |  |  |  | N/A |  |
| `download-aiden` | app notification |  |  |  | N/A |  |
| `forecast-vivian` | English and hyphenated number |  |  |  | N/A |  |
| `timer-serena` | app notification |  |  |  | N/A |  |
| `welcome-ryan` | sentence boundary and contraction |  |  |  | N/A |  |
| `pangram-aiden` | broad English phonemes |  |  |  | N/A |  |
| `number-sequence-vivian` | number sequence and decimal |  |  |  | N/A |  |
| `punctuation-serena` | question and answer prosody |  |  |  | N/A |  |
| `settings-ryan` | product terms and commas |  |  |  | N/A |  |
| `long-paragraph-ryan` | omissions, repeats, consistency |  |  |  | N/A |  |
| `style-neutral-aiden` | style baseline |  |  |  | N/A |  |
| `style-warm-aiden` | calm/warm/reassuring instruction |  |  |  |  |  |
| `japanese-ono-anna` | native Japanese case |  |  |  | N/A |  |

## Approval Gate

The quality milestone is approved when:

- Ryan, Aiden, Vivian, and Serena are acceptable for application use.
- The required English prompts are complete and intelligible.
- The long paragraph has no obvious omission, repetition, or corruption.
- The warm Aiden case audibly follows its instruction.
- The Japanese case is acceptable to a listener able to judge Japanese.
- Any failures are recorded with the case ID and a specific observation.
