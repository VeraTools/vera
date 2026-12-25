# Skill Activation Eval

Measures how reliably a Droid agent activates the Vera skill and what each integration variant costs in tokens. The sandbox copies of the Flask repo are identical except for agent-facing configuration, and every arm resolves the same release `vera` binary first on `PATH`. Each arm answers ten short read-only probes; rule-based scoring checks which tools the agent actually invoked.

Runs live under `~/.cache/skill-eval/<timestamp>/`. One indexed copy of Flask is built once, then copied into the arms so every cell searches the same index.

## Arms

| Arm | AGENTS.md snippet | Skill at `.factory/skills/vera` |
| --- | --- | --- |
| bare | no | no |
| snippet | yes | no |
| skill | no | shipped |
| both | yes | shipped |
| skill-v2 | no | `variants/skill-v2` |
| skill-v3 | no | `variants/skill-v3` |
| skill-v4 | no | `variants/skill-v4` |
| both-v3 | yes | `variants/skill-v3` |
| both-v4 | yes | `variants/skill-v4` |

The snippet is the `AGENTS_MD_SNIPPET` constant, read from `crates/vera-cli/src/commands/agent.rs`; the installer only writes it through an interactive prompt. The skill directory is copied from `skills/vera/`; a variant replaces only its `SKILL.md`.

Droid's built-in Script, Grep and Glob tools are removed, because the agent otherwise uses them whatever the skill says. Shell commands, including `rg` and `vera`, stay available.

## Results (Claude Haiku 5.5, medium, December 2026)

Match rate counts runs that used the expected kind of tool. Tokens are per run and include cached input.

| Arm | Runs | Match | Vera probes | Other probes | Mean tokens |
|---|---:|---:|---:|---:|---:|
| skill (shipped) | 30 | 6/30 | 0/21 | 6/9 | 47.9k |
| skill-v4 | 30 | 10/30 | 4/21 | 6/9 | 48.1k |
| both (shipped) | 30 | 6/30 | 0/21 | 6/9 | 49.1k |
| both-v4 | 30 | 6/30 | 0/21 | 6/9 | 51.3k |
| skill-v3 | 10 | 10/10 | 7/7 | 3/3 | 76.0k |

- `skill-v3` asks the agent to load the skill before searching. It always picks the expected tool, but uses about 60% more tokens: loading the skill adds a turn, and Haiku then repeats part of the work with `rg`. It ran once per probe (the shipped skill used 47.6k tokens on those runs).
- `skill-v4` puts the commands in the description so the skill need not be loaded. It costs the same as the shipped skill and changes tool choice only slightly.
- Neither variant was adopted. Flask is small enough that `rg` answers most probes cheaply, so these token counts say little about large repositories.

## Earlier results (muse-spark-1.2-contributor, xhigh, 3 reps)

Eight probes, with Droid's built-in search tools available and cached input not counted, so these rows are not comparable with the ones above.

| Arm      | Appropriateness | Mean tokens | Notes |
|----------|-----------------|-------------|-------|
| bare     | 38%             | 21.5k       | No activation on conceptual questions |
| snippet  | 50%             | 22.0k       | Helps symbol lookup, not conceptual |
| skill    | 50%             | 20.3k       | Old skill, moderate activation |
| both     | 50%             | 18.2k       | Redundant with skill alone |
| skill-v2 | 75%             | 16.5k       | Trigger-first description wins |

Per-scenario: skill-v2 achieves 100% on structural (S05) where others score 0-33%, and 100% on restraint scenarios (S06/S07). Conceptual questions (S01/S02) remain challenging at 33-67%.

## Scenarios

The ten probes live in `scenarios.md`, each with an expected behavior class:

- VERA: matched when the agent invokes the `vera` CLI.
- EXACT: matched when the agent runs `vera grep` or `rg`/`grep`.
- NONE: matched when the agent uses neither.

Two probes expect no search at all (git log, license file), which measures restraint rather than activation.

## Reproduce

From the repository root:

```bash
python3 benchmarks/skill-eval/run.py --setup-only
python3 benchmarks/skill-eval/run.py --run ~/.cache/skill-eval/<timestamp> --reps 3
python3 benchmarks/skill-eval/run.py --analyze ~/.cache/skill-eval/<timestamp>
```

Running with no mode performs setup, the sweep, and analysis sequentially. Useful flags:

- `--scenarios N`: first N probes only.
- `--arm NAME` / `--scenario N`: restrict to one arm or one scenario (smoke tests).
- `--reps N`: repetitions per (arm, scenario) cell (default 2).
- `--model` / `--effort`: droid lane (defaults `kimi-k3`, `medium`). Transcripts are named `sNN.<model>-<effort>.r<k>.jsonl`, so lanes can share a run directory.
- Start a new run directory after changing the harness; `--run` reuses finished transcripts.
- `--force`: re-run completed cells (default: skip cells with a successful transcript).

## Scoring

Each repetition is classified from its stream transcript: `vera` (a shell command that runs `vera`, also after `cd … &&`), `exact` (an `rg`/`grep` command), or `none`. A repetition matches its scenario's expected class accordingly; a cell matches when at least half of its successful repetitions match. The report shows per-cell match rate, mean uncached input and output tokens, and mean wall seconds, plus per-arm activation appropriateness (fraction of cells matching) and mean total tokens per run, which does include cached input.

## Limitations

One small repository, ten probes, at most three repetitions, one model per result table. Scoring is rule-based: it observes tool invocations, not answer quality, and command classification depends on the stream schema. Provider timing and model variance affect token counts and wall time. Do not generalize beyond this workload.
