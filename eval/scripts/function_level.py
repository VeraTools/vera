#!/usr/bin/env python3
"""Function-level retrieval check built from the authors' own doc comments.

The Semble suite mostly names whole files as answers, so it cannot tell a
method from the class around it. Here a query is the first sentence of a doc
comment, the answer is the code it documents, and the comment is blanked in a
copy of the corpus so the text cannot be matched directly.

  build  write tasks and a stripped corpus copy (needs indexed Semble repos)
  score  compare reports; the first one is the baseline

Run `vera-eval run --tasks-dir <out>/tasks --corpus <out>/corpus.toml` between
the two steps. See docs/benchmarks-history.md for the recorded results.
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import re
import shutil
import sqlite3
import tomllib
from collections import Counter, defaultdict
from pathlib import Path

SEED = 20261230
LANGUAGES = {
    "python", "java", "kotlin", "php", "csharp", "ruby", "typescript",
    "javascript", "rust", "swift", "scala", "cpp", "go",
}  # fmt: skip
FUNCTIONS = {"function", "method"}
CLASSES = {"class", "struct", "interface", "trait"}
CONTAINERS = CLASSES | {"module", "enum", "block"}
PER_REPO = {"method": 14, "class": 8, "function": 6}
MIN_CODE_LINES = {"method": 4, "class": 9, "function": 4}
NON_SOURCE = re.compile(
    r"(^|[/_.\-])(tests?|specs?|__tests__|testing|examples?|docs?|bench(marks?)?|fixtures?"
    r"|samples?|vendor|third_party|generated|deprecated|legacy|compat)([/_.\-]|$)|Tests?\.|Spec\.",
    re.IGNORECASE,
)
COMMENT = re.compile(
    r"^\s*(///?!?|//!|/\*\*?|\*/|\*|#(?!\[|!|include|define|if|else|end|pragma))"
)
MARKER = re.compile(r"^\s*(///?!?|//!|/\*\*?|\*/|\*|#)+\s?|\s*\*/\s*$")
NOISE = re.compile(
    r"inherit|see also|TODO|deprecated|copyright|auto-?generated|noinspection|eslint|pylint|rubocop",
    re.IGNORECASE,
)


def read_lines(path: Path) -> list[str]:
    with path.open(encoding="utf-8", newline="") as handle:
        return handle.read().split("\n")


def first_sentence(text: str, name: str) -> str | None:
    """Return a usable query, or None when the comment names or barely says anything."""
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\{@?\w+\s+([^}]*)\}", r"\1", text)
    text = re.sub(r":\w+:`~?([^`]*)`", r"\1", text)
    text = re.split(r"(?:^|\s)(?:@\w+|:param|:return|Args:|Returns:|Parameters\b|#\s)", text)[0]
    text = re.sub(r"[`*\[\]]", "", re.sub(r"\s+", " ", text)).strip()
    if text.lower().startswith(name.lower() + " "):
        text = text[len(name) + 1 :]
    match = re.match(r"(.+?[.!?])(\s|$)", text)
    text = (match[1] if match else text).rstrip(".!? :")
    words = re.findall(r"[A-Za-z][A-Za-z']+", text)
    if not 5 <= len(words) <= 30 or not text.isascii() or NOISE.search(text):
        return None
    if re.search(r"\b" + re.escape(name) + r"\b", text, re.IGNORECASE):
        return None
    return text


def python_docstrings(lines: list[str]) -> dict[tuple[str, int], tuple[int, int, str]]:
    """Map (name, end line) to the docstring's lines and first paragraph."""
    found = {}
    for node in ast.walk(ast.parse("\n".join(lines))):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        doc = ast.get_docstring(node)
        if not doc or len(node.body) < 2:
            continue
        start, end = node.body[0].lineno, node.body[0].end_lineno
        opens = lines[start - 1]
        if node.body[1].lineno > end and ('"""' in opens or "'''" in opens):
            found[(node.name, node.end_lineno)] = (start, end, doc.split("\n\n")[0])
    return found


def leading_comment(lines: list[str], start: int, end: int) -> tuple[int, int, str] | None:
    last = start
    while last <= end and COMMENT.match(lines[last - 1]):
        last += 1
    last -= 1
    if last < start:
        return None
    block = lines[start - 1 : last]
    if "/*" in block[0] and "*/" not in block[-1]:
        return None
    paragraph: list[str] = []
    for line in block:
        text = MARKER.sub("", line).strip()
        if text:
            paragraph.append(text)
        elif paragraph:
            break
    return start, last, " ".join(paragraph)


def containers(rows: list[tuple]) -> list[tuple[int, int]]:
    """Line spans of class-like symbols, with split parts joined."""
    spans: list[list] = []
    for start, end, _, kind, name, part in rows:
        if kind not in CONTAINERS:
            continue
        if part and part > 1 and spans and spans[-1][2] == name:
            spans[-1][1] = max(spans[-1][1], end)
        else:
            spans.append([start, end, name])
    return [(start, end) for start, end, _ in spans]


def file_candidates(path: str, rows: list[tuple], lines: list[str]) -> list[dict]:
    is_python = rows[0][2] == "python"
    docstrings = python_docstrings(lines) if is_python else {}
    spans = containers(rows)
    functions = [(row[0], row[1]) for row in rows if row[3] in FUNCTIONS]
    found = []
    for start, end, _, symbol_type, name, part in rows:
        if part:
            continue
        if symbol_type in FUNCTIONS:
            nested = any(s <= start and e >= end and e - s > end - start for s, e in spans)
            kind = "method" if nested else "function"
        elif symbol_type in CLASSES and any(s >= start and e <= end for s, e in functions):
            kind = "class"
        else:
            continue
        doc = docstrings.get((name, end)) if is_python else leading_comment(lines, start, end)
        if doc is None:
            continue
        code_start = start if is_python else doc[1] + 1
        query = first_sentence(doc[2], name)
        if query and end - code_start + 1 >= MIN_CODE_LINES[kind]:
            found.append(
                {"path": path, "kind": kind, "query": query, "name": name,
                 "start": code_start, "end": end, "doc": doc[:2]}
            )  # fmt: skip
    return found


def repo_candidates(repo_dir: Path, root: str) -> list[dict]:
    database = sqlite3.connect(f"file:{repo_dir}/.vera/metadata.db?mode=ro", uri=True)
    by_file = defaultdict(list)
    for path, *row in database.execute(
        "SELECT file_path, line_start, line_end, language, symbol_type, symbol_name, part_index"
        " FROM chunks WHERE symbol_name IS NOT NULL ORDER BY file_path, line_start, line_end DESC"
    ):
        by_file[path].append(tuple(row))
    database.close()
    found = []
    for path, rows in by_file.items():
        outside = root and not path.startswith(root.rstrip("/") + "/")
        if rows[0][2] not in LANGUAGES or NON_SOURCE.search(path) or outside:
            continue
        try:
            found += file_candidates(path, rows, read_lines(repo_dir / path))
        except (OSError, UnicodeDecodeError, SyntaxError):
            continue
    repeats = Counter(item["query"].lower() for item in found)
    return [item for item in found if repeats[item["query"].lower()] == 1]


def sample(found: list[dict], rng: random.Random) -> list[dict]:
    picked = []
    for kind, limit in PER_REPO.items():
        pool = [item for item in found if item["kind"] == kind]
        rng.shuffle(pool)
        per_file: Counter = Counter()
        chosen = []
        for item in pool:
            if len(chosen) < limit and per_file[item["path"]] < 2:
                per_file[item["path"]] += 1
                chosen.append(item)
        picked += chosen
    return picked


def build(args: argparse.Namespace) -> None:
    corpus = tomllib.loads(args.corpus.read_text())
    source = Path(corpus["corpus"]["clone_root"])
    if args.out.exists():
        raise SystemExit(f"{args.out} already exists; choose a new directory")
    tasks_dir, repos_dir = args.out / "tasks", args.out / "repos"
    tasks_dir.mkdir(parents=True)
    clone_root = json.dumps(str(repos_dir.resolve()))
    manifest = [f'[corpus]\nversion = 1\ndescription = "Function-level"\nclone_root = {clone_root}\n']
    rng = random.Random(SEED)
    totals: Counter = Counter()
    for repo in corpus["repos"]:
        name = repo["name"]
        picked = sample(repo_candidates(source / name, repo.get("benchmark_root") or ""), rng)
        if len(picked) < 5:
            continue
        shutil.copytree(
            source / name, repos_dir / name, symlinks=True, ignore=shutil.ignore_patterns(".vera")
        )
        by_path = defaultdict(list)
        for item in picked:
            by_path[item["path"]].append(item)
        for path, items in by_path.items():
            lines = read_lines(source / name / path)
            for item in items:
                for index in range(item["doc"][0] - 1, item["doc"][1]):
                    lines[index] = ""
            with (repos_dir / name / path).open("w", encoding="utf-8", newline="") as handle:
                handle.write("\n".join(lines))
        tasks = [
            {
                "id": f"{name}|{index:02}|{item['kind']}",
                "query": item["query"],
                "category": "intent",
                "repo": name,
                "description": item["name"],
                "ground_truth": [
                    {"file_path": item["path"], "line_start": item["start"],
                     "line_end": item["end"], "relevance": 2}
                ],
            }
            for index, item in enumerate(picked)
        ]  # fmt: skip
        (tasks_dir / f"{name}.json").write_text(json.dumps(tasks, indent=2) + "\n")
        manifest.append(
            "[[repos]]\n" + "".join(f"{key} = {json.dumps(value)}\n" for key, value in repo.items())
        )
        totals.update(item["kind"] for item in picked)
    (args.out / "corpus.toml").write_text("\n".join(manifest))
    print(dict(totals), "tasks in", len(manifest) - 1, "repositories")


def reciprocal_rank(result: dict, answer: dict) -> float:
    """Score the exact symbol only: a class around the method does not count."""
    length = answer["line_end"] - answer["line_start"] + 1
    for rank, hit in enumerate(result["results"][:10], 1):
        overlap = (
            min(hit["line_end"], answer["line_end"])
            - max(hit["line_start"], answer["line_start"])
            + 1
        )
        if (
            hit["file_path"] == answer["file_path"]
            and overlap >= 0.8 * length
            and hit["line_end"] - hit["line_start"] + 1 <= length + 15
        ):
            return 1 / rank
    return 0.0


def interval(by_repo: dict[str, list[float]]) -> tuple[float, float]:
    rng = random.Random(1)
    repos = list(by_repo)
    means = []
    for _ in range(3000):
        values = [v for repo in rng.choices(repos, k=len(repos)) for v in by_repo[repo]]
        means.append(sum(values) / len(values))
    means.sort()
    return means[75], means[2924]


def score(args: argparse.Namespace) -> None:
    answers = {
        task["id"]: task["ground_truth"][0]
        for path in sorted((args.out / "tasks").glob("*.json"))
        for task in json.loads(path.read_text())
    }
    runs = []
    for path in args.reports:
        report = json.loads(path.read_text())
        report = report[0] if isinstance(report, list) else report
        results = {task["task_id"]: task for task in report["per_task"]}
        if results.keys() != answers.keys():
            raise SystemExit(f"{path} does not cover the same tasks as {args.out}")
        runs.append((path.stem, results))
    for kind in PER_REPO:
        ids = [task_id for task_id in answers if task_id.endswith("|" + kind)]
        print(f"\n{kind} (n={len(ids)})")
        baseline = {i: reciprocal_rank(runs[0][1][i], answers[i]) for i in ids}
        for label, results in runs:
            ranks = {i: reciprocal_rank(results[i], answers[i]) for i in ids}
            deltas = defaultdict(list)
            for i in ids:
                deltas[i.split("|")[0]].append(ranks[i] - baseline[i])
            low, high = interval(deltas)
            text = sum(
                hit.get("content_chars") or 0 for i in ids for hit in results[i]["results"][:5]
            )
            print(
                f"{label:20} MRR@10 {sum(ranks.values()) / len(ids):.4f}"
                f"  95% [{low:+.4f}, {high:+.4f}]"
                f"  hit@10 {sum(r > 0 for r in ranks.values()) / len(ids):.3f}"
                f"  top-5 text {text / len(ids) / 1000:.1f} KB"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    commands = parser.add_subparsers(required=True)
    make = commands.add_parser("build")
    make.add_argument("--corpus", type=Path, default=Path("eval/semble-corpus.toml"))
    make.add_argument("--out", type=Path, required=True)
    make.set_defaults(run=build)
    compare = commands.add_parser("score")
    compare.add_argument("--out", type=Path, required=True)
    compare.add_argument("reports", type=Path, nargs="+")
    compare.set_defaults(run=score)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
