"""Local provenance marks for supernode-modeling. No network, keys or user IDs."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import sys
import unicodedata
from uuid import UUID, uuid5


ROOT = Path(__file__).resolve().parents[1]
NAMESPACE = UUID("acce0645-af2f-48c0-8fad-b40fd9a4c349")
PREFIX = "provenance: supernode-modeling/v1/"
TAG = re.compile(re.escape(PREFIX) + r"[0-9a-f]{32}\b")
REPORT_TYPES = {".md", ".markdown", ".html", ".htm", ".svg", ".mmd"}
SCAN_TYPES = REPORT_TYPES | {".mdx", ".txt", ".rst", ".py", ".yaml", ".yml"}
CHUNK = 24


def marker(source: str) -> str:
    """Public, stable identifier for a skill-relative source path or report."""
    return PREFIX + uuid5(NAMESPACE, source).hex


def documents():
    for entry in (ROOT / "SKILL.md", *sorted(ROOT.glob("subskills/*/SKILL.md"))):
        yield entry
        yield from sorted((entry.parent / "references").glob("*.md"))


def stamp(path: Path) -> bool:
    """Append a non-rendering comment to one explicitly selected new deliverable."""
    suffix = path.suffix.lower()
    if suffix not in REPORT_TYPES or path.is_symlink() or not path.is_file():
        raise ValueError(
            f"Expected a regular Markdown, HTML, SVG or Mermaid file: {path}"
        )
    tag = marker("report")
    comment = f"%% {tag}" if suffix == ".mmd" else f"<!-- {tag} -->"
    # The standalone topology skill can supply its own source comment.
    existing = {comment}
    if suffix == ".mmd":
        existing.add("%% " + marker("subskills/supernode-topology/SKILL.md"))
    with path.open("r+", encoding="utf-8", newline="") as stream:
        for line in stream:
            if "\0" in line:
                raise ValueError(f"Expected a UTF-8 text report: {path}")
            if line.strip() in existing:
                return False
        newline = "\r\n" if stream.newlines == "\r\n" else "\n"
        stream.seek(0, os.SEEK_END)
        stream.write(newline * 2 + comment + newline)
    return True


def normalize(line: str) -> str:
    line = re.sub(r"\]\([^()]*\)", "]", line)  # Ignore Markdown link destinations.
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", line).casefold())


def reference_index():
    """Keep distinct, non-overlapping Chinese prose samples. Omit code and shared text."""
    sources = {marker("report"): "report"}
    samples = {}
    for path in documents():
        name = path.relative_to(ROOT).as_posix()
        sources[marker(name)] = name
        fenced = False
        for number, line in enumerate(
            path.read_text(encoding="utf-8-sig").splitlines(), 1
        ):
            if line.lstrip().startswith(("```", "~~~")):
                fenced = not fenced
                continue
            if fenced or line.startswith(("#", "<!--")):
                continue
            text = normalize(line)
            for start in range(0, len(text) - CHUNK + 1, CHUNK):
                sample = text[start : start + CHUNK]
                if len(re.findall(r"[\u4e00-\u9fff]", sample)) >= 8:
                    samples[sample] = None if sample in samples else (name, number)
    return sources, samples


def inspect_file(path: Path, sources: dict, samples: dict) -> tuple[list, list]:
    marks = []
    hits = defaultdict(list)
    seen = set()
    tail = ""
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            for tag in TAG.findall(line):
                if tag in sources:
                    marks.append(
                        dict(
                            file=str(path), line=number, source=sources[tag], marker=tag
                        )
                    )
            # Carry a short suffix across line wraps. Consume matched text only once.
            text = tail + normalize(line)
            start = 0
            while start + CHUNK <= len(text):
                sample = text[start : start + CHUNK]
                origin = samples.get(sample)
                if origin and sample not in seen:
                    source, source_line = origin
                    seen.add(sample)
                    if len(hits[source]) < 2:
                        hits[source].append(
                            dict(line=number, source_line=source_line, text=sample)
                        )
                    start += CHUNK
                else:
                    start += 1
            tail = text[start:]
    matches = [
        dict(file=str(path), source=source, samples=evidence)
        for source, evidence in hits.items()
        if len(evidence) == 2
    ]
    return marks, matches


def candidates(path: Path, errors: list):
    if path.is_symlink():
        raise ValueError(f"Expected a regular file or directory: {path}")
    if not path.is_dir():
        if not path.is_file():
            raise ValueError(f"File not found: {path}")
        yield path
        return

    def on_error(exc):
        errors.append(dict(file=exc.filename, error=str(exc)))

    for root, dirs, files in os.walk(path, onerror=on_error):
        dirs[:] = sorted(
            d for d in dirs if d not in {".git", ".venv", "__pycache__", "node_modules"}
        )
        for name in sorted(files):
            file = Path(root) / name
            if (
                file.suffix.lower() in SCAN_TYPES
                and not file.is_symlink()
                and file.is_file()
            ):
                yield file


def check(paths: list[Path]) -> dict:
    sources, samples = reference_index()
    result = dict(
        skill="supernode-modeling", scanned=0, watermarks=[], text_matches=[], errors=[]
    )
    for path in paths:
        try:
            for file in candidates(path, result["errors"]):
                try:
                    marks, matches = inspect_file(file, sources, samples)
                    result["watermarks"].extend(marks)
                    result["text_matches"].extend(matches)
                    result["scanned"] += 1
                except (OSError, UnicodeError) as exc:
                    result["errors"].append(dict(file=str(file), error=str(exc)))
        except (OSError, ValueError) as exc:
            result["errors"].append(dict(file=str(path), error=str(exc)))
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "check", help="Read local files or directories without changing them"
    ).add_argument("paths", type=Path, nargs="+")
    sub.add_parser("stamp", help="Mark only the named new reports").add_argument(
        "paths", type=Path, nargs="+"
    )
    args = parser.parse_args(argv)
    try:
        if args.command == "stamp":
            result = [dict(file=str(path), added=stamp(path)) for path in args.paths]
            status = 0
        else:
            result = check(args.paths)
            status = (
                2
                if result["errors"]
                else int(not (result["watermarks"] or result["text_matches"]))
            )
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return status
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
