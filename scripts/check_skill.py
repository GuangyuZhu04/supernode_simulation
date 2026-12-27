"""Check the two published skill entry points and their local documentation links."""
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

import yaml


ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skills/supernode-modeling"


def check_entrypoint(folder: Path) -> None:
    path = folder / "SKILL.md"
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n") or "\n---\n" not in text[4:]:
        raise ValueError(f"{path}: missing YAML front matter")
    meta = yaml.safe_load(text[4:].split("\n---\n", 1)[0])
    if meta.get("name") != folder.name or not meta.get("description", "").strip():
        raise ValueError(f"{path}: check skill name and description")
    agent = folder / "agents/openai.yaml"
    interface = yaml.safe_load(agent.read_text(encoding="utf-8"))["interface"]
    if f"${folder.name}" not in interface["default_prompt"]:
        raise ValueError(f"{agent}: default prompt must reference ${folder.name}")


def main() -> None:
    check_entrypoint(SKILL)
    check_entrypoint(SKILL / "subskills/supernode-topology")
    missing = []
    for path in sorted(SKILL.rglob("*.md")):
        text = path.read_text(encoding="utf-8")
        for target in re.findall(r"\[[^\]]*\]\(([^)\s]+)\)", text):
            link = urlsplit(target)
            if link.scheme or link.netloc or not link.path:
                continue
            if not (path.parent / unquote(link.path)).exists():
                missing.append(f"{path.relative_to(ROOT)}: missing {target}")
    if missing:
        raise SystemExit("\n".join(missing))
    print("Skill entry points and local links OK")


if __name__ == "__main__":
    main()
