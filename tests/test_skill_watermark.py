"""Check what survives copying a skill and what changes in a marked deliverable."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest


ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skills/supernode-modeling"
SCRIPT = SKILL / "scripts/skill_watermark.py"
SPEC = importlib.util.spec_from_file_location("skill_watermark", SCRIPT)
wm = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(wm)


def cli(*args):
    return subprocess.run(
        [sys.executable, "-I", str(SCRIPT), *map(str, args)],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def test_each_document_has_one_distinct_nonrendering_source_comment():
    paths = list(wm.documents())
    result = wm.check(paths)
    assert not result["errors"]
    assert len(result["watermarks"]) == len(paths)
    assert len({hit["marker"] for hit in result["watermarks"]}) == len(paths)
    for path, hit in zip(paths, result["watermarks"], strict=True):
        assert hit["source"] == path.relative_to(SKILL).as_posix()
        line = path.read_text(encoding="utf-8").splitlines()[hit["line"] - 1]
        assert line == f"<!-- {hit['marker']} -->"


def test_recognizes_renamed_copy_and_unmarked_reflowed_excerpt_separately(tmp_path):
    ref = SKILL / "references/training.md"
    renamed = tmp_path / "another skill.md"
    renamed.write_bytes(ref.read_bytes())
    paragraph = next(
        line
        for line in ref.read_text(encoding="utf-8").splitlines()
        if len(line) >= 140 and line.count(" ") > 3
    )
    wrapped = paragraph.upper().replace("，", " ").replace("`", "")
    excerpt = tmp_path / "nested" / "摘录.txt"
    excerpt.parent.mkdir()
    excerpt.write_text(
        "\n".join(wrapped[i : i + 19] for i in range(0, len(wrapped), 19)),
        encoding="utf-8",
    )
    before = {path: path.read_bytes() for path in (renamed, excerpt)}
    run = cli("check", tmp_path)
    assert run.returncode == 0, run.stderr
    result = json.loads(run.stdout)
    assert result["scanned"] == 2 and not result["errors"]
    assert [(Path(r["file"]), r["source"]) for r in result["watermarks"]] == [
        (renamed, "references/training.md")
    ]
    matches = [r for r in result["text_matches"] if Path(r["file"]) == excerpt]
    assert len(matches) == 1 and matches[0]["source"] == "references/training.md"
    assert len({r["text"] for r in matches[0]["samples"]}) == 2
    assert all(path.read_bytes() == content for path, content in before.items())


def test_repetition_common_terms_and_unknown_id_do_not_establish_reuse(tmp_path):
    _, samples = wm.reference_index()
    sample = next(key for key, value in samples.items() if value)
    path = tmp_path / "notes.md"
    path.write_text(
        "TTFT TPOT HCCL 训练 推理 HBM 吞吐量 超节点\n"
        + (sample + "\n") * 6
        + f"<!-- {wm.PREFIX}{'0' * 32} -->",
        encoding="utf-8",
    )
    run = cli("check", path)
    assert run.returncode == 1, run.stderr
    result = json.loads(run.stdout)
    assert (
        not result["watermarks"] and not result["text_matches"] and not result["errors"]
    )


@pytest.mark.parametrize(
    ("name", "body"),
    [
        ("report.md", "\ufeff# 模拟结果\r\n\r\nTTFT 1.0 ms\r\n"),
        ("report.html", "<!doctype html><html><body>TTFT 1.0 ms</body></html>"),
        ("chart.svg", '<svg xmlns="http://www.w3.org/2000/svg"><text>HBM</text></svg>'),
        ("topology.mmd", "flowchart LR\n    A --> B\n"),
    ],
)
def test_stamp_only_appends_a_comment_once_and_preserves_original_bytes(
    tmp_path, name, body
):
    report = tmp_path / name
    data = body.encode("utf-8")
    report.write_bytes(data)
    assert wm.stamp(report)
    marked = report.read_bytes()
    assert marked.startswith(data)
    assert not wm.stamp(report)
    assert report.read_bytes() == marked
    suffix = marked[len(data) :].decode()
    if name.endswith(".mmd"):
        assert suffix.strip().startswith("%% ")
    else:
        assert suffix.strip().startswith("<!-- ") and suffix.strip().endswith(" -->")
    if name.endswith(".svg"):
        assert ET.tostring(ET.fromstring(marked)) == ET.tostring(ET.fromstring(data))
    if "\r\n" in body:
        assert "\n" not in suffix.replace("\r\n", "")
    result = wm.check([report])
    assert [r["source"] for r in result["watermarks"]] == ["report"]
    assert not result["text_matches"]


def test_no_writes_to_inputs_and_no_clean_result_on_read_error(tmp_path):
    for name in ("scenario.yaml", "result.json", "metrics.csv"):
        path = tmp_path / name
        path.write_bytes(b"{}")
        with pytest.raises(ValueError):
            wm.stamp(path)
        assert path.read_bytes() == b"{}"
    invalid = tmp_path / "broken.md"
    invalid.write_bytes(b"\xff\x00")
    run = cli("check", tmp_path, tmp_path / "missing.md")
    assert run.returncode == 2
    assert len(json.loads(run.stdout)["errors"]) == 2
    with pytest.raises(ValueError):
        wm.stamp(invalid)
    assert invalid.read_bytes() == b"\xff\x00"


def test_standalone_topology_comment_survives_parent_skill_delivery(tmp_path):
    source = "subskills/supernode-topology/SKILL.md"
    comment = (SKILL / source).read_text(encoding="utf-8").strip().splitlines()[-1]
    diagram = tmp_path / "topology.mmd"
    diagram.write_text(
        "flowchart LR\n    A --> B\n%% " + comment[4:-3].strip(), encoding="utf-8"
    )
    assert not wm.stamp(diagram)
    assert [hit["source"] for hit in wm.check([diagram])["watermarks"]] == [source]


def test_skill_script_marks_only_its_report_automatically(tmp_path):
    script = SKILL / "scripts/build_runtime_calibration.py"
    data = SKILL / "assets/runtime-calibration.synthetic.json"
    run = subprocess.run(
        [sys.executable, str(script), str(data), "-o", str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
    )
    assert run.returncode == 0, run.stderr
    result = wm.check(list(tmp_path.iterdir()))
    assert not result["errors"]
    assert [Path(hit["file"]) for hit in result["watermarks"]] == [
        tmp_path / "report.md"
    ]
    assert not wm.stamp(tmp_path / "report.md")


def test_engine_outputs_only_gain_skill_provenance_at_delivery(tmp_path):
    output = tmp_path / "demo"
    run = subprocess.run(
        [
            sys.executable,
            "-m",
            "supernode_sim",
            "simulate",
            "examples/demo_inference.yaml",
            "-o",
            str(output),
        ],
        cwd=ROOT,
        capture_output=True,
    )
    assert run.returncode == 0, run.stderr
    report = output / "report.md"
    assert not wm.check([report])["watermarks"]
    before = {file: file.read_bytes() for file in output.iterdir() if file.is_file()}
    stamp = cli("stamp", report)
    assert stamp.returncode == 0, stamp.stderr
    assert [
        path for path, content in before.items() if path.read_bytes() != content
    ] == [report]
    assert wm.check([report])["watermarks"][0]["source"] == "report"
