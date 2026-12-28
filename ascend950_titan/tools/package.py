"""Build a small transfer archive. Never include weights, user data, logs or caches."""
from pathlib import Path
import hashlib
import tarfile


ROOT = Path(__file__).resolve().parents[1]


def package(dest):
    # Explicit allowlist. Include only the standard-library simulator modules
    # used by the training adapter and the original repository license.
    base = ROOT.parent
    files = [base / p for p in ("LICENSE", "supernode_sim/__init__.py", "supernode_sim/fidelity_trace.py",
                                "supernode_sim/fidelity_trace_export.py", "supernode_sim/templates/operator_trace.html")]
    files += [ROOT / p for p in (
        "README.md", "guide.md", ".gitignore", ".gitattributes", "experiment.py", "run.py", "titan_recipe.py",
        "validate_recipe.py", "config/950dt.json", "data/sample.txt", "env/README.md", "env/setup.md", "env/activate.sh",
        "env/check.py", "env/container.sh", "env/runtime.py", "env/LICENSE.torchtitan-npu",
        "env/torchtitan-npu-c787b59e.tgz", "env/torchtitan-npu-c787b59e.tgz.sha256",
        "tools/__init__.py", "tools/weights.py", "tools/weights_manifest.json", "tools/local_weights.py", "tools/package.py",
        "tools/project.py", "tools/simulate.py", "tools/trace_fit.py", "tools/trace_report.html",
        "tools/probe_expert_step.py",
        "tests/test_trace_fit.py", "tests/test_weights.py", "tests/test_local_weights.py",
        "tests/test_pipeline.py",
    )]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest, "w:gz") as bundle:
        for path in files:
            if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(base):
                raise ValueError(f"Not a project file: {path}")
            arc = "a5/" + path.relative_to(base).as_posix()
            info = tarfile.TarInfo(arc)
            info.size = path.stat().st_size
            info.mode = 0o755 if path.suffix == ".sh" else 0o644
            with path.open("rb") as src:
                bundle.addfile(info, src)
    checksum = hashlib.sha256(dest.read_bytes()).hexdigest()
    dest.with_name(dest.name + ".sha256").write_bytes(f"{checksum}  {dest.name}\n".encode())
    print(f"{checksum}  {dest}")


if __name__ == "__main__":
    package(ROOT / "outputs/ascend950_titan.tar.gz")
