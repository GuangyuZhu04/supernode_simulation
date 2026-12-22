"""Reproduce or unpack the pinned, source-only TorchTitan-NPU runtime."""

import argparse
import gzip
import hashlib
import io
import tarfile
import tempfile
from pathlib import Path, PurePosixPath


COMMIT = "c787b59ed6e3bb33f8c85a4d28cac0c659606e39"
SOURCE_SHA256 = "95bc102f29cab16d4b40ce9651e80373cec0fe2564049a8e9fcc7a56fa9e1176"
HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / f"torchtitan-npu-{COMMIT[:8]}.tgz"
CHECKSUM = ARCHIVE.with_suffix(".tgz.sha256")
RUNTIME = HERE.parent / ".runtime" / "torchtitan-npu"


def include(name):
    if name in {"LICENSE", "pyproject.toml", "requirements.txt"}:
        return True
    if not name.startswith("torchtitan_npu/") or not name.endswith(".py"):
        return False
    return not name.removeprefix("torchtitan_npu/").startswith((
        "tools/", "models/gemma3/", "models/qwen", "override/qwen",
        "models/deepseek_v3_2/", "override/deepseek_v3_2/",
        # This optional V4 backend has a separate license. V4.1 uses AscendC.
        "ops/pypto_pro/", "override/deepseek_v4/lightning_indexer/pypto_pro.py",
    ))


def repack(source):
    """Use the original tarball as input. No remote code is executed."""
    raw = source.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError(f"Source archive mismatch. Expected commit {COMMIT} from codeload.github.com")
    prefix = f"torchtitan-npu-{COMMIT}/"
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as upstream, \
            ARCHIVE.open("wb") as out, gzip.GzipFile(filename="", mode="wb", fileobj=out, mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode="w|", format=tarfile.PAX_FORMAT) as bundled:
        for original in sorted(upstream.getmembers(), key=lambda member: member.name):
            name = original.name.removeprefix(prefix)
            if not original.isfile() or not include(name):
                continue
            entry = tarfile.TarInfo(name)
            entry.size = original.size
            bundled.addfile(entry, upstream.extractfile(original))
    digest = hashlib.sha256(ARCHIVE.read_bytes()).hexdigest()
    CHECKSUM.write_bytes(f"{digest}  {ARCHIVE.name}\n".encode("ascii"))


def read_bundle():
    raw = ARCHIVE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CHECKSUM.read_text(encoding="ascii").split()[0]:
        raise ValueError(f"Bundled runtime checksum mismatch: {ARCHIVE}")
    files = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as package:
        for member in package:
            path = PurePosixPath(member.name)
            if (not member.isfile() or not include(member.name) or path.is_absolute()
                    or ".." in path.parts or "\\" in member.name or ":" in member.name or path in files):
                raise ValueError(f"Unsafe or unexpected member: {member.name}")
            files[path] = package.extractfile(member).read()
    for name in ("LICENSE", "torchtitan_npu/train.py", "torchtitan_npu/models/deepseek_v4_1/config_registry.py"):
        if PurePosixPath(name) not in files:
            raise ValueError(f"Missing runtime member: {name}")
    return files


def install(files, target):
    """Publish a complete tree atomically, including on a shared mount."""
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as temp:
            stage = Path(temp) / "source"
            for name, data in files.items():
                dest = stage / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
            try:
                stage.rename(target)
            except OSError:
                if not target.is_dir():  # Another launcher may have finished first.
                    raise
    for name, data in files.items():
        dest = target / name
        if dest.is_symlink() or not dest.is_file() or dest.read_bytes() != data:
            raise ValueError(f"Cached file changed: {dest}. Move {target} aside and activate again.")
    expected = {str(name) for name in files}
    unexpected = [p for p in target.rglob("*.py") if p.relative_to(target).as_posix() not in expected]
    if unexpected:
        raise ValueError(f"Unexpected source in {target}: {unexpected[0]}. Move that cache aside and activate again.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repack", type=Path, help="rebuild the bundled archive from the pinned GitHub tarball")
    parser.add_argument("--verify", action="store_true", help="check the bundle without unpacking")
    args = parser.parse_args()
    if args.repack:
        repack(args.repack)
    files = read_bundle()
    if args.verify or args.repack:
        print(f"{ARCHIVE.name}  SHA256 OK  {len(files)} files")
    else:
        install(files, RUNTIME)


if __name__ == "__main__":
    main()
