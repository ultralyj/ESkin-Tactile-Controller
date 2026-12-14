"""Phase 1 v1.0. Build the Linux upload on Windows or Linux."""

import argparse
import gzip
import hashlib
import io
import os
from pathlib import Path
import tarfile
import tempfile


PHASE = Path(__file__).resolve().parent
PROJECT = PHASE.parents[1]
NAME = "phase1-v1.0"
FALLBACK = PROJECT.parent / "eskin-l40-v1/runs/round3-ab-25545/A/train/checkpoints/iter_0000035.pt"
FALLBACK_SHA = "ee2fc2f0ef10591358c6eaac2b774c4571f460987302d39e5cda8cf432e5b4de"


def payload():
    files = {"fallback/" + FALLBACK.name: FALLBACK, "requirements.lock": PROJECT / "requirements.lock",
             "tests/audit_carry.py": PROJECT / "tests/audit_carry.py"}
    for directory, patterns in (
        (PROJECT / "assets", ("*.xml", "*.STL", "*.stl")),
        (PROJECT / "tacdex", ("*.py",)),
        (PHASE, ("*.py", "*.md", "*.sh", "*.sbatch")),
    ):
        for pattern in patterns:
            for path in directory.rglob(pattern):
                files[path.relative_to(directory.parent).as_posix()] = path
    for key in ("phase1/run.py", "phase1/submit.sh", "phase1/run.sbatch", "phase1/collect.py",
                "assets/robot_tactile.xml", "assets/scene_tactile.xml", "tacdex/cartesian.py"):
        if key not in files:
            raise FileNotFoundError(key)
    if sum(key.lower().endswith(".stl") for key in files) != 34:
        raise ValueError("Expected 34 robot meshes")
    checksums = []
    for name, path in sorted(files.items()):
        data = path.read_bytes()
        if path.suffix in (".sh", ".sbatch", ".py", ".md"):
            data = data.replace(b"\r\n", b"\n")
        digest = hashlib.sha256(data).hexdigest()
        if path == FALLBACK and digest != FALLBACK_SHA:
            raise ValueError("Wrong 25545 A checkpoint")
        checksums.append(f"{digest}  {name}\n")
        yield name, data
    yield "SHA256SUMS", "".join(checksums).encode()


def build(output):
    output = Path(output)
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        with temp.open("wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as gz:
            with tarfile.open(fileobj=gz, mode="w|") as archive:
                for name, data in payload():
                    entry = tarfile.TarInfo(f"{NAME}/{name}")
                    entry.mode = 0o755 if name.endswith((".sh", ".sbatch")) else 0o644
                    entry.size = len(data)
                    archive.addfile(entry, io.BytesIO(data))
        os.replace(temp, output)
    finally:
        temp.unlink(missing_ok=True)
    print(hashlib.sha256(output.read_bytes()).hexdigest(), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=PROJECT / f"{NAME}.tar.gz")
    build(parser.parse_args().out)
