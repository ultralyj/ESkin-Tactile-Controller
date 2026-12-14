"""TacDex L40 Phase 1, version 1.0."""

import hashlib
from pathlib import Path


def manifest_sha256():
    package = Path(__file__).resolve().parent
    manifest = package.parent / "SHA256SUMS"
    if manifest.is_file():
        return hashlib.sha256(manifest.read_bytes()).hexdigest()
    # Development checkout. Never combine this fingerprint with a released bundle.
    digest = hashlib.sha256(b"source-tree-v1")
    for folder in (package, package.parents[1] / "tacdex"):
        for path in sorted(folder.glob("*.py")):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()
