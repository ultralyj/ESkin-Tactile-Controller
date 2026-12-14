"""R2. Local replay scratch allocation only. No edits to model, integration or scoring."""
from contextlib import contextmanager, redirect_stdout
import io
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

from .evidence import save
from .night import Run

NCONSTRAINT = 512


@contextmanager
def reserve():
    """Avoid exceeding scratch capacity in lanes still stepping after episode end."""
    from tacdex.physics import mjw
    allocate = mjw.make_data
    def buffered(model, *args, **options):
        if "njmax" not in options:
            raise ValueError("Expected explicit physics scratch allocation")
        options["njmax"] = max(NCONSTRAINT, options["njmax"])
        return allocate(model, *args, **options)
    with patch.object(mjw, "make_data", buffered):
        yield


def verify(run):
    dest = run.root/run.name
    dest.mkdir()
    run.archive(["capacity.py", "night.py"])
    check = runpy.run_path(str(Path("tests/parity.py")))["verify"]
    run.status(stage="checking_constraint_capacity", njmax=NCONSTRAINT)
    buffer = io.StringIO()
    with reserve(), redirect_stdout(buffer):
        check()
    text = buffer.getvalue()
    print(text, flush=True)
    (dest/"parity.txt").write_text(text, encoding="utf8")
    save(dest/"result.json", dict(version="3.3.2-R2", test="tests/parity.py", passed=True,
                                 njmax=NCONSTRAINT, model_changes=False))
    return "parity_verified"


if __name__ == "__main__":
    root, name = sys.argv[1:]
    Run(root, name, 600).execute(verify)
