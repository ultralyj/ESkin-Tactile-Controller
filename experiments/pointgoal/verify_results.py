"""Check selected published counts without MuJoCo or training checkpoints."""
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "evidence"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(actual, expected):
    if actual != expected:
        raise ValueError(f"{actual!r} != {expected!r}")


def main():
    for path in DATA.rglob("*.json"):
        read(path)
    ab, grip, terminal, damping = [
        read(p) for p in sorted(DATA.glob("l40/*/finished.json"))
    ]
    for group in ("A", "B"):
        check(ab["comparisons"]["fixed"][group]["counts"]["armor_carry"], 1)
        unseen = ab["comparisons"]["unseen"][group]["counts"]
        check([unseen[k] for k in ("armor_carry", "airborne", "dropped")], [0, 20, 19])
    check([grip["frozen"][key]["unseen"]["counts"]["armor_transport"]
           for key in ("original", "narrow")], [7, 12])
    check([terminal["ppo_updates"], damping["ppo_updates"]], [0, 0])
    check(read(DATA / "v32/learning.json")["fit"]["updates"], 256)
    check(read(DATA / "v33/RUN_LEDGER.json")["counts"],
          dict(teacher_supervised=16128, student_supervised=67584, ppo=0))
    repeat = [row["scores"] for row in read(DATA / "v34/summary.json")["stages"]
              if row["stage"] == "repeat"]
    check(len(repeat), 18)
    for key, expected in zip(("(0.0, 0)", "(0.0, 4)", "(-1.0, 0)"),
                             ([135, 2, 1186], [132, 2, 1185], [137, 2, 1179])):
        check([sum(row[key][metric] for row in repeat)
               for metric in ("clean", "settled", "dropped")], expected)
    with (DATA / "v35/batches.csv").open(encoding="utf-8") as f:
        batches = list(csv.DictReader(f))
    check(len({(b["run"], b["iteration"]) for b in batches}), 313)
    check(Counter(b["run"][0] for b in batches), dict(a=122, b=120, c=65, d=6))
    for index, near, moving in [(-1, 22, 32583), (0, 20, 32403), (3, 22, 32503), (6, 21, 32588)]:
        metrics = read(DATA / f"v35/val{index:04d}.json")["metrics"]
        keys = ("n", "near", "tail", "drop", "moving_both", "moving_samples", "skin80")
        check([metrics[k] for k in keys], [512, near, int(index >= 0), 249, 0, moving, 0])
    check([metrics["both"], metrics["samples"]], [122, 71532])
    print("OK: L40, v3.2 fit, v3.3 updates, v3.4 repeat, v3.5 batches and d01")


if __name__ == "__main__":
    main()
