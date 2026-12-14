"""TacDex 搬箱实验单 v1.0：生成、执行、校验读回历史中心作业 25545。"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile


VERSION = "1.0"
JOB = "25545"
TASK = "tacdex-box-carry"
BRANCHES = ("baseline", "A", "B")
METRICS = ("armor_carry", "armor_transport", "airborne", "dropped", "chassis_touched", "endpoint_loaded")
SPLITS = {"fixed": (24, range(8, 16)), "unseen": (96, range(32, 64))}
FILES = ("experiment.json", "finished.json")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def write_new(path, data):
    """Publish a complete file once. Identical retries may reuse their output."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        name = tmp.name
        try:
            tmp.write(data)
        except BaseException:
            tmp.close()
            Path(name).unlink()
            raise
    try:
        try:
            os.link(name, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"目标已存在且内容不同，请选择新的输出路径：{path}")
    finally:
        Path(name).unlink()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def make_order(inputs):
    config = json.loads(inputs["experiment.json"])
    return {
        "version": VERSION,
        "task": TASK,
        "operation": "recount_archived_carry_cases",
        "source_slurm_job_id": JOB,
        "inputs_sha256": {name: digest(data) for name, data in inputs.items()},
        "resume_sha256": config["resume_sha256"],
        "seed": config["seed"],
        "source_branch_iterations": {"start": config["first_iteration"], "end": config["final_iteration"]},
        "branches": list(BRANCHES),
        "primary_metric": "armor_carry",
        "metrics": list(METRICS),
        "case_ids": {split: list(ids) for split, (_, ids) in SPLITS.items()},
    }


def recount(archive):
    scores = {}
    for split, (full_size, case_ids) in SPLITS.items():
        groups = archive["comparisons"][split]
        split_scores = {}
        for branch in BRANCHES:
            group = groups[branch]
            rows = group["cases"]
            context = f"{split}/{branch}"
            ids = [row["case"] for row in rows]
            require(all(type(i) is int for i in ids) and sorted(ids) == list(case_ids),
                    f"{context} 工况编号重复、缺失或越界")
            require(group["full_split_cases"] == full_size and group["carry_cases"] == len(ids),
                    f"{context} 分母不符")
            counts = {}
            true_ids = {}
            for key in METRICS:
                require(all(type(row[key]) is bool for row in rows), f"{context}/{key} 含非布尔值")
                true_ids[key] = sorted(row["case"] for row in rows if row[key])
                counts[key] = len(true_ids[key])
                require(type(group["counts"][key]) is int and counts[key] == group["counts"][key],
                        f"{context}/{key} 汇总与逐条记录不符")
            split_scores[branch] = {"carry_cases": len(ids), "counts": counts, "true_case_ids": true_ids}
        scores[split] = split_scores
    return scores


def render_report(scores, run, result_sha):
    location = f"Slurm 作业 {run['slurm_job_id']}" if run["slurm_job_id"] else "本地离线进程"
    lines = [
        "# TacDex 搬箱离线评测", "", f"版本 {VERSION}。历史数据来自中心作业 {JOB}。本次由{location}重算，无新增 PPO 更新。",
        "", "| 工况 | 方案 | 搬运工况数 | 严格成功 | 达到运输条件 | 离地 | 掉箱 | 底盘接触 | 腕端受力 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for split in SPLITS:
        for branch in BRANCHES:
            entry = scores[split][branch]
            cells = [split, branch, entry["carry_cases"], *(entry["counts"][key] for key in METRICS)]
            lines.append("| " + " | ".join(map(str, cells)) + " |")
    a = scores["unseen"]["A"]
    base = scores["unseen"]["baseline"]
    gained = sorted(set(a["true_case_ids"]["armor_transport"]) - set(base["true_case_ids"]["armor_transport"]))
    lines += ["", f"未见搬运工况中，A 相比 baseline 新达到运输条件的工况编号为 {gained}。"
              f"A 和 baseline 的严格成功数分别为 {a['counts']['armor_carry']} 和 {base['counts']['armor_carry']}。",
              "", f"结果文件 SHA-256 为 `{result_sha}`。"]
    return ("\n".join(lines) + "\n").encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "run", "read"):
        cmd = commands.add_parser(action)
        cmd.add_argument("--archive", type=Path, required=True, help="历史 25545 的归档目录")
        cmd.add_argument("--order", type=Path, required=True)
        if action != "prepare":
            cmd.add_argument("--result", type=Path, required=True)
        if action == "read":
            cmd.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    try:
        inputs = {name: (args.archive / name).read_bytes() for name in FILES}
        expected_order = make_order(inputs)
        if args.action == "prepare":
            write_new(args.order, json_bytes(expected_order))
            print(args.order)
            return
        order_bytes = args.order.read_bytes()
        require(json_bytes(json.loads(order_bytes)) == json_bytes(expected_order), "实验单与当前归档或任务定义不符")
        scores = recount(json.loads(inputs["finished.json"]))
        payload = {"version": VERSION, "task": TASK, "order_sha256": digest(order_bytes),
                   "source_slurm_job_id": JOB, "scores": scores}
        if args.action == "run":
            job_id = os.environ.get("SLURM_JOB_ID")
            if job_id:
                require(job_id.isdecimal(), "SLURM_JOB_ID 应为数字")
            payload["execution"] = {"operation": "archive_replay", "slurm_job_id": job_id or None}
            result_bytes = json_bytes({"payload": payload, "payload_sha256": digest(json_bytes(payload))})
            write_new(args.result, result_bytes)
            print(args.result)
            return
        result_bytes = args.result.read_bytes()
        result = json.loads(result_bytes)
        received = result["payload"]
        require(result["payload_sha256"] == digest(json_bytes(received)), "结果指纹不符")
        execution = received["execution"]
        job_id = execution["slurm_job_id"]
        require(job_id is None or (isinstance(job_id, str) and job_id.isdecimal()), "作业编号无效")
        payload["execution"] = {"operation": "archive_replay", "slurm_job_id": job_id}
        require(json_bytes(received) == json_bytes(payload), "结果与实验单或逐工况复算不一致")
        write_new(args.report, render_report(scores, execution, digest(result_bytes)))
        print(args.report)
    except (OSError, TypeError, KeyError, ValueError) as exc:
        parser.exit(1, f"离线评测失败：{exc}\n")


if __name__ == "__main__":
    main()
