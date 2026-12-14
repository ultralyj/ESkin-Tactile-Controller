"""3.3.2. Count independent source scenes, not controller branches or random draws."""
from pathlib import Path
import sys

from .evidence import read, save


def elapsed(root, job):
    state = read(root/(job+"-end.json"))
    if state["stage"] != "finished" or state["supervised_updates"] or state["ppo_updates"]:
        raise ValueError("Expected an isolated, complete action study")
    return state["finished"]-state["start"]


def metrics(root, jobs, stages):
    raw = [r for name in jobs for r in read(root/("batch00" if name == "short" else name)/"pairs.json")]
    early = {r["source"]:r for r in raw if r["stage"] != "late"}
    if len(early) != sum(r["stage"] != "late" for r in raw):
        raise ValueError("Duplicates in first-support set")
    first = {j for j, r in early.items() if r["positives"]}
    results = [r for name in jobs for r in read(root/(name+"_stress")/"summary.json")["by_option"]]
    def robust(n):
        return [(r["source"], r["action"]) for r in results if
                r["action"] in early[r["source"]]["positives"] and r["n"] == 8 and r["gain"] >= n
                and not (r["sham"] or r["loss"] or r["added"])]
    strong = robust(6)
    unique = {s for s, _ in strong}
    all_eight = {s for s, _ in robust(8)}
    if not all_eight <= unique <= first:
        raise ValueError("Unreconciled source count")
    seconds = sum(elapsed(root, name) for name in stages)
    stress_s = sum(elapsed(root, name+"_stress") for name in jobs)
    collect = read(root/"batch00"/"collected.json")["seconds"]
    total = seconds+stress_s
    if not total or not seconds:
        raise ValueError("Missing wall time")
    arms = []
    for j in range(6):
        trials = [r["actions"][j]["repeats"] for r in early.values()]
        arms.append(dict(mode=j, clean=[sum(t[i]["clean"] for t in trials) for i in (0,1)],
                         any_loss=sum(any(y["lost"] for y in t) for t in trials),
                         added=sum(any(y["added"] for y in t) for t in trials),
                         positive=sum(j in row["positives"] for row in early.values()),
                         robust=sum(k == j for _, k in strong)))
    return dict(sources=sorted(early), states=len(raw), trials=12*len(raw), paired_positive=len(first),
                screening_s=seconds, stress_s=stress_s, shared_collection_s=collect,
                initial_per_hour=len(first)*3600/seconds, robust_scenes=len(unique),
                robust_modes=len(strong), all_eight=len(all_eight), verified_per_hour=len(unique)*3600/total,
                with_collection_per_hour=len(unique)*3600/(total+collect), modes=arms,
                covered_by_2_5=len({s for s,k in strong if k in (2,5)}))


def build(root):
    short = metrics(root, ["short"], ["resume"])
    hold = metrics(root, ["hold00", "hold01"], ["hold00", "hold01"])
    if short.pop("sources") != hold.pop("sources"):
        raise ValueError("Training comparison requires identical underlying sources")
    comparison = {k:hold[k]/short[k] for k in
                  ("initial_per_hour", "verified_per_hour", "with_collection_per_hour")}
    declared = read(root/"declared-valid02"/"plan.json")
    rejected = read(root/"gate01"/"result.json")
    if declared["excluded"] != rejected["rejected"] or rejected["passed"]:
        raise ValueError("Inconsistent reduced action study")
    active = declared["positive"]
    rate = active*3600/(hold["screening_s"]+hold["stress_s"])
    reduced = dict(retained=active, per_hour=rate, relative=rate/short["verified_per_hour"])
    return dict(version="3.3.2-R1", source="batch00", role="training_only",
                short=short, hold=hold, relative=comparison, reduced=reduced)


def markdown(out):
    revised = out["reduced"]
    rows = ["# 同一训练池的有效采样效率", "",
            "版本 3.3.2-R1 · 本机单卡仿真 · 只比较动作筛选，不能据此推断完整策略的成功率或训练加速倍数。", "",
            f"**筛选后的修正**　下表的五种动作在训练池中有 {out['hold']['robust_scenes']} 个合格来源，但该版本在[独立检查](gate01/result.json)的 "
            "[239 号场景](valid01-tip239.json)中出现了机器人倾倒。禁用 3、4、5 号后，只保留 "
            f"[{revised['retained']} 个训练来源](declared-valid02/plan.json)。计入原先五种动作的全部筛选和扰动成本，"
            f"折合每小时 {revised['per_hour']:.1f} 个可用来源，约为短时动作的 {revised['relative']:.1f} 倍。"
            "这个比值只计算从已有状态库找训练样本的速度，"
            "不包含独立复验或策略拟合时间。", "",
            "从同一批 512 个地面起步场景中获得 322 个可复验的首次承重状态。每个来源最多计一次。",
            "每个候选必须先有两次干净救回并确认执行器与关节变化。另换 8 条点云流，至少 6 条净增，"
            "不能丢失干净搬运、增加腕端或底盘接触、出现倾倒或基线复跑结论不一致。", "",
            "| 方案 | 起点数 | 双遍筛选耗时 | 重复救回 | 8 流复测耗时 | ≥6/8 合格 | 8/8 合格 | 每小时合格来源 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, name in (("short","短时托举、内收等"), ("hold","转向时保持承重")):
        m = out[k]
        rows.append(f"| {name} | {m['states']} | {m['screening_s']/60:.2f} 分钟 | {m['paired_positive']} | "
                    f"{m['stress_s']/60:.2f} 分钟 | {m['robust_scenes']} | {m['all_eight']} | "
                    f"{m['verified_per_hour']:.1f} |")
    ratios, h = out["relative"], out["hold"]
    rows += ["", f"按双遍筛选与扰动复测实际耗时，合格来源产出率为原方案的 {ratios['verified_per_hour']:.1f} 倍。"
             f"两组如果各计入一次共同采集成本（{h['shared_collection_s']/60:.2f} 分钟），则为 "
             f"{ratios['with_collection_per_hour']:.1f} 倍。",
             "短时方案包含 223 个失稳前快照，没有带来独有正例。新方案改用首次承重，并同时改变控制方式。"
             "收益包含动作能力、采样方式和复验批次安排的共同影响。计时排除中断、人工分析与方案间空闲，"
             "单次实验的旧方案合格基数很小。", "",
             "## 按固定动作比较 322 个训练场景", "",
             "| 模式 | 两遍干净搬运 | 任一遍损失 | 任一遍新增事件 | 重复救回 | 扰动合格 |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in h["modes"]:
        rows.append(f"| {r['mode']} | {r['clean'][0]}、{r['clean'][1]} | {r['any_loss']} | "
                    f"{r['added']} | {r['positive']} | {r['robust']} |")
    rows += ["", f"2、5 号动作合计覆盖 {h['covered_by_2_5']}/{h['robust_scenes']} 个合格来源。"
             "逐例损失包括不同并行槽位间的仿真波动。不同动作的来源可以重合，不能逐行相加。",
             "另见 [逐模式失败分布](hold_analysis01/summary.json) 和 [原始计时与计数](efficiency.json)。"]
    return "\n".join(rows)+"\n"


if __name__ == "__main__":
    root = Path(sys.argv[1])
    data = build(root)
    save(root/"efficiency.json", data)
    with (root/"SAMPLE_EFFICIENCY.md").open("x", encoding="utf8") as f:
        f.write(markdown(data))
