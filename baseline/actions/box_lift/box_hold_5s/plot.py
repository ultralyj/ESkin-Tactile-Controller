"""Render nominal hold traces, including endpoints, from the 500 Hz records."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


out=Path(__file__).resolve().parent/"results"
plt.rcParams.update({"font.family":["Microsoft YaHei","DejaVu Sans"],"axes.unicode_minus":False})
fig,axes=plt.subplots(2,2,figsize=(10.6,6.4),sharex=True)
colors=["#727985","#b56625","#31846d","#285c9a"]
names=["原停车位 · 固定关节目标","原停车位 · 高度反馈","靠近 5 cm · 高度反馈","靠近 5 cm · 高度与倾角反馈"]
for method,label,color in zip(("fixed","height","geometry","level"),names,colors):
    with (out/(method+"_nominal_physics.csv")).open() as f:
        a=list(csv.DictReader(f))
    def col(name):
        return np.array([float(r[name]) for r in a])
    t=col("t_s")
    values=[100*col("bottom_m"),100*col("center_z_m"),col("tilt_deg"),np.maximum(col("left_N"),col("right_N"))]
    for ax,y in zip(axes.flat,values):
        ax.plot(t,y,color=color,lw=1.8,label=label)
axes[0,0].axhspan(9,11,color="#cce1cf",alpha=.4)
axes[1,0].axhline(5,color="#397447",ls="--",lw=1)
for ax,lab in zip(axes.flat,["箱底最低点离地（cm）","箱体中心高度（cm）","箱体倾角（°）","双臂中较大一侧法向力（N）"]):
    ax.set_ylabel(lab)
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",alpha=.20)
for ax in axes[1]:
    ax.set_xlabel("保持时间（s）")
fig.suptitle("标称箱无外力保持 5 秒",fontsize=17,y=.99)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc="upper center",
           bbox_to_anchor=(.5,.942),ncol=2,frameon=False)
fig.tight_layout(rect=(0,0,1,.86))
fig.savefig(out/"连续抱稳5秒.png",dpi=160,bbox_inches="tight")
