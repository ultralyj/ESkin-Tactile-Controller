"""3.4.2-r1. Render a time-aligned MuJoCo replay without overwriting artifacts."""
import argparse
import csv
import json
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from harbor.teacher_v33.film_students import draw_goal
from tacdex.model import build_model
from .audit_night import digest, require


WHITE, MUTED, BG = "#eff4f7","#aabfd0","#0b1b27"
MINT, AMBER, BLUE, RED = "#66e0c4","#ffca72","#80b7ff","#ff8a73"
W,H = 1280,720
FONTS = {n:ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc",n) for n in (15,16,17,18,20,22,24,26,28)}
CHANNELS = ("error_m","height_m","speeds","forearm_N","fresh","changed","dropped","qpos","armor_impulse_Ns",
            "tipped","chassis_hit_50hz","wrist_end_N")


def check_output(source, branch, base, preview):
    protected = {p.resolve() for src in (source,branch) if src is not None
                 for p in (src,src.with_suffix(".json"),src.with_suffix(".npz"))}
    for ext in ((".png",) if preview is not None else (".mp4",".csv",".json")):
        path = base.with_suffix(ext)
        if path.resolve() in protected or path.exists() or path.is_symlink():
            raise FileExistsError(path)


def load(archive,i,branch=None,lane=None):
    with np.load(archive) as data:
        require(0 <= i < len(data["steps"]), "case out of range")
        v = {k:data[k][i].copy() for k in ("size","goal","rotation")}
        v.update({k:data[k][:,i].copy() for k in CHANNELS})
        n = int(data["steps"][i])
        first = int(data["first_end"][i])
    if branch:
        with np.load(branch) as b:
            require("source_sha" in b and str(b["source_sha"].item())==digest(archive),
                    "branch belongs to another trajectory")
            require(lane is not None and 0 <= lane < len(b["source"]), "lane out of range")
            require(int(b["source"][lane])==i and int(b["at"][lane])==first,"wrong arrival")
            n = first+int(b["valid"][:,lane].sum())
            for k in CHANNELS:
                v[k][first:n] = b[k][:n-first,lane]
    a = v["armor_impulse_Ns"]
    arms = a[:,:2]+a[:,2:4]
    v["support"] = (arms[:,:,0]>2e-5).all(1) & (arms[:,:,1]>0).all(1) & (v["height_m"]>.05)
    v["vertical"] = arms[:,:,1]/.02
    v["quiet"] = (v["speeds"] < [.03,.1,.03,.1]).all(1)
    v["goal_ok"] = v["error_m"]<.02
    good = v["quiet"] & v["goal_ok"] & v["support"]
    run = 0
    streak = []
    for flag in good:
        run = run+1 if flag else 0
        streak.append(run)
    v["streak"] = np.asarray(streak)
    v["first"] = first if v["goal_ok"][first-1] else None
    v["n"] = n
    return v


def camera(v,begin,end):
    cam = mj.MjvCamera()
    q = v["qpos"][begin:end]
    direction = (q[:,-7:-5]-q[:,:2]).mean(0)
    azimuth = np.degrees(np.arctan2(direction[1],direction[0]))
    cam.azimuth,cam.elevation = float(azimuth+106), -17.
    cam.distance = 2.27
    cam.lookat[:] = [*(.39*q[:,:2]+.61*q[:,-7:-5]).mean(0),.69]
    return cam


def make_frame(model,data,renderer,cam,v,begin,end,t,label,title,skin):
    data.qpos[:] = v["qpos"][t]
    mj.mj_forward(model,data)
    renderer.update_scene(data,camera=cam)
    draw_goal(renderer.scene,v)
    im = Image.new("RGB",(W,H),BG)
    im.paste(Image.fromarray(renderer.render()),(0,74))
    p = ImageDraw.Draw(im)
    def text(x,y,s,color=WHITE,size=18,anchor="lm"):
        p.text((x,y),s,font=FONTS[size],fill=color,anchor=anchor)

    text(24,35,title,WHITE,26)
    text(549,36,label,MUTED,18)
    text(1253,36,f"{(t+1)/50:05.2f} s    /    0.5×",MINT,20,"rm")
    p.rectangle((14,90,210,127),fill="#102632")
    text(25,108,"绿框为目标位姿",MINT,17)

    def chart(y,caption,values,names,colors,units,threshold=None):
        x0,x1 = 832,1248
        h = 82
        hi = max(1e-4,float(values[begin:end].max()),threshold or 0)*1.08
        lo = min(float(values[begin:end].min()),0)*1.08
        x = np.linspace(x0,x1,end-begin)
        def ordinate(z):
            return y+60+h*(hi-z)/(hi-lo)
        text(812,y,caption,WHITE,18)
        for k,(name,color) in enumerate(zip(names,colors)):
            text(814+207*k,y+29,f"{name}   {values[t,k]:.3f} {units}",color,16)
        p.line((x0,y+60,x0,y+60+h,x1,y+60+h),fill="#365065")
        if threshold is not None:
            yy=ordinate(threshold)
            for c in range(x0,x1,9):
                p.line((c,yy,c+4,yy),fill=AMBER)
        elif lo<0:
            p.line((x0,ordinate(0),x1,ordinate(0)),fill="#516677")
        xnow = x[t-begin]
        p.line((xnow,y+55,xnow,y+60+h),fill="#e1ecf1")
        for k,color in enumerate(colors):
            z = ordinate(values[begin:end,k])
            p.line(list(zip(x,z)),fill="#445c6b",width=2)
            if t>begin:
                p.line(list(zip(x[:t-begin+1],z[:t-begin+1])),fill=color,width=3)
            yy = z[t-begin]
            p.ellipse((xnow-4,yy-4,xnow+4,yy+4),fill=color)

    chart(104,"表面误差    ·    黄线 2 cm",v["error_m"][:,None]*100,["距离"],[MINT],"cm",2.)
    if skin:
        chart(285,"前臂皮肤法向力    ·    每 50 ms 更新",v["forearm_N"],["左","右"],[BLUE,AMBER],"N")
        chart(466,"双臂对箱体的竖直力    ·    含硬壳",v["vertical"],["左","右"],[BLUE,AMBER],"N")
    else:
        chart(285,"平动速度    ·    黄线 3 cm/s",v["speeds"][:,[0,2]]*100,["底盘","箱体"],[BLUE,MINT],"cm/s",3.)
        chart(466,"角速度    ·    黄线 0.1 rad/s",v["speeds"][:,[1,3]],["底盘","箱体"],[BLUE,MINT],"rad/s",.1)
    text(832,626,f"{(begin+1)/50:.2f} s",MUTED,15)
    text(1248,626,f"{end/50:.2f} s",MUTED,15,"rm")
    if v["dropped"][t]:
        state,color="已掉箱",RED
    elif v["support"][t]:
        state,color="双臂承重",MINT
    else:
        state,color="未满足双臂承重",RED
    text(24,674,state,color,22)
    text(220,674,f"箱底高度   {100*v['height_m'][t]:.1f} cm",WHITE,18)
    text(470,674,"本拍触发纠偏" if v["changed"][t] else "本拍沿用原控制",AMBER if v["changed"][t] else MUTED,18)
    if skin:
        text(812,674,"双侧皮肤有压" if (v["forearm_N"][t]>0).all() else "未同时测到双侧压力",WHITE,18)
        text(1250,674,"新采样" if v["fresh"][t] else "沿用读数",MUTED,16,"rm")
    else:
        text(812,674,f"连续达标   {v['streak'][t]} / 25 拍",MINT if v["streak"][t]>=25 else WHITE,20)
    p.rectangle((0,H-5,round((t-begin+1)*W/(end-begin)),H),fill=MINT)
    return im


def encode(args):
    check_output(args.source,args.branch,args.output,args.preview)
    v = load(args.source,args.case,args.branch,args.lane)
    end = min(args.end or v["n"],v["n"])
    start = (args.start-1) if args.start else max(0,end-180)
    require(0<=start<end-1,"clip bounds")
    cam = camera(v,start,end)
    m,_ = build_model(sensors=False)
    g = m.geom("carton").id
    half = v["size"]/2
    m.geom_size[g] = m.geom_aabb[g,3:] = half
    m.geom_rbound[g] = np.linalg.norm(half)
    m.vis.quality.offsamples=4
    data = mj.MjData(m)
    out = args.output
    out.parent.mkdir(parents=True,exist_ok=True)
    with mj.Renderer(m,height=560,width=790) as renderer:
        def frame(t):
            return make_frame(m,data,renderer,cam,v,start,end,t,args.label,args.title,args.skin)
        if args.preview is not None:
            require(start < args.preview <= end, "preview outside clip")
            shot = frame(args.preview-1)
            with out.with_suffix(".png").open("xb") as f:
                shot.save(f,format="PNG")
            return
        dest = out.with_suffix(".mp4")
        require(not dest.exists(), "output exists")
        command = ["ffmpeg","-nostdin","-n","-loglevel","error","-f","rawvideo","-pix_fmt","rgb24",
                   "-s",f"{W}x{H}","-r","25","-i","-","-an","-vcodec","libx264","-threads","3",
                   "-pix_fmt","yuv420p","-crf","16","-preset","veryfast","-movflags","+faststart",str(dest)]
        with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
            for t in range(start,end):
                proc.stdin.write(frame(t).tobytes())
            proc.stdin.close()
            require(proc.wait()==0,"ffmpeg")
    meta = json.loads(subprocess.check_output(["ffprobe","-v","error","-select_streams","v:0","-count_frames",
                              "-show_entries","stream=nb_read_frames,width,height,avg_frame_rate","-of","json",str(dest)]))["streams"][0]
    require(int(meta["nb_read_frames"])==end-start and meta["avg_frame_rate"]=="25/1" and
            (meta["width"],meta["height"])==(W,H), "encoded frames")
    with out.with_suffix(".csv").open("x",encoding="utf8",newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["tick","time_s","surface_error_m","height_m","supported","skin_fresh","skin_L_N","skin_R_N",
                    "arm_up_L_N","arm_up_R_N","base_v","base_w","box_v","box_w","changed","dropped","streak"])
        for t in range(start,end):
            w.writerow([t+1,(t+1)/50,v["error_m"][t],v["height_m"][t],v["support"][t],v["fresh"][t],
                        *v["forearm_N"][t],*v["vertical"][t],*v["speeds"][t],v["changed"][t],v["dropped"][t],v["streak"][t]])
    metadata = dict(version="3.4.2-r1",source=str(args.source),source_sha=digest(args.source),
                          branch=str(args.branch) if args.branch else None,
                          branch_sha=digest(args.branch) if args.branch else None,lane=args.lane,case=args.case,
                          first=start+1,last=end,video=meta,sha256=digest(dest))
    with out.with_suffix(".json").open("x",encoding="utf8") as stream:
        json.dump(metadata,stream,indent=2,allow_nan=False)
    print(dest,meta,flush=True)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source",type=Path)
    p.add_argument("case",type=int)
    p.add_argument("output",type=Path)
    p.add_argument("--branch",type=Path)
    p.add_argument("--lane",type=int)
    p.add_argument("--start",type=int)
    p.add_argument("--end",type=int)
    p.add_argument("--title",required=True)
    p.add_argument("--label",required=True)
    p.add_argument("--skin",action="store_true")
    p.add_argument("--preview",type=int)
    encode(p.parse_args())
