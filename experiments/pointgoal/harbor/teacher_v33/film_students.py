"""v1.0. Render archived P9 student poses. No dynamics integration or policy changes."""
from itertools import product
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tacdex.model import build_model
from .student_support import measure

ROOT = Path(__file__).resolve().parents[1] / "runs/teacher-v33-night01"
OUT = ROOT / "mujoco_v1"
KEYS = [s+"-"+r for s in ("433101","433202") for r in ("anchors","combined")]
CASES = {34: 105, 94: 157, 58: 119, 88: 113, 91: 153}
WIDTH, HEIGHT = 960, 540
FONTS = {i:ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc",i) for i in (19,21,22,24)}
MINT, WHITE, SOFT, RED = "#76ffda", "#f2f7ff", "#c3d5e4", "#ff906f"


def load():
    checks = {s[66:]:s[:64] for s in (ROOT/"TRAINING_FILES.sha256").read_text().splitlines()}
    def verified(name):
        path = ROOT/"bc10"/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=checks["bc10/"+name]:
            raise ValueError(name)
        return path

    report = json.loads(verified("result.json").read_text())
    samples, meta, verify = {}, {}, {}
    for key in KEYS:
        rows = json.loads(verified(key+".json").read_text())
        with np.load(verified(key+".npz")) as f:
            values = {n:f[n] for n in f.files}
        s = measure(values,rows,report["timing"][key]["first"])
        assert s==report["support"][key]
        assert str(values["split"])=="dev" and report["test"]=="sealed"
        assert values["qpos"].shape==(1000,96,36)
        assert np.allclose(values["box_pose_50hz"][:,:,:3],values["qpos"][:,:,-7:-4],atol=1e-6)
        for name in ("goal","rotation","size","start","initial_qpos"):
            if name in verify:
                assert np.allclose(verify[name],values[name],atol=1.e-6,rtol=0),name
            verify[name]=values[name]
        air = [i for i,row in enumerate(rows) if row["task"]=="Air"]
        held = [i for i in air if i in s["cases"]["still_supported"]]
        closest = lambda items:min(items,key=lambda j:rows[j]["min_error_m"])
        meta[key] = dict(closest=closest(air),supported=closest(held),counts=s["counts"]["Air"],
                         source=checks["bc10/"+key+".npz"],cases={})
        for i in CASES:
            assert i in air and values["steps"][i]==1000 and not rows[i]["success"]
            v = {n:a[:,i] for n,a in values.items() if a.shape[:2]==(1000,96)}
            v.update({n:values[n][i] for n in ("goal","size","rotation","start")})
            side = v["armor_impulse_Ns"][:,:2]+v["armor_impulse_Ns"][:,2:4]
            v["up"] = (side[:,:,0]>2.e-5).all(1)&(side[:,:,1]>0).all(1)&(v["height_m"]>.05)
            v["bad"] = s["ticks"]["bad"][i]
            v["ever"] = np.maximum.accumulate(v["dropped"])
            v["best"] = np.minimum.accumulate(v["error_m"])
            assert np.isclose(v["best"][-1],rows[i]["min_error_m"])
            samples[key,i] = v
            meta[key]["cases"][i] = dict(min_cm=round(rows[i]["min_error_m"]*100,3),
                 end_cm=round(rows[i]["final_error_m"]*100,3),best_s=rows[i]["best_s"],
                 support_s=round((s["ticks"]["support"][i]+1)/50,2),
                 drop_s=round((int(np.argmax(v["dropped"]))+1)/50,2) if v["ever"][-1] else None,
                 alarm_s=(v["bad"]+1)/50 if v["bad"]>=0 else None,
                 supported_end=bool(v["up"][-1]),clean=rows[i]["clean_carry"])
    return samples,meta


def camera_path(samples,i):
    q = np.mean([samples[k,i]["qpos"] for k in KEYS],axis=0)
    target = samples[KEYS[0],i]["goal"][:2]
    center = .46*q[:,:2]+.46*q[:,-7:-5]+.08*target
    spread = np.linalg.norm(q[:,:2]-q[:,-7:-5],axis=1)
    return center, 2.96+np.maximum(spread-.8,0)*.78


def draw_goal(scene,v):
    corners = {idx:v["goal"]+v["rotation"]@(np.array(idx)*v["size"]*.5)
               for idx in product([-1,1],repeat=3)}
    for a,p in corners.items():
        for b,q in corners.items():
            if a<b and sum(x!=y for x,y in zip(a,b))==1:
                g = scene.geoms[scene.ngeom]
                scene.ngeom += 1
                shape = mj.mjtGeom.mjGEOM_CAPSULE
                mj.mjv_initGeom(g,shape,np.zeros(3),np.zeros(3),np.eye(3).ravel(),
                                np.array([.04,1.,.74,.85],np.float32))
                mj.mjv_connector(g,shape,.004,p,q)


def render(renderer,model,data,cam,view,k,i,t,samples):
    v = samples[k,i]
    data.qpos[:] = v["qpos"][t]
    mj.mj_forward(model,data)
    cam.lookat[:] = [*view[0][t],.74]
    cam.azimuth,cam.elevation,cam.distance = CASES[i],-22,view[1][t]
    renderer.update_scene(data,camera=cam)
    draw_goal(renderer.scene,v)
    im = Image.fromarray(renderer.render())
    pen = ImageDraw.Draw(im,"RGBA")
    pen.rectangle((0,0,WIDTH,43),(8,20,33,232))
    pen.rectangle((0,HEIGHT-48,WIDTH,HEIGHT),(8,20,33,232))
    def txt(x,y,label,color=WHITE,size=22):
        pen.text((x,y),label,fill=color,font=FONTS[size],anchor="lm")
    txt(17,21,"ABCD"[KEYS.index(k)],MINT,24)
    txt(54,21,k[:6],WHITE)
    txt(158,21,"原示范" if k.endswith("anchors") else "加入转向示范",SOFT,21)
    txt(434,21,f"空中搬运  {i:02d}",WHITE,21)
    txt(643,21,"绿框为目标",MINT,19)
    txt(810,21,f"{(t+1)/50:05.2f} s",WHITE)
    state = "双臂承重" if v["up"][t] else "未满足承重"
    color = MINT if v["up"][t] else SOFT
    if v["bad"]>=0 and t>=v["bad"]:
        state,color = "已掉箱" if v["ever"][t] else "已发生异常",RED
    y = HEIGHT-26
    txt(17,y,state,color)
    txt(196,y,f"箱底  {max(0.,v['height_m'][t]*100):.1f} cm",SOFT)
    txt(429,y,f"表面误差  {v['error_m'][t]*100:.2f} cm")
    txt(714,y,f"最小  {v['best'][t]*100:.2f} cm",SOFT)
    pen.rectangle((0,HEIGHT-4,round(WIDTH*(t+1)/1000),HEIGHT),color)
    return im


def movie(path,frame):
    args = ["ffmpeg","-nostdin","-v","error","-n","-f","rawvideo","-pix_fmt","rgb24",
            "-s","960x540","-r","25","-i","-","-an","-pix_fmt","yuv420p","-c:v","libx264",
            "-threads","4","-crf","16","-preset","veryfast","-movflags","+faststart",str(path)]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
        for t in range(1,1000,2):
            proc.stdin.write(frame(t).tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError(path)


def main(preview):
    OUT.mkdir(exist_ok=True)
    samples,meta = load()
    model,_ = build_model(sensors=False)
    g = model.geom("carton").id
    data,cam = mj.MjData(model),mj.MjvCamera()
    model.vis.quality.offsamples=4
    grid = Image.new("RGB",(1440,270*len(CASES)))
    with mj.Renderer(model,height=HEIGHT,width=WIDTH) as renderer:
        for line,i in enumerate(CASES):
            view = camera_path(samples,i)
            half = samples[KEYS[0],i]["size"]*.5
            model.geom_size[g] = model.geom_aabb[g,3:] = half
            model.geom_rbound[g] = np.linalg.norm(half)
            for col,k in enumerate(KEYS):
                frame = lambda t:render(renderer,model,data,cam,view,k,i,t,samples)
                if preview:
                    for n,t in enumerate([1,meta[k]["cases"][i]["support_s"]*50+35,949]):
                        grid.paste(frame(int(t)).resize((480,270)),(n*480,line*270))
                    break
                path = OUT/f"air{i}-{'ABCD'[col]}.mp4"
                start = time.time()
                movie(path,frame)
                print(path.name,round(time.time()-start,1),flush=True)
    if preview:
        grid.save(OUT/"angles.jpg",quality=95)
    else:
        with (OUT/"scores.json").open("x",encoding="utf8") as f:
            json.dump(meta,f,indent=2,allow_nan=False)


if __name__=="__main__":
    main("--preview" in sys.argv)
