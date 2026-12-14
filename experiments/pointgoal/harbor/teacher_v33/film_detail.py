"""v1.0. A quarter-speed close-up with the measured 50 Hz contact impulses."""
import csv
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .film_students import OUT, load, draw_goal, build_model, MINT, WHITE, SOFT, RED


def main():
    samples,meta=load()
    key = "433202-combined"
    v = samples[key,94]
    assert meta[key]["closest"]==94
    assert v["error_m"].argmin()==973 and v["ever"].argmax()==991
    model,_ = build_model(sensors=False)
    g = model.geom("carton").id
    half = v["size"]/2
    model.geom_size[g] = model.geom_aabb[g,3:] = half
    model.geom_rbound[g] = np.linalg.norm(half)
    model.vis.quality.offsamples=4
    data,cam = mj.MjData(model),mj.MjvCamera()
    cam.azimuth,cam.elevation,cam.distance = 144,-14,1.85
    f = v["armor_impulse_Ns"][:,:4,1]/.02
    force = f[:,:2]+f[:,2:]
    assert np.all(force[987:]==0.)
    labels = ("time_s","left_N","right_N","bottom_cm","surface_cm","dropped")
    with (OUT/"D94.csv").open("x",encoding="utf8",newline="") as file:
        w=csv.writer(file)
        w.writerow(labels)
        for t in range(799,1000):
            w.writerow([(t+1)/50,*force[t],v["height_m"][t]*100,v["error_m"][t]*100,int(v["ever"][t])])
    fonts = {i:ImageFont.truetype("C:/Windows/Fonts/msyhbd.ttc",i) for i in (16,18,20,22,26,30)}
    blue = "#85baff"
    args = ["ffmpeg","-nostdin","-n","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s","1440x810",
            "-r","25/2","-i","-","-pix_fmt","yuv420p","-c:v","libx264","-threads","5","-r","25",
            "-crf","16","-preset","veryfast","-movflags","+faststart",str(OUT/"D94-slow.mp4")]
    with mj.Renderer(model,height=648,width=864) as renderer,subprocess.Popen(args,stdin=subprocess.PIPE) as proc:
        for t in range(800,1000):
            data.qpos[:]=v["qpos"][t]
            mj.mj_forward(model,data)
            cam.lookat[:]=.55*v["goal"]+.45*v["qpos"][t,-7:-4]
            cam.lookat[2]=.536
            renderer.update_scene(data,camera=cam)
            draw_goal(renderer.scene,v)
            im = Image.new("RGB",(1440,810),"#0c1a27")
            im.paste(Image.fromarray(renderer.render()),(0,76))
            p=ImageDraw.Draw(im)
            def text(x,y,s,color=WHITE,size=20):
                p.text((x,y),s,fill=color,font=fonts[size],anchor="lm")
            text(27,37,"D   /   94",MINT,26)
            text(176,37,"从最接近目标到掉箱",WHITE,30)
            text(620,37,"仿真慢放    0.25×",SOFT,22)
            text(903,37,"点云学生    433202   ·   加入转向示范",SOFT,20)
            text(1294,37,f"{(t+1)/50:.2f} s",MINT,26)

            def chart(y,title,values,colors,lo,hi):
                text(900,y,title,WHITE,20)
                x = np.linspace(916,1398,201)
                def ordinate(v):
                    return y+43+(hi-v)*114/(hi-lo)
                for lev in [lo,0,hi] if lo<0 else [0,hi]:
                    h=ordinate(lev)
                    p.line((916,h,1398,h),fill="#3e5467",width=1)
                    if lev!=0 or lo!=-2:
                        text(878,h,str(lev),SOFT,16)
                for row,c in zip(values,colors):
                    xy=list(zip(x,ordinate(row[799:])))
                    p.line(xy,fill="#3b4a5a",width=2)
                    p.line(xy[:t-798],fill=c,width=3)
                    u,b=xy[t-799]
                    p.ellipse((u-5,b-5,u+5,b+5),fill=c)
                p.line((u,y+39,u,y+161),fill=WHITE,width=1)
            chart(109,"双臂竖直支撑力",force.T,[MINT,blue],-4,8)
            text(1117,109,f"左  {force[t,0]:.2f} N",MINT,18)
            text(1277,109,f"右  {force[t,1]:.2f} N",blue,18)
            chart(310,"箱底相对地面高度",[v["height_m"]*100],[MINT],-2,20)
            text(1260,310,f"{v['height_m'][t]*100:.2f} cm",MINT)
            chart(511,"目标表面误差",[v["error_m"]*100],[RED],0,26)
            text(1260,511,f"{v['error_m'][t]*100:.2f} cm",RED)
            for n in range(5):
                text(895+120*n,693,f"{16+n} s",SOFT,16)
            tag = ("两臂仍在支撑，箱子逐渐接近绿色目标框",WHITE)
            if t>=973:
                tag=("19.48 秒达到最小误差 3.93 cm，距离 2 cm 标准还差 1.93 cm",MINT)
            if t>=984:
                tag=("左臂向上的支撑已中断，箱子开始快速下滑",RED)
            if t>=987:
                tag=("19.76 秒起，左右臂竖直支撑力均为零",RED)
            if t>=991:
                tag=("19.84 秒记录到掉箱，距最接近目标仅过了 0.36 秒",RED)
            text(27,765,tag[0],tag[1],22)
            text(903,765,"每 20 毫秒的竖直冲量折算为平均力",SOFT,18)
            proc.stdin.write(im.tobytes())
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("encode failed")


if __name__=="__main__":
    main()
