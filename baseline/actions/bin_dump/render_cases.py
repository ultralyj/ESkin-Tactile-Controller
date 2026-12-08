"""Render synchronized orthographic GIFs from physical bin-dump rollouts."""
import argparse
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import sys
import sysconfig

import mujoco as mj
import numpy as np

try:
    from PIL import Image, ImageDraw, ImageFont
except ModuleNotFoundError:
    # The baseline virtualenv may share Pillow with its base interpreter.
    host_packages = sysconfig.get_path(
        "platlib", vars={"base": sys.base_prefix, "platbase": sys.base_prefix})
    sys.path.append(host_packages)
    try:
        from PIL import Image, ImageDraw, ImageFont
    finally:
        sys.path.remove(host_packages)

from cases import BY_ID, CASES
from run import rollout
from scene import ROOT, make_model
from validation import RolloutCheck


FPS = 10
VIEW_W, VIEW_H = 356, 356
PAD, GAP = 12, 5
WIDTH = PAD * 2 + VIEW_W * 3 + GAP * 2
VIEW_Y = 112
HEIGHT = VIEW_Y + VIEW_H + 55
PAPER, INK, MUTED = "#f1f5f2", "#162a34", "#4a626b"
PHASE = {"settle": "就位", "grasp": "前臂夹持", "lift": "举升", "tip": "倾倒",
         "hold": "保持倾角", "return": "回正"}
VIEWS = (
    ("正视", "XZ", 90, 0, (0, -.39, .99), 2.15),
    ("侧视", "YZ", 180, 0, (0, -.39, .99), 2.15),
    ("俯视", "XY", 90, -90, (0, -.36, .90), 1.58),
)


@lru_cache
def font(size, bold=False):
    names = (["msyhbd.ttc", "Dengb.ttf"] if bold else ["msyh.ttc", "Deng.ttf"])
    names += ["NotoSansCJK-Regular.ttc", "NotoSansSC-VF.ttf", "PingFang.ttc"]
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    raise RuntimeError("Install a Chinese font such as Microsoft YaHei or Noto Sans CJK")


def signed(value):
    return "0" if abs(value) < .00001 else f"{value:+g}"


@dataclass
class Sample:
    time: float
    phase: str
    tilt: float
    qpos: np.ndarray


class Recorder:
    def __init__(self, model, data):
        self.data = data
        self.check = RolloutCheck(model, data)
        self.frames = []

    def sample(self, phase):
        self.check.sample(phase)
        if self.data.time + 1e-9 >= len(self.frames) / FPS:
            self.append(phase)

    def append(self, phase):
        self.frames.append(Sample(float(self.data.time), phase, self.check.last["tilt_deg"],
                                  self.data.qpos.copy()))


def verdict(report):
    if report["success"]:
        return "验收通过"
    if report["status"] == "forearm_contact_lost":
        return "未通过 · 前臂接触中断"
    if report["status"] == "bilateral_forearm_grasp_missing":
        return "未通过 · 双臂夹持未建立"
    messages = (
        ("hands_clear_throughout", "手部接触"), ("no_forearm_cover_load", "护壳承力"),
        ("no_other_robot_load", "其他部位承力"), ("lifted", "举升未达标"),
        ("retained_grip", "夹持中断"), ("forward_tip", "倾转未达标"),
        ("exited_through_mouth", "球未有效出桶"),
        ("payload_only_receiver_after_exit", "球出桶后碰到障碍"),
        ("payload_off_floor", "球触地"), ("settled_in_receiver", "球未在盘内停稳"),
        ("returned_upright", "回正未达标"), ("stayed_airborne", "桶重新接触支撑"),
    )
    for key, message in messages:
        if not report["checks"].get(key, True):
            return "未通过 · " + message
    return "验收未通过"


def header_template(case, result):
    image = Image.new("RGB", (WIDTH, HEIGHT), PAPER)
    draw = ImageDraw.Draw(image)
    draw.text((PAD, 12), f"{CASES.index(case)+1:02d}/{len(CASES)}", font=font(21, True), fill="#39716c")
    draw.text((93, 8), case.label, font=font(27, True), fill=INK)
    legend_x = WIDTH - 320
    for offset, color, text in [(0, "#219d91", "桶"), (55, "#ef861d", "球"), (112, "#5477a0", "接收盘")]:
        x = legend_x + offset
        draw.ellipse((x, 23, x+10, 33), fill=color)
        draw.text((x+14, 14), text, fill=MUTED, font=font(16))
    draw.text((WIDTH-PAD, 14), "完整回放", anchor="ra", font=font(15), fill=MUTED)
    offsets = "  /  ".join(f"{axis} {signed(v*1000)}" for axis, v in
                           zip("XYZ", (case.dx_m, case.dy_m, case.dz_m)))
    details = (f"桶高 {case.height_m*1000:g} mm     初始桶位偏移（相对标称） {offsets} mm     "
               f"偏航 {signed(case.yaw_deg)}°     桶内球 X {signed(case.payload_x_m*1000)} mm · {case.payload_mass_kg*1000:g} g")
    draw.text((PAD, 52), details, font=font(17), fill=INK)
    draw.line((PAD, 82, WIDTH-PAD, 82), fill="#c9d4d1")
    for j, (label, plane, *_) in enumerate(VIEWS):
        x = PAD + (VIEW_W+GAP)*j
        draw.text((x+2, 87), label, font=font(17, True), fill=INK)
        draw.text((x+VIEW_W-4, 88), plane, font=font(15), fill=MUTED, anchor="ra")
    good = result["success"]
    draw.text((WIDTH-PAD, HEIGHT-37), verdict(result), anchor="ra", font=font(18, True),
              fill="#186656" if good else "#9c3e21")
    return image


def make_frames(case, model, recorder, result):
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, VIEW_W)
    model.vis.global_.offheight = max(model.vis.global_.offheight, VIEW_H)
    model.vis.global_.orthographic = 1
    opt = mj.MjvOption()
    opt.geomgroup[3] = 0
    opt.sitegroup[:] = 0
    cameras = []
    for _, _, azimuth, elevation, lookat, span in VIEWS:
        cam = mj.MjvCamera()
        cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, 3
        cam.lookat[:] = lookat
        cam.orthographic = 1
        cameras.append((cam, span))
    header = header_template(case, result)
    frames = []
    # Reconstruct all three views from one saved joint state; no second physics step.
    display = mj.MjData(model)
    with mj.Renderer(model, height=VIEW_H, width=VIEW_W) as renderer:
        for record in recorder.frames:
            display.qpos[:] = record.qpos
            mj.mj_forward(model, display)
            canvas = header.copy()
            for j, (camera, span) in enumerate(cameras):
                model.vis.global_.fovy = span
                renderer.update_scene(display, camera=camera, scene_option=opt)
                canvas.paste(Image.fromarray(renderer.render()), (PAD+j*(VIEW_W+GAP), VIEW_Y))
            draw = ImageDraw.Draw(canvas)
            draw.text((PAD, HEIGHT-37), f"仿真 {record.time:05.2f} s", font=font(18, True), fill=INK)
            draw.text((175, HEIGHT-37), PHASE.get(record.phase, record.phase), font=font(18), fill=INK)
            draw.text((324, HEIGHT-37), f"桶身倾角 {record.tilt:.1f}°", font=font(18), fill=INK)
            frames.append(canvas)
    return frames


def write_gif(frames, path, durations):
    # A shared palette keeps the static labels and background stable between frames.
    palette_sheet = Image.new("RGB", (WIDTH//2, (HEIGHT//2)*9))
    for j, i in enumerate(np.linspace(0, len(frames)-1, 9, dtype=int)):
        palette_sheet.paste(frames[i].resize((WIDTH//2, HEIGHT//2)), (0, j*(HEIGHT//2)))
    palette = palette_sheet.quantize(colors=224)
    # Preserve small objects and HUD accents even when they occupy very few pixels.
    swatches = (
        (239,134,29),(251,135,0),(255,161,15),(255,183,32),(255,200,62),
        (242,116,0),(218,96,0),(189,80,0),(157,68,0),(118,52,0),
        (255,219,116),(255,235,170),(156,62,33),(24,102,86),(33,157,145),
        (84,119,160),(241,245,242),(22,42,52),(74,98,107),(57,113,108))
    colors = palette.getpalette()[:224*3] + [channel for rgb in swatches for channel in rgb]
    palette.putpalette(colors + [0] * (768-len(colors)))
    indexed = [frame.quantize(palette=palette, dither=Image.Dither.NONE) for frame in frames]
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp.gif")
    try:
        indexed[0].save(temp, save_all=True, append_images=indexed[1:], loop=0,
                        duration=durations, optimize=False, disposal=1)
        with Image.open(temp) as saved:
            if saved.n_frames != len(frames) or saved.size != (WIDTH, HEIGHT):
                raise RuntimeError(f"Invalid GIF frame count or dimensions: {temp}")
            saved.seek(saved.n_frames-1)
            saved.load()
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def render_case(case, dest, reference):
    model = make_model(case)
    data = mj.MjData(model)
    mj.mj_forward(model, data)
    recorder = Recorder(model, data)
    status = rollout(model, data, recorder)
    if data.time - recorder.frames[-1].time > 1e-8:
        recorder.append(recorder.check.last["phase"])
    result = recorder.check.result()
    result["status"] = status
    result["success"] = bool(status == "finished" and result["success"])
    if reference and (result["checks"] != reference["checks"] or status != reference["status"]):
        raise RuntimeError(f"{case.id}: physical replay disagrees with cases/summary.json")
    frames = make_frames(case, model, recorder, result)
    deltas = np.diff([f.time for f in recorder.frames])
    durations = [max(10, round(dt*100)*10) for dt in deltas] + [400]
    write_gif(frames, dest / "cases" / f"{case.id}.gif", durations)
    print(case.id, status, result["success"], len(frames), flush=True)


def overview(dest):
    frames, durations = [], []
    for case in CASES:
        with Image.open(dest / "cases" / f"{case.id}.gif") as src:
            n = src.n_frames
            # Include approach, grip, lift, material exit, and recovery; keep stopped failures short.
            indices = sorted(set([min(n-1, round(t*FPS)) for t in
                                  (0, 1.5, 3.3, 4.8, 5.8, 6.8, 7.4, 7.7, 8.0, 8.4, 9.2, 11.5)]
                                 + [n-1]))
            for i in indices:
                src.seek(i)
                frame = src.convert("RGB")
                draw = ImageDraw.Draw(frame)
                draw.rectangle((WIDTH-119, 5, WIDTH-2, 42), fill=PAPER)
                draw.text((WIDTH-PAD, 14), "关键帧总览", anchor="ra", font=font(15), fill=MUTED)
                frames.append(frame)
                durations.append(550 if i in (0, n-1) else 170)
    write_gif(frames, dest / "three_views.gif", durations)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=BY_ID, action="append", help="Render only the selected cases")
    parser.add_argument("--overview-only", action="store_true", help="Combine existing case GIFs")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    reference = {}
    summary = args.output_dir / "cases" / "summary.json"
    if summary.exists():
        reference = {row["id"]: row["result"] for row in json.loads(summary.read_text(encoding="utf-8"))["cases"]}
    if not args.overview_only:
        for case in ([BY_ID[id_] for id_ in args.case] if args.case else CASES):
            render_case(case, args.output_dir, reference.get(case.id))
    if args.overview_only or not args.case:
        overview(args.output_dir)


if __name__ == "__main__":
    main()
