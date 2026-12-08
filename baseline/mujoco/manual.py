"""Numeric manual controls for the offline mobile dual-arm simulation."""

import math
import sys
import time
import tkinter as tk
from tkinter import font, ttk

import mujoco
import numpy as np

from demo import ARMS, drive, load_scene


MAX_SPEED = 0.20  # m/s
MAX_TURN = 20.0  # degrees/s
LINEAR_ACCEL = 0.18  # m/s²
TURN_ACCEL = 25.0  # degrees/s²
ARM_SPEED = 18.0  # degrees/s
ARM_ACCEL = 40.0  # degrees/s²
TILT_STOP = 8.0
TILT_RESUME = 4.0


def approach(value, target, increment):
    return value + max(-increment, min(target - value, increment))


class ManualControl:
    def __init__(self, model):
        self.model = model
        self.data = mujoco.MjData(model)
        mujoco.mj_forward(model, self.data)
        self.arm_ids = [model.actuator(name).id for name in ARMS]
        self.arm_limits = np.degrees(model.actuator_ctrlrange[self.arm_ids])
        self.goal = np.zeros(12)
        self.position = np.zeros(12)
        self.arm_velocity = np.zeros(12)
        self.speed = self.turn = self.speed_goal = self.turn_goal = 0.0
        self.base = self.data.body("base_link")
        self.tilt = 0.0
        self.tripped = False
        self.floor = model.geom("floor").id
        self.tires = {i for i in range(model.ngeom) if model.geom(i).name.startswith("tire_")}
        self.labels = []
        for i in range(model.ngeom):
            body = model.body(model.geom_bodyid[i]).name
            self.labels.append("地面" if i == self.floor else
                               (model.geom(i).name or body))
        self.contact_text = ""
        self.contact_until = -1.0

    def apply(self, values):
        try:
            numbers = np.array([float(v) for v in values])
        except ValueError:
            raise ValueError("请在每个输入框填写数字") from None
        if numbers.shape != (14,) or not np.isfinite(numbers).all():
            raise ValueError("请输入 14 个有限数值")
        speed, turn, *angles = numbers
        if abs(speed) > MAX_SPEED or abs(turn) > MAX_TURN:
            raise ValueError(f"底盘速度范围 ±{MAX_SPEED:.2f} m/s，转速范围 ±{MAX_TURN:g} °/s")
        for name, angle, (low, high) in zip(ARMS, angles, self.arm_limits):
            if not low <= angle <= high:
                raise ValueError(f"{name} 超出关节范围（{low:.2f}° 至 {high:.2f}°）")
        if self.tripped and self.tilt > TILT_RESUME:
            raise ValueError(f"机身倾角须回落至 {TILT_RESUME:g}° 以内才能重新应用")
        self.tripped = False
        self.speed_goal, self.turn_goal = speed, turn
        self.goal[:] = angles

    def stop(self):
        self.speed_goal = self.turn_goal = 0.0
        self.goal[:] = self.position
        self.arm_velocity.fill(0)

    def note_contacts(self):
        pairs = set()
        for contact in self.data.contact:
            if contact.efc_address < 0 or contact.dist > 0:
                continue
            a, b = map(int, contact.geom)
            if (a == self.floor and b in self.tires) or (b == self.floor and a in self.tires):
                continue
            pairs.add(" ↔ ".join(sorted((self.labels[a], self.labels[b]))))
        if pairs:
            self.contact_text = "、".join(sorted(pairs))
            self.contact_until = self.data.time + 1.5

    def step(self):
        dt = self.model.opt.timestep
        self.tilt = math.degrees(math.acos(max(-1.0, min(1.0, self.base.xmat[8]))))
        if self.tilt >= TILT_STOP and not self.tripped:
            self.stop()
            self.tripped = True
        self.speed = approach(self.speed, self.speed_goal, LINEAR_ACCEL * dt)
        self.turn = approach(self.turn, self.turn_goal, TURN_ACCEL * dt)
        drive(self.model, self.data, self.speed, math.radians(self.turn))
        velocity = np.clip(2.0 * (self.goal - self.position), -ARM_SPEED, ARM_SPEED)
        self.arm_velocity += np.clip(velocity - self.arm_velocity, -ARM_ACCEL * dt, ARM_ACCEL * dt)
        self.position += self.arm_velocity * dt
        self.data.ctrl[self.arm_ids] = np.radians(self.position)
        mujoco.mj_step(self.model, self.data)
        self.note_contacts()

    def banner(self):
        alerts = []
        if self.data.time <= self.contact_until:
            alerts.append("实体碰撞　" + self.contact_text)
        if self.tripped:
            alerts.append(f"倾斜保护已停车　{self.tilt:.1f}°")
        return "　|　".join(alerts)


class Window:
    def __init__(self, root):
        self.root = root
        root.title("移动双臂机器人 · 手动控制")
        self.control = ManualControl(load_scene())
        self.style = ttk.Style(root)
        self.style.theme_use("clam")
        self.size_tier = None
        self.style.configure(".", background="#f3f5f6", foreground="#192d36",
                             bordercolor="#c9d4d7", focuscolor="#157b7e")
        self.style.configure("TEntry", fieldbackground="#ffffff", padding=(5, 3))
        self.style.configure("TNotebook", borderwidth=0, tabmargins=0)
        self.style.configure("TNotebook.Tab", background="#e2e9eb", padding=(16, 5))
        self.style.map("TNotebook.Tab", background=[("selected", "#d1eae6")],
                       foreground=[("selected", "#075956")])
        self.style.configure("Horizontal.TScale", troughcolor="#cbd8da", background="#18817e",
                             bordercolor="#18817e", lightcolor="#18817e", darkcolor="#18817e")
        self.style.configure("Apply.TButton", background="#126d69", foreground="white")
        self.style.map("Apply.TButton", background=[("pressed", "#08514f"), ("active", "#187f79")])
        self.style.configure("Hold.TButton", background="#fff7ee", foreground="#76451c")
        self.style.map("Hold.TButton", background=[("active", "#f7e8d6")])
        header = tk.Frame(root, bg="#152d36", padx=16, pady=6)
        header.pack(fill="x")
        self.title = tk.Label(header, text="移动双臂机器人", bg="#152d36", fg="#f4f8f7")
        self.title.pack(side="left")
        self.banner = tk.Label(header, anchor="w", padx=10, pady=4)
        self.banner.pack(side="left", padx=16)
        body = ttk.Frame(root)
        body.pack(fill="both", expand=True)
        sidebar = ttk.Frame(body, padding=(14, 8, 14, 4))
        body.rowconfigure(0, weight=1)
        body.columnconfigure(0, weight=1, uniform="workspace")
        body.columnconfigure(1, weight=2, uniform="workspace")
        sidebar.grid(row=0, column=0, sticky="nsew")
        self.view = tk.Canvas(body, width=640, height=480, highlightthickness=0, bg="black")
        self.view.grid(row=0, column=1, sticky="nsew")
        self.image_item = self.view.create_image(0, 0, anchor="nw")
        self.values = []
        self.thumbs = []
        self.limits = [(-MAX_SPEED, MAX_SPEED), (-MAX_TURN, MAX_TURN), *self.control.arm_limits]

        def add_input(parent, row, label):
            index = len(self.values)
            low, high = self.limits[index]
            value = tk.StringVar(root, "0")
            thumb = tk.DoubleVar(root, 0.0)
            self.values.append(value)
            self.thumbs.append(thumb)
            ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w")
            scale = ttk.Scale(parent, from_=low, to=high, variable=thumb,
                              command=lambda v: self.slide(index, float(v)))
            scale.grid(row=row, column=1, sticky="ew", padx=6, pady=4)
            parent.columnconfigure(1, weight=1)
            ttk.Entry(parent, width=7, justify="right", textvariable=value,
                      font="ManualValue").grid(row=row, column=2, pady=2)
            value.trace_add("write", lambda *_: self.follow_entry(index))

        self.value_font = font.Font(root=root, name="ManualValue", family="Consolas", size=-16)
        base = ttk.LabelFrame(sidebar, text="底盘运动", padding=(10, 5))
        base.pack(fill="x")
        add_input(base, 0, "前进 (m/s)")
        add_input(base, 1, "转向 (°/s)")
        self.arm_area = ttk.Frame(sidebar)
        self.arm_area.pack(fill="x", pady=8)
        self.arm_tabs = ttk.Notebook(self.arm_area)
        self.arm_tabs.pack(fill="x")
        self.arm_panels = []
        self.arm_titles = []
        self.show_both = False
        self.selected_arm = 0
        for side in ("左臂", "右臂"):
            panel = ttk.Frame(self.arm_area, padding=(10, 5))
            title = ttk.Label(self.arm_area, text=f"{side} · 关节目标 (°)", style="Section.TLabel")
            self.arm_panels.append(panel)
            self.arm_titles.append(title)
            self.arm_tabs.add(panel, text=f"{side} (°)")
            for row in range(6):
                add_input(panel, row, f"J{row + 1}")
        actions = ttk.Frame(sidebar)
        actions.pack(fill="x", pady=5)
        for i, (label, style, callback) in enumerate((("应用数值", "Apply.TButton", self.apply),
                                                     ("停车并保持", "Hold.TButton", self.stop))):
            actions.columnconfigure(i, weight=1, uniform="actions")
            ttk.Button(actions, text=label, style=style, command=callback).grid(
                row=0, column=i, sticky="ew", padx=(0, 3) if i == 0 else (3, 0))
        self.message = tk.StringVar(value="拖动滑条即时应用；输入数字后按 Enter。")
        self.hint = ttk.Label(sidebar, textvariable=self.message, foreground="#46616a")
        self.hint.pack(anchor="w", pady=4)
        root.bind("<Return>", self.apply)
        root.bind("<Configure>", self.scale_controls, add="+")
        self.set_control_size(15)
        root.geometry(f"{min(1200, round(root.winfo_screenwidth() * .9))}x"
                      f"{min(760, round(root.winfo_screenheight() * .83))}")

        self.renderer = None
        self.render_size = None
        self.resize_task = None
        self.photo = None
        self.view.bind("<Configure>", self.queue_resize)
        self.camera = mujoco.MjvCamera()
        self.camera.azimuth, self.camera.elevation, self.camera.distance = -55, -14, 3.4
        self.drag = (0, 0)
        self.view.bind("<ButtonPress-1>", self.drag_start)
        self.view.bind("<B1-Motion>", self.orbit)
        self.view.bind("<MouseWheel>", self.zoom)
        self.previous = time.monotonic()
        self.remainder = 0.0
        self.pending = None
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.tick()

    def scale_controls(self, event):
        if event.widget is self.root:
            size = round(min(event.width / 70, event.height / 39))
            self.set_control_size(max(13, min(26, size)))
            self.hint.configure(wraplength=max(150, event.width // 3 - 35))
            self.arrange_arms(event.height >= 1150)

    def arrange_arms(self, both):
        if self.show_both == both:
            return
        self.show_both = both
        if both:
            self.selected_arm = self.arm_tabs.index("current")
            self.arm_tabs.pack_forget()
            for title, panel in zip(self.arm_titles, self.arm_panels):
                self.arm_tabs.forget(panel)
                title.pack(anchor="w", padx=10, pady=(8, 0))
                panel.pack(fill="x")
        else:
            for side, title, panel in zip(("左臂", "右臂"), self.arm_titles, self.arm_panels):
                title.pack_forget()
                panel.pack_forget()
                self.arm_tabs.add(panel, text=f"{side} (°)")
            self.arm_tabs.select(self.selected_arm)
            self.arm_tabs.pack(fill="x")

    def set_control_size(self, size):
        if self.size_tier == size:
            return
        self.size_tier = size
        face = "Microsoft YaHei UI"
        self.style.configure(".", font=(face, -size))
        self.style.configure("TLabelframe.Label", font=(face, -size, "bold"))
        self.style.configure("Section.TLabel", font=(face, -size, "bold"), foreground="#115d5a")
        self.style.configure("TNotebook.Tab", padding=(size, max(3, size // 3)))
        self.style.configure("TButton", padding=(4, max(4, size // 3)))
        self.style.configure("TEntry", padding=(size // 2, max(3, (size - 10) // 2)))
        self.style.configure("Horizontal.TScale", sliderlength=size + 10, sliderthickness=size)
        self.value_font.configure(size=-(size + 2))
        self.title.configure(font=(face, -(size + 5), "bold"))
        self.banner.configure(font=(face, -size))

    def follow_entry(self, index):
        try:
            value = float(self.values[index].get())
        except ValueError:
            return  # Allow partial input such as a minus sign.
        low, high = self.limits[index]
        if low <= value <= high:
            self.thumbs[index].set(value)

    def slide(self, index, value):
        low, high = self.limits[index]
        value = max(low, min(high, round(value, 3 if index == 0 else 1)))
        self.values[index].set(str(float(value)))
        ctrl = self.control
        if ctrl.tripped:
            self.message.set("倾斜保护已触发，恢复后请按 Enter 应用。")
            return
        targets = [ctrl.speed_goal, ctrl.turn_goal, *ctrl.goal]
        targets[index] = value
        ctrl.apply(targets)
        self.message.set("滑条目标已应用")

    def apply(self, event=None):
        try:
            self.control.apply([value.get() for value in self.values])
            self.message.set("目标已应用")
        except ValueError as exc:
            self.message.set(str(exc))

    def stop(self):
        self.control.stop()
        self.display_targets()
        self.message.set("底盘减速停车，双臂保持当前指令角")

    def display_targets(self):
        ctrl = self.control
        for field, target in zip(self.values, [ctrl.speed_goal, ctrl.turn_goal, *ctrl.goal]):
            field.set(str(float(target)))

    def queue_resize(self, event):
        if self.resize_task is not None:
            self.root.after_cancel(self.resize_task)
        self.resize_task = self.root.after(100, self.resize_view)

    def resize_view(self):
        self.resize_task = None
        width, height = self.view.winfo_width(), self.view.winfo_height()
        if min(width, height) < 2:
            return
        size = (width, height)
        if size == self.render_size:
            return
        if self.renderer is not None:
            self.renderer.close()
        model = self.control.model
        model.vis.global_.offwidth, model.vis.global_.offheight = size
        self.renderer = mujoco.Renderer(model, width=size[0], height=size[1])
        self.render_size = size

    def drag_start(self, event):
        self.drag = event.x, event.y

    def orbit(self, event):
        x, y = self.drag
        self.camera.azimuth += (event.x - x) * 0.4
        self.camera.elevation = np.clip(self.camera.elevation + (event.y - y) * 0.3, -85, 85)
        self.drag_start(event)

    def zoom(self, event):
        self.camera.distance = np.clip(self.camera.distance * (0.9 if event.delta > 0 else 1.1), 0.6, 8)

    def tick(self):
        now = time.monotonic()
        self.remainder += min(0.1, now - self.previous)
        self.previous = now
        ctrl = self.control
        dt = ctrl.model.opt.timestep
        was_tripped = ctrl.tripped
        while self.remainder >= dt:
            ctrl.step()
            self.remainder -= dt
        if ctrl.tripped and not was_tripped:
            self.display_targets()
        alert = ctrl.banner()
        self.banner.configure(text=alert or "运行中　无实体碰撞", fg="white",
                              bg="#af302b" if alert else "#31544d", wraplength=820)
        self.camera.lookat[:] = (*ctrl.base.xpos[:2], 1.03)
        if self.renderer is not None and self.view.winfo_ismapped():
            self.renderer.update_scene(ctrl.data, camera=self.camera)
            pixels = self.renderer.render()
            width, height = self.render_size
            header = f"P6\n{width} {height}\n255\n".encode("ascii")
            frame = header + pixels.tobytes()
            if self.photo is None or (self.photo.width(), self.photo.height()) != self.render_size:
                self.photo = tk.PhotoImage(master=self.root, data=frame, format="PPM")
                self.view.itemconfigure(self.image_item, image=self.photo)
            else:
                self.photo.configure(data=frame, format="PPM")
        self.pending = self.root.after(16, self.tick)

    def close(self):
        if self.pending is not None:
            self.root.after_cancel(self.pending)
        if self.resize_task is not None:
            self.root.after_cancel(self.resize_task)
        if self.renderer is not None:
            self.renderer.close()
        self.root.destroy()


if __name__ == "__main__":
    if sys.platform == "win32":
        import ctypes
        # Give Tk physical monitor pixels before it creates the first window.
        user32 = ctypes.windll.user32
        if hasattr(user32, "SetProcessDpiAwarenessContext"):
            user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        else:
            user32.SetProcessDPIAware()
    root = tk.Tk()
    Window(root)
    root.mainloop()
