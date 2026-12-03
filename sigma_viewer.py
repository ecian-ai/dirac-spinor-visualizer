"""Native interactive Pauli-matrix and Dirac-spinor explorer."""

import math
import time
import tkinter as tk
from tkinter import ttk

import numpy as np

from sigma_model import (I2, LorentzFrame, axis_angle, multiply, pauli_matrix,
                         phase_flag, spin_step, stereographic, su2)


BG, PANEL, PLOT = "#101820", "#18252e", "#101d26"
INK, MUTED, LINE = "#eff5f6", "#a2b7c2", "#344956"
CYAN, AMBER = "#5fdfd1", "#ffbc78"
AXIS_COLORS = ("#f28f97", "#93d5a5", "#89b7fa")
FONT, MONO = "Microsoft YaHei UI", "Consolas"
MODES = ("狄拉克双球", "泡利坐标", "四元数投影")
TAU = 2 * np.pi


def sphere_grid():
    t = np.linspace(0, TAU, 97)
    curves = []
    for latitude in np.deg2rad([-60, -30, 0, 30, 60]):
        curves.append(np.column_stack((np.cos(t) * np.cos(latitude),
                                       np.sin(t) * np.cos(latitude),
                                       np.full_like(t, np.sin(latitude)))))
    for longitude in np.arange(6) * np.pi / 6:
        curves.append(np.column_stack((np.cos(t) * np.cos(longitude),
                                       np.cos(t) * np.sin(longitude), np.sin(t))))
    return np.array(curves)


def great_circles():
    t = np.linspace(0, TAU, 361)
    circles = np.zeros((3, len(t), 4))
    circles[:, :, 0] = np.cos(t)
    for i in range(3):
        circles[i, :, i + 1] = np.sin(t)
    return circles


GRID, CIRCLES = sphere_grid(), great_circles()
OUTLINE = np.column_stack((np.cos(np.linspace(0, TAU, 97)), np.sin(np.linspace(0, TAU, 97))))
SIGNS = ("σ₁", "σ₂", "σ₃")


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2])


def complex_text(z, digits=3):
    small = 0.5 * 10**-digits
    real = 0.0 if abs(z.real) < small else z.real
    imag = 0.0 if abs(z.imag) < small else z.imag
    return f"{real: .{digits}f}{imag:+.{digits}f}i"


def matrix_text(mat):
    return "\n".join("[ " + "   ".join(complex_text(z) for z in row) + " ]" for row in mat)


def label(parent, value, size=14, color=INK, bg=PANEL, bold=False, **options):
    return tk.Label(parent, text=value, bg=bg, fg=color,
                    font=(FONT, -size, "bold" if bold else "normal"), **options)


def button(parent, caption, command):
    return tk.Button(parent, text=caption, command=command, bg=LINE, fg=INK,
                     activebackground=CYAN, activeforeground=BG, relief="flat",
                     borderwidth=0, padx=10, pady=5, cursor="hand2", font=(FONT, -13))


class Scene(tk.Canvas):
    """Retain Tk items between frames. Coordinates are projected in NumPy."""

    def __init__(self, parent, app):
        super().__init__(parent, bg=PLOT, highlightthickness=0, width=1, height=1)
        self.app = app
        self.items = {}
        self.bind("<Configure>", app.schedule)
        self.bind("<ButtonPress-1>", app.start_drag)
        self.bind("<B1-Motion>", app.drag)
        self.bind("<Double-Button-1>", app.reset_camera)
        self.bind("<MouseWheel>", lambda e: app.zoom_by(1.12 if e.delta > 0 else 1 / 1.12))
        self.bind("<Button-4>", lambda e: app.zoom_by(1.12))
        self.bind("<Button-5>", lambda e: app.zoom_by(1 / 1.12))

    def begin(self, extent):
        width, height = self.winfo_width(), self.winfo_height()
        self.center = np.array([width / 2, height / 2])
        self.scale = max(1, min(width - 46, height - 38)) * self.app.zoom / (2 * extent)
        self.used = set()

    def item(self, key, kind, coords, **style):
        self.used.add(key)
        if key in self.items:
            item_id, old_style = self.items[key]
            self.coords(item_id, *coords)
            if old_style != style:
                self.itemconfigure(item_id, **style)
        else:
            item_id = getattr(self, "create_" + kind)(*coords, **style)
        self.items[key] = (item_id, style)
        self.tag_raise(item_id)

    def finish(self):
        for key in self.items.keys() - self.used:
            item_id, _ = self.items.pop(key)
            self.delete(item_id)

    def project(self, points):
        return np.asarray(points) @ self.app.camera[:2].T * self.scale + self.center

    def line(self, key, points, color, width=1, **style):
        coords = self.project(points).ravel().tolist()
        self.item(key, "line", coords, fill=color, width=width, **style)

    def text_at(self, key, xy, value, color):
        self.item(key, "text", xy, text=value, fill=color, font=(FONT, -13))

    def dot(self, key, pos, color, radius=5):
        x, y = self.project(pos)
        self.item(key, "oval", (x-radius, y-radius, x+radius, y+radius),
                  fill=color, outline=PLOT, width=1)

    def grid_sphere(self, radius):
        if radius * self.scale < 1:
            return
        for i, curve in enumerate(GRID):
            self.line(("ring", i), curve * radius, "#2b414e")
            for j, (start, end) in enumerate(runs(curve @ self.app.camera[2] >= 0)):
                if end - start > 1:
                    self.line(("front", i, j), curve[start:end] * radius, "#496675")
        x, y = self.center
        r = radius * self.scale
        self.item("rim", "oval", (x-r, y-r, x+r, y+r), outline="#63818d")

    def axes(self, length, names=SIGNS):
        for i, end in enumerate(np.eye(3) * length):
            self.line(("axis", i), [-end, end], AXIS_COLORS[i], arrow=tk.LAST)
            self.text_at(("label", i), self.project(1.07 * end), names[i], AXIS_COLORS[i])

    def transformed_sphere(self, radius, spatial, time_vector):
        """Project one constant-seed-time sphere after its Lorentz sandwich."""
        if radius < 1e-15:
            return
        center = radius * time_vector
        shape = radius * spatial
        camera = self.app.camera
        facing = np.linalg.solve(spatial, camera[2])
        mesh = GRID @ shape.T + center
        for i, curve in enumerate(mesh):
            self.line(("ring", i), curve, "#304754")
            for j, (start, end) in enumerate(runs(GRID[i] @ facing > 0)):
                if end - start > 1:
                    self.line(("front", i, j), curve[start:end], "#688593")
        axes, lengths, _ = np.linalg.svd(camera[:2] @ shape, full_matrices=False)
        rim = self.project(center) + (OUTLINE * lengths) @ axes.T * self.scale
        self.item("mesh outline", "line", rim.ravel().tolist(), fill="#91a8b2", width=1)
        if np.linalg.norm(center) * self.scale > 3:
            self.line("center offset", [np.zeros(3), center], MUTED, dash=(2, 3))
            self.dot("mesh center", center, MUTED, 3)

    def arrow(self, key, point, color):
        self.line(("vector", key), [np.zeros(3), point], color, 3, arrow=tk.LAST)
        self.dot(("tip", key), point, color)

    def flag(self, point, normal, flag, color):
        # Size the annotation in pixels so a small chiral weight still has a legible flag.
        size = 21 / self.scale
        top = point + size * normal
        bottom = point + 0.35 * size * normal
        middle = (top + bottom) / 2
        self.line("flag mast", [point, top], color, 2)
        self.line("phase zero", [middle, middle + 1.4 * size * flag.zero], INK, dash=(3, 3))
        vertices = [bottom, top, middle + size * flag.direction]
        self.item("phase flag", "polygon", self.project(vertices).ravel().tolist(),
                  fill=color, outline=INK, width=1)


class Explorer:
    def __init__(self, root):
        self.root = root
        root.title("泡利矩阵 · 旋量与旋转")
        root.configure(bg=BG)
        root.geometry("1140x740")
        root.minsize(880, 600)
        self.mode = -1
        self.pending = self.timer = None
        self.vars = {}
        self.history = [(LorentzFrame(), "初态")]
        self.reset_camera()
        header = tk.Frame(root, bg=BG)
        header.pack(fill="x", padx=18, pady=(12, 10))
        label(header, "泡利矩阵", 24, bg=BG, bold=True).pack(side="left")
        self.tabs = []
        for i, name in enumerate(MODES):
            tab = button(header, name, lambda idx=i: self.switch(idx))
            tab.pack(side="left", padx=(16 if i == 0 else 3, 0))
            self.tabs.append(tab)
        body = tk.Frame(root, bg=BG)
        body.pack(fill="both", expand=True, padx=14, pady=(0, 14))
        self.sidebar = tk.Frame(body, bg=PANEL, width=255)
        self.sidebar.pack(side="left", fill="y", padx=(0, 8))
        self.sidebar.pack_propagate(False)
        self.main = tk.Frame(body, bg=BG)
        self.main.pack(side="left", fill="both", expand=True)
        root.bind("<space>", self.space)
        self.switch(0)

    def reset_camera(self, event=None):
        self.yaw, self.pitch, self.zoom = 0.67, 0.35, 1.0
        if self.mode >= 0:
            self.schedule()

    @property
    def camera(self):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        u, v = math.cos(self.pitch), math.sin(self.pitch)
        return np.array([[-s, c, 0], [c*v, s*v, -u], [c*u, s*u, v]])

    def start_drag(self, event):
        self.drag_pos = event.x_root, event.y_root

    def drag(self, event):
        x, y = self.drag_pos
        self.yaw -= (event.x_root - x) * 0.009
        self.pitch = np.clip(self.pitch + (event.y_root - y) * 0.009, -1.52, 1.52)
        self.start_drag(event)
        self.schedule()

    def zoom_by(self, factor):
        self.zoom = np.clip(self.zoom * factor, 0.4, 2.8)
        self.schedule()

    def schedule(self, *_):
        if self.pending is None:
            self.pending = self.root.after_idle(self.draw)

    def switch(self, mode):
        self.pause()
        for parent in (self.sidebar, self.main):
            for child in parent.winfo_children():
                child.destroy()
        self.mode = mode
        self.reset_camera()
        for i, tab in enumerate(self.tabs):
            tab.config(bg=CYAN if i == mode else LINE, fg=BG if i == mode else INK)
        self.controls = tk.Frame(self.sidebar, bg=PANEL)
        self.controls.pack(fill="x", padx=14, pady=6)
        self.scenes, self.readouts = [], []
        self.make_controls()
        deck = tk.Frame(self.main, bg=BG)
        deck.pack(fill="both", expand=True)
        titles = (("左手旋量  L", "右手旋量  R"), ("厄米矩阵的空间分量",),
                  ("S³ 立体投影",))[mode]
        for i, title in enumerate(titles):
            card = tk.Frame(deck, bg=PLOT)
            card.grid(row=0, column=i, sticky="nsew", padx=(6 if i else 0, 0))
            deck.columnconfigure(i, weight=1, uniform="card")
            label(card, title, 18, CYAN if i == 0 else AMBER, PLOT, True).pack(
                anchor="w", padx=14, pady=(10, 0))
            scene = Scene(card, self)
            scene.pack(fill="both", expand=True)
            self.scenes.append(scene)
            info = label(card, "", 12, MUTED, PLOT)
            info.pack(anchor="w", padx=12, pady=(0, 8))
            self.readouts.append(info)
        deck.rowconfigure(0, weight=1)
        self.ruler = tk.Canvas(self.main, bg=PANEL, height=77, width=10, highlightthickness=0)
        self.ruler.pack(fill="x", pady=6)
        self.ruler.bind("<Configure>", self.schedule)
        self.data = tk.Label(self.main, anchor="w", justify="left", bg=PANEL, fg=INK,
                             font=(MONO, -14), padx=14, pady=8)
        self.data.pack(fill="x")
        self.schedule()

    def section(self, name):
        label(self.controls, name, 15, bold=True).pack(anchor="w", pady=(7, 4))

    def var(self, key, cls, initial):
        if key not in self.vars:
            self.vars[key] = cls(value=initial)
            self.vars[key].trace_add("write", self.schedule)
        return self.vars[key]

    def slider(self, key, name, low, high, step, initial, *, editable=False):
        row = tk.Frame(self.controls, bg=PANEL)
        row.pack(fill="x")
        label(row, name, 13, MUTED, width=5, anchor="w").pack(side="left")
        var = self.var(key, tk.DoubleVar, initial)
        scale = tk.Scale(row, variable=var, from_=low, to=high, resolution=step,
                         orient="horizontal", showvalue=False, width=5, sliderlength=13,
                         bg=PANEL, fg=INK, troughcolor=LINE, activebackground=CYAN, bd=0,
                         highlightthickness=0)
        scale.pack(side="left", expand=True, fill="x")
        if editable:
            self.step_text = tk.StringVar(value=f"{var.get():g}")
            entry = tk.Entry(row, textvariable=self.step_text, width=6, justify="right",
                             bg=BG, fg=INK, insertbackground=INK, font=(MONO, -13))
            entry.pack(side="right")
            sync = var.trace_add("write", lambda *_: self.step_text.set(f"{var.get():g}"))
            entry.bind("<Destroy>", lambda _: var.trace_remove("write", sync))
            entry.bind("<Return>", lambda _: self.accept_step_text())
        else:
            tk.Label(row, textvariable=var, bg=PANEL, fg=INK, font=(MONO, -13),
                     anchor="e", width=6).pack(side="right")
        return scale

    def options(self, key, choices, initial):
        selector = ttk.Combobox(self.controls, values=choices, state="readonly",
                                textvariable=self.var(key, tk.StringVar, initial),
                                font=(FONT, -13))
        selector.pack(fill="x", pady=2)
        return selector

    def make_controls(self):
        if self.mode == 0:
            self.section("初态")
            self.slider("m", "m", 0, 3, 0.01, 1)
            self.slider("theta", "θ / °", 0, 180, 1, 0)
            self.slider("phi", "φ / °", -180, 180, 1, 0)
            self.section("下一步 · 实验室坐标轴")
            kind = self.options("kind", ("Boost · 快度 η", "空间旋转 · 角度 °"), "Boost · 快度 η")
            kind.bind("<<ComboboxSelected>>", self.change_kind)
            axis = self.options("axis", ("x", "y", "z"), "z")
            axis.config(state="normal")
            label(self.controls, "方向可选轴，或输入向量如 1,1,0", 12, MUTED).pack(anchor="w")
            bound = 720 if self.rotating() else 2
            self.amount = self.slider("amount", "步长", -bound, bound,
                                      1 if self.rotating() else 0.01, 0, editable=True)
            row = tk.Frame(self.controls, bg=PANEL)
            row.pack(fill="x", pady=3)
            for name, action in (("应用此步", self.commit), ("撤销", self.undo), ("重置", self.reset_sequence)):
                button(row, name, action).pack(side="left", padx=(0, 4))
            self.rest = button(self.controls, "逆 boost 回到动量静止系", self.return_to_rest)
            self.rest.pack(fill="x")
            self.status = label(self.controls, "", 12, MUTED, wraplength=212, justify="left")
            self.status.pack(anchor="w", pady=2)
            self.section("实验室原点的时间")
            self.slider("t", "t", 0, 20, 0.01, 0)
        elif self.mode == 1:
            self.section("H 的实系数")
            for key, name, val in zip(("a0", "x", "y", "z"), ("I", *SIGNS), (0, 1, 1, 0)):
                self.slider(key, name, -2, 2, 0.01, val)
        else:
            for key, name, axis, angle in (("a", "旋转 A", "σ₁", 70), ("b", "旋转 B", "σ₂", 40)):
                self.section(name)
                self.options(key + "axis", SIGNS, axis)
                self.slider(key, "角 / °", 0, 720, 1, angle)
            self.section("作用顺序")
            self.options("order", ("AB（先 B 后 A）", "BA（先 A 后 B）"), "AB（先 B 后 A）")
        if self.mode != 1:
            self.play = button(self.controls, self.play_caption(), self.toggle)
            self.play.pack(fill="x", pady=(10, 0))
        foot = tk.Frame(self.sidebar, bg=PANEL)
        foot.pack(side="bottom", anchor="w", padx=12, pady=4)
        button(foot, "复位视角", self.reset_camera).pack(side="left")
        label(foot, "拖动转视角 · 滚轮缩放", 12, MUTED).pack(side="left", padx=4)

    def rotating(self):
        return self.vars["kind"].get().startswith("空间")

    def change_kind(self, event=None):
        self.vars["amount"].set(0)
        bound = 720 if self.rotating() else 2
        self.amount.config(from_=-bound, to=bound, resolution=1 if self.rotating() else 0.01)

    def preview(self):
        current, last = self.history[-1]
        amount = self.vars["amount"].get()
        if amount == 0:
            return current, last
        axis_text = self.vars["axis"].get().strip().lower()
        if axis_text in ("x", "y", "z"):
            axis = np.eye(3)["xyz".index(axis_text)]
        else:
            try:
                axis = [float(s) for s in axis_text.replace("，", ",").split(",")]
            except ValueError:
                raise ValueError("方向请输入 x、y、z 或三个逗号分隔的数") from None
        rotate = self.rotating()
        step = spin_step(axis, np.deg2rad(amount) if rotate else amount, rotation=rotate)
        name = f"绕 {axis_text} 转 {amount:g}°" if rotate else f"沿 {axis_text} boost η={amount:g}"
        return current.then(step), name

    def accept_step_text(self):
        lo, hi = float(self.amount["from"]), float(self.amount["to"])
        try:
            value = float(self.step_text.get())
            if not lo <= value <= hi:
                raise ValueError
        except ValueError:
            self.status.config(text=f"步长须在 {lo:g} 到 {hi:g} 之间", fg=AMBER)
            return False
        self.amount.set(value)
        return True

    def commit(self):
        if not self.accept_step_text():
            return
        if self.vars["amount"].get() != 0:
            try:
                self.history.append(self.preview())
            except ValueError as error:
                self.status.config(text=str(error))
                return
            self.vars["amount"].set(0)

    def undo(self):
        if self.vars["amount"].get() == 0 and len(self.history) > 1:
            self.history.pop()
        self.vars["amount"].set(0)

    def reset_sequence(self):
        self.history = self.history[:1]
        self.vars["amount"].set(0)
        self.vars["t"].set(0)
        self.pause()

    def return_to_rest(self):
        if not self.accept_step_text():
            return
        try:
            frame, name = self.preview()
            rest = frame.back_to_rest()
        except ValueError as error:
            self.status.config(text=str(error))
            return
        if self.vars["amount"].get() != 0:
            self.history.append((frame, name))
        if rest is not frame:
            self.history.append((rest, "逆 boost 回静止系"))
        self.vars["amount"].set(0)

    def play_caption(self):
        return "播放时间" if self.mode == 0 else "播放旋转 A"

    def pause(self):
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None
            self.play.configure(text=self.play_caption())

    def space(self, event):
        if self.mode != 1 and event.widget.winfo_class() not in ("Button", "TCombobox", "Entry"):
            self.toggle()
            return "break"

    def toggle(self):
        if self.timer is not None:
            self.pause()
            return
        key = "t" if self.mode == 0 else "a"
        self.last_value = self.vars[key].get()
        self.play_value = self.last_value
        self.clock = time.perf_counter()
        self.play.config(text="暂停")
        self.tick()

    def tick(self):
        now = time.perf_counter()
        key, speed, maximum, digits = ("t", 1, 20, 2) if self.mode == 0 else ("a", 45, 720, 0)
        current = self.vars[key].get()
        if current != self.last_value:
            self.play_value = current
        self.play_value = (self.play_value + (now - self.clock) * speed) % maximum
        self.clock = now
        self.last_value = round(self.play_value, digits)
        self.vars[key].set(self.last_value)
        self.timer = self.root.after(16, self.tick)

    def scalar_axis(self, low, high, markers):
        ruler = self.ruler
        ruler.delete("all")
        width = ruler.winfo_width()
        x0, x1, y = 91, max(92, width - 60), 38
        title = "ρ 的 a₀" if self.mode == 0 else "σ₀ = I"
        ruler.create_text(14, y, anchor="w", text=title, fill=INK, font=(FONT, -16, "bold"))
        ruler.create_line(x0, y, x1, y, fill=MUTED, width=2)
        for val in np.linspace(low, high, 5):
            x = x0 + (val-low) / (high-low) * (x1-x0)
            ruler.create_line(x, y-3, x, y+4, fill=MUTED)
            ruler.create_text(x, y+12, text=f"{val:g}", fill=MUTED, font=(MONO, -11))
        for i, (name, val, color) in enumerate(markers):
            x = x0 + (val-low) / (high-low) * (x1-x0)
            yy = 12 if i == 0 else 67
            ruler.create_line(x, yy+8 if i == 0 else yy-8, x, y, fill=color, width=2)
            ruler.create_oval(x-3, y-3, x+3, y+3, fill=color, outline=color)
            ruler.create_text(x, yy, text=f"{name}  {val:.4f}", fill=color, font=(MONO, -13, "bold"))

    def draw(self):
        self.pending = None
        values = {k: v.get() for k, v in self.vars.items()}
        if self.mode == 0:
            self.draw_dirac(values)
        elif self.mode == 1:
            self.draw_pauli(values)
        else:
            self.draw_quaternion(values)

    def draw_dirac(self, v):
        try:
            frame, name = self.preview()
            mode = "预览" if v["amount"] else "最近"
            self.status.config(text=f"已应用 {len(self.history)-1} 步 · {mode}：{name}", fg=MUTED)
        except ValueError as exc:
            self.status.config(text=f"{exc}（显示已应用状态）", fg=AMBER)
            frame = self.history[-1][0]
        self.rest.config(state="normal" if v["m"] > 0 else "disabled")
        wave, momentum, densities, radii = frame.observe(
            v["m"], np.deg2rad(v["theta"]), np.deg2rad(v["phi"]), v["t"])
        transform = frame.lorentz
        bound = max(radii) * (transform[0, 0] + np.linalg.norm(transform[1:, 0]))
        extent = 1.18 * bound
        markers, readings = [], []
        for i, (spin, name, color) in enumerate(((wave.left, "L", CYAN), (wave.right, "R", AMBER))):
            scene, info = self.scenes[i], self.readouts[i]
            scalar, point = densities[i][0], densities[i][1:]
            time_vector = (-1 if i == 0 else 1) * transform[1:, 0]
            scene.begin(extent)
            scene.transformed_sphere(radii[i], transform[1:, 1:], time_vector)
            scene.axes(bound)
            scene.arrow(name, point, color)
            flag = phase_flag(spin)
            if flag is None:
                phase_text = "零旋量，公共相位无定义"
            else:
                scene.flag(point, point / scalar, flag, color)
                basis = ("上", "下")[flag.component]
                phase_text = f"旗角 {np.rad2deg(flag.angle):+.1f}°（以{basis}分量定相）"
            info.config(text=coord_text(point, "a") + "\n" + phase_text
                        + f"\nI′ = {transform[0,0]:.3f} I + b·σ    " + coord_text(time_vector, "b"),
                        wraplength=max(160, scene.winfo_width() - 22), justify="left")
            markers.append((name, scalar, color))
            scene.finish()
            readings.append(f"{name}  [ {complex_text(spin[0])}   {complex_text(spin[1])} ]ᵀ")
        self.scalar_axis(0, max(0.5, bound), markers)
        off_diag = [chi[0] * chi[1].conjugate() for chi in (wave.left, wave.right)]
        readings.append(f"(ρL)₁₂ = {complex_text(off_diag[0])}    (ρR)₁₂ = {complex_text(off_diag[1])}")
        readings.append(f"E = {wave.energy:.4f}   {coord_text(momentum, 'p')}   残差 {wave.residual:.1e}")
        event = frame.seed_event(v["t"])
        readings.append(f"初始系事件  t₀ = {event[0]:.3f}   " + coord_text(event[1:], "x₀"))
        if v["m"] > 0:
            angle, axis = frame.rest_rotation()
            rotation_text = f"去净 boost 后的旋转  {np.rad2deg(angle):.2f}°"
            if axis is not None:
                rotation_text += "   " + coord_text(axis, "轴")
            readings.append(rotation_text)
        self.data.config(text="\n".join(readings))

    def draw_pauli(self, v):
        point = np.array([v["x"], v["y"], v["z"]])
        scene = self.scenes[0]
        scene.begin(max(1.35, np.linalg.norm(point) * 1.12))
        scene.grid_sphere(1)
        scene.axes(max(1.13, max(abs(point)) * 1.04))
        scene.arrow("H", point, CYAN)
        scene.finish()
        self.readouts[0].config(text=coord_text(point, "a") + "     ·     网格半径 1")
        self.scalar_axis(-2, 2, [("a0", v["a0"], CYAN)])
        mat = pauli_matrix(v["a0"], point)
        error = np.linalg.norm(mat.conj().T @ mat - I2)
        self.data.config(text=matrix_text(mat) + f"\nH     ‖H†H − I‖ = {error:.2e}")

    def draw_quaternion(self, v):
        a = axis_angle(SIGNS.index(v["aaxis"]), np.deg2rad(v["a"]))
        b = axis_angle(SIGNS.index(v["baxis"]), np.deg2rad(v["b"]))
        q = multiply(a, b) if v["order"].startswith("AB") else multiply(b, a)
        chart = self.scenes[0]
        chart.begin(2.4)
        chart.axes(2, ("X₁", "X₂", "X₃"))
        curves = stereographic(multiply(q, CIRCLES))
        for i, curve in enumerate(curves):
            for j, (start, end) in enumerate(runs(np.linalg.norm(curve, axis=1) <= 8)):
                if end - start > 1:
                    chart.line(("circle", i, j), curve[start:end], AXIS_COLORS[i], 2)
        pos = stereographic(q)
        projected = chart.project(pos)
        if not np.all(np.isfinite(pos)):
            note = "U 位于投影极点（∞）"
        elif np.any(projected < 0) or np.any(projected > [chart.winfo_width(), chart.winfo_height()]):
            note = "U 的投影超出当前视窗"
        else:
            chart.dot("U", pos, CYAN, 6)
            note = "亮点为 U 的投影"
        chart.finish()
        self.readouts[0].config(text=note)
        self.scalar_axis(-1, 1, [("w", q[0], CYAN)])
        mat = su2(q)
        err = np.linalg.norm(mat.conj().T @ mat - I2)
        self.data.config(text=f"v = ({q[1]:+.3f}, {q[2]:+.3f}, {q[3]:+.3f})"
                              f"     ‖U†U − I‖ = {err:.1e}\n" + matrix_text(mat))


def coord_text(point, symbol):
    return symbol + " = (" + ",  ".join(f"{value:+.3f}" for value in point) + ")"


if __name__ == "__main__":
    window = tk.Tk()
    Explorer(window)
    window.mainloop()
