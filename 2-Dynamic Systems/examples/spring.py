"""
Mass–Spring–Damper with PID control (Pygame)
-------------------------------------------
This script simulates a 1D mass–spring–damper system and controls the mass position
using a PID controller. Everything is organized with classes and commented in English.

Controls
--------
ESC            : Quit
SPACE          : Toggle PID controller ON/OFF
LEFT / RIGHT   : Move position setpoint (target) left/right
R              : Reset system state
H              : Toggle auto-reload on file save
MOUSE (top-right sliders): Adjust Kp, Ki, Kd by dragging
1 / 2          : Decrease / Increase Kp
3 / 4          : Decrease / Increase Ki
5 / 6          : Decrease / Increase Kd
"""

from __future__ import annotations
import os
import sys
import pygame


# -----------------------------
# Core physics model
# -----------------------------
class MassSpringDamper:
    """
    Continuous-time model:
        m * x_ddot + c * x_dot + k * (x - x_eq) = u + d

    Where:
        x      : position (m)
        x_dot  : velocity (m/s)
        u      : external control force (N)
        d      : external disturbance force (N)
        x_eq   : equilibrium position (m), usually 0
    """

    def __init__(self, m: float, k: float, c: float, x_eq: float = 0.0) -> None:
        self.m = float(m)
        self.k = float(k)
        self.c = float(c)
        self.x_eq = float(x_eq)

        # State variables
        self.x = 0.0
        self.v = 0.0

    def reset(self, x: float = 0.0, v: float = 0.0) -> None:
        self.x = float(x)
        self.v = float(v)

    def step(self, dt: float, u: float, disturbance: float = 0.0) -> None:
        """
        Integrate one time step using semi-implicit Euler:
            a = (u + d - c*v - k*(x - x_eq)) / m
            v <- v + a*dt
            x <- x + v*dt
        This method is stable enough for interactive simulations with small dt.
        """
        dt = float(dt)
        u = float(u)
        disturbance = float(disturbance)

        # Compute acceleration from force balance
        spring_force = -self.k * (self.x - self.x_eq)
        damping_force = -self.c * self.v
        total_force = u + disturbance + spring_force + damping_force
        a = total_force / self.m

        # Semi-implicit Euler integration
        self.v += a * dt
        self.x += self.v * dt


# -----------------------------
# PID controller
# -----------------------------
class PIDController:
    """
    Discrete-time PID:
        e = r - y
        I <- I + e*dt   (with optional anti-windup clamp)
        D = (e - e_prev)/dt
        u = Kp*e + Ki*I + Kd*D

    Anti-windup here is implemented by clamping the integral state.
    """

    def __init__(
        self,
        kp: float,
        ki: float,
        kd: float,
        u_min: float = -50.0,
        u_max: float = 50.0,
        i_min: float = -10.0,
        i_max: float = 10.0,
    ) -> None:
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)

        # Output saturation limits (actuator force limits)
        self.u_min = float(u_min)
        self.u_max = float(u_max)

        # Integral clamping limits (anti-windup)
        self.i_min = float(i_min)
        self.i_max = float(i_max)

        self.integral = 0.0
        self.e_prev = 0.0
        self.initialized = False
        self.last_p = 0.0
        self.last_i = 0.0
        self.last_d = 0.0
        self.last_u_raw = 0.0

    def reset(self) -> None:
        self.integral = 0.0
        self.e_prev = 0.0
        self.initialized = False
        self.last_p = 0.0
        self.last_i = 0.0
        self.last_d = 0.0
        self.last_u_raw = 0.0

    def update(self, dt: float, setpoint: float, measurement: float) -> float:
        dt = float(dt)
        e = float(setpoint - measurement)

        # Initialize derivative term cleanly on first call
        if not self.initialized:
            self.e_prev = e
            self.initialized = True

        # Integral term with clamping (anti-windup)
        self.integral += e * dt
        self.integral = max(self.i_min, min(self.i_max, self.integral))

        # Derivative term
        de = (e - self.e_prev) / dt if dt > 0.0 else 0.0
        self.e_prev = e

        # PID terms (kept for visualization/teaching)
        self.last_p = self.kp * e
        self.last_i = self.ki * self.integral
        self.last_d = self.kd * de
        self.last_u_raw = self.last_p + self.last_i + self.last_d

        # Saturate output
        u = max(self.u_min, min(self.u_max, self.last_u_raw))
        return u


# -----------------------------
# Rendering utilities
# -----------------------------
class WorldToScreen:
    """
    Converts world coordinates (meters) to screen pixels.
    The world is 1D (x-axis), but we draw it on a horizontal line.
    """

    def __init__(self, width: int, height: int, pixels_per_meter: float) -> None:
        self.width = int(width)
        self.height = int(height)
        self.ppm = float(pixels_per_meter)

        # Choose a vertical center line for the 1D system
        self.y_line = self.height // 2

        # World origin (x=0) mapped to screen center
        self.x0 = self.width // 2

    def x_to_px(self, x_m: float) -> int:
        return int(self.x0 + x_m * self.ppm)

    def px_to_x(self, x_px: int) -> float:
        return (float(x_px) - self.x0) / self.ppm


class Renderer:
    def __init__(self, screen: pygame.Surface, w2s: WorldToScreen) -> None:
        self.screen = screen
        self.w2s = w2s
        self.font = pygame.font.SysFont("consolas", 18)
        self.small_font = pygame.font.SysFont("consolas", 15)

    def draw(
        self,
        plant: MassSpringDamper,
        setpoint: float,
        u: float,
        pid_enabled: bool,
        pid: PIDController,
        x_history: list[float],
        r_history: list[float],
        p_history: list[float],
        i_history: list[float],
        d_history: list[float],
        active_gain: str | None,
    ) -> None:
        self.screen.fill((245, 245, 245))

        # Draw baseline
        pygame.draw.line(
            self.screen,
            (50, 50, 50),
            (0, self.w2s.y_line),
            (self.w2s.width, self.w2s.y_line),
            2,
        )

        # Draw equilibrium marker (x_eq)
        x_eq_px = self.w2s.x_to_px(plant.x_eq)
        pygame.draw.line(
            self.screen,
            (120, 120, 120),
            (x_eq_px, self.w2s.y_line - 60),
            (x_eq_px, self.w2s.y_line + 60),
            2,
        )

        # Draw setpoint marker
        sp_px = self.w2s.x_to_px(setpoint)
        pygame.draw.line(
            self.screen,
            (0, 120, 200),
            (sp_px, self.w2s.y_line - 50),
            (sp_px, self.w2s.y_line + 50),
            3,
        )

        # Draw the mass as a rectangle
        mass_px = self.w2s.x_to_px(plant.x)
        mass_w, mass_h = 60, 40
        rect = pygame.Rect(0, 0, mass_w, mass_h)
        rect.center = (mass_px, self.w2s.y_line)
        pygame.draw.rect(self.screen, (220, 80, 80), rect, border_radius=6)

        # Draw a simple spring visualization between x_eq and mass
        self._draw_spring(x_eq_px, mass_px, self.w2s.y_line, coils=10, amplitude=12)
        self._draw_control_force_arrow(mass_px=mass_px, y=self.w2s.y_line, u=u)
        self._draw_position_ruler()

        # HUD text
        lines = [
            f"PID: {'ON' if pid_enabled else 'OFF'}   (SPACE to toggle)",
            f"Setpoint r = {setpoint:+.3f} m   (LEFT/RIGHT to move)",
            f"Position x = {plant.x:+.3f} m   Velocity v = {plant.v:+.3f} m/s",
            f"Control u = {u:+.3f} N   (saturated to [{pid.u_min:.1f}, {pid.u_max:.1f}] if PID ON)",
            f"P={pid.last_p:+.3f} N   I={pid.last_i:+.3f} N   D={pid.last_d:+.3f} N",
            f"Kp={pid.kp:.2f}  Ki={pid.ki:.2f}  Kd={pid.kd:.2f}   (1/2 Kp, 3/4 Ki, 5/6 Kd)",
            "R to reset",
        ]
        y = 10
        for s in lines:
            surf = self.font.render(s, True, (20, 20, 20))
            self.screen.blit(surf, (10, y))
            y += 22

        self._draw_pid_sliders(pid=pid, active_gain=active_gain)
        self._draw_bottom_plots(
            x_history=x_history,
            r_history=r_history,
            p_history=p_history,
            i_history=i_history,
            d_history=d_history,
        )

    def _draw_pid_sliders(self, pid: PIDController, active_gain: str | None) -> None:
        panel_w = 280
        panel_h = 125
        panel_x = self.w2s.width - panel_w - 12
        panel_y = 10
        panel = pygame.Rect(panel_x, panel_y, panel_w, panel_h)

        pygame.draw.rect(self.screen, (252, 252, 252), panel, border_radius=6)
        pygame.draw.rect(self.screen, (120, 120, 120), panel, 1, border_radius=6)

        title = self.small_font.render("PID gains (drag bars)", True, (20, 20, 20))
        self.screen.blit(title, (panel_x + 10, panel_y + 8))

        specs = [
            ("kp", "Kp", pid.kp, 0.0, 80.0, (220, 80, 80), panel_y + 34),
            ("ki", "Ki", pid.ki, 0.0, 20.0, (70, 160, 70), panel_y + 62),
            ("kd", "Kd", pid.kd, 0.0, 30.0, (0, 120, 200), panel_y + 90),
        ]
        bar_x = panel_x + 54
        bar_w = 190
        bar_h = 8

        for key, label, value, v_min, v_max, color, y in specs:
            track = pygame.Rect(bar_x, y, bar_w, bar_h)
            pygame.draw.rect(self.screen, (220, 220, 220), track, border_radius=3)
            pygame.draw.rect(self.screen, (120, 120, 120), track, 1, border_radius=3)

            ratio = 0.0 if v_max <= v_min else (value - v_min) / (v_max - v_min)
            ratio = max(0.0, min(1.0, ratio))
            knob_x = track.left + int(ratio * track.width)
            knob_r = 6 if active_gain == key else 5
            pygame.draw.circle(self.screen, color, (knob_x, track.centery), knob_r)

            gain_label = self.small_font.render(f"{label} {value:5.2f}", True, (20, 20, 20))
            self.screen.blit(gain_label, (panel_x + 10, y - 6))

    def _draw_bottom_plots(
        self,
        x_history: list[float],
        r_history: list[float],
        p_history: list[float],
        i_history: list[float],
        d_history: list[float],
    ) -> None:
        margin = 20
        gap = 20
        plot_y = self.w2s.height - 165
        plot_h = 145
        plot_w = (self.w2s.width - (2 * margin) - gap) // 2

        left_rect = pygame.Rect(margin, plot_y, plot_w, plot_h)
        right_rect = pygame.Rect(margin + plot_w + gap, plot_y, plot_w, plot_h)

        self._draw_series_panel(
            rect=left_rect,
            title="Position x (red) and reference r (blue)",
            series=[
                (x_history, (220, 80, 80)),
                (r_history, (0, 120, 200)),
            ],
            y_min=-1.0,
            y_max=1.0,
        )
        self._draw_series_panel(
            rect=right_rect,
            title="PID terms: P(red), I(green), D(blue)",
            series=[
                (p_history, (220, 80, 80)),
                (i_history, (70, 160, 70)),
                (d_history, (0, 120, 200)),
            ],
            y_min=-60.0,
            y_max=60.0,
        )

    def _draw_series_panel(
        self,
        rect: pygame.Rect,
        title: str,
        series: list[tuple[list[float], tuple[int, int, int]]],
        y_min: float,
        y_max: float,
    ) -> None:
        pygame.draw.rect(self.screen, (255, 255, 255), rect)
        pygame.draw.rect(self.screen, (90, 90, 90), rect, 1)

        if not series or not series[0][0]:
            return

        def to_point(idx: int, value: float, n: int) -> tuple[int, int]:
            x = rect.left + int(idx * (rect.width - 1) / max(1, n - 1))
            v = max(y_min, min(y_max, value))
            y_norm = (v - y_min) / (y_max - y_min)
            y = rect.bottom - 1 - int(y_norm * (rect.height - 1))
            return (x, y)

        zero_y = to_point(0, 0.0, 2)[1]
        pygame.draw.line(self.screen, (210, 210, 210), (rect.left, zero_y), (rect.right - 1, zero_y), 1)

        n = min(len(values) for values, _ in series)
        for values, color in series:
            points = [to_point(i, values[i], n) for i in range(n)]
            if len(points) >= 2:
                pygame.draw.lines(self.screen, color, False, points, 2)

        title_surf = self.small_font.render(title, True, (25, 25, 25))
        self.screen.blit(title_surf, (rect.left + 8, rect.top + 5))

    def _draw_position_ruler(self) -> None:
        ruler_y = self.w2s.y_line + 70
        x_min_m = -1.0
        x_max_m = 1.0
        x0 = self.w2s.x_to_px(x_min_m)
        x1 = self.w2s.x_to_px(x_max_m)

        pygame.draw.line(self.screen, (70, 70, 70), (x0, ruler_y), (x1, ruler_y), 2)

        tick = x_min_m
        while tick <= x_max_m + 1e-9:
            x_tick = self.w2s.x_to_px(tick)
            is_major = abs((tick * 10) % 5) < 1e-9
            tick_h = 10 if is_major else 6
            pygame.draw.line(
                self.screen,
                (70, 70, 70),
                (x_tick, ruler_y - tick_h // 2),
                (x_tick, ruler_y + tick_h // 2),
                1,
            )
            if is_major:
                label = self.small_font.render(f"{tick:+.1f}", True, (30, 30, 30))
                self.screen.blit(label, (x_tick - label.get_width() // 2, ruler_y + 8))
            tick += 0.1

        axis_label = self.small_font.render("Position x [m]", True, (25, 25, 25))
        self.screen.blit(axis_label, (x0, ruler_y - 24))

    def _draw_control_force_arrow(self, mass_px: int, y: int, u: float) -> None:
        # Arrow length scales with |u| and direction follows sign(u).
        if abs(u) < 1e-6:
            return

        max_u_for_scale = 60.0
        max_len = 90
        min_len = 18
        scale = min(1.0, abs(u) / max_u_for_scale)
        arrow_len = int(min_len + scale * (max_len - min_len))
        direction = 1 if u > 0.0 else -1

        start_x = mass_px
        start_y = y - 42
        end_x = start_x + direction * arrow_len
        end_y = start_y

        color = (30, 150, 40)
        pygame.draw.line(self.screen, color, (start_x, start_y), (end_x, end_y), 4)

        head_len = 10
        head_h = 6
        if direction > 0:
            head = [(end_x, end_y), (end_x - head_len, end_y - head_h), (end_x - head_len, end_y + head_h)]
        else:
            head = [(end_x, end_y), (end_x + head_len, end_y - head_h), (end_x + head_len, end_y + head_h)]
        pygame.draw.polygon(self.screen, color, head)

        label = self.small_font.render(f"u={u:+.1f} N", True, color)
        label_x = min(start_x, end_x) + 4
        self.screen.blit(label, (label_x, start_y - 18))

    def _draw_spring(self, x0: int, x1: int, y: int, coils: int = 8, amplitude: int = 10) -> None:
        """
        Draw a zig-zag spring between x0 and x1 on the same y.
        This is only a visual aid; it does not affect physics.
        """
        # Ensure left-to-right drawing
        if x1 < x0:
            x0, x1 = x1, x0

        length = x1 - x0
        if length < 20:
            # Too short to draw a spring nicely; draw a simple line
            pygame.draw.line(self.screen, (80, 80, 80), (x0, y), (x1, y), 2)
            return

        # Build spring polyline
        points = []
        points.append((x0, y))
        step = length / (coils * 2)

        x = float(x0)
        up = True
        for _ in range(coils * 2):
            x += step
            dy = -amplitude if up else amplitude
            points.append((int(x), y + dy))
            up = not up

        points.append((x1, y))

        pygame.draw.lines(self.screen, (80, 80, 80), False, points, 2)


# -----------------------------
# Simulation orchestration
# -----------------------------
class Simulation:
    def __init__(self) -> None:
        pygame.init()

        self.width, self.height = 900, 500
        self.screen = pygame.display.set_mode((self.width, self.height))
        pygame.display.set_caption("Mass–Spring–Damper with PID (1D)")

        self.clock = pygame.time.Clock()
        self.running = True

        # World/screen mapping
        self.w2s = WorldToScreen(self.width, self.height, pixels_per_meter=350.0)
        self.w2s.y_line = 220
        self.renderer = Renderer(self.screen, self.w2s)

        # Plant parameters (tweak these to change the system behavior)
        self.plant = MassSpringDamper(m=1.0, k=25.0, c=4.0, x_eq=0.0)
        self.plant.reset(x=-0.6, v=0.0)

        # PID controller (start with reasonable gains; then tune live)
        self.pid = PIDController(
            kp=35.0, ki=5.0, kd=8.0,
            u_min=-60.0, u_max=60.0,
            i_min=-2.0, i_max=2.0
        )

        self.pid_enabled = True
        self.setpoint = 0.3

        # Current control output (force)
        self.u = 0.0

        # Gain adjustment steps
        self.kp_step = 1.0
        self.ki_step = 0.2
        self.kd_step = 0.5

        # Optional disturbance (set to non-zero if you want a constant bias force)
        self.disturbance = 0.0

        # History buffers for plotting (last ~6.6 s at 120 FPS)
        self.history_len = 800
        self.x_history: list[float] = []
        self.r_history: list[float] = []
        self.p_history: list[float] = []
        self.i_history: list[float] = []
        self.d_history: list[float] = []

        # Hot reload: restart process when this file changes on disk.
        self.auto_reload_enabled = False
        self._script_path = os.path.abspath(__file__)
        self._last_file_mtime = self._get_script_mtime()
        self._reload_check_timer = 0.0

        # Mouse-driven slider state (top-right panel)
        self.active_gain_slider: str | None = None

    def run(self) -> None:
        while self.running:
            dt = self._tick()

            self._handle_events()
            self._update(dt)
            self._check_hot_reload(dt)
            self._render()

        pygame.quit()

    def _tick(self) -> float:
        """
        Use a fixed-ish timestep based on the frame rate.
        The clock tick limits FPS and returns milliseconds since last call.
        """
        ms = self.clock.tick(120)  # Cap FPS; higher FPS gives smoother integration
        dt = ms / 1000.0
        # Clamp dt to avoid huge jumps (e.g., if the window is dragged)
        return min(dt, 1.0 / 30.0)

    def _handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False

            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False

                elif event.key == pygame.K_SPACE:
                    self.pid_enabled = not self.pid_enabled
                    # When toggling PID, reset integral to avoid a sudden jump
                    self.pid.reset()
                    self.u = 0.0

                elif event.key == pygame.K_r:
                    self.plant.reset(x=-0.6, v=0.0)
                    self.pid.reset()
                    self.u = 0.0
                    self.x_history.clear()
                    self.r_history.clear()
                    self.p_history.clear()
                    self.i_history.clear()
                    self.d_history.clear()
                elif event.key == pygame.K_h:
                    self.auto_reload_enabled = not self.auto_reload_enabled

                # Gain tuning keys
                elif event.key == pygame.K_1:
                    self.pid.kp = max(0.0, self.pid.kp - self.kp_step)
                elif event.key == pygame.K_2:
                    self.pid.kp += self.kp_step

                elif event.key == pygame.K_3:
                    self.pid.ki = max(0.0, self.pid.ki - self.ki_step)
                elif event.key == pygame.K_4:
                    self.pid.ki += self.ki_step

                elif event.key == pygame.K_5:
                    self.pid.kd = max(0.0, self.pid.kd - self.kd_step)
                elif event.key == pygame.K_6:
                    self.pid.kd += self.kd_step
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                self.active_gain_slider = self._gain_slider_at(event.pos)
                if self.active_gain_slider is not None:
                    self._set_active_gain_from_mouse(event.pos[0])
            elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
                self.active_gain_slider = None
            elif event.type == pygame.MOUSEMOTION and self.active_gain_slider is not None:
                self._set_active_gain_from_mouse(event.pos[0])

        # Continuous key presses for setpoint movement
        keys = pygame.key.get_pressed()
        if keys[pygame.K_LEFT]:
            self.setpoint -= 0.7 * (1.0 / 120.0)  # Smooth, frame-based
        if keys[pygame.K_RIGHT]:
            self.setpoint += 0.7 * (1.0 / 120.0)

        # Keep setpoint within a visible range
        self.setpoint = max(-1.0, min(1.0, self.setpoint))

    def _slider_layout(self) -> dict[str, pygame.Rect]:
        panel_w = 280
        panel_x = self.width - panel_w - 12
        bar_x = panel_x + 54
        bar_w = 190
        bar_h = 8
        return {
            "kp": pygame.Rect(bar_x, 10 + 34, bar_w, bar_h),
            "ki": pygame.Rect(bar_x, 10 + 62, bar_w, bar_h),
            "kd": pygame.Rect(bar_x, 10 + 90, bar_w, bar_h),
        }

    def _gain_slider_at(self, pos: tuple[int, int]) -> str | None:
        x, y = pos
        for gain, rect in self._slider_layout().items():
            if rect.inflate(0, 12).collidepoint(x, y):
                return gain
        return None

    def _set_active_gain_from_mouse(self, mouse_x: int) -> None:
        if self.active_gain_slider is None:
            return
        layout = self._slider_layout()
        rect = layout[self.active_gain_slider]
        ratio = (mouse_x - rect.left) / max(1, rect.width)
        ratio = max(0.0, min(1.0, ratio))

        if self.active_gain_slider == "kp":
            self.pid.kp = 0.0 + ratio * 80.0
        elif self.active_gain_slider == "ki":
            self.pid.ki = 0.0 + ratio * 20.0
        elif self.active_gain_slider == "kd":
            self.pid.kd = 0.0 + ratio * 30.0

    def _update(self, dt: float) -> None:
        """
        Update control and integrate the plant.
        """
        if self.pid_enabled:
            self.u = self.pid.update(dt=dt, setpoint=self.setpoint, measurement=self.plant.x)
        else:
            # Manual mode: no control force
            self.u = 0.0
            self.pid.last_p = 0.0
            self.pid.last_i = 0.0
            self.pid.last_d = 0.0
            self.pid.last_u_raw = 0.0

        self.plant.step(dt=dt, u=self.u, disturbance=self.disturbance)

        self.x_history.append(self.plant.x)
        self.r_history.append(self.setpoint)
        self.p_history.append(self.pid.last_p)
        self.i_history.append(self.pid.last_i)
        self.d_history.append(self.pid.last_d)
        if len(self.x_history) > self.history_len:
            self.x_history = self.x_history[-self.history_len:]
        if len(self.r_history) > self.history_len:
            self.r_history = self.r_history[-self.history_len:]
        if len(self.p_history) > self.history_len:
            self.p_history = self.p_history[-self.history_len:]
        if len(self.i_history) > self.history_len:
            self.i_history = self.i_history[-self.history_len:]
        if len(self.d_history) > self.history_len:
            self.d_history = self.d_history[-self.history_len:]

    def _get_script_mtime(self) -> float:
        try:
            return os.path.getmtime(self._script_path)
        except OSError:
            return 0.0

    def _check_hot_reload(self, dt: float) -> None:
        if not self.auto_reload_enabled:
            return

        # Polling interval keeps overhead tiny while still feeling instant.
        self._reload_check_timer += dt
        if self._reload_check_timer < 0.25:
            return
        self._reload_check_timer = 0.0

        current_mtime = self._get_script_mtime()
        if current_mtime <= self._last_file_mtime:
            return

        self._last_file_mtime = current_mtime
        pygame.quit()
        os.execv(sys.executable, [sys.executable] + sys.argv)

    def _render(self) -> None:
        self.renderer.draw(
            plant=self.plant,
            setpoint=self.setpoint,
            u=self.u,
            pid_enabled=self.pid_enabled,
            pid=self.pid,
            x_history=self.x_history,
            r_history=self.r_history,
            p_history=self.p_history,
            i_history=self.i_history,
            d_history=self.d_history,
            active_gain=self.active_gain_slider,
        )
        status = "ON" if self.auto_reload_enabled else "OFF"
        hint = self.renderer.small_font.render(f"Auto reload: {status} (H to toggle)", True, (20, 20, 20))
        self.screen.blit(hint, (10, 170))
        pygame.display.flip()

def main() -> None:
    sim = Simulation()
    sim.run()

if __name__ == "__main__":
    main()
