"""
Tank Level Control System (Pygame)
----------------------------------
Interactive simulation of a tank controlled by PID through:
- Ultrasonic sensor (optional noise)
- Controller (PID gains adjustable with sliders)
- Motor driver (command -> PWM dynamics)
- Pump (PWM -> inflow dynamics)
- Tank level process (inflow and outflow)

Main controls
-------------
ESC             : Quit
SPACE           : Toggle PID ON/OFF
O               : Toggle outlet (drain hole) open/closed
R               : Reset system
Mouse drag      : Adjust sliders
"""

from __future__ import annotations

import math
import random
import pygame


def clamp(value: float, vmin: float, vmax: float) -> float:
    return max(vmin, min(vmax, value))


class PIDController:
    def __init__(
        self,
        kp: float,
        ki: float,
        kd: float,
        u_min: float = 0.0,
        u_max: float = 100.0,
        i_min: float = -200.0,
        i_max: float = 200.0,
    ) -> None:
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.u_min = u_min
        self.u_max = u_max
        self.i_min = i_min
        self.i_max = i_max
        self.integral = 0.0
        self.prev_error = 0.0
        self.initialized = False

        self.last_p = 0.0
        self.last_i = 0.0
        self.last_d = 0.0
        self.last_u_raw = 0.0

    def reset(self) -> None:
        self.integral = 0.0
        self.prev_error = 0.0
        self.initialized = False
        self.last_p = 0.0
        self.last_i = 0.0
        self.last_d = 0.0
        self.last_u_raw = 0.0

    def update(self, dt: float, setpoint: float, measurement: float) -> float:
        error = setpoint - measurement
        if not self.initialized:
            self.prev_error = error
            self.initialized = True

        self.integral += error * dt
        self.integral = clamp(self.integral, self.i_min, self.i_max)
        derivative = (error - self.prev_error) / dt if dt > 1e-9 else 0.0
        self.prev_error = error

        self.last_p = self.kp * error
        self.last_i = self.ki * self.integral
        self.last_d = self.kd * derivative
        self.last_u_raw = self.last_p + self.last_i + self.last_d
        return clamp(self.last_u_raw, self.u_min, self.u_max)


class MotorDriver:
    """First-order dynamics for PWM output."""

    def __init__(self, tau: float = 0.25) -> None:
        self.tau = tau
        self.pwm = 0.0

    def reset(self) -> None:
        self.pwm = 0.0

    def update(self, dt: float, pwm_cmd: float) -> float:
        pwm_cmd = clamp(pwm_cmd, 0.0, 100.0)
        alpha = dt / max(1e-6, self.tau)
        self.pwm += (pwm_cmd - self.pwm) * clamp(alpha, 0.0, 1.0)
        return self.pwm


class Pump:
    """Pump converts PWM to inflow using first-order response."""

    def __init__(self, q_max: float = 0.0025, tau: float = 0.5) -> None:
        self.q_max = q_max
        self.tau = tau
        self.state = 0.0
        self.q_in = 0.0

    def reset(self) -> None:
        self.state = 0.0
        self.q_in = 0.0

    def update(self, dt: float, pwm: float) -> float:
        cmd = clamp(pwm / 100.0, 0.0, 1.0)
        alpha = dt / max(1e-6, self.tau)
        self.state += (cmd - self.state) * clamp(alpha, 0.0, 1.0)
        self.q_in = self.q_max * self.state
        return self.q_in


class TankPlant:
    """
    Tank model:
        dh/dt = (qin - qout) / A
        qout = k_out * sqrt(h)
    """

    def __init__(self, area: float = 0.08, k_out: float = 0.0018, h_max: float = 1.2) -> None:
        self.area = area
        self.k_out_base = k_out
        self.h_max = h_max
        self.h = 0.25
        self.q_out = 0.0
        self.outlet_open = True
        self.orifice_area = 1.0

    def reset(self, h: float = 0.25) -> None:
        self.h = clamp(h, 0.0, self.h_max)
        self.q_out = 0.0

    def update(self, dt: float, q_in: float) -> float:
        k_eff = self.k_out_base * self.orifice_area
        self.q_out = k_eff * math.sqrt(max(self.h, 0.0)) if self.outlet_open else 0.0
        dh = (q_in - self.q_out) / self.area
        self.h = clamp(self.h + dh * dt, 0.0, self.h_max)
        return self.h


class UltrasonicSensor:
    def __init__(self, noise_std: float = 0.003) -> None:
        self.noise_std = noise_std

    def measure(self, true_height: float) -> float:
        if self.noise_std > 0.0:
            return max(0.0, true_height + random.gauss(0.0, self.noise_std))
        return max(0.0, true_height)


class Slider:
    def __init__(
        self,
        key: str,
        label: str,
        vmin: float,
        vmax: float,
        value: float,
        unit: str = "",
        color: tuple[int, int, int] = (40, 120, 220),
    ) -> None:
        self.key = key
        self.label = label
        self.vmin = vmin
        self.vmax = vmax
        self.value = clamp(value, vmin, vmax)
        self.unit = unit
        self.color = color
        self.track = pygame.Rect(0, 0, 10, 10)
        self.active = False

    def set_rect(self, x: int, y: int, w: int, h: int) -> None:
        self.track = pygame.Rect(x, y, w, h)

    def value_to_x(self) -> int:
        ratio = (self.value - self.vmin) / max(1e-9, self.vmax - self.vmin)
        ratio = clamp(ratio, 0.0, 1.0)
        return self.track.left + int(ratio * self.track.width)

    def set_from_mouse_x(self, mx: int) -> None:
        ratio = (mx - self.track.left) / max(1, self.track.width)
        ratio = clamp(ratio, 0.0, 1.0)
        self.value = self.vmin + ratio * (self.vmax - self.vmin)

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            if self.track.inflate(0, 16).collidepoint(event.pos):
                self.active = True
                self.set_from_mouse_x(event.pos[0])
                return True
        elif event.type == pygame.MOUSEBUTTONUP and event.button == 1:
            self.active = False
        elif event.type == pygame.MOUSEMOTION and self.active:
            self.set_from_mouse_x(event.pos[0])
            return True
        return False

    def draw(self, surf: pygame.Surface, font: pygame.font.Font, small: pygame.font.Font) -> None:
        pygame.draw.rect(surf, (225, 225, 225), self.track, border_radius=3)
        pygame.draw.rect(surf, (135, 135, 135), self.track, 1, border_radius=3)
        knob_r = 7 if self.active else 6
        pygame.draw.circle(surf, self.color, (self.value_to_x(), self.track.centery), knob_r)

        label = font.render(f"{self.label}: {self.value:5.2f}{self.unit}", True, (25, 25, 25))
        surf.blit(label, (self.track.left, self.track.top - 21))
        min_text = small.render(f"{self.vmin:.1f}", True, (60, 60, 60))
        max_text = small.render(f"{self.vmax:.1f}", True, (60, 60, 60))
        surf.blit(min_text, (self.track.left, self.track.bottom + 2))
        surf.blit(max_text, (self.track.right - max_text.get_width(), self.track.bottom + 2))


class Toggle:
    def __init__(self, label: str, value: bool = False) -> None:
        self.label = label
        self.value = value
        self.rect = pygame.Rect(0, 0, 10, 10)

    def set_rect(self, x: int, y: int, w: int, h: int) -> None:
        self.rect = pygame.Rect(x, y, w, h)

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1 and self.rect.collidepoint(event.pos):
            self.value = not self.value
            return True
        return False

    def draw(self, surf: pygame.Surface, font: pygame.font.Font) -> None:
        color = (46, 165, 79) if self.value else (190, 60, 60)
        pygame.draw.rect(surf, color, self.rect, border_radius=5)
        pygame.draw.rect(surf, (50, 50, 50), self.rect, 1, border_radius=5)
        txt = font.render(f"{self.label}: {'ON' if self.value else 'OFF'}", True, (255, 255, 255))
        surf.blit(
            txt,
            (
                self.rect.centerx - txt.get_width() // 2,
                self.rect.centery - txt.get_height() // 2,
            ),
        )


class TankControlApp:
    def __init__(self) -> None:
        pygame.init()
        info = pygame.display.Info()
        w = max(1200, info.current_w - 80)
        h = max(760, info.current_h - 120)
        self.screen = pygame.display.set_mode((w, h), pygame.RESIZABLE)
        pygame.display.set_caption("Tank Level Control with PID, PWM Driver and Pump")
        self.clock = pygame.time.Clock()
        self.running = True

        self.font = pygame.font.SysFont("consolas", 18)
        self.small_font = pygame.font.SysFont("consolas", 14)

        self.pid = PIDController(kp=140.0, ki=45.0, kd=12.0, u_min=0.0, u_max=100.0, i_min=-2.5, i_max=2.5)
        self.driver = MotorDriver(tau=0.22)
        self.pump = Pump(q_max=0.0030, tau=0.55)
        self.tank = TankPlant(area=0.085, k_out=0.0017, h_max=1.2)
        self.sensor = UltrasonicSensor(noise_std=0.003)

        self.setpoint = 0.75
        self.pid_enabled = True
        self.measurement = self.tank.h
        self.error = 0.0
        self.pwm_cmd = 0.0

        self.time_s = 0.0
        self.history_window = 1500
        self.level_history: list[float] = []
        self.sensor_history: list[float] = []
        self.ref_history: list[float] = []
        self.error_history: list[float] = []
        self.p_history: list[float] = []
        self.i_history: list[float] = []
        self.d_history: list[float] = []

        self.sliders = [
            Slider("ref", "Reference h", 0.05, 1.15, self.setpoint, " m", (100, 110, 230)),
            Slider("kp", "Kp", 0.0, 300.0, self.pid.kp, "", (220, 80, 80)),
            Slider("ki", "Ki", 0.0, 120.0, self.pid.ki, "", (230, 90, 170)),
            Slider("kd", "Kd", 0.0, 90.0, self.pid.kd, "", (150, 80, 200)),
            Slider("noise", "Sensor noise", 0.0, 0.50, self.sensor.noise_std, " m", (150, 90, 150)),
            Slider("orifice", "Orifice area", 0.0, 2.0, self.tank.orifice_area, " x", (210, 90, 60)),
        ]

        self.pid_toggle = Toggle("PID", True)
        self.outlet_toggle = Toggle("Outlet", True)
        self.full_history_toggle = Toggle("Full history", True)
        self._layout_ui()

    def _layout_ui(self) -> None:
        w, h = self.screen.get_size()
        self.sim_rect = pygame.Rect(16, 16, int(w * 0.58), int(h * 0.62))
        self.panel_rect = pygame.Rect(self.sim_rect.right + 14, 16, w - self.sim_rect.right - 30, self.sim_rect.height)
        self.graphs_rect = pygame.Rect(16, self.sim_rect.bottom + 12, w - 32, h - self.sim_rect.bottom - 28)

        y = self.panel_rect.top + 24
        track_h = 8
        for slider in self.sliders:
            slider.set_rect(self.panel_rect.left + 18, y + 22, self.panel_rect.width - 36, track_h)
            y += 56

        self.pid_toggle.set_rect(self.panel_rect.left + 18, self.panel_rect.bottom - 118, self.panel_rect.width - 36, 30)
        self.outlet_toggle.set_rect(self.panel_rect.left + 18, self.panel_rect.bottom - 82, self.panel_rect.width - 36, 30)
        self.full_history_toggle.set_rect(self.panel_rect.left + 18, self.panel_rect.bottom - 154, self.panel_rect.width - 36, 30)

        gap = 10
        g_w = (self.graphs_rect.width - 2 * gap) // 3
        self.level_graph = pygame.Rect(self.graphs_rect.left, self.graphs_rect.top, g_w, self.graphs_rect.height)
        self.error_graph = pygame.Rect(self.level_graph.right + gap, self.graphs_rect.top, g_w, self.graphs_rect.height)
        self.pid_graph = pygame.Rect(self.error_graph.right + gap, self.graphs_rect.top, g_w, self.graphs_rect.height)

    def reset(self) -> None:
        self.pid.reset()
        self.driver.reset()
        self.pump.reset()
        self.tank.reset(h=0.25)
        self.time_s = 0.0
        self.level_history.clear()
        self.sensor_history.clear()
        self.ref_history.clear()
        self.error_history.clear()
        self.p_history.clear()
        self.i_history.clear()
        self.d_history.clear()

    def run(self) -> None:
        while self.running:
            dt = min(self.clock.tick(120) / 1000.0, 1.0 / 30.0)
            self._events()
            self._sync_params()
            self._update(dt)
            self._render()
        pygame.quit()

    def _events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.VIDEORESIZE:
                self.screen = pygame.display.set_mode((max(1100, event.w), max(700, event.h)), pygame.RESIZABLE)
                self._layout_ui()
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                elif event.key == pygame.K_SPACE:
                    self.pid_toggle.value = not self.pid_toggle.value
                elif event.key == pygame.K_o:
                    self.outlet_toggle.value = not self.outlet_toggle.value
                elif event.key == pygame.K_g:
                    self.full_history_toggle.value = not self.full_history_toggle.value
                elif event.key == pygame.K_r:
                    self.reset()

            handled = False
            for slider in self.sliders:
                if slider.handle_event(event):
                    handled = True
            if not handled:
                self.pid_toggle.handle_event(event)
                self.outlet_toggle.handle_event(event)
                self.full_history_toggle.handle_event(event)

    def _sync_params(self) -> None:
        values = {s.key: s.value for s in self.sliders}
        self.setpoint = values["ref"]
        self.pid.kp = values["kp"]
        self.pid.ki = values["ki"]
        self.pid.kd = values["kd"]
        self.sensor.noise_std = values["noise"]
        self.tank.orifice_area = values["orifice"]

        self.pid_enabled = self.pid_toggle.value
        self.tank.outlet_open = self.outlet_toggle.value

    def _graph_view(self, values: list[float]) -> list[float]:
        if self.full_history_toggle.value:
            return values
        return values[-self.history_window:]

    def _update(self, dt: float) -> None:
        self.time_s += dt
        self.measurement = self.sensor.measure(self.tank.h)
        self.error = self.setpoint - self.measurement

        if self.pid_enabled:
            self.pwm_cmd = self.pid.update(dt=dt, setpoint=self.setpoint, measurement=self.measurement)
        else:
            self.pwm_cmd = 0.0
            self.pid.last_p = 0.0
            self.pid.last_i = 0.0
            self.pid.last_d = 0.0
            self.pid.last_u_raw = 0.0

        pwm = self.driver.update(dt, self.pwm_cmd)
        q_in = self.pump.update(dt, pwm)
        self.tank.update(dt, q_in)

        self.level_history.append(self.tank.h)
        self.sensor_history.append(self.measurement)
        self.ref_history.append(self.setpoint)
        self.error_history.append(self.error)
        self.p_history.append(self.pid.last_p)
        self.i_history.append(self.pid.last_i)
        self.d_history.append(self.pid.last_d)

    def _render(self) -> None:
        self.screen.fill((236, 242, 247))
        self._draw_process(self.sim_rect)
        self._draw_panel(self.panel_rect)
        self._draw_graph(self.level_graph, "Level h(t) [m]", -0.05, 1.25, [
            (self._graph_view(self.level_history), (35, 115, 210)),
            (self._graph_view(self.sensor_history), (240, 145, 30)),
            (self._graph_view(self.ref_history), (70, 160, 70)),
        ])
        self._draw_graph(self.error_graph, "Error e(t) = r - y [m]", -0.8, 0.8, [
            (self._graph_view(self.error_history), (190, 70, 70)),
        ])
        self._draw_graph(self.pid_graph, "PID Terms [controller output units]", -120.0, 120.0, [
            (self._graph_view(self.p_history), (220, 80, 80)),
            (self._graph_view(self.i_history), (230, 90, 170)),
            (self._graph_view(self.d_history), (150, 80, 200)),
        ])
        pygame.display.flip()

    def _draw_process(self, rect: pygame.Rect) -> None:
        pygame.draw.rect(self.screen, (251, 252, 253), rect, border_radius=8)
        pygame.draw.rect(self.screen, (130, 140, 150), rect, 2, border_radius=8)

        # Use the full process area for centered scene (no left text block).
        scene_rect = pygame.Rect(rect.left + 10, rect.top + 10, rect.width - 20, rect.height - 20)

        # Tank
        tank_w = int(scene_rect.width * 0.36)
        tank_h = int(scene_rect.height * 0.62)
        # Center the whole process group (pump + control blocks + tank + ruler) in the middle process area.
        group_left_offset = -220   # pump sits this much left from tank
        group_right_extra = tank_w + 20  # tank width + ruler side margin
        tank_x = scene_rect.centerx - int((group_left_offset + group_right_extra) / 2)
        tank_y = scene_rect.top + int(scene_rect.height * 0.20)
        tank_rect = pygame.Rect(tank_x, tank_y, tank_w, tank_h)
        pygame.draw.rect(self.screen, (120, 130, 140), tank_rect, 3, border_radius=6)

        # Water in tank
        level_ratio = clamp(self.tank.h / self.tank.h_max, 0.0, 1.0)
        water_h = int((tank_h - 6) * level_ratio)
        water_rect = pygame.Rect(tank_rect.left + 3, tank_rect.bottom - 3 - water_h, tank_w - 6, water_h)
        pygame.draw.rect(self.screen, (55, 145, 230), water_rect, border_radius=4)
        if water_rect.height > 4:
            pygame.draw.line(
                self.screen,
                (185, 230, 255),
                (water_rect.left + 3, water_rect.top + 3),
                (water_rect.right - 3, water_rect.top + 3),
                2,
            )

        # Dashed green reference line extended to the ruler.
        ref_ratio = clamp(self.setpoint / self.tank.h_max, 0.0, 1.0)
        ref_y = tank_rect.bottom - 3 - int(ref_ratio * (tank_h - 6))
        dash_len = 10
        gap_len = 7
        ruler_x = scene_rect.right - 60
        x = tank_rect.left + 6
        while x < ruler_x:
            x2 = min(x + dash_len, ruler_x)
            pygame.draw.line(self.screen, (80, 180, 90), (x, ref_y), (x2, ref_y), 2)
            x += dash_len + gap_len

        # Dashed blue level line extended to the ruler.
        level_y = water_rect.top + 1 if water_rect.height > 0 else (tank_rect.bottom - 3)
        x = tank_rect.left + 6
        while x < ruler_x:
            x2 = min(x + dash_len, ruler_x)
            pygame.draw.line(self.screen, (90, 170, 255), (x, level_y), (x2, level_y), 2)
            x += dash_len + gap_len

        # Height ruler beside tank
        pygame.draw.line(self.screen, (80, 80, 80), (ruler_x, tank_rect.top), (ruler_x, tank_rect.bottom), 2)
        for i in range(0, 13):
            h_m = i * 0.1
            y = tank_rect.bottom - int((h_m / self.tank.h_max) * tank_rect.height)
            tick_len = 14 if i % 2 == 0 else 8
            pygame.draw.line(self.screen, (80, 80, 80), (ruler_x, y), (ruler_x + tick_len, y), 1)
            if i % 2 == 0:
                t = self.small_font.render(f"{h_m:.1f}m", True, (40, 40, 40))
                self.screen.blit(t, (ruler_x + 17, y - 8))

        # Sensor aligned with summing line (horizontal connection to sum node).
        sum_line_y = tank_rect.top - 19
        sensor_rect = pygame.Rect(tank_rect.centerx + 10, sum_line_y - 13, 80, 26)
        pygame.draw.rect(self.screen, (60, 60, 70), sensor_rect, border_radius=5)
        s_txt = self.small_font.render("Ultrasonic", True, (245, 245, 245))
        self.screen.blit(s_txt, (sensor_rect.centerx - s_txt.get_width() // 2, sensor_rect.centery - s_txt.get_height() // 2))
        for k in range(3):
            yy = sensor_rect.bottom + 6 + k * 10
            ww = 24 + k * 24
            pygame.draw.arc(
                self.screen,
                (90, 160, 220),
                pygame.Rect(sensor_rect.centerx - ww // 2, yy, ww, 10),
                math.pi,
                2 * math.pi,
                2,
            )

        # Block order from top to bottom: PID -> Driver -> Pump.
        stack_x = tank_rect.left - 220
        stack_top = tank_rect.top + 40
        ctrl_rect = pygame.Rect(stack_x - 3, stack_top, 126, 42)
        driver_rect = pygame.Rect(stack_x - 3, ctrl_rect.bottom + 32, 126, 52)
        pump_rect = pygame.Rect(stack_x, driver_rect.bottom + 32, 120, 64)
        # rounded rectangle of the pump, driver and PID controller blocks 
        pygame.draw.rect(self.screen, (90, 145, 210), pump_rect, border_radius=10)
        pygame.draw.rect(self.screen, (70, 80, 90), driver_rect, border_radius=8)
        pygame.draw.rect(self.screen, (105, 112, 120), ctrl_rect, border_radius=8)
        # black border
        pygame.draw.rect(self.screen, (40, 45, 50), pump_rect, 2, border_radius=10)
        pygame.draw.rect(self.screen, (35, 35, 35), driver_rect, 2, border_radius=8)
        pygame.draw.rect(self.screen, (35, 35, 35), ctrl_rect, 2, border_radius=8)

        self.screen.blit(self.small_font.render("PID", True, (240, 240, 240)), (ctrl_rect.left + 48, ctrl_rect.top + 12))

        driver_lbl = self.small_font.render("Driver", True, (238, 238, 238))
        self.screen.blit(driver_lbl, driver_lbl.get_rect(center=driver_rect.center))

        pump_lbl = self.small_font.render("Pump", True, (238, 238, 238))
        self.screen.blit(pump_lbl, pump_lbl.get_rect(center=pump_rect.center))

        # Values at the left side of Driver and Pump blocks.
        u_val = self.small_font.render(f"u={self.pwm_cmd:5.1f}%", True, (35, 35, 35))
        u_line_mid_y = (ctrl_rect.bottom + 2 + driver_rect.top - 4) // 2
        self.screen.blit(u_val, u_val.get_rect(midright=(ctrl_rect.left - 8, u_line_mid_y)))
        driver_val = self.small_font.render(f"PWM={self.driver.pwm:5.1f}%", True, (35, 35, 35))
        self.screen.blit(driver_val, driver_val.get_rect(midright=(driver_rect.left - 8, driver_rect.centery)))
        pump_val = self.small_font.render(f"q_in={self.pump.q_in*1000.0:4.2f} L/s", True, (35, 35, 35))
        self.screen.blit(pump_val, pump_val.get_rect(midright=(pump_rect.left - 8, pump_rect.centery + 12)))

        # Live PID term values at the left side of the PID block.
        pid_vals = [
            (f"P={self.pid.last_p:+6.2f}", (220, 80, 80)),
            (f"I={self.pid.last_i:+6.2f}", (230, 90, 170)),
            (f"D={self.pid.last_d:+6.2f}", (150, 80, 200)),
        ]
        py = ctrl_rect.top - 2
        for txt, color in pid_vals:
            surf = self.small_font.render(txt, True, color)
            self.screen.blit(surf, (ctrl_rect.left - surf.get_width() - 12, py))
            py += 15

        # Pipeline (pump only injects water into the upper part of the tank).
        inlet_x = tank_rect.left + 6
        inlet_y = tank_rect.top + 24
        pipe_color = (90, 105, 120)
        riser_x = tank_rect.left - 34
        pipe_pts = [
            (pump_rect.right, pump_rect.centery),
            (riser_x, pump_rect.centery),
            (riser_x, inlet_y),
            (inlet_x, inlet_y),
        ]
        pygame.draw.lines(self.screen, pipe_color, False, pipe_pts, 9)
        qin_txt = self.small_font.render(f"q_in={self.pump.q_in*1000.0:4.2f} L/s", True, (80, 185, 255))
        qin_mid_x = (riser_x + inlet_x) // 2
        self.screen.blit(qin_txt, qin_txt.get_rect(midbottom=(qin_mid_x-40, inlet_y - 8)))

        # Inflow arc (Bernoulli-like jet trajectory).
        if self.pump.q_in > 1e-6:
            flow_w = int(2 + 8 * clamp(self.pump.q_in / self.pump.q_max, 0.0, 1.0))
            water_surface_y = water_rect.top if water_rect.height > 0 else (tank_rect.bottom - 6)
            end_x = min(tank_rect.right - 18, inlet_x + 82)
            end_y = clamp(water_surface_y + 4, tank_rect.top + 44, tank_rect.bottom - 8)
            start_x = inlet_x + 2
            start_y = inlet_y + 2
            c1x = start_x + 28
            c1y = start_y
            c2x = end_x - 10
            c2y = end_y - 36
            points: list[tuple[int, int]] = []
            for i in range(24):
                t = i / 23.0
                omt = 1.0 - t
                x = int(
                    (omt ** 3) * start_x
                    + 3 * (omt ** 2) * t * c1x
                    + 3 * omt * (t ** 2) * c2x
                    + (t ** 3) * end_x
                )
                y = int(
                    (omt ** 3) * start_y
                    + 3 * (omt ** 2) * t * c1y
                    + 3 * omt * (t ** 2) * c2y
                    + (t ** 3) * end_y
                )
                points.append((x, y))
            pygame.draw.lines(self.screen, (80, 185, 255), False, points, flow_w)
            pygame.draw.lines(self.screen, (180, 230, 255), False, points, max(1, flow_w - 2))

        # Outlet pipe leaving the tank (no square marker).
        outlet_port = (tank_rect.right, tank_rect.bottom - 14)
        out_pipe_color = (90, 105, 120)
        out_pipe_w = 8
        out_pipe_start = outlet_port
        out_pipe_end = (outlet_port[0] + 34, outlet_port[1])
        pygame.draw.line(self.screen, out_pipe_color, out_pipe_start, out_pipe_end, out_pipe_w)
        qout_txt = self.small_font.render(f"q_out={self.tank.q_out*1000.0:4.2f} L/s", True, (85, 185, 255))
        self.screen.blit(qout_txt, qout_txt.get_rect(midtop=(outlet_port[0] + 8, outlet_port[1] + 20)))

        if self.tank.outlet_open and self.tank.q_out > 1e-6:
            out_ratio = clamp(
                self.tank.q_out
                / max(1e-9, self.tank.k_out_base * self.tank.orifice_area * math.sqrt(max(self.tank.h_max, 1e-9))),
                0.0,
                1.0,
            )
            out_w = int(2 + 6 * out_ratio)
            start_x, start_y = out_pipe_end[0], out_pipe_end[1]
            end_x = start_x + 62
            end_y = start_y + 54
            c1x = start_x + 14
            c1y = start_y
            c2x = end_x - 8
            c2y = end_y - 26
            drop_points: list[tuple[int, int]] = []
            for i in range(22):
                t = i / 21.0
                omt = 1.0 - t
                x = int(
                    (omt ** 3) * start_x
                    + 3 * (omt ** 2) * t * c1x
                    + 3 * omt * (t ** 2) * c2x
                    + (t ** 3) * end_x
                )
                y = int(
                    (omt ** 3) * start_y
                    + 3 * (omt ** 2) * t * c1y
                    + 3 * omt * (t ** 2) * c2y
                    + (t ** 3) * end_y
                )
                drop_points.append((x, y))
            pygame.draw.lines(self.screen, (85, 185, 255), False, drop_points, out_w)
            pygame.draw.lines(self.screen, (185, 235, 255), False, drop_points, max(1, out_w - 2))

        # Summing junction before PID in classic control-diagram style.
        sum_center = (ctrl_rect.centerx, ctrl_rect.centery-80)
        sum_r = 13
        pygame.draw.circle(self.screen, (248, 248, 248), sum_center, sum_r)
        pygame.draw.circle(self.screen, (60, 60, 60), sum_center, sum_r, 2)
        pygame.draw.line(
            self.screen,
            (60, 60, 60),
            (sum_center[0] - 8, sum_center[1] - 8),
            (sum_center[0] + 8, sum_center[1] + 8),
            2,
        )
        pygame.draw.line(
            self.screen,
            (60, 60, 60),
            (sum_center[0] - 8, sum_center[1] + 8),
            (sum_center[0] + 8, sum_center[1] - 8),
            2,
        )
        plus_txt = self.small_font.render("+", True, (40, 40, 40))
        minus_txt = self.small_font.render("-", True, (40, 40, 40))
        self.screen.blit(plus_txt, (sum_center[0] - 16, sum_center[1] - 25))
        self.screen.blit(minus_txt, (sum_center[0] + 16, sum_center[1] - 18))

        # Signal arrows and labels
        self._arrow((ctrl_rect.centerx, ctrl_rect.bottom + 2), (driver_rect.centerx, driver_rect.top - 4), (50, 60, 70), 3)
        self._arrow((driver_rect.centerx, driver_rect.bottom + 2), (pump_rect.centerx, pump_rect.top - 4), (50, 60, 70), 3)
        # reference input r from top into summing node
        ref_start = (ctrl_rect.centerx, sum_center[1] - 40)
        self._arrow(ref_start, (sum_center[0], sum_center[1] - sum_r - 1), (50, 60, 70), 3)
        # ultrasonic feedback entering from the right (horizontal).
        self._arrow((sensor_rect.left - 2, sensor_rect.centery), (sum_center[0] + sum_r + 1, sum_center[1]), (50, 60, 70), 3)
        # control error leaving from the bottom and feeding PID
        err_mid = (sum_center[0], ctrl_rect.centery)
        self._arrow((sum_center[0], sum_center[1] + sum_r + 1), (ctrl_rect.centerx, ctrl_rect.top - 4), (50, 60, 70), 3)
        # self._arrow(err_mid, (ctrl_rect.left - 2, ctrl_rect.centery), (50, 60, 70), 3)

        ref_txt = self.small_font.render(f"r: {self.setpoint:4.3f} m", True, (35, 35, 35))
        err_txt = self.small_font.render(f"e: {self.error:+.4f} m", True, (35, 35, 35))
        y_label = "y=h" if self.sensor.noise_std <= 0.0 else "y=h+n"
        y_txt = self.small_font.render(f"{y_label}: {self.measurement:4.3f} m", True, (35, 35, 35))
        self.screen.blit(ref_txt, ref_txt.get_rect(midbottom=(ref_start[0], ref_start[1] - 4)))
        self.screen.blit(err_txt, err_txt.get_rect(midright=(err_mid[0] - 8, err_mid[1] - 60)))
        self.screen.blit(y_txt, (sum_center[0] + 45, sum_center[1] - 25))

    def _draw_panel(self, rect: pygame.Rect) -> None:
        pygame.draw.rect(self.screen, (250, 250, 252), rect, border_radius=8)
        pygame.draw.rect(self.screen, (125, 135, 150), rect, 2, border_radius=8)
        title = self.font.render("Control Panel", True, (20, 20, 20))
        self.screen.blit(title, (rect.left + 16, rect.top + 8))

        for slider in self.sliders:
            slider.draw(self.screen, self.small_font, self.small_font)
        self.full_history_toggle.draw(self.screen, self.small_font)
        self.pid_toggle.draw(self.screen, self.small_font)
        self.outlet_toggle.draw(self.screen, self.small_font)

    def _draw_graph(
        self,
        rect: pygame.Rect,
        title: str,
        y_min: float,
        y_max: float,
        series: list[tuple[list[float], tuple[int, int, int]]],
    ) -> None:
        pygame.draw.rect(self.screen, (252, 252, 252), rect, border_radius=6)
        pygame.draw.rect(self.screen, (140, 140, 140), rect, 1, border_radius=6)
        self.screen.blit(self.small_font.render(title, True, (25, 25, 25)), (rect.left + 8, rect.top + 6))

        plot = pygame.Rect(rect.left + 45, rect.top + 28, rect.width - 54, rect.height - 42)
        pygame.draw.rect(self.screen, (255, 255, 255), plot)
        pygame.draw.rect(self.screen, (165, 165, 165), plot, 1)

        # Axes grid and labels
        for i in range(6):
            yv = y_min + (y_max - y_min) * i / 5.0
            py = plot.bottom - int((i / 5.0) * plot.height)
            pygame.draw.line(self.screen, (228, 228, 228), (plot.left, py), (plot.right, py), 1)
            lab = self.small_font.render(f"{yv: .2f}", True, (80, 80, 80))
            self.screen.blit(lab, (rect.left + 2, py - 8))

        pygame.draw.line(self.screen, (190, 190, 190), (plot.left, plot.bottom), (plot.right, plot.bottom), 1)
        pygame.draw.line(self.screen, (190, 190, 190), (plot.left, plot.top), (plot.left, plot.bottom), 1)

        if not series or not series[0][0]:
            return

        n = min(len(values) for values, _ in series)
        if n < 2:
            return

        for values, color in series:
            pts: list[tuple[int, int]] = []
            for i in range(n):
                x = plot.left + int(i * (plot.width - 1) / (n - 1))
                v = clamp(values[i], y_min, y_max)
                norm = (v - y_min) / max(1e-9, (y_max - y_min))
                y = plot.bottom - int(norm * (plot.height - 1))
                pts.append((x, y))
            pygame.draw.lines(self.screen, color, False, pts, 2)

        t_axis = self.small_font.render("time ->", True, (90, 90, 90))
        self.screen.blit(t_axis, (plot.right - t_axis.get_width() - 2, plot.bottom - 18))

    def _arrow(
        self,
        start: tuple[int, int],
        end: tuple[int, int],
        color: tuple[int, int, int],
        width: int,
    ) -> None:
        pygame.draw.line(self.screen, color, start, end, width)
        dx = end[0] - start[0]
        dy = end[1] - start[1]
        angle = math.atan2(dy, dx)
        head_len = 12
        a1 = angle + 2.7
        a2 = angle - 2.7
        p1 = (int(end[0] + head_len * math.cos(a1)), int(end[1] + head_len * math.sin(a1)))
        p2 = (int(end[0] + head_len * math.cos(a2)), int(end[1] + head_len * math.sin(a2)))
        pygame.draw.polygon(self.screen, color, [end, p1, p2])


def main() -> None:
    app = TankControlApp()
    app.run()


if __name__ == "__main__":
    main()
