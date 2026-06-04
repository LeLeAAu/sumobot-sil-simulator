import math
from collections import deque

import numpy as np
import pygame

from src.env.config import *


class SumoRenderer:
    def __init__(
        self,
        screen,
        font_main,
        font_header,
        show_trails=True,
        show_sensors=True,
        show_ui=True,
    ):
        self.screen = screen
        self.font_main = font_main
        self.font_header = font_header
        self.font_sub = pygame.font.SysFont("Consolas", 10, bold=True)
        self.font_info = pygame.font.SysFont("Consolas", 11, bold=False)
        
        self.screen_w = self.screen.get_width()
        self.screen_h = self.screen.get_height()
        
        self.offset_x = self.screen_w // 2
        self.offset_y = self.screen_h // 2
        
        self.show_trails = show_trails
        self.show_sensors = show_sensors
        self.show_ui = show_ui
        self.trails = [deque(maxlen=500), deque(maxlen=500)]
        
        # UI Margin và Anchor (Căn lề)
        self.margin_x = 20
        self.ui_anchors = [
            (self.margin_x, "left"),
            (self.screen_w - self.margin_x, "right")
        ]
        self.ui_y_cursors = [20, 20]

        self.bg_surface = None

    # --- HÀM HELPER: VẼ TEXT CĂN LỀ ---
    def _draw_text(self, text, font, color, anchor_x, y, align="left"):
        surf = font.render(text, True, color)
        x = anchor_x if align == "left" else anchor_x - surf.get_width()
        self.screen.blit(surf, (x, y))
        return surf.get_height()

    # --- HÀM HELPER: VẼ TEXT KEY-VALUE THẲNG HÀNG ---
    def _draw_kv(self, key_txt, val_txt, val_color, anchor_x, y, align, gap=75):
        key_surf = self.font_main.render(key_txt + ":", True, (0, 0, 0))
        val_surf = self.font_main.render(val_txt, True, val_color)

        # Sử dụng BIẾN GAP CỐ ĐỊNH để đảm bảo các cột thẳng tắp
        if align == "left":
            self.screen.blit(key_surf, (anchor_x, y))
            self.screen.blit(val_surf, (anchor_x + gap, y)) 
        else:
            self.screen.blit(val_surf, (anchor_x - val_surf.get_width(), y))
            # Key ép vào lề trừ đi gap (Không phụ thuộc vào độ dài Value nữa)
            self.screen.blit(key_surf, (anchor_x - gap - key_surf.get_width(), y))

    # --- HÀM HELPER: VẼ BAR CÓ LABEL THẲNG HÀNG ---
    def _draw_status_bar(self, label, value_norm, col_lo, col_hi, anchor_x, y, align, gap=155):
        BAR_W, BAR_H = 120, 10
        lbl_surf = self.font_info.render(label, True, (80, 80, 80))
        
        if align == "left":
            self.screen.blit(lbl_surf, (anchor_x, y))
            bar_x = anchor_x + gap # Cố định vị trí Bar
            
            pygame.draw.rect(self.screen, (220, 220, 220), (bar_x, y, BAR_W, BAR_H))
            filled = int(max(0.0, min(1.0, value_norm)) * BAR_W)
            if filled > 0:
                rc = int(col_lo[0] + (col_hi[0] - col_lo[0]) * value_norm)
                gc = int(col_lo[1] + (col_hi[1] - col_lo[1]) * value_norm)
                bc = int(col_lo[2] + (col_hi[2] - col_lo[2]) * value_norm)
                pygame.draw.rect(self.screen, (rc, gc, bc), (bar_x, y, filled, BAR_H))
            pygame.draw.rect(self.screen, (100, 100, 100), (bar_x, y, BAR_W, BAR_H), 1)

        else:
            self.screen.blit(lbl_surf, (anchor_x - lbl_surf.get_width(), y))
            bar_x = anchor_x - gap - BAR_W # Cố định vị trí Bar bên phải
            
            pygame.draw.rect(self.screen, (220, 220, 220), (bar_x, y, BAR_W, BAR_H))
            filled = int(max(0.0, min(1.0, value_norm)) * BAR_W)
            if filled > 0:
                rc = int(col_lo[0] + (col_hi[0] - col_lo[0]) * value_norm)
                gc = int(col_lo[1] + (col_hi[1] - col_lo[1]) * value_norm)
                bc = int(col_lo[2] + (col_hi[2] - col_lo[2]) * value_norm)
                pygame.draw.rect(self.screen, (rc, gc, bc), (bar_x + BAR_W - filled, y, filled, BAR_H))
            pygame.draw.rect(self.screen, (100, 100, 100), (bar_x, y, BAR_W, BAR_H), 1)

    # ----------------------------------------

    def _to_screen(self, x, y):
        return int(self.offset_x + x), int(self.offset_y - y)

    def draw_arena(self, radius):
        if self.bg_surface is None:
            self.bg_surface = pygame.Surface((self.screen_w, self.screen_h))
            LIGHT_BG = (245, 248, 250) 
            self.bg_surface.fill(LIGHT_BG)
            
            center = (self.offset_x, self.offset_y)
            pygame.draw.circle(self.bg_surface, ARENA_LINE_COLOR, center, radius)
            
            inner_radius = int((ARENA_INNER_DIAMETER_M / 2) * M_TO_PX)
            pygame.draw.circle(self.bg_surface, ARENA_COLOR, center, inner_radius)
            
            self._draw_grid(inner_radius, surface=self.bg_surface)
            pygame.draw.circle(self.bg_surface, (50, 50, 50), center, radius, 2)

        self.screen.blit(self.bg_surface, (0, 0))

    def _draw_grid(self, radius, surface):
        grid_color = (235, 235, 235)
        step_px = int(ROBOT_SIDE / 2 * M_TO_PX)
        
        for x_val in range(-radius, radius, step_px):
            dx = abs(x_val)
            dy = math.sqrt(max(0, radius**2 - dx**2))
            p1 = self._to_screen(x_val, -dy)
            p2 = self._to_screen(x_val, dy)
            pygame.draw.line(surface, grid_color, p1, p2, 1)
            
        for y_val in range(-radius, radius, step_px):
            dy = abs(y_val)
            dx = math.sqrt(max(0, radius**2 - dy**2))
            p1 = self._to_screen(-dx, y_val)
            p2 = self._to_screen(dx, y_val)
            pygame.draw.line(surface, grid_color, p1, p2, 1)

    def draw_robot(self, robot, color, robot_idx):
        screen_pos = self._to_screen(robot.x, robot.y)
        self.trails[robot_idx].append(screen_pos)

        if self.show_trails and len(self.trails[robot_idx]) > 1:
            pygame.draw.lines(self.screen, color, False, list(self.trails[robot_idx]), 2)

        world_corners = robot.get_corners()
        screen_corners = [self._to_screen(c[0], c[1]) for c in world_corners]

        pygame.draw.polygon(self.screen, color, screen_corners)
        pygame.draw.polygon(self.screen, (0, 0, 0), screen_corners, 2)

        rad = math.radians(robot.angle)
        forward = np.array([math.cos(rad), math.sin(rad)])
        side = np.array([-math.sin(rad), math.cos(rad)])

        for m in [-1, 1]:
            wheel_center = np.array([robot.x, robot.y]) + side * (robot.width / 2 * m)
            wheel_center += forward * (robot.width * WHEEL_POS_OFFSET)
            s_world = wheel_center - forward * (robot.width * 0.2)
            e_world = wheel_center + forward * (robot.width * 0.2)
            pygame.draw.line(
                self.screen, (0, 0, 0),
                self._to_screen(s_world[0], s_world[1]),
                self._to_screen(e_world[0], e_world[1]), 6,
            )

        front_mid_world = (world_corners[1] + world_corners[2]) / 2
        pygame.draw.line(
            self.screen, (220, 0, 0), screen_pos,
            self._to_screen(front_mid_world[0], front_mid_world[1]), 3,
        )

        for corner in world_corners:
            pygame.draw.circle(self.screen, (255, 255, 255), self._to_screen(corner[0], corner[1]), 3)
            pygame.draw.circle(self.screen, (0, 0, 0), self._to_screen(corner[0], corner[1]), 3, 1)

    def draw_observations_visual(self, robots, observations):
        if not self.show_sensors or observations is None:
            return

        for i, (robot, obs) in enumerate(zip(robots, observations)):
            global_angle_rad = math.radians(robot.angle)
            start_pos = self._to_screen(robot.x, robot.y)

            sensor_vals = obs[7 : 7 + NUM_SENSORS]
            for j, val in enumerate(sensor_vals):
                angle_deg = SENSOR_ANGLES[j]
                ray_angle = global_angle_rad + math.radians(angle_deg)
                
                fov_rad = math.radians(SENSOR_FOV)
                d_px = val * SENSOR_MAX_DIST_PX
                color = (0, 200, 0) if val < 0.99 else (150, 0, 0)
                
                for offset in [-fov_rad/2, 0, fov_rad/2]:
                    target_x = robot.x + math.cos(ray_angle + offset) * d_px
                    target_y = robot.y + math.sin(ray_angle + offset) * d_px
                    pygame.draw.line(self.screen, color, start_pos, self._to_screen(target_x, target_y), 1)

    def draw_ui(self, robots, observations=None, names=None, archs=None, agents=None):
        if not self.show_ui:
            return

        self.ui_y_cursors = [20, 20]

        ui_configs = [
            {"name": "ROBOT 1 (GREEN)", "color": (0, 150, 0)},
            {"name": "ROBOT 2 (BLUE)", "color": (0, 0, 200)},
        ]

        labels_info = [(0, "Spd"), (1, "Rot"), (6, "IM_Impact")]
        
        idx = 7
        TOF_INDICES = set()
        for angle in SENSOR_ANGLES:
            labels_info.append((idx, f"S{angle}°"))
            TOF_INDICES.add(idx)
            idx += 1
            
        labels_info.extend([(idx, "E_RR"), (idx+1, "E_FR"), (idx+2, "E_FL"), (idx+3, "E_RL")])

        for i, data in enumerate(ui_configs):
            anchor_x, align = self.ui_anchors[i]
            curr_y = self.ui_y_cursors[i]

            self._draw_text(data["name"], self.font_header, data["color"], anchor_x, curr_y, align)
            curr_y += 25

            if names and archs:
                display_name = names[i] if len(names[i]) <= 25 else names[i][:22] + "..."
                self._draw_text(f"Name: {display_name}", self.font_info, (50, 50, 50), anchor_x, curr_y, align)
                curr_y += 15
                self._draw_text(f"Arch: {archs[i]}", self.font_info, (50, 50, 50), anchor_x, curr_y, align)
                curr_y += 20

            if observations is not None:
                self._draw_text("SENSORS:", self.font_main, (100, 100, 100), anchor_x, curr_y, align)
                curr_y += 20

                for (j, key_txt) in labels_info:
                    val = observations[i][j]

                    if j in TOF_INDICES:
                        cm = val * 80.0
                        val_str = f"{cm:5.1f}cm"
                        if cm >= 55:      val_color = (60, 60, 60)
                        elif cm >= 30:    val_color = (0, 150, 0)
                        elif cm >= 15:    val_color = (200, 140, 0)
                        else:             val_color = (200, 0, 0)
                    else:
                        val_str = f"{val:6.2f}"
                        val_color = (0, 150, 0) if val > 0.1 else (150, 0, 0) if val < -0.1 else (60, 60, 60)

                    self._draw_kv(key_txt, val_str, val_color, anchor_x, curr_y, align, gap=75)
                    curr_y += 16
                curr_y += 10

            if agents is not None and i < len(agents) and agents[i] is not None:
                agent = agents[i]
                if hasattr(agent, 'current_state'):
                    self._draw_text("FSM STATE:", self.font_main, (100, 100, 100), anchor_x, curr_y, align)
                    curr_y += 20
                    
                    state_val = getattr(agent, 'current_state', 'UNKNOWN')
                    state_name = str(state_val).replace('STATE_', '')
                    if hasattr(agent, 'current_state_name'): state_name = agent.current_state_name

                    fsm_info = [
                        ("State", state_name),
                        ("v_0", f"{getattr(agent, 'v_0', 0.0):.2f}"),
                        ("Angle", f"{getattr(agent, 'enemy_angle', 0.0):.1f}°"),
                    ]
                    
                    for key, val_str in fsm_info:
                        val_color = (0, 0, 200) if key == "State" else (0, 0, 0)
                        self._draw_kv(key, val_str, val_color, anchor_x, curr_y, align, gap=75)
                        curr_y += 16
                    curr_y += 10

            self.ui_y_cursors[i] = curr_y

    def draw_motor_status(self, robots):
        if not self.show_ui:
            return

        for i, robot in enumerate(robots):
            anchor_x, align = self.ui_anchors[i]
            y = self.ui_y_cursors[i]

            self._draw_text("HARDWARE:", self.font_main, (100, 100, 100), anchor_x, y, align)
            y += 20

            # V_motor
            v_motor = robot.motor_voltage_v
            v_nom   = robot.motor_cfg.nominal_voltage
            v_norm  = min(1.0, v_motor / v_nom) if v_nom > 0 else 0.0
            lbl = f"Vmot: {v_motor:.1f}V/{v_nom:.0f}V"
            self._draw_status_bar(lbl, v_norm, (180, 50, 50), (50, 210, 100), anchor_x, y, align, gap=155)
            y += 16

            # I_motor
            i_motor = robot.motor_current_a
            i_stall = robot.motor_cfg.stall_current_a
            i_norm  = min(1.0, i_motor / i_stall) if i_stall > 0 else 0.0
            lbl = f"I: {i_motor:.1f}A/{i_stall:.0f}A"
            self._draw_status_bar(lbl, i_norm, (50, 180, 80), (255, 80, 30), anchor_x, y, align, gap=155)
            y += 16

            # PWM Duty
            duty = robot.duty_cycle
            lbl = f"PWM: {duty * 100:.0f}%"
            self._draw_status_bar(lbl, duty, (60, 100, 200), (120, 180, 255), anchor_x, y, align, gap=155)
            y += 16

            # Heat
            heat = robot.stall_heat
            lbl = f"Heat: {heat * 100:.0f}%"
            self._draw_status_bar(lbl, heat, (200, 180, 0), (255, 0, 0), anchor_x, y, align, gap=155)
            y += 25
            
            self.ui_y_cursors[i] = y

    def draw_actions(self, actions):
        if not self.show_ui or actions is None:
            return

        labels = ["THROTTLE", "STEER"]
        BAR_W = 120 
        GAP = 155 # Tái sử dụng khoảng cách chuẩn

        for i, action in enumerate(actions):
            anchor_x, align = self.ui_anchors[i]
            curr_y = self.ui_y_cursors[i]

            self._draw_text("ACTIONS:", self.font_main, (100, 100, 100), anchor_x, curr_y, align)
            curr_y += 20

            for j, label in enumerate(labels):
                val = action[j]
                lbl_surf = self.font_info.render(f"{label}: {val:5.2f}", True, (0, 0, 0))
                
                # Cố định hoàn toàn vị trí Bar Action
                if align == "left":
                    self.screen.blit(lbl_surf, (anchor_x, curr_y))
                    box_x = anchor_x + GAP
                else:
                    self.screen.blit(lbl_surf, (anchor_x - lbl_surf.get_width(), curr_y))
                    box_x = anchor_x - GAP - BAR_W

                bar_height = 10
                pygame.draw.rect(self.screen, (220, 220, 220), (box_x, curr_y, BAR_W, bar_height))

                mid_x = box_x + BAR_W // 2
                fill_w = int((val / 1.0) * (BAR_W / 2))
                bar_color = (0, 180, 0) if val > 0 else (180, 0, 0)

                if fill_w > 0:
                    pygame.draw.rect(self.screen, bar_color, (mid_x, curr_y, fill_w, bar_height))
                else:
                    pygame.draw.rect(self.screen, bar_color, (mid_x + fill_w, curr_y, abs(fill_w), bar_height))

                pygame.draw.rect(self.screen, (100, 100, 100), (box_x, curr_y, BAR_W, bar_height), 1)
                pygame.draw.line(self.screen, (100, 100, 100), (mid_x, curr_y), (mid_x, curr_y + bar_height), 1)

                curr_y += 18

            self.ui_y_cursors[i] = curr_y

    def clear_trails(self):
        self.trails[0].clear()
        self.trails[1].clear()