"""
VOID RUNNER - Synthwave Endless Runner with Face & Hand Tracking

A Subway Surfers-style endless runner with:
- FACE TRACKING: Look left/right to switch lanes, look up to jump
- HAND TRACKING: Wave your hand to slash enemies with a plasma sword
- COMBO SYSTEM: Chain kills for score multipliers
- SYNTHWAVE VISUALS: Neon grids, particles, screen shake

GAMEPLAY:
- Avoid trains by jumping or switching lanes
- Collect coins for score
- Slash flying enemies (birds) with hand sword
- Chain kills for combo multiplier (up to 5x)
- Survive as long as possible!

CONTROLS:
- FACE: Look LEFT = left lane, RIGHT = right lane
- FACE: Look UP = jump
- HAND: Show hand, sword follows wrist-to-middle-finger direction
- SPACE: Jump (keyboard backup)
- ESC: Quit

CONCEPTS DEMONSTRATED:
- Face Mesh (MediaPipe): 468 facial landmarks for head pose
- Hand Tracking: Sword direction from wrist-to-finger vector
- 3D Projection: Converting world coordinates to screen pixels
- Particle Systems: Visual feedback on kills
- Hit Stop & Screen Shake: "Game juice" for impactful combat
- Combo System: Timer-based score multipliers

SYNTHWAVE COLOR PALETTE:
- Void Black, Deep Purple (background)
- Electric Violet, Hot Pink (accents)
- Neon Cyan, Sunset Orange (UI)
- Toxic Green (enemies), Glitch Red (damage)

"""

import pygame
import cv2
import mediapipe as mp
import numpy as np
import random
import time
import sys
import os
import math



# --- Constants ---
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
FPS = 60

# === VOID RUNNER: SYNTHWAVE PALETTE ===
# Primary
VOID_BLACK = (15, 10, 35)
DEEP_PURPLE = (30, 27, 75)
ELECTRIC_VIOLET = (139, 92, 246)

# Accent
HOT_PINK = (236, 72, 153)
NEON_CYAN = (6, 182, 212)
SUNSET_ORANGE = (251, 146, 60)

# Danger/Enemies
TOXIC_GREEN = (34, 197, 94)
GLITCH_RED = (239, 68, 68)

# Rewards
GOLD = (245, 158, 11)
COIN_GLOW = (255, 215, 0)

# UI
COLOR_TEXT = NEON_CYAN
COLOR_UI_BG = (10, 5, 25)
COLOR_UI_BORDER = HOT_PINK
COLOR_OBSTACLE = HOT_PINK
COLOR_COIN = GOLD
COLOR_BIRD = TOXIC_GREEN

# Legacy mappings
NEON_MAGENTA = HOT_PINK
NEON_RED = GLITCH_RED
NEON_GREEN = TOXIC_GREEN
COLOR_SWORD = ELECTRIC_VIOLET

# Game Settings
LANE_WIDTH = 2.0
SPEED_INITIAL = 28.0
JUMP_FORCE = 16.0
GRAVITY = 32.0

# Combo System
COMBO_DECAY_TIME = 2.0
COMBO_MULTIPLIERS = [1, 2, 3, 4, 5]

class Particle:
    def __init__(self, x, y, z, color, vel, life):
        self.x = x
        self.y = y
        self.z = z
        self.color = color
        self.vel = vel # (vx, vy, vz)
        self.life = life
        self.max_life = life
        self.size = random.uniform(2, 5)

    def update(self, dt):
        self.x += self.vel[0] * dt
        self.y += self.vel[1] * dt
        self.z += self.vel[2] * dt
        self.life -= dt
        self.size *= 0.95 # Shrink


class Game:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("VOID RUNNER")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Arial", 24, bold=True)
        self.large_font = pygame.font.SysFont("Arial", 48, bold=True)

        # --- MediaPipe Setup ---
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # --- MediaPipe Hands (For Anchoring) ---
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            max_num_hands=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # --- Hand Tracking (Sword) ---
        # Pure Hand Vector (Wrist Rotation)
        self.hand_landmarks = None
        
        # Smoothing state
        self.smooth_tip = None # (x, y)
        
        # --- Camera Setup ---
        self.cap = self.find_working_camera()
        
        # --- Game State ---
        self.state = "MENU" # MENU, GAME, GAME_OVER
        self.reset_game()

    def find_working_camera(self):
        # Try indices 1, 0, 2 (User prefers 1)
        for i in [0,2, 1]:
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    print(f"Found working camera at index {i}")
                    return cap
                cap.release()
        print("Error: No working webcam found.")
        return None

    def reset_game(self):
        self.score = 0
        self.coins = 0
        self.speed = SPEED_INITIAL
        self.z_pos = 0.0
        self.run_time = 0.0
        
        # Player State
        self.lane = 0
        self.target_lane = 0
        self.lane_x = -LANE_WIDTH * 0.5 
        self.y_pos = 0.0 
        self.y_vel = 0.0
        self.is_jumping = False
        self.lives = 3
        
        # Head Control State
        self.head_x = 0.5
        self.head_y = 0.5
        
        # Objects
        self.obstacles = []
        self.next_spawn_z = 50.0
        
        # Combat
        self.sword_tip = None
        self.sword_base = None
        self.sword_active = False 
        self.sword_trail = []
        
        # === COMBO SYSTEM ===
        self.combo = 0
        self.combo_timer = 0.0
        self.max_combo = 0
        
        # === POWER-UPS ===
        self.power_up_active = None  # "time_warp", "blade_storm", "ghost", "magnet"
        self.power_up_timer = 0.0
        
        # === VFX STATE ===
        self.chromatic_aberration = 0.0
        self.speed_lines = []
        self.pulse_phase = 0.0
        
        # --- Industry Juice ---
        self.particles = []
        self.screen_shake = 0.0
        self.hit_stop = 0.0
        self.starfield = []
        for _ in range(150):  # More stars
            self.starfield.append([random.uniform(-15, 15), random.uniform(-2, 8), random.uniform(0, 120)])
        self.sword_trail = []
        self.birds = []
        
        # FX
        self.texts = []
        self.near_miss_flash = 0.0

    def handle_input(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.cleanup()
                sys.exit()
            
            # Mouse Click for Buttons & Calibration
            if event.type == pygame.MOUSEBUTTONDOWN:
                mouse_pos = event.pos
                
                
                # Left Click
                if event.button == 1:
                    if self.state == "MENU" or self.state == "GAME_OVER":
                        # Restart Button (Green -> Cyan/Magenta)
                        if self.restart_btn_rect.collidepoint(mouse_pos):
                            self.state = "GAME"
                            self.reset_game()
                        # Exit Button (Red)
                        if self.exit_btn_rect.collidepoint(mouse_pos):
                            self.cleanup()
                            sys.exit()

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    if self.state == "MENU" or self.state == "GAME_OVER":
                        self.state = "GAME"
                        self.reset_game()
                    elif self.state == "GAME":
                         # Debug Jump
                         if not self.is_jumping:
                            self.y_vel = JUMP_FORCE
                            self.is_jumping = True
                if event.key == pygame.K_ESCAPE:
                    self.cleanup()
                    sys.exit()

        # Webcam Input
        if self.cap:
            ret, frame = self.cap.read()
            if ret:
                frame = cv2.flip(frame, 1)
                self.current_frame = frame # Store for display
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.face_mesh.process(rgb_frame)
                
                if results.multi_face_landmarks:
                    landmarks = results.multi_face_landmarks[0].landmark
                    self.face_landmarks = landmarks # Store for drawing
                    
                    # Nose Tip (1)
                    self.head_x = landmarks[1].x
                    self.head_y = landmarks[1].y
                    
                    # Control Logic
                    # Lane Switching (2 Lanes)
                    if self.head_x < 0.5: self.target_lane = 0 # Left
                    else: self.target_lane = 1 # Right
                    
                    # Jumping (Look Up)
                    if self.head_y < 0.40 and not self.is_jumping:
                        self.y_vel = JUMP_FORCE
                        self.is_jumping = True

                # Sword Tracking (Hand Based)
                # Reset
                self.sword_active = False
                self.hand_landmarks = None
                
                hand_results = self.hands.process(rgb_frame)
                if hand_results.multi_hand_landmarks:
                    # Use first hand
                    self.hand_landmarks = hand_results.multi_hand_landmarks[0] # For drawing
                    
                    # Geometry
                    lm = self.hand_landmarks.landmark
                    wrist = lm[0]
                    self.sword_base = (wrist.x, wrist.y)
                    
                    # Wrist Rotation Logic (Vector from Wrist to Middle MCP)
                    # This represents the hand's orientation perfectly for a sword
                    middle = lm[9]
                    dx = middle.x - wrist.x
                    dy = middle.y - wrist.y
                    
                    # Extend for tip
                    # Scale vector to project blade out
                    scale = 5.0 # Longer extension for better stability
                    target_tip = (wrist.x + dx * scale, wrist.y + dy * scale)
                    
                    # Smoothing (Low Pass Filter) - RESTORED
                    if self.smooth_tip is None:
                        self.smooth_tip = target_tip
                    else:
                        # Lerp factor 0.2 = smoother/heavier feel
                        sx = self.smooth_tip[0] + (target_tip[0] - self.smooth_tip[0]) * 0.2
                        sy = self.smooth_tip[1] + (target_tip[1] - self.smooth_tip[1]) * 0.2
                        self.smooth_tip = (sx, sy)
                    
                    self.sword_tip = self.smooth_tip
                    self.sword_active = True

    def update(self, dt):
        if self.state != "GAME": return
        
        self.run_time += dt
        if self.screen_shake > 0:
            self.screen_shake -= dt

        # 1. Move Player (Smooth Lane Transition)
        # 2 Lanes: -0.5 * W (Left), +0.5 * W (Right)
        target_x = (self.target_lane - 0.5) * LANE_WIDTH
        self.lane_x += (target_x - self.lane_x) * 20 * dt
        # 1. Hit Stop Control (Freeze Frame)
        if self.hit_stop > 0:
            self.hit_stop -= dt
            # Still update shake and particles for visual continuity, but freeze game logic
            self.update_juice(dt)
            return

        if self.state == "GAME":
            self.run_time += dt
            self.update_juice(dt) # Shake decay, particles

            # Difficulty ramping
            self.speed = SPEED_INITIAL + self.run_time * 0.5

            # Move Player Forward
            dist = self.speed * dt
            self.z_pos += dist

            # 1. Move Player (Smooth Lane Transition)
            # 2 Lanes: -0.5 * W (Left), +0.5 * W (Right)
            target_x = (self.target_lane - 0.5) * LANE_WIDTH
            self.lane_x += (target_x - self.lane_x) * 20 * dt

            # 2. Jump Physics
            if self.is_jumping:
                self.y_pos += self.y_vel * dt
                self.y_vel -= GRAVITY * dt

                if self.y_pos <= 0:
                    self.y_pos = 0
                    self.is_jumping = False
                    self.y_vel = 0

            # 3. Move World
            self.score += self.speed * dt

            # Move Birds (Kamikaze)
            player_x_world = self.lane_x
            # Approximation of head height in world units
            head_height_world = self.y_pos + 4.0

            for b in self.birds:
                if not b["active"]: continue

                # Active Flight (Fly towards player Z)
                # ROCKET SPEED
                b["z"] -= 120.0 * dt

                # Fly towards player head as they get closer
                if b["z"] > self.z_pos:
                    # Lerp X towards player X
                    # AGGRESSIVE HOMING - Undodgeable
                    dist_factor = max(0.1, (b["z"] - self.z_pos) / 30.0) # Faster homing

                    # Target is player lane position
                    target_x = player_x_world

                    # Target Y is head height
                    target_y = head_height_world

                    # Move - Increased homing speed to match rocket velocity
                    b["x"] += (target_x - b["x"]) * (15.0 / dist_factor) * dt
                    b["y"] += (target_y - b["y"]) * (10.0 / dist_factor) * dt

            # 4. Spawn Obstacles & Coins
            if self.z_pos + 100 > self.next_spawn_z:
                lane = random.randint(0, 1) # 0 or 1

                # Spawn Obstacles: Trains, Coins (Removed Beams)

                # 70% Chance for Obstacle (Increased from 30%)
                if random.random() < 0.7:
                    orb_type = random.choice(["train", "coin"])

                    if orb_type == "train":
                        self.obstacles.append({
                            "z": self.z_pos + 120,
                            "lane": lane,
                            "type": "train", # Jump over or switch lane
                            "active": True
                        })
                    elif orb_type == "coin":
                         for i in range(5):
                            self.obstacles.append({
                                "z": self.z_pos + 120 + i * 3,
                                "lane": lane,
                                "type": "coin",
                                "active": True
                            })

                    self.next_spawn_z += 30 # Tighter spacing (was 40)
                else:
                    self.next_spawn_z += 15 # Tighter empty spacing (was 20)

                # Spawn Birds (Flying Enemies) - MAX AGGRESSION
                # Increased chance since they are the only enemy
                if random.random() < 0.4: # Was 0.2 -> SWARM MODE
                     # Spawn bird
                     b_lane = random.randint(0, 1)

                     # Random Direction Origin (Up, Left, Right)
                     start_x = (b_lane - 0.5) * LANE_WIDTH + random.uniform(-10, 10) # Wide X
                     start_y = random.uniform(5, 15) # Start high

                     self.birds.append({
                         "z": self.z_pos + 120 + random.uniform(0, 50), # Spawn further
                         "lane": b_lane,
                         "x": start_x,
                         "y": start_y,
                         "active": True
                     })

            # 5. Collision Detection
            # Remove passed objects
            self.obstacles = [o for o in self.obstacles if o["z"] > self.z_pos - 10]

            for obs in self.obstacles:
                if not obs.get("active", True): continue

                dist = obs["z"] - self.z_pos

                if 0 < dist < 1.5: # Collision Zone
                    if obs["lane"] == self.target_lane:
                        if obs["type"] == "train":
                            if self.y_pos < 1.5: # Hit Train (Must Jump)
                                self.state = "GAME_OVER"
                        elif obs["type"] == "coin":
                            # Collect Coin
                                self.coins += 1
                                self.score += 50
                                obs["active"] = False

            # Collision: Birds
            self.birds = [b for b in self.birds if b["z"] > self.z_pos - 10]
            for bird in self.birds:
                if not bird["active"]: continue

                # 1. Player Hit (Damage with lives)
                dist = bird["z"] - self.z_pos
                if 0 < dist < 1.0:
                    bird["active"] = False
                    self.lives -= 1
                    self.combo = 0  # Reset combo on hit
                    self.chromatic_aberration = 1.0  # Damage effect
                    self.screen_shake = 0.5
                    self.spawn_particles(self.lane_x, self.y_pos + 2, self.z_pos + 1, 30, GLITCH_RED, speed=8.0)
                    if self.lives <= 0:
                        self.state = "GAME_OVER"

                # 2. Sword Hit (Kill Bird with COMBO)
                if self.sword_active and 0 < dist < 25:
                    b_x = bird.get("x", (bird["lane"]-0.5)*LANE_WIDTH)
                    b_screen = self.project(b_x, bird["y"], bird["z"], (self.lane_x * 0.8), self.y_pos + 2.0, self.z_pos)

                    if b_screen:
                        if hasattr(self, 'sword_base') and self.sword_base and hasattr(self, 'sword_tip') and self.sword_tip:
                            sx_tip = self.sword_tip[0] * WINDOW_WIDTH
                            sy_tip = self.sword_tip[1] * WINDOW_HEIGHT
                            sx_base = self.sword_base[0] * WINDOW_WIDTH
                            sy_base = self.sword_base[1] * WINDOW_HEIGHT

                            hit_dist = self.point_line_segment_distance(b_screen[0], b_screen[1], sx_base, sy_base, sx_tip, sy_tip)
                            hit_threshold = 100 + (25.0 / (dist + 0.1)) * 10

                            if hit_dist < hit_threshold:
                                bird["active"] = False
                                
                                # === COMBO SYSTEM ===
                                self.combo += 1
                                self.combo_timer = COMBO_DECAY_TIME
                                if self.combo > self.max_combo:
                                    self.max_combo = self.combo
                                
                                # Score with multiplier
                                multiplier = min(self.combo, 5)
                                base_score = 100
                                self.score += base_score * multiplier
                                
                                # VFX based on combo
                                particle_count = 20 + self.combo * 5
                                self.spawn_particles(b_x, bird["y"], bird["z"], particle_count, ELECTRIC_VIOLET, speed=12.0)
                                
                                # Feedback text
                                if self.combo >= 5:
                                    self.spawn_text(b_screen[0], b_screen[1], f"🔥 {self.combo}x COMBO!")
                                elif self.combo >= 3:
                                    self.spawn_text(b_screen[0], b_screen[1], f"⚡ {self.combo}x CHAIN!")
                                else:
                                    self.spawn_text(b_screen[0], b_screen[1], "SLICED!")
                                
                                self.screen_shake = 0.15 + self.combo * 0.05
                                self.hit_stop = 0.03 + self.combo * 0.02

        # Text
        for t in self.texts:
            t["y"] -= 50 * dt # Float up
            t["life"] -= dt
        self.texts = [t for t in self.texts if t["life"] > 0]

    def update_juice(self, dt):
        # Decay Shake
        if self.screen_shake > 0:
            self.screen_shake -= 50 * dt
            if self.screen_shake < 0: self.screen_shake = 0

        # === COMBO DECAY ===
        if self.combo > 0:
            self.combo_timer -= dt
            if self.combo_timer <= 0:
                self.combo = 0

        # === CHROMATIC ABERRATION DECAY ===
        if self.chromatic_aberration > 0:
            self.chromatic_aberration -= dt * 3
            if self.chromatic_aberration < 0:
                self.chromatic_aberration = 0

        # === PULSE PHASE (for visual effects) ===
        self.pulse_phase += dt * 4

        # Update Particles
        for p in self.particles:
            p.update(dt)
        self.particles = [p for p in self.particles if p.life > 0]

        # Update Stars (Warp Effect)
        speed = self.speed if self.state == "GAME" else 5.0
        for s in self.starfield:
            s[2] -= speed * dt * 0.8
            if s[2] < 0:
                s[2] = 120
                s[0] = random.uniform(-15, 15)
                s[1] = random.uniform(-2, 8)

    def spawn_particles(self, x, y, z, count, color, speed=5.0):
        for _ in range(count):
            vel = (
                random.uniform(-1, 1) * speed,
                random.uniform(-1, 1) * speed,
                random.uniform(-1, 1) * speed
            )
            self.particles.append(Particle(x, y, z, color, vel, life=random.uniform(0.3, 0.7)))



    def draw(self):
        # === SYNTHWAVE GRADIENT BACKGROUND ===
        for y in range(WINDOW_HEIGHT):
            ratio = y / WINDOW_HEIGHT
            r = int(VOID_BLACK[0] + (DEEP_PURPLE[0] - VOID_BLACK[0]) * ratio)
            g = int(VOID_BLACK[1] + (DEEP_PURPLE[1] - VOID_BLACK[1]) * ratio)
            b = int(VOID_BLACK[2] + (DEEP_PURPLE[2] - VOID_BLACK[2]) * ratio)
            pygame.draw.line(self.screen, (r, g, b), (0, y), (WINDOW_WIDTH, y))
        
        # Draw starfield in all states
        self.draw_starfield_simple()
        
        # Define Buttons
        btn_w, btn_h = 280, 65
        center_x = WINDOW_WIDTH // 2 - btn_w // 2
        self.restart_btn_rect = pygame.Rect(center_x, WINDOW_HEIGHT // 2 + 80, btn_w, btn_h)
        self.exit_btn_rect = pygame.Rect(center_x, WINDOW_HEIGHT // 2 + 160, btn_w, btn_h)

        if self.state == "MENU":
            # Title with glow effect
            self.draw_glowing_text("VOID RUNNER", WINDOW_WIDTH//2, WINDOW_HEIGHT//2 - 180, 72, ELECTRIC_VIOLET)
            self.draw_glowing_text("FEEL THE VOID", WINDOW_WIDTH//2, WINDOW_HEIGHT//2 - 120, 28, HOT_PINK)

            self.draw_button("⚡ ENTER THE VOID", self.restart_btn_rect, VOID_BLACK, border_color=TOXIC_GREEN)
            self.draw_button("✖ EXIT", self.exit_btn_rect, VOID_BLACK, border_color=GLITCH_RED)

            if hasattr(self, 'current_frame'):
                 self.draw_cam_preview()

        elif self.state == "GAME_OVER":
            self.draw_glowing_text("VOID COLLAPSE", WINDOW_WIDTH//2, WINDOW_HEIGHT//2 - 120, 64, GLITCH_RED)
            self.draw_text_centered(f"DISTANCE: {int(self.score)}", -40, color=GOLD)
            self.draw_text_centered(f"MAX COMBO: {self.max_combo}x", 0, color=HOT_PINK)
            self.draw_text_centered(f"COINS: {self.coins}", 40, color=COIN_GLOW)

            self.draw_button("🔄 REBOOT", self.restart_btn_rect, VOID_BLACK, border_color=TOXIC_GREEN)
            self.draw_button("✖ SHUTDOWN", self.exit_btn_rect, VOID_BLACK, border_color=GLITCH_RED)

        elif self.state == "GAME":
            self.draw_world()
            self.draw_hud()
            self.draw_sword()
            self.draw_speed_lines()

        pygame.display.flip()
    
    def draw_starfield_simple(self):
        """Draw simple 2D starfield for menu/game over"""
        for s in self.starfield:
            sx = int(WINDOW_WIDTH/2 + s[0] * 50)
            sy = int(WINDOW_HEIGHT/2 + s[1] * 50)
            if 0 < sx < WINDOW_WIDTH and 0 < sy < WINDOW_HEIGHT:
                brightness = int(100 + 50 * math.sin(self.run_time * 2 + s[2]))
                pygame.draw.circle(self.screen, (brightness, brightness, brightness + 50), (sx, sy), 1)
    
    def draw_glowing_text(self, text, x, y, size, color):
        """Draw text with glow effect"""
        font = pygame.font.SysFont("Impact", size)
        # Glow layers
        for i in range(3, 0, -1):
            glow_color = (color[0]//3, color[1]//3, color[2]//3)
            glow_surf = font.render(text, True, glow_color)
            glow_rect = glow_surf.get_rect(center=(x, y))
            # Offset for glow
            self.screen.blit(glow_surf, glow_rect.move(i, i))
        # Main text
        text_surf = font.render(text, True, color)
        text_rect = text_surf.get_rect(center=(x, y))
        self.screen.blit(text_surf, text_rect)
    
    def draw_speed_lines(self):
        """Draw radial speed lines emanating from center"""
        if self.state != "GAME":
            return
        speed_factor = min(1.0, (self.speed - SPEED_INITIAL) / 30.0)
        num_lines = int(20 * speed_factor)
        for _ in range(num_lines):
            angle = random.uniform(0, 2 * math.pi)
            length = random.uniform(50, 150) * speed_factor
            start_dist = random.uniform(100, 300)
            sx = WINDOW_WIDTH//2 + math.cos(angle) * start_dist
            sy = WINDOW_HEIGHT//2 + math.sin(angle) * start_dist
            ex = WINDOW_WIDTH//2 + math.cos(angle) * (start_dist + length)
            ey = WINDOW_HEIGHT//2 + math.sin(angle) * (start_dist + length)
            alpha = int(100 * speed_factor)
            pygame.draw.line(self.screen, (alpha, alpha, alpha + 50), (sx, sy), (ex, ey), 1)

    def draw_button(self, text, rect, color, border_color=(255, 255, 255)):
        pygame.draw.rect(self.screen, color, rect, border_radius=15)
        pygame.draw.rect(self.screen, border_color, rect, 3, border_radius=15)

        # Glow Effect (Simple)
        pygame.draw.rect(self.screen, border_color, rect.inflate(4, 4), 1, border_radius=15)

        text_surf = self.font.render(text, True, border_color)
        text_rect = text_surf.get_rect(center=rect.center)
        self.screen.blit(text_surf, text_rect)

    def draw_world(self):
        # POV Rendering
        # Head Bob
        bob_y = 0.0
        if not self.is_jumping:
            bob_y = np.sin(self.run_time * 15) * 0.1
        # Camera Shake Offset
        shake_x = random.uniform(-self.screen_shake, self.screen_shake)
        shake_y = random.uniform(-self.screen_shake, self.screen_shake)

        # Camera Logic
        cam_x = self.lane_x * 0.8 + shake_x * 0.1
        cam_y = self.y_pos + 2.0 + bob_y + shake_y * 0.1
        cam_z = self.z_pos
        
        # === SYNTHWAVE GRID ===
        grid_spacing = 10.0
        start_z = (int(cam_z) // int(grid_spacing)) * grid_spacing
        
        # Pulse effect
        pulse = 0.7 + 0.3 * math.sin(self.pulse_phase)
        
        # Horizontal grid lines
        for z in range(int(start_z), int(start_z + 200), int(grid_spacing)):
            p_left = self.project(-50, 0, z, cam_x, cam_y, cam_z)
            p_right = self.project(50, 0, z, cam_x, cam_y, cam_z)
            if p_left and p_right:
                dist = z - cam_z
                fade = max(0.2, 1.0 - dist / 150.0)
                color = (int(HOT_PINK[0] * fade * pulse), int(HOT_PINK[1] * fade * pulse), int(HOT_PINK[2] * fade * pulse))
                pygame.draw.line(self.screen, color, p_left, p_right, 2)

        # Vertical grid lines
        for x in range(-20, 21, 5):
            p_start = self.project(x, 0, cam_z + 1, cam_x, cam_y, cam_z)
            p_end = self.project(x, 0, cam_z + 200, cam_x, cam_y, cam_z)
            if p_start and p_end:
                color = (int(ELECTRIC_VIOLET[0] * 0.4), int(ELECTRIC_VIOLET[1] * 0.4), int(ELECTRIC_VIOLET[2] * 0.4))
                pygame.draw.line(self.screen, color, p_start, p_end, 1)

        # Draw Birds
        self.draw_birds(cam_x, cam_y, cam_z)

        # === NEON TRACKS ===
        for l in [0, 1]:
            x_center = (l - 0.5) * LANE_WIDTH
            
            rail_off = LANE_WIDTH * 0.3
            p_l_start = self.project(x_center - rail_off, 0, cam_z + 1, cam_x, cam_y, cam_z)
            p_l_end = self.project(x_center - rail_off, 0, cam_z + 100, cam_x, cam_y, cam_z)
            p_r_start = self.project(x_center + rail_off, 0, cam_z + 1, cam_x, cam_y, cam_z)
            p_r_end = self.project(x_center + rail_off, 0, cam_z + 100, cam_x, cam_y, cam_z)
            
            if p_l_start and p_l_end: pygame.draw.line(self.screen, (255, 0, 255), p_l_start, p_l_end, 3) # Magenta Rails
            if p_r_start and p_r_end: pygame.draw.line(self.screen, (255, 0, 255), p_r_start, p_r_end, 3)
            
            # Draw Sleepers (Ties) - Less frequent
            for z in range(int(cam_z) // 5 * 5, int(cam_z) + 100, 5):
                p1 = self.project(x_center - rail_off - 0.2, 0, z, cam_x, cam_y, cam_z)
                p2 = self.project(x_center + rail_off + 0.2, 0, z, cam_x, cam_y, cam_z)
                if p1 and p2:
                    pygame.draw.line(self.screen, (0, 255, 255), p1, p2, 2) # Cyan Sleepers

        # Draw Objects
        visible_obstacles = [o for o in self.obstacles if o["z"] > cam_z + 1 and o.get("active", True)]
        visible_obstacles.sort(key=lambda x: -x["z"]) 
        
        for obs in visible_obstacles:
            if obs["type"] == "train":
                self.draw_train(obs["lane"], obs["z"], cam_x, cam_y, cam_z)
            elif obs["type"] == "beam":
                self.draw_beam(obs["lane"], obs["z"], cam_x, cam_y, cam_z)
            elif obs["type"] == "coin":
                self.draw_coin(obs["lane"], obs["z"], cam_x, cam_y, cam_z)
        
        
        # Draw Particles
        self.draw_particles(cam_x, cam_y, cam_z)
        
        # Draw Floating Texts
        self.draw_floating_texts()
                
    def draw_starfield(self, cam_x, cam_y, cam_z):
        for s in self.starfield:
             # Project star relative to camera Z
             # Warp effect: Stars are "local" to player Z loop
             rel_z = (s[2] + self.z_pos) % 100
             # Avoid divide by zero close to cam
             if rel_z < 0.1: rel_z += 100
             
             p = self.project(s[0], s[1], self.z_pos + rel_z, cam_x, cam_y, cam_z)
             if p:
                 size = 20.0 / rel_z
                 c = min(255, max(50, 255 - rel_z * 2))
                 pygame.draw.circle(self.screen, (c, c, c), p, int(max(1, size)))

    def draw_particles(self, cam_x, cam_y, cam_z):
        for p in self.particles:
             proj = self.project(p.x, p.y, p.z, cam_x, cam_y, cam_z)
             if proj:
                 alpha = int((p.life / p.max_life) * 255)
                 # Add glow surface? For now simple circles
                 pygame.draw.circle(self.screen, p.color, proj, int(p.size))

    def draw_beam(self, lane, z_world, cam_x, cam_y, cam_z):
        # High Energy Beam - Must Slide Under
        x_world = (lane - 0.5) * LANE_WIDTH
        h_min = 1.0 # High enough to pass if sliding (head ~0.5), hit if standing (head ~1.7)
        h_max = 3.0
        w = LANE_WIDTH * 0.9
        
        # Draw Frame
        p1 = self.project(x_world - w/2, h_min, z_world, cam_x, cam_y, cam_z)
        p2 = self.project(x_world + w/2, h_min, z_world, cam_x, cam_y, cam_z)
        p3 = self.project(x_world + w/2, h_max, z_world, cam_x, cam_y, cam_z)
        p4 = self.project(x_world - w/2, h_max, z_world, cam_x, cam_y, cam_z)
        
        if p1 and p2 and p3 and p4:
            # Pulsing Red Barrier
            glow = int(150 + np.sin(self.run_time * 10) * 100)
            color = (glow, 0, 50)
            pygame.draw.polygon(self.screen, color, [p1, p2, p3, p4])
            pygame.draw.rect(self.screen, (255, 0, 0), pygame.draw.polygon(self.screen, color, [p1, p2, p3, p4]), 3)
            # Text Warning?
            # self.draw_text_centered("SLIDE!", 0, color=(255,0,0)) # Maybe too much clutter

    def draw_train(self, lane, z_world, cam_x, cam_y, cam_z):
        x_world = (lane - 0.5) * LANE_WIDTH
        w = LANE_WIDTH * 0.9
        h = 2.5
        
        # Front Face
        p1 = self.project(x_world - w/2, 0, z_world, cam_x, cam_y, cam_z)
        p2 = self.project(x_world + w/2, 0, z_world, cam_x, cam_y, cam_z)
        p3 = self.project(x_world + w/2, h, z_world, cam_x, cam_y, cam_z)
        p4 = self.project(x_world - w/2, h, z_world, cam_x, cam_y, cam_z)
        
        if p1 and p2 and p3 and p4:
            pygame.draw.polygon(self.screen, COLOR_OBSTACLE, [p1, p2, p3, p4])
            # Windows
            win_h = h * 0.4
            win_w = w * 0.3
            wp1 = self.project(x_world - win_w, h*0.5, z_world-0.1, cam_x, cam_y, cam_z)
            wp2 = self.project(x_world + win_w, h*0.5, z_world-0.1, cam_x, cam_y, cam_z)
            wp3 = self.project(x_world + win_w, h*0.8, z_world-0.1, cam_x, cam_y, cam_z)
            wp4 = self.project(x_world - win_w, h*0.8, z_world-0.1, cam_x, cam_y, cam_z)
            if wp1 and wp2 and wp3 and wp4:
                pygame.draw.polygon(self.screen, (200, 255, 255), [wp1, wp2, wp3, wp4])

    def draw_coin(self, lane, z_world, cam_x, cam_y, cam_z):
        x_world = (lane - 0.5) * LANE_WIDTH
        
        # Spin
        rot = (self.run_time * 5 + z_world) % (2 * np.pi)
        w = 0.5 * np.abs(np.cos(rot))
        h = 0.5
        y_off = 1.0 # Float height
        
        p1 = self.project(x_world - w, y_off - h, z_world, cam_x, cam_y, cam_z)
        p2 = self.project(x_world + w, y_off - h, z_world, cam_x, cam_y, cam_z)
        p3 = self.project(x_world + w, y_off + h, z_world, cam_x, cam_y, cam_z)
        p4 = self.project(x_world - w, y_off + h, z_world, cam_x, cam_y, cam_z)
        
        if p1 and p2 and p3 and p4:
            pygame.draw.polygon(self.screen, COLOR_COIN, [p1, p2, p3, p4])

    def draw_birds(self, cam_x, cam_y, cam_z):
        for b in self.birds:
            if not b["active"]: continue
            
            # Project Center
            p = self.project(b["x"], b["y"], b["z"], cam_x, cam_y, cam_z)
            
            if p:
                # Glitch Triangle Enemy
                # Size scales with distance (closer = bigger = scarier)
                dist = b["z"] - self.z_pos
                base_size = 40.0
                if dist < 10: base_size = 80.0
                if dist < 5: base_size = 150.0 
                
                size = base_size * (30.0 / max(1.0, dist))
                
                # Jitter vertices for glitch effect
                jitter = 5.0
                p1 = (p[0] + random.uniform(-jitter, jitter), p[1] - size + random.uniform(-jitter, jitter)) # Top
                p2 = (p[0] - size/2 + random.uniform(-jitter, jitter), p[1] + size/2 + random.uniform(-jitter, jitter)) # BL
                p3 = (p[0] + size/2 + random.uniform(-jitter, jitter), p[1] + size/2 + random.uniform(-jitter, jitter)) # BR
                
                # Draw Neon Triangle
                color = NEON_MAGENTA
                if random.random() < 0.1: color = (255, 255, 255) # White flash
                
                pygame.draw.polygon(self.screen, color, [p1, p2, p3], 3)
                pygame.draw.polygon(self.screen, (50, 0, 50), [p1, p2, p3]) # Fill dark
                
                # Inner Glitch
                pygame.draw.circle(self.screen, NEON_CYAN, p, int(size/4))

    def draw_sword(self):
        if hasattr(self, 'sword_base') and self.sword_base and hasattr(self, 'sword_tip') and self.sword_tip:
             base_x = self.sword_base[0] * WINDOW_WIDTH
             base_y = self.sword_base[1] * WINDOW_HEIGHT
             tip_x = self.sword_tip[0] * WINDOW_WIDTH
             tip_y = self.sword_tip[1] * WINDOW_HEIGHT
             
             # === PLASMA KATANA TRAIL ===
             self.sword_trail.append((tip_x, tip_y))
             max_trail = 15 + self.combo * 2  # Longer trail with combo
             if len(self.sword_trail) > max_trail: self.sword_trail.pop(0)
             
             # Draw sakura-style trail
             if len(self.sword_trail) > 2:
                 for i in range(len(self.sword_trail) - 1):
                     pt1 = self.sword_trail[i]
                     pt2 = self.sword_trail[i+1]
                     progress = i / len(self.sword_trail)
                     width = int(3 + 12 * progress)
                     
                     # Color: fade from deep purple to hot pink
                     r = int(DEEP_PURPLE[0] + (HOT_PINK[0] - DEEP_PURPLE[0]) * progress)
                     g = int(DEEP_PURPLE[1] + (HOT_PINK[1] - DEEP_PURPLE[1]) * progress)
                     b = int(DEEP_PURPLE[2] + (HOT_PINK[2] - DEEP_PURPLE[2]) * progress)
                     pygame.draw.line(self.screen, (r, g, b), pt1, pt2, width)

             # === PLASMA BLADE ===
             num_segments = 12
             points = []
             jitter_intensity = 8 + self.combo * 3  # More electric with combo
             
             for i in range(num_segments + 1):
                 t = i / num_segments
                 px = base_x + (tip_x - base_x) * t
                 py = base_y + (tip_y - base_y) * t
                 
                 if 0 < i < num_segments:
                     dx = tip_x - base_x
                     dy = tip_y - base_y
                     length = math.hypot(dx, dy)
                     if length > 0:
                         perp_x = -dy / length
                         perp_y = dx / length
                         offset = random.uniform(-jitter_intensity, jitter_intensity)
                         px += perp_x * offset
                         py += perp_y * offset
                 
                 points.append((px, py))
             
             # Draw layered glow
             if len(points) >= 2:
                 # Outer glow (deep purple)
                 pygame.draw.lines(self.screen, DEEP_PURPLE, False, points, 18)
                 # Mid glow (electric violet)
                 pygame.draw.lines(self.screen, ELECTRIC_VIOLET, False, points, 10)
                 # Core (hot pink)
                 pygame.draw.lines(self.screen, HOT_PINK, False, points, 5)
                 # White hot center
                 pygame.draw.lines(self.screen, (255, 255, 255), False, points, 2)
            
    def spawn_text(self, x, y, text):
        self.texts.append({
            "x": x, "y": y,
            "text": text,
            "life": 1.0
        })

    def point_line_segment_distance(self, px, py, x1, y1, x2, y2):
        # Vector from p1 to p2
        dx = x2 - x1
        dy = y2 - y1
        if dx == 0 and dy == 0:
            return np.hypot(px - x1, py - y1)

        # Project point onto line (parameter t)
        t = ((px - x1) * dx + (py - y1) * dy) / (dx*dx + dy*dy)

        # Clamp t to segment [0, 1]
        t = max(0, min(1, t))

        # Closest point on segment
        cx = x1 + t * dx
        cy = y1 + t * dy

        return np.hypot(px - cx, py - cy)

    def project(self, x, y, z, cam_x, cam_y, cam_z):
        # Simple Perspective Projection
        fov = 500
        
        rel_x = x - cam_x
        rel_y = y - cam_y
        rel_z = z - cam_z
        
        if rel_z <= 0.1: return None # Behind camera
        
        scale = fov / rel_z
        
        screen_x = WINDOW_WIDTH / 2 + (rel_x * scale)
        screen_y = WINDOW_HEIGHT / 2 - (rel_y * scale) # Invert Y for screen coords
        
        return (int(screen_x), int(screen_y))

    def draw_hud(self):
        # === LIVES (Top Left) ===
        lives_x = 20
        for i in range(3):
            heart_color = GLITCH_RED if i < self.lives else (50, 50, 50)
            pygame.draw.circle(self.screen, heart_color, (lives_x + i * 35, 30), 12)
            # Heart shape
            pygame.draw.polygon(self.screen, heart_color, [
                (lives_x + i * 35 - 12, 25),
                (lives_x + i * 35, 45),
                (lives_x + i * 35 + 12, 25)
            ])
        
        # === SCORE (Top Center) ===
        score_text = f"{int(self.score):,}"
        font_large = pygame.font.SysFont("Impact", 42)
        score_surf = font_large.render(score_text, True, GOLD)
        score_rect = score_surf.get_rect(center=(WINDOW_WIDTH // 2, 35))
        # Glow
        glow_surf = font_large.render(score_text, True, (80, 50, 0))
        self.screen.blit(glow_surf, score_rect.move(2, 2))
        self.screen.blit(score_surf, score_rect)
        
        # === COINS (Below Score) ===
        coin_text = self.font.render(f"💰 {self.coins}", True, COIN_GLOW)
        coin_rect = coin_text.get_rect(center=(WINDOW_WIDTH // 2, 70))
        self.screen.blit(coin_text, coin_rect)
        
        # === COMBO METER (Top Right) ===
        if self.combo > 0:
            combo_x = WINDOW_WIDTH - 150
            combo_y = 30
            
            # Background bar
            bar_width = 120
            bar_height = 25
            pygame.draw.rect(self.screen, (30, 30, 30), (combo_x, combo_y, bar_width, bar_height), border_radius=5)
            
            # Fill based on combo timer
            fill_ratio = self.combo_timer / COMBO_DECAY_TIME
            fill_width = int(bar_width * fill_ratio)
            
            # Color based on combo level
            if self.combo >= 5:
                bar_color = SUNSET_ORANGE
            elif self.combo >= 3:
                bar_color = HOT_PINK
            else:
                bar_color = ELECTRIC_VIOLET
            
            pygame.draw.rect(self.screen, bar_color, (combo_x, combo_y, fill_width, bar_height), border_radius=5)
            pygame.draw.rect(self.screen, (255, 255, 255), (combo_x, combo_y, bar_width, bar_height), 2, border_radius=5)
            
            # Combo text
            combo_font = pygame.font.SysFont("Impact", 36)
            combo_surf = combo_font.render(f"{self.combo}x", True, (255, 255, 255))
            self.screen.blit(combo_surf, (combo_x + bar_width + 10, combo_y - 5))
        
        # === SPEED INDICATOR (Bottom Left) ===
        speed_pct = min(1.0, (self.speed - SPEED_INITIAL) / 50.0)
        speed_text = self.font.render(f"⚡ {int(self.speed)} km/h", True, NEON_CYAN)
        self.screen.blit(speed_text, (20, WINDOW_HEIGHT - 40))
        
        # Webcam Preview
        if self.state != "MENU":
           self.draw_cam_preview()
           
        # Jump Feedback
        if self.is_jumping:
            pulse = abs(math.sin(self.run_time * 15))
            jump_color = (255, int(255 * pulse), 0)
            jump_text = self.large_font.render("⬆️ JUMP!", True, jump_color)
            rect = jump_text.get_rect(center=(WINDOW_WIDTH//2, WINDOW_HEIGHT//2 - 80))
            self.screen.blit(jump_text, rect)

    def draw_cam_preview(self):
        if hasattr(self, 'current_frame'):
             # Resize - Increased Size
             preview_w, preview_h = 320, 240
             small = cv2.resize(self.current_frame, (preview_w, preview_h))
             small_rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
             small_surf = pygame.image.frombuffer(small_rgb.tobytes(), small_rgb.shape[1::-1], "RGB")
             
             # Position
             x_pos = WINDOW_WIDTH - preview_w - 20
             y_pos = WINDOW_HEIGHT - preview_h - 20
             
             # Draw Border/Background
             pygame.draw.rect(self.screen, COLOR_UI_BG, (x_pos-5, y_pos-25, preview_w+10, preview_h+30))
             
             border_col = (0, 255, 255)
             if self.sword_active: border_col = (0, 255, 0)
             pygame.draw.rect(self.screen, border_col, (x_pos-5, y_pos-25, preview_w+10, preview_h+30), 2) # Cyan Border for Cam
             
             # Label
             label = self.font.render("CAMERA VIEW", True, border_col)
             self.screen.blit(label, (x_pos, y_pos - 22))
             
             # Blit Image
             self.screen.blit(small_surf, (x_pos, y_pos))

             # --- Draw Face Mask / Scan Effect ---
             if hasattr(self, 'face_landmarks'):
                 # Draw a simple mask over the face
                 # Get face bounds roughly
                 xs = [l.x for l in self.face_landmarks]
                 ys = [l.y for l in self.face_landmarks]
                 min_x, max_x = min(xs), max(xs)
                 min_y, max_y = min(ys), max(ys)
                 
                 # Convert to screen coords
                 face_x = x_pos + int(min_x * preview_w)
                 face_y = y_pos + int(min_y * preview_h)
                 face_w = int((max_x - min_x) * preview_w)
                 face_h = int((max_y - min_y) * preview_h)
                 
                 # Simple Mask (Semi-transparent Cyan)
                 mask_surf = pygame.Surface((face_w, face_h), pygame.SRCALPHA)
                 mask_surf.fill((0, 255, 255, 50)) # Cyan with low opacity
                 self.screen.blit(mask_surf, (face_x, face_y))
                 
                 # Border
                 pygame.draw.rect(self.screen, (0, 255, 255), (face_x, face_y, face_w, face_h), 2)
             
             # Draw Head Position Indicator (The "Controller")
             # Box - Moved to left of the larger camera view
             ctrl_size = 100
             ctrl_x = x_pos - ctrl_size - 20
             ctrl_y = WINDOW_HEIGHT - ctrl_size - 20
             
             pygame.draw.rect(self.screen, COLOR_UI_BG, (ctrl_x, ctrl_y, ctrl_size, ctrl_size))
             pygame.draw.rect(self.screen, (0, 255, 0), (ctrl_x, ctrl_y, ctrl_size, ctrl_size), 2) # Green Border for Control
             
             # Draw Chidori (Lightning)
             if hasattr(self, 'hand_landmarks') and self.hand_landmarks:
                 self.draw_chidori(self.hand_landmarks, x_pos, y_pos, preview_w, preview_h)
             
             # Center Line
             pygame.draw.line(self.screen, (50, 50, 50), (ctrl_x + ctrl_size//2, ctrl_y), (ctrl_x + ctrl_size//2, ctrl_y + ctrl_size))
             
             # Head Dot
             dot_x = ctrl_x + int(self.head_x * ctrl_size)
             dot_y = ctrl_y + int(self.head_y * ctrl_size)
             # Clamp
             dot_x = max(ctrl_x, min(ctrl_x + ctrl_size, dot_x))
             dot_y = max(ctrl_y, min(ctrl_y + ctrl_size, dot_y))
             
             pygame.draw.circle(self.screen, (255, 0, 100), (dot_x, dot_y), 6) # Neon Pink Dot
             
             # Jump Threshold Line
             pygame.draw.line(self.screen, (255, 255, 0), (ctrl_x, ctrl_y + int(0.4 * ctrl_size)), (ctrl_x + ctrl_size, ctrl_y + int(0.4 * ctrl_size)), 1)


    def draw_chidori(self, landmarks, offset_x, offset_y, w, h):
        lms = landmarks.landmark
        
        def to_screen(idx):
            lx, ly = lms[idx].x, lms[idx].y
            return (offset_x + int(lx * w), offset_y + int(ly * h))
        
        # Calculate Center at Fingertips (Average of tips)
        tips_indices = [4, 8, 12, 16, 20]
        sum_x, sum_y = 0, 0
        for idx in tips_indices:
            p = to_screen(idx)
            sum_x += p[0]
            sum_y += p[1]
        
        cx = int(sum_x / 5)
        cy = int(sum_y / 5)
        
        # Iron-Blooded Chidori (Red Lightning)
        # Generate random electric bolts
        for _ in range(12): 
            start_x, start_y = cx, cy
            segments = random.randint(3, 6)
            points = [(start_x, start_y)]
            curr_x, curr_y = start_x, start_y
            
            for i in range(segments):
                angle = random.uniform(0, 6.28)
                dist = random.uniform(10, 30)
                curr_x += np.cos(angle) * dist
                curr_y += np.sin(angle) * dist
                points.append((curr_x, curr_y))
            
            # Blood Red Lightning - No Mask
            width = random.choice([1, 2, 3])
            color = random.choice([(255, 0, 0), (200, 0, 0), (100, 0, 0), (50, 0, 0)])
            if len(points) > 1:
                pygame.draw.lines(self.screen, color, False, points, width)
        
        # 3. Sound Effect visual (Screen Flash maybe? - kept simple for now)


    def draw_text_centered(self, text, y_offset, color=(255, 255, 255)):
        # Pulsing Text
        scale = 1.0 + 0.1 * np.sin(self.run_time * 8)
        font_size = int(50 * scale)
        if font_size != self.large_font.get_height():
             # Simple optimization: don't recreate font every frame if possible avoiding huge jitter
             # But for juice we do it.
             font = pygame.font.SysFont("impact", font_size)
        else:
             font = self.large_font
             
        text_surf = font.render(text, True, color)
        
        # Add shadow
        shadow_surf = font.render(text, True, (0, 0, 0))
        
        rect = text_surf.get_rect(center=(WINDOW_WIDTH // 2, WINDOW_HEIGHT // 2 + y_offset))
        shadow_rect = rect.move(4, 4)
        
        self.screen.blit(shadow_surf, shadow_rect)
        self.screen.blit(text_surf, rect)

    def draw_floating_texts(self):
        for t in self.texts:
             surf = self.font.render(t["text"], True, (255, 255, 255))
             self.screen.blit(surf, (t["x"], t["y"]))

    def cleanup(self):
        self.cap.release()
        pygame.quit()

if __name__ == "__main__":
    game = Game()
    while True:
        dt = game.clock.tick(FPS) / 1000.0
        game.handle_input()
        game.update(dt)
        game.draw()
# now perfect this game for industry  level...