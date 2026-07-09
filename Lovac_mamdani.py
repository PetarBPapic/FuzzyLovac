import pygame as pg
import random
import math

# =============================================================================
# DEO 1: KONSTANTE
# =============================================================================

WIDTH            = 600
HEIGHT           = 600
SIDE_PANEL_WIDTH = 240
TOTAL_WIDTH      = WIDTH + SIDE_PANEL_WIDTH

ROWS = 50
CELL = WIDTH // ROWS
FPS  = 30

WHITE         = (255, 255, 255)
BLACK         = (0,   0,   0  )
RED           = (210, 40,  40 )
DARK_RED      = (139, 0,   0  )
YELLOW        = (255, 215, 0  )
ORANGE        = (255, 165, 0  )
TREE_GREEN    = (34,  85,  34 )
TREE_DARK     = (20,  60,  20 )
GRASS_GREEN   = (120, 200, 100)
GRASS_DARK    = (100, 175, 85 )
DARK_GREY     = (30,  30,  35 )
PANEL_LINE    = (60,  60,  70 )
BUTTON_COLOR  = (70,  70,  80 )
BUTTON_HOVER  = (100, 100, 115)
BUTTON_ACTIVE = (50,  160, 80 )
BTN_GREEN     = (50,  140, 60 )
BTN_GREEN_H   = (70,  180, 80 )
BTN_RED       = (150, 40,  40 )
BTN_RED_H     = (200, 60,  60 )
LIGHT_BLUE    = (120, 170, 255)
GOLD          = (255, 200, 50 )

HUNTER_DETECTION_RANGE = 18
RABBIT_DETECTION_RANGE = 10
CATCH_DISTANCE         = 1.5
TREE_DENSITY           = 0.08
MAX_HUNT_HISTORY       = 3

HUNTER_SEARCH_STEP     = 37
HUNTER_CENTER_MARGIN   = 0.4
RABBIT_WANDER_FREQ     = 0.08
RABBIT_WANDER_AMP      = 35.0
RABBIT_TREE_AVOID_OFFS = 25.0

SPEED_MAX = 2.5


# =============================================================================
# DEO 2: MAMDANI FAZI SISTEM
# =============================================================================
#
# Komponente:
#   ULAZI   : distance (udaljenost), angle (ugao)
#   IZLAZI  : speed (brzina), direction (smer)
#   BAZA PRAVILA : 9 IF-THEN pravila (4 za brzinu, 5 za smer)
#   FIS     : Mamdani implikacija, max agregacija, centroid defazifikacija
#
# Pipeline po frejmu:
#   1. Fazifikacija    → ulazi u fazi skupove
#   2. Ulazna agregacija → AND/OR operatori unutar pravila
#   3. Primena implikacije → IF-THEN, min isecanje fazi izlaznih skupova
#   4. Izlazna agregacija → max spajanje svih isecenih skupova
#   5. Defazifikacija  → centroid (tezinska sredina)


class MamdaniFIS:
    """
    Mamdani Fazi Inference System (FIS).

    Ulazi  : distance [0, detection_range], angle [-180, +180]
    Izlazi : speed [0.1, 2.5], direction [-180, +180]
    """

    # --- Parametri funkcija pripadnosti za udaljenost ---
    # (sve vrednosti su procenti od detection_range)
    D_VC_END = 0.15   # very_close: trapezoid, opada do 0 na 15%
    D_CL_C   = 0.30   # close:      trougao, centar na 30%
    D_CL_W   = 0.20   # close:      sirina ±20%
    D_ME_C   = 0.60   # medium:     trougao, centar na 60%
    D_ME_W   = 0.25   # medium:     sirina ±25%
    D_FA_S   = 0.70   # far:        trapezoid, pocinje na 70%

    # --- Parametri funkcija pripadnosti za ugao ---
    ANG_W = 45        # sirina svake trougaone f-je (stepeni)

    # --- Izlazni fazi skupovi za brzinu ---
    # Svaki skup je trapezoid definisan sa (a, b, c, d)
    # vrednost = 1 za x u [b, c], linearno opada van toga
    SPD_STOP = (0.0,  0.0,  0.2,  0.4 )   # stop:  oko 0.1
    SPD_SLOW = (0.2,  0.5,  1.0,  1.3 )   # slow:  oko 0.8
    SPD_FAST = (1.2,  1.7,  2.5,  2.5 )   # fast:  oko 2.0

    # --- Izlazni fazi skupovi za smer ---
    # Svaki skup je simetricni trougao definisan sa (centar, sirina)
    DIR_SETS = {
        'far_left':  (-135, 60),
        'left':      ( -45, 60),
        'center':    (   0, 60),
        'right':     (  45, 60),
        'far_right': ( 135, 60),
    }

    # --- Rezolucija za centroid integraciju ---
    SPD_RES = 50    # tacaka za brzinu  [0.0, 2.5]
    DIR_RES = 72    # tacaka za smer    [-180, +180]

    def __init__(self, detection_range):
        self.dr = detection_range

    # =========================================================================
    # KORAK 1: FAZIFIKACIJA
    # =========================================================================

    def _mf_trap(self, x, a, b, c, d):
        """Trapezoidna funkcija pripadnosti."""
        if x <= a or x >= d:
            return 0.0
        if b <= x <= c:
            return 1.0
        if x < b:
            return (x - a) / (b - a)
        return (d - x) / (d - c)

    def _mf_tri(self, x, center, width):
        """Trougaona funkcija pripadnosti."""
        return max(0.0, 1.0 - abs(x - center) / width)

    def fazifikacija(self, distance, angle):
        """
        Korak 1 — Fazifikacija.
        Preslikava krisp ulaze u stepene pripadnosti fazi skupovima.

        Ulazni fazi skupovi za udaljenost (4 skupa):
            very_close, close, medium, far

        Ulazni fazi skupovi za ugao (5 skupova):
            far_left, left, center, right, far_right
        """
        d  = max(0.0, min(distance, self.dr))
        dr = self.dr

        # --- Fazifikacija udaljenosti ---
        mu_dist = {
            'very_close': self._mf_trap(d, 0, 0, dr*self.D_VC_END, dr*self.D_VC_END*2),
            'close':      self._mf_tri(d, dr*self.D_CL_C, dr*self.D_CL_W),
            'medium':     self._mf_tri(d, dr*self.D_ME_C, dr*self.D_ME_W),
            'far':        self._mf_trap(d, dr*self.D_FA_S, dr*(self.D_FA_S+0.15), dr, dr),
        }

        # --- Fazifikacija ugla ---
        a = ((angle + 180) % 360) - 180
        w = self.ANG_W
        raw = {
            'far_left':  self._mf_tri(a, -135, w) if a < -45 else 0.0,
            'left':      self._mf_tri(a,  -45, w),
            'center':    self._mf_tri(a,    0, w),
            'right':     self._mf_tri(a,   45, w),
            'far_right': self._mf_tri(a,  135, w) if a > 45 else 0.0,
        }
        total = sum(raw.values())
        mu_ang = {k: v/total for k, v in raw.items()} if total > 0 \
                 else {'far_left': 0, 'left': 0, 'center': 1, 'right': 0, 'far_right': 0}

        return mu_dist, mu_ang

    # =========================================================================
    # KORAK 2: ULAZNA AGREGACIJA
    # =========================================================================

    @staticmethod
    def fuzzy_and(a, b):
        """AND = min(a, b)"""
        return min(a, b)

    @staticmethod
    def fuzzy_or(a, b):
        """OR = max(a, b)"""
        return max(a, b)

    # =========================================================================
    # KORAK 3: PRIMENA IMPLIKACIJE (IF-THEN pravila)
    # =========================================================================
    #
    # Baza fazi pravila:
    #
    #   Pravila za brzinu (4 pravila):
    #     B1: IF distance = very_close  THEN speed = STOP
    #     B2: IF distance = close       THEN speed = SLOW
    #     B3: IF distance = medium      THEN speed = FAST
    #     B4: IF distance = far         THEN speed = FAST
    #         [B3 i B4 se kombinuju OR jer vode istom zakljucku]
    #
    #   Pravila za smer (5 pravila):
    #     S1: IF angle = far_left       THEN direction = far_left
    #     S2: IF angle = left           THEN direction = left
    #     S3: IF angle = center         THEN direction = center
    #     S4: IF angle = right          THEN direction = right
    #     S5: IF angle = far_right      THEN direction = far_right
    #
    # Mamdani implikacija: snaga pravila = aktivaciona snaga uslova,
    # izlazni fazi skup se "iseca" na taj nivo (min operator).

    def implikacija(self, mu_dist, mu_ang):
        """
        Korak 3 — Primena implikacije (IF-THEN pravila, Mamdani min implikacija).

        Svako IF-THEN pravilo:
          - IF  <ulazni fazi skup>  THEN  <izlazni fazi skup>
          - Snaga zakljucka = stepen aktivacije uslova  (min operator)
          - Izlazni fazi skup se iseca na tu snagu u Koraku 4
        """

        # =====================================================================
        # IF-THEN PRAVILA ZA BRZINU (B1 – B4)
        # =====================================================================

        # B1: IF distance je very_close  THEN speed = STOP
        if mu_dist['very_close'] > 0:
            snaga_stop = mu_dist['very_close']
        else:
            snaga_stop = 0.0

        # B2: IF distance je close  THEN speed = SLOW
        if mu_dist['close'] > 0:
            snaga_slow = mu_dist['close']
        else:
            snaga_slow = 0.0

        # B3: IF distance je medium  THEN speed = FAST
        # B4: IF distance je far     THEN speed = FAST
        # [B3 i B4 vode istom zakljucku — kombinuju se OR pre implikacije]
        if mu_dist['medium'] > 0 or mu_dist['far'] > 0:
            snaga_fast = self.fuzzy_or(mu_dist['medium'], mu_dist['far'])
        else:
            snaga_fast = 0.0

        snage_brzine = {
            'stop': snaga_stop,
            'slow': snaga_slow,
            'fast': snaga_fast,
        }

        # =====================================================================
        # IF-THEN PRAVILA ZA SMER (S1 – S5)
        # =====================================================================

        # S1: IF angle je far_left   THEN direction = far_left  (-135°)
        if mu_ang['far_left'] > 0:
            snaga_far_left = mu_ang['far_left']
        else:
            snaga_far_left = 0.0

        # S2: IF angle je left       THEN direction = left      (-45°)
        if mu_ang['left'] > 0:
            snaga_left = mu_ang['left']
        else:
            snaga_left = 0.0

        # S3: IF angle je center     THEN direction = center    (0°)
        if mu_ang['center'] > 0:
            snaga_center = mu_ang['center']
        else:
            snaga_center = 0.0

        # S4: IF angle je right      THEN direction = right     (+45°)
        if mu_ang['right'] > 0:
            snaga_right = mu_ang['right']
        else:
            snaga_right = 0.0

        # S5: IF angle je far_right  THEN direction = far_right (+135°)
        if mu_ang['far_right'] > 0:
            snaga_far_right = mu_ang['far_right']
        else:
            snaga_far_right = 0.0

        snage_smera = {
            'far_left':  snaga_far_left,
            'left':      snaga_left,
            'center':    snaga_center,
            'right':     snaga_right,
            'far_right': snaga_far_right,
        }

        return snage_brzine, snage_smera

    # =========================================================================
    # KORAK 4: IZLAZNA AGREGACIJA
    # =========================================================================
    #
    # Za svaku tacku na izlaznoj osi racunamo:
    #   - Za svako pravilo: min(snaga_pravila, vrednost_f-je_u_tacki)  [isecanje]
    #   - Agregat u tacki:  max svih isecenih vrednosti               [max spajanje]
    #
    # Rezultat je agregirani fazi skup spreman za defazifikaciju.

    def izlazna_agregacija_brzine(self, snage):
        """
        Korak 4A — Izlazna agregacija za brzinu.
        Vraca agregirani fazi skup brzine kao listu (x, mu) parova.
        """
        xs  = [i * 2.5 / self.SPD_RES for i in range(self.SPD_RES + 1)]
        agg = []
        for x in xs:
            # Isecanje svakog izlaznog skupa na snagu odgovarajuceg pravila
            mu_stop = min(snage['stop'], self._mf_trap(x, *self.SPD_STOP))
            mu_slow = min(snage['slow'], self._mf_trap(x, *self.SPD_SLOW))
            mu_fast = min(snage['fast'], self._mf_trap(x, *self.SPD_FAST))
            # Max agregacija svih isecenih skupova
            agg.append((x, max(mu_stop, mu_slow, mu_fast)))
        return agg

    def izlazna_agregacija_smera(self, snage):
        """
        Korak 4B — Izlazna agregacija za smer.
        Vraca agregirani fazi skup smera kao listu (x, mu) parova.
        """
        xs  = [-180 + i * 360 / self.DIR_RES for i in range(self.DIR_RES + 1)]
        agg = []
        for x in xs:
            iseceni = []
            for naziv, snaga in snage.items():
                centar, sirina = self.DIR_SETS[naziv]
                mu = self._mf_tri(x, centar, sirina)
                iseceni.append(min(snaga, mu))   # Mamdani isecanje
            agg.append((x, max(iseceni)))         # max agregacija
        return agg

    # =========================================================================
    # KORAK 5: DEFAZIFIKACIJA
    # =========================================================================
    #
    # Centroid metoda (tezinska sredina):
    #   izlaz = SUM(x_i * mu_i) / SUM(mu_i)
    #
    # Radi nad agregiranim fazi skupom iz Koraka 4.

    def defazifikacija(self, agregirani_skup, fallback=0.0):
        """
        Korak 5 — Defazifikacija centroid metodom.
        Ulaz: lista (x, mu) parova iz izlazne agregacije.
        Izlaz: jedna krisp vrednost.
        """
        brojilac  = sum(x * mu for x, mu in agregirani_skup)
        imenilac  = sum(mu     for _, mu in agregirani_skup)
        if imenilac == 0:
            return fallback
        return brojilac / imenilac

    # =========================================================================
    # GLAVNI PIPELINE
    # =========================================================================

    def compute(self, distance, angle):
        """Izvrsava svih 5 koraka Mamdani FIS-a."""
        mu_dist, mu_ang = self.fazifikacija(distance, angle)
        snage_b, snage_s = self.implikacija(mu_dist, mu_ang)
        agg_brzina = self.izlazna_agregacija_brzine(snage_b)
        agg_smer   = self.izlazna_agregacija_smera(snage_s)
        brzina = self.defazifikacija(agg_brzina, fallback=0.5)
        smer   = self.defazifikacija(agg_smer,   fallback=0.0)
        return min(brzina, SPEED_MAX), smer

    def get_mu_dist(self, distance):
        """Pomocna metoda — vraca samo fazifikovanu udaljenost (za grafik)."""
        mu, _ = self.fazifikacija(distance, 0)
        return mu


# =============================================================================
# DEO 3: AGENTI
# =============================================================================

class Agent:
    def __init__(self, x, y, color, name, detection_range):
        self.pos             = (float(x), float(y))
        self.color           = color
        self.name            = name
        self.detection_range = detection_range
        self.fuzzy           = MamdaniFIS(detection_range)
        self.vx, self.vy    = 0.0, 1.0
        self.caught          = False
        self._frame          = 0
        self.search_angle    = 0.0
        self.escape_timer    = 0
        self.stuck_timer     = 0
        self.stuck_escape_timer = 0
        self.last_pos        = self.pos

    def distance_to(self, other_pos):
        return math.sqrt((self.pos[0]-other_pos[0])**2 + (self.pos[1]-other_pos[1])**2)

    def angle_to(self, other_pos):
        return math.degrees(math.atan2(other_pos[1]-self.pos[1], other_pos[0]-self.pos[0]))

    def move(self, speed, direction, grid):
        rad   = math.radians(direction)
        new_x = max(0, min(self.pos[0] + speed*math.cos(rad), ROWS-1))
        new_y = max(0, min(self.pos[1] + speed*math.sin(rad), ROWS-1))
        if not self.is_tree(int(new_x), int(new_y), grid):
            self.pos = (new_x, new_y)
            self.vx  = speed*math.cos(rad)
            self.vy  = speed*math.sin(rad)
        else:
            self.avoid_tree(grid, speed)
        self.stuck_timer += 1
        if self.stuck_timer >= 15:
            self.stuck_timer = 0
            if math.hypot(self.pos[0]-self.last_pos[0], self.pos[1]-self.last_pos[1]) < 0.5:
                self.search_angle = math.degrees(math.atan2(self.vy, self.vx)) + 270
                self.stuck_escape_timer = 40
            self.last_pos = self.pos

    def is_tree(self, x, y, grid):
        if 0 <= x < ROWS and 0 <= y < ROWS:
            return grid[x][y] == 1
        return True

    def avoid_tree(self, grid, speed):
        cur = math.degrees(math.atan2(self.vy, self.vx))
        for off in [45, -45, 90, -90, 135, -135]:
            rad   = math.radians(cur + off)
            new_x = max(0, min(self.pos[0] + speed*0.8*math.cos(rad), ROWS-1))
            new_y = max(0, min(self.pos[1] + speed*0.8*math.sin(rad), ROWS-1))
            if not self.is_tree(int(new_x), int(new_y), grid):
                self.pos = (new_x, new_y)
                self.vx  = speed*0.8*math.cos(rad)
                self.vy  = speed*0.8*math.sin(rad)
                break

    def draw(self, win):
        x, y = int(self.pos[0]), int(self.pos[1])
        pg.draw.rect(win, self.color, (x*CELL, y*CELL, CELL, CELL))
        pg.draw.rect(win, BLACK,      (x*CELL, y*CELL, CELL, CELL), 1)


class Hunter(Agent):
    def __init__(self, x, y):
        super().__init__(x, y, RED, "Lovac", detection_range=HUNTER_DETECTION_RANGE)
        self.search_timer = 0

    def update(self, rabbit, grid, frame):
        if self.caught:
            return
        self._frame = frame
        dist = self.distance_to(rabbit.pos)

        if self.stuck_escape_timer > 0:
            self.stuck_escape_timer -= 1
            for i in range(8):
                rad = math.radians(self.search_angle + i*45)
                nx  = max(0, min(self.pos[0] + 1.5*math.cos(rad), ROWS-1))
                ny  = max(0, min(self.pos[1] + 1.5*math.sin(rad), ROWS-1))
                if not self.is_tree(int(nx), int(ny), grid):
                    self.pos = (nx, ny); self.vx = 1.5*math.cos(rad); self.vy = 1.5*math.sin(rad)
                    break
            if dist < CATCH_DISTANCE:
                self.caught = rabbit.caught = True
            return

        if dist <= self.detection_range:
            angle = self.angle_to(rabbit.pos)
            speed, direction = self.fuzzy.compute(dist, angle)
            self.move(min(speed*1.1, SPEED_MAX), direction, grid)
        else:
            self.search_timer += 1
            if self.search_timer % 20 == 0:
                self.search_angle = (self.search_angle + HUNTER_SEARCH_STEP) % 360
            center_dist = math.hypot(self.pos[0]-ROWS/2, self.pos[1]-ROWS/2)
            if center_dist > ROWS * HUNTER_CENTER_MARGIN:
                self.search_angle = (self.search_angle*2 + self.angle_to((ROWS/2, ROWS/2))) / 3
            self.move(1.0, self.search_angle, grid)

        if dist < CATCH_DISTANCE:
            self.caught = rabbit.caught = True


class Rabbit(Agent):
    def __init__(self, x, y):
        super().__init__(x, y, YELLOW, "Zec", detection_range=RABBIT_DETECTION_RANGE)

    def update(self, hunter, grid):
        if self.caught:
            return
        self._frame += 1
        dist = self.distance_to(hunter.pos)
        tree_near, tree_angle = self.check_trees(grid)

        if self.stuck_escape_timer > 0:
            self.stuck_escape_timer -= 1
            for i in range(8):
                rad = math.radians(self.search_angle + i*45)
                nx  = max(0, min(self.pos[0] + 1.5*math.cos(rad), ROWS-1))
                ny  = max(0, min(self.pos[1] + 1.5*math.sin(rad), ROWS-1))
                if not self.is_tree(int(nx), int(ny), grid):
                    self.pos = (nx, ny); self.vx = 1.5*math.cos(rad); self.vy = 1.5*math.sin(rad)
                    break
            return

        if dist < self.detection_range:
            escape_angle = (self.angle_to(hunter.pos) + 180) % 360
            if escape_angle > 180:
                escape_angle -= 360
            if tree_near and abs((tree_angle - escape_angle + 180) % 360 - 180) < 60:
                escape_angle += RABBIT_TREE_AVOID_OFFS
            speed, _ = self.fuzzy.compute(dist, escape_angle)
            self.move(min(speed*1.5, SPEED_MAX), escape_angle, grid)
            self.escape_timer = 20
            self.search_angle = escape_angle
        else:
            if self.escape_timer > 0:
                self.escape_timer -= 1
                self.move(0.6, self.search_angle, grid)
            else:
                self.search_angle += RABBIT_WANDER_AMP * math.sin(RABBIT_WANDER_FREQ * self._frame)
                if tree_near:
                    av = (tree_angle + 180) % 360
                    if av > 180: av -= 360
                    self.search_angle = 0.7*av + 0.3*self.search_angle + RABBIT_TREE_AVOID_OFFS
                self.move(0.3, self.search_angle, grid)

    def check_trees(self, grid):
        for dx in range(-2, 3):
            for dy in range(-2, 3):
                x, y = int(self.pos[0]+dx), int(self.pos[1]+dy)
                if 0 <= x < ROWS and 0 <= y < ROWS and grid[x][y] == 1:
                    return True, self.angle_to((x, y))
        return False, 0


# =============================================================================
# DEO 4: FAZI GRAFIK I STATISTIKA LOVA
# =============================================================================

class HuntStats:
    SAMPLE_EVERY = 5

    def __init__(self):
        self.distances   = []
        self.frames      = []
        self.fuzzy_snaps = []
        self._counter    = 0

    def record(self, frame, dist, mu_dist):
        self._counter += 1
        if self._counter >= self.SAMPLE_EVERY:
            self._counter = 0
            self.distances.append(dist)
            self.frames.append(frame)
            self.fuzzy_snaps.append(dict(mu_dist))

    def duration(self):
        return self.frames[-1] if self.frames else 0

    def category(self):
        dur = self.duration()
        if dur < 200:   return "kratak"
        elif dur < 500: return "srednji"
        else:           return "dug"

    def color(self):
        c = self.category()
        if c == "kratak":  return (220, 60,  60)
        if c == "srednji": return (220, 200, 60)
        return                    (60,  140, 220)


def draw_fuzzy_panel(win, font, small_font, hunter, rabbit, frame,
                     hunt_history, current_stats, panel_x, panel_y, panel_w):
    dist = hunter.distance_to(rabbit.pos)
    dr   = hunter.detection_range
    fd   = hunter.fuzzy.get_mu_dist(dist)

    GH = 90
    GW = panel_w - 20
    gx = panel_x + 10
    gy = panel_y + 18

    t = font.render("FAZI SKUPOVI (udaljenost)", True, GOLD)
    win.blit(t, (gx, panel_y + 2))

    pg.draw.rect(win, (18, 20, 26), (gx, gy, GW, GH))
    pg.draw.rect(win, PANEL_LINE,   (gx, gy, GW, GH), 1)

    fis = hunter.fuzzy
    colors_fd = {
        'very_close': (255, 80,  80),
        'close':      (255, 200, 50),
        'medium':     (80,  220, 100),
        'far':        (80,  160, 255)
    }
    labels_fd = {
        'very_close': 'Jako blizu',
        'close':      'Blizu',
        'medium':     'Srednje',
        'far':        'Daleko'
    }

    N = GW
    for key, col in colors_fd.items():
        pts = []
        for px in range(N):
            d_val = (px / N) * dr
            if key == 'very_close':
                val = fis._mf_trap(d_val, 0, 0, dr*fis.D_VC_END, dr*fis.D_VC_END*2)
            elif key == 'close':
                val = fis._mf_tri(d_val, dr*fis.D_CL_C, dr*fis.D_CL_W)
            elif key == 'medium':
                val = fis._mf_tri(d_val, dr*fis.D_ME_C, dr*fis.D_ME_W)
            else:
                val = fis._mf_trap(d_val, dr*fis.D_FA_S, dr*(fis.D_FA_S+0.15), dr, dr)
            pts.append((gx + px, gy + GH - 2 - int(val * (GH - 4))))
        if len(pts) > 1:
            pg.draw.lines(win, col, False, pts, 2)

    cur_x = gx + int((min(dist, dr) / dr) * GW)
    pg.draw.line(win, WHITE, (cur_x, gy), (cur_x, gy + GH), 1)

    win.blit(small_font.render("0",    True, (140, 140, 160)), (gx, gy + GH + 1))
    lbl = small_font.render(f"{dr}", True, (140, 140, 160))
    win.blit(lbl, (gx + GW - lbl.get_width(), gy + GH + 1))
    mid = small_font.render(f"{dr//2}", True, (140, 140, 160))
    win.blit(mid, (gx + GW//2 - mid.get_width()//2, gy + GH + 1))

    legend_y = gy + GH + 16
    for i, (key, col) in enumerate(colors_fd.items()):
        col2 = col if fd[key] >= 0.05 else (50, 50, 55)
        surf = small_font.render(f"{labels_fd[key]}: {fd[key]:.2f}", True, col2)
        rx = gx + (i % 2) * (GW // 2)
        ry = legend_y + (i // 2) * 14
        pg.draw.rect(win, col2, (rx, ry+3, 8, 8))
        win.blit(surf, (rx + 11, ry))

    comp_y = legend_y + 36
    win.blit(font.render("POREDJENJE LOVOVA (zadnja 3)", True, GOLD), (gx, comp_y))
    comp_y += 16

    CG_H = 70
    pg.draw.rect(win, (18, 20, 26), (gx, comp_y, GW, CG_H))
    pg.draw.rect(win, PANEL_LINE,   (gx, comp_y, GW, CG_H), 1)
    for pct in [0.25, 0.5, 0.75]:
        ly = comp_y + int(pct * CG_H)
        pg.draw.line(win, (35, 38, 48), (gx, ly), (gx + GW, ly))

    all_hunts = list(hunt_history) + ([current_stats] if current_stats and current_stats.distances else [])
    if not all_hunts:
        s = small_font.render("Nema podataka...", True, (80, 80, 90))
        win.blit(s, (gx + GW//2 - s.get_width()//2, comp_y + CG_H//2 - 6))
    else:
        all_d = [d for h in all_hunts for d in h.distances]
        all_f = [f for h in all_hunts for f in h.frames]
        max_d = max(all_d) if all_d else dr
        max_f = max(all_f) if all_f else 1
        for hunt in all_hunts:
            if len(hunt.distances) < 2:
                continue
            pts = [(gx + int((f/max_f)*(GW-2))+1,
                    comp_y + CG_H - 2 - int((d/max_d)*(CG_H-4)))
                   for f, d in zip(hunt.frames, hunt.distances)]
            pg.draw.lines(win, hunt.color(), False, pts, 2 if hunt is current_stats else 1)

    leg_y = comp_y + CG_H + 4
    for i, (lbl, col) in enumerate([("kratak < 200fr", (220,60,60)),
                                     ("srednji 200-500", (220,200,60)),
                                     ("dug > 500fr", (60,140,220))]):
        rx = gx + i * (GW // 3)
        pg.draw.line(win, col, (rx, leg_y+5), (rx+14, leg_y+5), 2)
        win.blit(small_font.render(lbl, True, (160, 160, 170)), (rx+16, leg_y))


# =============================================================================
# DEO 5: POMOCNE FUNKCIJE ZA CRTANJE
# =============================================================================

def draw_forest(win, grid, show_ranges, hunter, rabbit, sim_active):
    for x in range(ROWS):
        for y in range(ROWS):
            c = GRASS_GREEN if (x + y) % 2 == 0 else GRASS_DARK
            pg.draw.rect(win, c, (x*CELL, y*CELL, CELL, CELL))
    for x in range(ROWS):
        for y in range(ROWS):
            if grid[x][y] == 1:
                px, py = x*CELL, y*CELL
                pg.draw.rect(win, TREE_DARK,      (px+2, py+2, CELL, CELL))
                pg.draw.rect(win, TREE_GREEN,     (px,   py,   CELL, CELL))
                pg.draw.rect(win, (60, 130, 60),  (px+1, py+1, CELL//3, CELL//3))
    if show_ranges and sim_active:
        surf = pg.Surface((WIDTH, HEIGHT), pg.SRCALPHA)
        hcx = int(hunter.pos[0]*CELL + CELL//2)
        hcy = int(hunter.pos[1]*CELL + CELL//2)
        pg.draw.circle(surf, (255,80,80,40),  (hcx, hcy), hunter.detection_range*CELL)
        pg.draw.circle(surf, (255,80,80,160), (hcx, hcy), hunter.detection_range*CELL, 2)
        rcx = int(rabbit.pos[0]*CELL + CELL//2)
        rcy = int(rabbit.pos[1]*CELL + CELL//2)
        pg.draw.circle(surf, (255,240,80,40),  (rcx, rcy), rabbit.detection_range*CELL)
        pg.draw.circle(surf, (255,240,80,160), (rcx, rcy), rabbit.detection_range*CELL, 2)
        win.blit(surf, (0, 0))


def draw_button(win, rect, label, font, hover, active=False,
                c_normal=BUTTON_COLOR, c_hover=BUTTON_HOVER, c_active=BUTTON_ACTIVE):
    col = c_active if active else (c_hover if hover else c_normal)
    pg.draw.rect(win, col,        rect, border_radius=8)
    pg.draw.rect(win, PANEL_LINE, rect, 1, border_radius=8)
    txt = font.render(label, True, WHITE)
    win.blit(txt, txt.get_rect(center=rect.center))


def reset_game():
    grid = [[0]*ROWS for _ in range(ROWS)]
    placed = 0
    while placed < int(ROWS*ROWS*TREE_DENSITY):
        x, y = random.randint(3, ROWS-4), random.randint(3, ROWS-4)
        if grid[x][y] == 0:
            grid[x][y] = 1
            placed += 1

    def safe_pos():
        while True:
            x, y = random.randint(5, ROWS-6), random.randint(5, ROWS-6)
            if grid[x][y] == 0 and math.hypot(x-ROWS/2, y-ROWS/2) >= 15:
                return x, y

    hx, hy = safe_pos()
    rx, ry = safe_pos()
    for _ in range(100):
        if math.hypot(hx-rx, hy-ry) >= 20:
            break
        rx, ry = safe_pos()
    return grid, Hunter(hx, hy), Rabbit(rx, ry)


# =============================================================================
# DEO 6: GLAVNA IGRA
# =============================================================================

def game_loop():
    pg.init()
    win   = pg.display.set_mode((TOTAL_WIDTH, HEIGHT))
    pg.display.set_caption("Lovac vs Zec - Mamdani FIS v3.0")
    clock = pg.time.Clock()

    font       = pg.font.SysFont("consolas", 13, bold=True)
    title_font = pg.font.SysFont("consolas", 20, bold=True)
    small_font = pg.font.SysFont("consolas", 11)

    grid, hunter, rabbit = reset_game()
    frame = 0; caught_frame = None; show_ranges = False
    prev_click = False; running = True; simulation_active = False
    hunt_history = []; current_stats = HuntStats()

    PANEL_X = WIDTH + 8
    PANEL_W = SIDE_PANEL_WIDTH - 16

    while running:
        clock.tick(FPS)
        mouse = pg.mouse.get_pos()
        click = pg.mouse.get_pressed()[0]
        click_trigger = click and not prev_click
        prev_click = click

        for e in pg.event.get():
            if e.type == pg.QUIT:
                pg.quit(); exit()

        draw_forest(win, grid, show_ranges, hunter, rabbit, simulation_active)
        if simulation_active:
            rabbit.draw(win); hunter.draw(win)

        for i in range(HEIGHT):
            a = i / HEIGHT
            pg.draw.line(win, (int(25+a*10), int(25+a*10), int(30+a*15)), (WIDTH, i), (TOTAL_WIDTH, i))

        t = title_font.render("FUZZY LOV", True, GOLD)
        win.blit(t, (WIDTH + (SIDE_PANEL_WIDTH - t.get_width())//2, 6))
        pg.draw.line(win, PANEL_LINE, (WIDTH+8, 30), (TOTAL_WIDTH-8, 30), 1)

        x0    = WIDTH + 10
        btn_w = SIDE_PANEL_WIDTH - 20

        if not simulation_active:
            sb = pg.Rect(x0, 36, btn_w, 32)
            draw_button(win, sb, "START LOV", font, sb.collidepoint(mouse), c_normal=BTN_GREEN, c_hover=BTN_GREEN_H)
            if sb.collidepoint(mouse) and click_trigger:
                simulation_active = True; frame = 0; current_stats = HuntStats()
        else:
            stxt = "ZEC ULOVLJEN!" if hunter.caught else "AKTIVNO"
            win.blit(font.render(stxt, True, GOLD if hunter.caught else (100,220,100)), (x0, 40))

        if simulation_active:
            rb = pg.Rect(x0, 74, btn_w, 26)
            if rb.collidepoint(mouse) and click_trigger:
                show_ranges = not show_ranges
            draw_button(win, rb, f"Domet: {'ON' if show_ranges else 'OFF'}", small_font, rb.collidepoint(mouse), active=show_ranges)

        rstb = pg.Rect(x0, 106, btn_w, 26)
        draw_button(win, rstb, "RESTART", font, rstb.collidepoint(mouse))
        if rstb.collidepoint(mouse) and click_trigger:
            if current_stats and current_stats.distances:
                hunt_history.append(current_stats)
                if len(hunt_history) > MAX_HUNT_HISTORY: hunt_history.pop(0)
            grid, hunter, rabbit = reset_game()
            frame = 0; caught_frame = None; simulation_active = False
            show_ranges = False; current_stats = HuntStats()

        eb = pg.Rect(x0, HEIGHT-36, btn_w, 30)
        draw_button(win, eb, "IZLAZ", font, eb.collidepoint(mouse), c_normal=BTN_RED, c_hover=BTN_RED_H)
        if eb.collidepoint(mouse) and click_trigger:
            return

        if simulation_active:
            dist = hunter.distance_to(rabbit.pos)
            rows = [
                ("Frejm",      f"{frame}",   WHITE),
                ("Udaljenost", f"{dist:.1f}", LIGHT_BLUE),
                ("Status",     "LOVLJENJE!" if dist<=hunter.detection_range else "Pretraga",
                               (255,100,100) if dist<=hunter.detection_range else (160,160,160)),
                ("Domet L/Z",  f"{HUNTER_DETECTION_RANGE}/{RABBIT_DETECTION_RANGE}", (200,160,160)),
            ]
            bx = pg.Rect(x0-2, 138, btn_w+4, len(rows)*22+8)
            pg.draw.rect(win, (18,20,28), bx, border_radius=5)
            pg.draw.rect(win, PANEL_LINE, bx, 1, border_radius=5)
            for i, (lbl, val, col) in enumerate(rows):
                iy = bx.y + 6 + i*22
                win.blit(small_font.render(lbl, True, (130,130,150)), (bx.x+6, iy))
                vs = small_font.render(val, True, col)
                win.blit(vs, (bx.right-6-vs.get_width(), iy))
            if hunter.caught and caught_frame is None:
                caught_frame = frame
            if caught_frame:
                win.blit(small_font.render(f"Ulovljen: {caught_frame}fr", True, GOLD), (x0, bx.bottom+4))

        if simulation_active:
            fz_y = 240 if not caught_frame else 254
            draw_fuzzy_panel(win, small_font, small_font, hunter, rabbit, frame,
                             hunt_history, current_stats, PANEL_X, fz_y, PANEL_W)

        if simulation_active and not hunter.caught:
            dist_now = hunter.distance_to(rabbit.pos)
            mu_now   = hunter.fuzzy.get_mu_dist(dist_now)
            current_stats.record(frame, dist_now, mu_now)
            hunter.update(rabbit, grid, frame)
            rabbit.update(hunter, grid)
            frame += 1

        if hunter.caught and current_stats and current_stats.distances and caught_frame == frame-1:
            hunt_history.append(current_stats)
            if len(hunt_history) > MAX_HUNT_HISTORY: hunt_history.pop(0)

        pg.display.flip()


# =============================================================================
# DEO 7: GLAVNI MENI
# =============================================================================

def main_menu():
    pg.init()
    screen = pg.display.set_mode((480, 360))
    pg.display.set_caption("Lovac vs Zec - Mamdani FIS v3.0")
    clock = pg.time.Clock()
    font       = pg.font.SysFont("consolas", 15, bold=True)
    title_font = pg.font.SysFont("consolas", 28, bold=True)
    small_font = pg.font.SysFont("consolas", 12)

    running = True
    while running:
        clock.tick(60)
        mouse = pg.mouse.get_pos()
        click = pg.mouse.get_pressed()[0]
        for i in range(360):
            a = i / 360
            pg.draw.line(screen, (int(18+a*12), int(18+a*12), int(22+a*18)), (0, i), (480, i))
        t = title_font.render("LOVAC  vs  ZEC", True, RED)
        screen.blit(t, ((480-t.get_width())//2, 25))
        sub = small_font.render("Mamdani FIS simulacija  v3.0", True, (180, 180, 200))
        screen.blit(sub, ((480-sub.get_width())//2, 68))
        for i, line in enumerate([
            "[L]  Lovac  - domet vida 18  |  lovi zeca",
            "[Z]  Zec    - domet vida 10  |  bezi od lovca",
            "[D]  Drvece - prepreke u sumi",
            "[F]  Mamdani FIS - 5 koraka, fazi izlazni skupovi",
            "[G]  Fazi grafik - 4 skupa + poredjenje",
        ]):
            screen.blit(small_font.render(line, True, (200, 210, 200)), (50, 110+i*24))
        btn   = pg.Rect(140, 270, 200, 46)
        hover = btn.collidepoint(mouse)
        pg.draw.rect(screen, BTN_GREEN_H if hover else BTN_GREEN, btn, border_radius=10)
        pg.draw.rect(screen, (80, 180, 90), btn, 1, border_radius=10)
        screen.blit(font.render("POKRENI", True, WHITE),
                    font.render("POKRENI", True, WHITE).get_rect(center=btn.center))
        if hover and click:
            game_loop()
        for e in pg.event.get():
            if e.type == pg.QUIT:
                running = False
        pg.display.flip()
    pg.quit()


# =============================================================================
# POKRETANJE
# =============================================================================

if __name__ == "__main__":
    main_menu()
