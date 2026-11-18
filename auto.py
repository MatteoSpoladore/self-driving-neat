from collections import deque
import math
import pygame
from circuiti import Circuito, Gate

ANGOLI_SENSORI = (-75, -45, -20, 0, 20, 45, 75)
MAX_RADAR = 300.0
MIN_VELOCITA = 2.5
MAX_VELOCITA = 12.0
MAX_STERZO = 6.2
TIMER_INIZIALE = 200

# Dimensioni fisiche dell'auto (mezza lunghezza e mezza larghezza)
AUTO_MEZZA_LUNG = 11.0
AUTO_MEZZA_LARG = 5.5


def _differenza_angolo(a: float, b: float) -> float:
    """Restituisce l'angolo con segno (a - b) normalizzato in (-180, 180]."""
    return (a - b + 180.0) % 360.0 - 180.0


def _ccw(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> bool:
    return (cy - ay) * (bx - ax) > (by - ay) * (cx - ax)


def _segmenti_intersecano(
    p1: tuple[float, float],
    p2: tuple[float, float],
    q1: tuple[float, float],
    q2: tuple[float, float],
) -> bool:
    """Restituisce True se il segmento p1-p2 interseca il segmento q1-q2."""
    return (
        _ccw(p1[0], p1[1], q1[0], q1[1], q2[0], q2[1])
        != _ccw(p2[0], p2[1], q1[0], q1[1], q2[0], q2[1])
    ) and (
        _ccw(p1[0], p1[1], p2[0], p2[1], q1[0], q1[1])
        != _ccw(p1[0], p1[1], p2[0], p2[1], q2[0], q2[1])
    )


def _distanza_punto_segmento(
    px: float, py: float, a: tuple[float, float], b: tuple[float, float]
) -> float:
    """Distanza euclidea minima dal punto (px, py) al segmento a-b."""
    vx = b[0] - a[0]
    vy = b[1] - a[1]
    len_sq = vx * vx + vy * vy
    if len_sq < 1e-9:
        return math.hypot(px - a[0], py - a[1])
    t = ((px - a[0]) * vx + (py - a[1]) * vy) / len_sq
    t = max(0.0, min(1.0, t))
    proj_x = a[0] + t * vx
    proj_y = a[1] + t * vy
    return math.hypot(px - proj_x, py - proj_y)


class Auto:
    """Agente auto con 7 sensori radar, fisica di aderenza/deriva e frenata."""

    def __init__(self, circuito: Circuito):
        self.x = circuito.spawn_x
        self.y = circuito.spawn_y
        self.angolo = circuito.spawn_angolo
        self.angolo_moto = circuito.spawn_angolo
        self.angolo_deriva = 0.0
        self.stato_aderenza = "Grip"

        self.velocita = 4.0
        self.viva = True
        self.radars: list[float] = [MAX_RADAR] * len(ANGOLI_SENSORI)
        self.scie: deque[tuple[tuple[float, float], tuple[float, float]]] = deque(maxlen=16)

        # Tracciamento progressi sul circuito
        self.target_cp = 0
        self.giri = 0
        self.frame_giro_corrente = 0
        self.ultimo_giro_sec: float | None = None
        self.miglior_giro_sec: float | None = None
        self.timer_vita = TIMER_INIZIALE
        self.max_progresso = 0.0
        self.ultimo_sterzo = 0.0
        self.ultima_accelerazione = 0.0

        self.calcola_radar(circuito)

    def _punti_carrozzeria(self) -> list[tuple[float, float]]:
        """Restituisce i 4 angoli dell'auto ruotati nel mondo."""
        rad = math.radians(self.angolo)
        cos_a = math.cos(rad)
        sin_a = -math.sin(rad)
        nx, ny = -sin_a, cos_a

        fx, fy = cos_a * AUTO_MEZZA_LUNG, sin_a * AUTO_MEZZA_LUNG
        sx, sy = nx * AUTO_MEZZA_LARG, ny * AUTO_MEZZA_LARG

        return [
            (self.x + fx + sx, self.y + fy + sy),
            (self.x + fx - sx, self.y + fy - sy),
            (self.x - fx - sx, self.y - fy - sy),
            (self.x - fx + sx, self.y - fy + sy),
        ]

    def calcola_radar(self, circuito: Circuito) -> None:
        """Calcola la distanza dai bordi pista per i 7 sensori con passo veloce."""
        self.radars.clear()
        larghezza = circuito.larghezza
        altezza = circuito.altezza
        maschera = circuito.maschera_flat

        for angolo_offset in ANGOLI_SENSORI:
            rad = math.radians(self.angolo + angolo_offset)
            dx = math.cos(rad)
            dy = -math.sin(rad)

            lunghezza = 0.0
            passo = 3.0
            colpito = False

            while lunghezza < MAX_RADAR:
                lunghezza += passo
                rx = int(self.x + dx * lunghezza)
                ry = int(self.y + dy * lunghezza)
                if rx < 0 or rx >= larghezza or ry < 0 or ry >= altezza:
                    colpito = True
                    break
                if maschera[ry * larghezza + rx] == 0:
                    colpito = True
                    break

            if colpito:
                lunghezza -= passo
                for _ in range(3):
                    if lunghezza + 1.0 > MAX_RADAR:
                        break
                    lunghezza += 1.0
                    rx = int(self.x + dx * lunghezza)
                    ry = int(self.y + dy * lunghezza)
                    if (
                        rx < 0
                        or rx >= larghezza
                        or ry < 0
                        or ry >= altezza
                        or maschera[ry * larghezza + rx] == 0
                    ):
                        break

            self.radars.append(min(MAX_RADAR, max(0.0, lunghezza)))

    def input_rete(self) -> list[float]:
        """Restituisce i 9 input normalizzati per la rete neurale."""
        sensori = [d / MAX_RADAR for d in self.radars]
        vel_norm = (self.velocita - MIN_VELOCITA) / (MAX_VELOCITA - MIN_VELOCITA)
        sensori.append(max(0.0, min(1.0, vel_norm)))
        sensori.append(max(-1.0, min(1.0, self.angolo_deriva / 45.0)))
        return sensori

    def applica_controllo(self, decisione: list[float]) -> None:
        """Applica sterzo, accelerazione e fisica di aderenza/sottosterzo/sovrasterzo."""
        sterzo = max(-1.0, min(1.0, float(decisione[0])))
        accelerazione = max(-1.0, min(1.0, float(decisione[1])))

        self.ultimo_sterzo = sterzo
        self.ultima_accelerazione = accelerazione

        fattore_vel = (self.velocita - MIN_VELOCITA) / (MAX_VELOCITA - MIN_VELOCITA)
        carico_laterale = fattore_vel * abs(sterzo)

        if carico_laterale > 0.48 and accelerazione <= 0.25:
            eccesso = (carico_laterale - 0.48) / 0.52
            efficacia_sterzo = 1.0 - 0.35 * eccesso
            tasso_allineamento = max(0.32, 0.72 - 0.40 * eccesso)
            self.stato_aderenza = "Sottosterzo"
        elif carico_laterale > 0.35 and accelerazione > 0.35:
            eccesso = (carico_laterale - 0.35) / 0.65
            efficacia_sterzo = 1.0 + 0.28 * eccesso
            tasso_allineamento = max(0.28, 0.68 - 0.40 * eccesso)
            self.stato_aderenza = "Sovrasterzo"
        else:
            efficacia_sterzo = 1.0
            tasso_allineamento = 0.85
            self.stato_aderenza = "Grip"

        self.angolo = (self.angolo + sterzo * MAX_STERZO * efficacia_sterzo) % 360.0

        diff = _differenza_angolo(self.angolo, self.angolo_moto)
        self.angolo_moto = (self.angolo_moto + diff * tasso_allineamento) % 360.0
        self.angolo_deriva = _differenza_angolo(self.angolo, self.angolo_moto)

        attrito_deriva = min(0.22, abs(self.angolo_deriva) * 0.004)
        self.velocita += accelerazione * 0.45 - attrito_deriva
        if self.velocita > MAX_VELOCITA:
            self.velocita = MAX_VELOCITA
        elif self.velocita < MIN_VELOCITA:
            self.velocita = MIN_VELOCITA

    def aggiorna(self, circuito: Circuito) -> float:
        """Aggiorna fisica, collisioni e restituisce la ricompensa fitness del frame."""
        if not self.viva:
            return 0.0

        prev_x, prev_y = self.x, self.y
        rad_moto = math.radians(self.angolo_moto)
        self.x += math.cos(rad_moto) * self.velocita
        self.y -= math.sin(rad_moto) * self.velocita

        punti_corpo = self._punti_carrozzeria()
        if abs(self.angolo_deriva) > 6.0:
            self.scie.append((punti_corpo[2], punti_corpo[3]))

        if not circuito.punto_su_pista(self.x, self.y):
            self.viva = False
            return 0.0
        for px, py in punti_corpo:
            if not circuito.punto_su_pista(px, py):
                self.viva = False
                return 0.0

        self.frame_giro_corrente += 1
        self.timer_vita -= 1
        if self.timer_vita <= 0:
            self.viva = False
            return 0.0

        gates = circuito.gates
        n_gates = len(gates)
        gate_corrente: Gate = gates[self.target_cp]

        if self.giri == 0 and self.target_cp == 0:
            prev_centro = (circuito.spawn_x, circuito.spawn_y)
        else:
            prev_centro = gates[(self.target_cp - 1) % n_gates].centro

        vx = gate_corrente.centro[0] - prev_centro[0]
        vy = gate_corrente.centro[1] - prev_centro[1]
        len_sq = vx * vx + vy * vy
        if len_sq > 1e-6:
            t = ((self.x - prev_centro[0]) * vx + (self.y - prev_centro[1]) * vy) / len_sq
            t = max(0.0, min(0.99, t))
        else:
            t = 0.0

        progresso = self.giri * n_gates + self.target_cp + t
        ricompensa = 0.0
        if progresso > self.max_progresso:
            ricompensa += (progresso - self.max_progresso) * 100.0
            self.max_progresso = progresso

        attraversato = _segmenti_intersecano(
            (prev_x, prev_y), (self.x, self.y), gate_corrente.a, gate_corrente.b
        )
        vicino = (
            _distanza_punto_segmento(self.x, self.y, gate_corrente.a, gate_corrente.b)
            < 11.0
        )

        if attraversato or vicino:
            self.target_cp += 1
            self.timer_vita = TIMER_INIZIALE
            ricompensa += (self.velocita / MAX_VELOCITA) * 15.0

            if self.target_cp >= n_gates:
                self.target_cp = 0
                self.giri += 1
                tempo_giro_sec = self.frame_giro_corrente / 60.0
                self.ultimo_giro_sec = tempo_giro_sec
                if (
                    self.miglior_giro_sec is None
                    or tempo_giro_sec < self.miglior_giro_sec
                ):
                    self.miglior_giro_sec = tempo_giro_sec
                self.frame_giro_corrente = 0
                ricompensa += 500.0

            progresso_gate = float(self.giri * n_gates + self.target_cp)
            if progresso_gate > self.max_progresso:
                ricompensa += (progresso_gate - self.max_progresso) * 100.0
                self.max_progresso = progresso_gate

        self.calcola_radar(circuito)
        return ricompensa

    def disegna(
        self,
        surface: pygame.Surface,
        is_leader: bool = False,
        mostra_radar: bool = False,
    ) -> None:
        """Disegna scie di derapata, raggi radar e l'auto orientata."""
        if not self.viva:
            return

        if len(self.scie) >= 2:
            for i in range(1, len(self.scie)):
                p_prev_l, p_prev_r = self.scie[i - 1]
                p_cur_l, p_cur_r = self.scie[i]
                pygame.draw.line(surface, (28, 30, 34), p_prev_l, p_cur_l, 2)
                pygame.draw.line(surface, (28, 30, 34), p_prev_r, p_cur_r, 2)

        if mostra_radar:
            for i, distanza in enumerate(self.radars):
                rad = math.radians(self.angolo + ANGOLI_SENSORI[i])
                fine_x = self.x + math.cos(rad) * distanza
                fine_y = self.y - math.sin(rad) * distanza
                colore_raggio = (255, 230, 80) if is_leader else (200, 200, 90)
                pygame.draw.line(
                    surface, colore_raggio, (self.x, self.y), (fine_x, fine_y), 1
                )
                pygame.draw.circle(surface, (255, 90, 90), (int(fine_x), int(fine_y)), 2)

        angoli_corpo = self._punti_carrozzeria()
        if is_leader:
            colore_carrozzeria = (255, 195, 35)
            colore_bordo = (255, 255, 255)
        else:
            colore_carrozzeria = (35, 165, 255)
            colore_bordo = (15, 45, 85)

        if is_leader:
            colore_anello = (
                (255, 100, 80)
                if self.stato_aderenza != "Grip"
                else (255, 215, 70)
            )
            pygame.draw.circle(surface, colore_anello, (int(self.x), int(self.y)), 15, 1)

        pygame.draw.polygon(surface, colore_carrozzeria, angoli_corpo)
        pygame.draw.polygon(surface, colore_bordo, angoli_corpo, 1)

        rad = math.radians(self.angolo)
        muso_x = self.x + math.cos(rad) * (AUTO_MEZZA_LUNG * 0.55)
        muso_y = self.y - math.sin(rad) * (AUTO_MEZZA_LUNG * 0.55)
        pygame.draw.circle(surface, (20, 25, 35), (int(muso_x), int(muso_y)), 3)
