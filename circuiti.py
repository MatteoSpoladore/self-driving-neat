from dataclasses import dataclass
import math
import os
import numpy as np
import pygame

LARGHEZZA = 1440
ALTEZZA = 810
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

COLORE_ERBA_ORIGINALE = (34, 177, 76)


@dataclass(frozen=True)
class Gate:
    """Traguardo (segmento perpendicolare alla pista) con centro e direzione."""

    a: tuple[float, float]
    b: tuple[float, float]
    centro: tuple[float, float]


@dataclass
class Circuito:
    """Rappresenta un circuito completo con grafica, maschera di collisione e traguardi."""

    id_nome: str
    nome: str
    descrizione: str
    immagine: pygame.Surface
    maschera_flat: bytes
    larghezza: int
    altezza: int
    spawn_x: float
    spawn_y: float
    spawn_angolo: float
    gates: list[Gate]
    centerline: list[tuple[float, float]]
    mezza_larghezza: int
    percorso_immagine: str | None = None

    def punto_su_pista(self, x: float, y: float) -> bool:
        """Restituisce True se le coordinate (x, y) sono dentro l'area guidabile."""
        ix = int(x)
        iy = int(y)
        if ix < 0 or ix >= self.larghezza or iy < 0 or iy >= self.altezza:
            return False
        return self.maschera_flat[iy * self.larghezza + ix] == 1


@dataclass(frozen=True)
class DefinizioneCircuito:
    id_nome: str
    nome: str
    descrizione: str
    mezza_larghezza: int
    punti_controllo: list[tuple[float, float]]
    num_gates: int = 44


DEFINIZIONI_CIRCUITI: list[DefinizioneCircuito] = [
    DefinizioneCircuito(
        id_nome="circuito_rapido",
        nome="1 - Circuito Rapido",
        descrizione="Veloce e scorrevole con chicane e curvoni ampi",
        mezza_larghezza=46,
        num_gates=42,
        punti_controllo=[
            (450, 685),
            (760, 690),
            (1080, 675),
            (1265, 585),
            (1285, 415),
            (1185, 265),
            (1020, 175),
            (805, 138),
            (590, 182),
            (480, 290),
            (345, 295),
            (230, 185),
            (125, 270),
            (138, 445),
            (245, 610),
        ],
    ),
    DefinizioneCircuito(
        id_nome="circuito_tecnico",
        nome="2 - Circuito Tecnico",
        descrizione="Serpentina tecnica a S, doppio tornante e cambi di ritmo",
        mezza_larghezza=42,
        num_gates=48,
        punti_controllo=[
            (400, 690),
            (750, 695),
            (1095, 670),
            (1275, 555),
            (1265, 370),
            (1095, 295),
            (950, 370),
            (815, 255),
            (680, 132),
            (480, 145),
            (340, 252),
            (220, 185),
            (120, 285),
            (145, 445),
            (295, 510),
            (205, 632),
        ],
    ),
    DefinizioneCircuito(
        id_nome="circuito_misto",
        nome="3 - Circuito Misto",
        descrizione="Misto ad alta velocita con settore interno tecnico",
        mezza_larghezza=44,
        num_gates=46,
        punti_controllo=[
            (475, 690),
            (875, 690),
            (1195, 645),
            (1290, 495),
            (1195, 332),
            (1045, 325),
            (960, 188),
            (775, 128),
            (588, 170),
            (538, 345),
            (400, 400),
            (288, 262),
            (145, 232),
            (120, 412),
            (208, 595),
        ],
    ),
    DefinizioneCircuito(
        id_nome="monaco",
        nome="4 - GP di Monaco",
        descrizione="Riproduzione fedele del circuito cittadino di Monte Carlo (19 curve)",
        mezza_larghezza=25,
        num_gates=64,
        punti_controllo=[
            (205, 555),  # Rettilineo di partenza (Boulevard Albert 1er)
            (238, 435),
            (270, 325),
            (292, 245),  # Sainte-Devote (Curva 1)
            (375, 222),
            (515, 175),  # Salita Beau Rivage
            (655, 128),
            (755, 92),   # Massenet (ampia a sinistra)
            (865, 96),   # Casino Square (piega a destra)
            (960, 134),
            (1015, 196), # Discesa verso Mirabeau Haute
            (945, 248),  # Mirabeau Haute
            (852, 295),  # Ingresso Fairmont / Loews Hairpin
            (878, 358),  # Apice Tornante Fairmont (180 deg)
            (985, 332),  # Uscita verso Mirabeau Bas
            (1085, 298), # Mirabeau Bas
            (1165, 350), # Portier
            (1140, 448), # Ingresso Tunnel
            (1010, 502), # Tunnel (curvone lungo sul mare)
            (845, 508),  # Uscita Tunnel
            (745, 492),  # Nouvelle Chicane (Sinistra-Destra-Sinistra)
            (695, 552),
            (640, 492),
            (578, 510),  # Quai des Etats-Unis
            (480, 528),  # Tabac (sinistra secca)
            (448, 590),
            (455, 646),  # Piscine 1 (Louis Chiron: S veloce)
            (504, 680),
            (472, 734),  # Piscine 2 (chicane stretta)
            (402, 708),
            (342, 748),  # La Rascasse (tornante stretto a destra)
            (262, 742),
            (254, 686),
            (190, 660),  # Anthony Noghes (ultima curva sul rettilineo)
            (188, 608),
        ],
    ),
]


def _catmull_rom_chiusa(
    punti: list[tuple[float, float]], campioni_per_segmento: int = 60
) -> list[tuple[float, float]]:
    """Interpola una spline Catmull-Rom chiusa attraverso tutti i punti di controllo."""
    n = len(punti)
    risultato: list[tuple[float, float]] = []

    for i in range(n):
        p0 = punti[(i - 1) % n]
        p1 = punti[i]
        p2 = punti[(i + 1) % n]
        p3 = punti[(i + 2) % n]

        for j in range(campioni_per_segmento):
            t = j / campioni_per_segmento
            t2 = t * t
            t3 = t2 * t

            x = 0.5 * (
                (2.0 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2.0 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3
            )
            risultato.append((x, y))

    return risultato


def _ricampiona_uniforme(
    punti: list[tuple[float, float]], passo: float = 2.5
) -> list[tuple[float, float]]:
    """Ricampiona una polilinea chiusa con distanza uniforme lungo l'arco."""
    n = len(punti)
    dist_cum = [0.0]
    for i in range(1, n + 1):
        ax, ay = punti[i - 1]
        bx, by = punti[i % n]
        dist_cum.append(dist_cum[-1] + math.hypot(bx - ax, by - ay))

    lunghezza_totale = dist_cum[-1]
    num_punti = max(120, int(lunghezza_totale / passo))
    uniformi: list[tuple[float, float]] = []

    idx = 0
    for k in range(num_punti):
        target = (k / num_punti) * lunghezza_totale
        while idx < n - 1 and dist_cum[idx + 1] < target:
            idx += 1
        d0 = dist_cum[idx]
        d1 = dist_cum[idx + 1]
        frac = (target - d0) / max(1e-6, d1 - d0)
        ax, ay = punti[idx]
        bx, by = punti[(idx + 1) % n]
        uniformi.append((ax + (bx - ax) * frac, ay + (by - ay) * frac))

    return uniformi


def _disegna_sfondo_erba(surface: pygame.Surface) -> None:
    """Disegna uno sfondo erboso realistico con strisce diagonali da prato da corsa."""
    surface.fill((34, 142, 60))
    striscia = pygame.Surface((LARGHEZZA, ALTEZZA), pygame.SRCALPHA)
    colore_chiaro = (40, 154, 68, 255)
    larghezza_banda = 56
    for offset in range(-ALTEZZA, LARGHEZZA + ALTEZZA, larghezza_banda * 2):
        punti = [
            (offset, 0),
            (offset + larghezza_banda, 0),
            (offset + larghezza_banda - ALTEZZA * 0.5, ALTEZZA),
            (offset - ALTEZZA * 0.5, ALTEZZA),
        ]
        pygame.draw.polygon(striscia, colore_chiaro, punti)
    surface.blit(striscia, (0, 0))


def _disegna_linea_partenza(
    surface: pygame.Surface,
    centro: tuple[float, float],
    tangente: tuple[float, float],
    mezza_larghezza: int,
) -> None:
    """Disegna una bandiera a scacchi bianco/nera sulla linea di partenza."""
    tx, ty = tangente
    nx, ny = -ty, tx
    righe = 2
    colonne = 10
    profondita = 9.0
    larg_cella = (2.0 * mezza_larghezza) / colonne

    for r in range(righe):
        offset_t = (r - 0.5) * profondita
        for c in range(colonne):
            offset_n0 = -mezza_larghezza + c * larg_cella
            offset_n1 = offset_n0 + larg_cella
            colore = (245, 245, 245) if (r + c) % 2 == 0 else (25, 25, 28)

            def _pt(ot: float, on: float) -> tuple[float, float]:
                return (
                    centro[0] + tx * ot + nx * on,
                    centro[1] + ty * ot + ny * on,
                )

            quad = [
                _pt(offset_t - profondita * 0.5, offset_n0),
                _pt(offset_t + profondita * 0.5, offset_n0),
                _pt(offset_t + profondita * 0.5, offset_n1),
                _pt(offset_t - profondita * 0.5, offset_n1),
            ]
            pygame.draw.polygon(surface, colore, quad)


def _costruisci_circuito(
    defn: DefinizioneCircuito,
    salva_png: bool = True,
    cartella_output: str | None = None,
) -> Circuito:
    """Genera grafica, maschera veloce di collisione e gate per una definizione."""
    if cartella_output is None:
        cartella_output = os.path.join(BASE_DIR, "piste")

    grezzi = _catmull_rom_chiusa(defn.punti_controllo, campioni_per_segmento=60)
    centerline = _ricampiona_uniforme(grezzi, passo=2.5)
    n = len(centerline)
    w = defn.mezza_larghezza

    surface = pygame.Surface((LARGHEZZA, ALTEZZA))
    _disegna_sfondo_erba(surface)

    # 1. Bordo esterno / barriera scura
    for px, py in centerline:
        pygame.draw.circle(surface, (24, 28, 32), (int(px), int(py)), w + 10)

    # 2. Cordoli bianchi e rossi alternati sui bordi
    lunghezza_blocco = 8
    for i, (px, py) in enumerate(centerline):
        colore_cordolo = (218, 44, 44) if (i // lunghezza_blocco) % 2 == 0 else (242, 242, 242)
        pygame.draw.circle(surface, colore_cordolo, (int(px), int(py)), w + 6)

    # 3. Asfalto principale
    for px, py in centerline:
        pygame.draw.circle(surface, (52, 56, 63), (int(px), int(py)), w)

    # 4. Sottile linea centrale tratteggiata per leggibilita visiva
    for i in range(n):
        if (i // 7) % 2 == 0:
            p1 = centerline[i]
            p2 = centerline[(i + 1) % n]
            pygame.draw.line(surface, (115, 122, 132), p1, p2, 2)

    # Tangente iniziale e linea di partenza
    dx0 = centerline[4][0] - centerline[0][0]
    dy0 = centerline[4][1] - centerline[0][1]
    norm0 = max(1e-6, math.hypot(dx0, dy0))
    tx0, ty0 = dx0 / norm0, dy0 / norm0
    _disegna_linea_partenza(surface, centerline[0], (tx0, ty0), w - 1)

    percorso_png = os.path.join(cartella_output, f"{defn.id_nome}.png")
    if salva_png:
        os.makedirs(cartella_output, exist_ok=True)
        pygame.image.save(surface, percorso_png)

    # Maschera di collisione (include asfalto + parte interna del cordolo)
    mask_surf = pygame.Surface((LARGHEZZA, ALTEZZA))
    mask_surf.fill((0, 0, 0))
    for px, py in centerline:
        pygame.draw.circle(mask_surf, (255, 255, 255), (int(px), int(py)), w + 2)

    arr_xy = pygame.surfarray.array2d(mask_surf)
    maschera_flat = (arr_xy.T > 0).astype(np.uint8).tobytes()

    # Genera i gate ordinati lungo il tracciato
    gates: list[Gate] = []
    larghezza_gate = w + 10
    for g in range(1, defn.num_gates + 1):
        idx = int((g / defn.num_gates) * n) % n
        prev_p = centerline[(idx - 2) % n]
        next_p = centerline[(idx + 2) % n]
        tx = next_p[0] - prev_p[0]
        ty = next_p[1] - prev_p[1]
        norm = max(1e-6, math.hypot(tx, ty))
        nx, ny = -ty / norm, tx / norm
        cx, cy = centerline[idx]
        gates.append(
            Gate(
                a=(cx + nx * larghezza_gate, cy + ny * larghezza_gate),
                b=(cx - nx * larghezza_gate, cy - ny * larghezza_gate),
                centro=(cx, cy),
            )
        )

    spawn_angolo = math.degrees(math.atan2(-ty0, tx0))

    return Circuito(
        id_nome=defn.id_nome,
        nome=defn.nome,
        descrizione=defn.descrizione,
        immagine=surface,
        maschera_flat=maschera_flat,
        larghezza=LARGHEZZA,
        altezza=ALTEZZA,
        spawn_x=centerline[0][0],
        spawn_y=centerline[0][1],
        spawn_angolo=spawn_angolo,
        gates=gates,
        centerline=centerline,
        mezza_larghezza=w,
        percorso_immagine=percorso_png,
    )


def carica_circuito_predefinito(indice: int = 0) -> Circuito:
    """Costruisce e restituisce uno dei circuiti predefiniti."""
    idx = indice % len(DEFINIZIONI_CIRCUITI)
    return _costruisci_circuito(DEFINIZIONI_CIRCUITI[idx], salva_png=True)


def carica_tutti_i_circuiti() -> list[Circuito]:
    """Genera e restituisce tutti i circuiti predefiniti."""
    return [_costruisci_circuito(d, salva_png=True) for d in DEFINIZIONI_CIRCUITI]


def carica_circuito_da_png_originale(percorso: str) -> Circuito:
    """Carica una pista storica PNG adattandola alla finestra corrente."""
    surf_raw = pygame.image.load(percorso)
    orig_w, orig_h = surf_raw.get_size()
    if (orig_w, orig_h) != (LARGHEZZA, ALTEZZA):
        surf = pygame.transform.scale(surf_raw, (LARGHEZZA, ALTEZZA))
    else:
        surf = surf_raw

    if pygame.display.get_surface() is not None:
        surf = surf.convert()

    rgb = pygame.surfarray.array3d(surf)
    is_grass = (
        (rgb[:, :, 0] == COLORE_ERBA_ORIGINALE[0])
        & (rgb[:, :, 1] == COLORE_ERBA_ORIGINALE[1])
        & (rgb[:, :, 2] == COLORE_ERBA_ORIGINALE[2])
    )
    maschera_flat = (~is_grass.T).astype(np.uint8).tobytes()

    sx = LARGHEZZA / orig_w
    sy = ALTEZZA / orig_h
    gates = [
        Gate(a=(388 * sx, 35 * sy), b=(448 * sx, 95 * sy), centro=(418 * sx, 65 * sy)),
        Gate(a=(447 * sx, 440 * sy), b=(507 * sx, 500 * sy), centro=(477 * sx, 470 * sy)),
        Gate(a=(820 * sx, 500 * sy), b=(880 * sx, 560 * sy), centro=(850 * sx, 530 * sy)),
    ]

    return Circuito(
        id_nome="originale",
        nome="5 - Pista Originale",
        descrizione="Tracciato originale preservato per storico",
        immagine=surf,
        maschera_flat=maschera_flat,
        larghezza=LARGHEZZA,
        altezza=ALTEZZA,
        spawn_x=866.0 * sx,
        spawn_y=300.0 * sy,
        spawn_angolo=90.0,
        gates=gates,
        centerline=[],
        mezza_larghezza=int(28 * sx),
        percorso_immagine=percorso,
    )


if __name__ == "__main__":
    pygame.init()
    circuiti = carica_tutti_i_circuiti()
    for c in circuiti:
        print(
            f"Generato {c.nome} ({c.larghezza}x{c.altezza}): {c.percorso_immagine}, "
            f"spawn=({c.spawn_x:.1f}, {c.spawn_y:.1f}) angolo={c.spawn_angolo:.1f}, "
            f"gates={len(c.gates)}"
        )
    pygame.quit()
