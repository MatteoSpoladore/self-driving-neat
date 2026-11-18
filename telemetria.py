from dataclasses import dataclass
import neat
import pygame

ETICHETTE_INPUT = ["-75°", "-45°", "-20°", "0°", "+20°", "+45°", "+75°", "Vel", "Der"]
ETICHETTE_OUTPUT = ["Sterzo", "Gas/Fr"]


@dataclass
class PuntoStorico:
    generazione: int
    best_fitness: float
    avg_fitness: float
    num_specie: int


class TelemetriaEvoluzione:
    """Raccoglie le metriche per generazione e disegna il grafico live dell'evoluzione."""

    def __init__(self, max_punti: int = 60):
        self.storico: list[PuntoStorico] = []
        self.max_punti = max_punti

    def registra_generazione(
        self,
        generazione: int,
        best_fitness: float,
        avg_fitness: float,
        num_specie: int,
    ) -> None:
        self.storico.append(
            PuntoStorico(
                generazione=generazione,
                best_fitness=best_fitness,
                avg_fitness=avg_fitness,
                num_specie=num_specie,
            )
        )
        if len(self.storico) > self.max_punti:
            self.storico = self.storico[-self.max_punti :]

    def reset(self) -> None:
        self.storico.clear()

    def disegna(
        self,
        surface: pygame.Surface,
        rect: pygame.Rect,
        font_titolo: pygame.font.Font,
        font_piccolo: pygame.font.Font,
    ) -> None:
        pannello = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
        pannello.fill((12, 16, 22, 192))
        surface.blit(pannello, rect.topleft)
        pygame.draw.rect(surface, (70, 82, 100), rect, 1, border_radius=6)

        titolo = font_titolo.render("Evoluzione Fitness [G]", True, (255, 210, 60))
        surface.blit(titolo, (rect.x + 10, rect.y + 7))

        if not self.storico:
            attesa = font_piccolo.render(
                "In attesa della fine Gen 1...", True, (180, 190, 205)
            )
            surface.blit(attesa, (rect.x + 10, rect.y + 42))
            info = font_piccolo.render(
                "Mostra Best (oro) e Media (ciano)", True, (140, 150, 165)
            )
            surface.blit(info, (rect.x + 10, rect.y + 62))
            return

        ultimo = self.storico[-1]
        legenda = font_piccolo.render(
            f"Best: {ultimo.best_fitness:.0f} | Media: {ultimo.avg_fitness:.0f} | Specie: {ultimo.num_specie}",
            True,
            (215, 225, 235),
        )
        surface.blit(legenda, (rect.x + 10, rect.y + 27))

        # Area del grafico
        gx = rect.x + 12
        gy = rect.y + 48
        gw = rect.width - 24
        gh = rect.height - 64

        pygame.draw.rect(surface, (20, 26, 35), (gx, gy, gw, gh))
        for frac in (0.25, 0.5, 0.75):
            ly = int(gy + gh * frac)
            pygame.draw.line(surface, (38, 46, 58), (gx, ly), (gx + gw, ly), 1)
        pygame.draw.rect(surface, (65, 75, 92), (gx, gy, gw, gh), 1)

        max_val = max(100.0, max(p.best_fitness for p in self.storico))
        n = len(self.storico)

        def _punti_linea(estrai) -> list[tuple[int, int]]:
            pts: list[tuple[int, int]] = []
            for i, p in enumerate(self.storico):
                px = gx + (int((i / max(1, n - 1)) * (gw - 4)) + 2 if n > 1 else gw // 2)
                val_norm = max(0.0, min(1.0, estrai(p) / max_val))
                py = gy + gh - 3 - int(val_norm * (gh - 6))
                pts.append((px, py))
            return pts

        pts_avg = _punti_linea(lambda p: p.avg_fitness)
        pts_best = _punti_linea(lambda p: p.best_fitness)

        if len(pts_avg) >= 2:
            pygame.draw.lines(surface, (70, 210, 245), False, pts_avg, 2)
            pygame.draw.lines(surface, (255, 200, 45), False, pts_best, 2)
        else:
            pygame.draw.circle(surface, (70, 210, 245), pts_avg[0], 3)
            pygame.draw.circle(surface, (255, 200, 45), pts_best[0], 4)

        etichetta_max = font_piccolo.render(f"{max_val:.0f}", True, (150, 160, 175))
        surface.blit(etichetta_max, (gx + 4, gy + 2))


def _colore_attivazione(valore: float) -> tuple[int, int, int]:
    """Mappa un valore di attivazione [-1, 1] su una scala cromatica leggibile."""
    v = max(-1.0, min(1.0, valore))
    if v >= 0.0:
        return (int(40 + 40 * (1 - v)), int(100 + 145 * v), int(90 + 130 * v))
    intensita = -v
    return (int(110 + 135 * intensita), int(70 * (1 - intensita)), int(70 * (1 - intensita)))


def disegna_rete_neurale(
    surface: pygame.Surface,
    rect: pygame.Rect,
    cervello: neat.nn.FeedForwardNetwork | None,
    font_titolo: pygame.font.Font,
    font_piccolo: pygame.font.Font,
) -> None:
    """Disegna in tempo reale i nodi e le connessioni della rete neurale del leader."""
    pannello = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
    pannello.fill((12, 16, 22, 192))
    surface.blit(pannello, rect.topleft)
    pygame.draw.rect(surface, (70, 82, 100), rect, 1, border_radius=6)

    titolo = font_titolo.render("Cervello Leader [N]", True, (140, 230, 255))
    surface.blit(titolo, (rect.x + 10, rect.y + 7))

    if cervello is None:
        vuoto = font_piccolo.render("Nessun leader attivo", True, (175, 185, 200))
        surface.blit(vuoto, (rect.x + 10, rect.y + 42))
        return

    input_ids = list(cervello.input_nodes)
    output_ids = list(cervello.output_nodes)
    output_set = set(output_ids)

    # Calcola la profondita topologica di ciascun nodo
    livello: dict[int, int] = {nid: 0 for nid in input_ids}
    connessioni: list[tuple[int, int, float]] = []

    for node_id, _, _, _, _, links in cervello.node_evals:
        max_src = 0
        for src_id, peso in links:
            connessioni.append((src_id, node_id, peso))
            max_src = max(max_src, livello.get(src_id, 0) + 1)
        livello[node_id] = max_src

    hidden_ids = [
        node_id
        for node_id, _, _, _, _, _ in cervello.node_evals
        if node_id not in output_set
    ]
    max_hidden_lvl = max([livello.get(nid, 1) for nid in hidden_ids], default=0)
    col_output = max(1, max_hidden_lvl + 1)
    for out_id in output_ids:
        livello[out_id] = col_output

    # Raggruppa i nodi per colonna
    colonne: dict[int, list[int]] = {}
    colonne[0] = input_ids
    for hid in hidden_ids:
        colonne.setdefault(livello.get(hid, 1), []).append(hid)
    colonne[col_output] = output_ids

    x_min = rect.x + 42
    x_max = rect.right - 52
    y_min = rect.y + 30
    y_max = rect.bottom - 8

    posizioni: dict[int, tuple[int, int]] = {}
    num_col = max(1, col_output)
    for col_idx, nodi_col in colonne.items():
        px = int(x_min + (col_idx / num_col) * (x_max - x_min))
        k = len(nodi_col)
        for idx, nid in enumerate(nodi_col):
            py = int(y_min + ((idx + 0.5) / max(1, k)) * (y_max - y_min))
            posizioni[nid] = (px, py)

    # Disegna connessioni (verde=eccitatoria, rosso=inibitoria)
    valori = cervello.values
    for src_id, dst_id, peso in connessioni:
        if src_id not in posizioni or dst_id not in posizioni:
            continue
        attivita = abs(valori.get(src_id, 0.0) * peso)
        spessore = 1 if abs(peso) < 1.0 else (2 if abs(peso) < 2.5 else 3)
        intensita = min(255, int(95 + min(1.0, attivita * 0.6) * 160))
        if peso >= 0:
            colore = (45, intensita, 95)
        else:
            colore = (intensita, 55, 65)
        pygame.draw.line(surface, colore, posizioni[src_id], posizioni[dst_id], spessore)

    # Disegna i nodi e le etichette
    for idx, nid in enumerate(input_ids):
        pos = posizioni[nid]
        val = valori.get(nid, 0.0)
        pygame.draw.circle(surface, _colore_attivazione(val), pos, 5)
        pygame.draw.circle(surface, (220, 230, 240), pos, 5, 1)
        label = ETICHETTE_INPUT[idx] if idx < len(ETICHETTE_INPUT) else f"I{idx}"
        txt = font_piccolo.render(label, True, (195, 205, 215))
        surface.blit(txt, (rect.x + 8, pos[1] - 7))

    for hid in hidden_ids:
        pos = posizioni[hid]
        val = valori.get(hid, 0.0)
        pygame.draw.circle(surface, _colore_attivazione(val), pos, 6)
        pygame.draw.circle(surface, (255, 220, 120), pos, 6, 1)

    for idx, oid in enumerate(output_ids):
        pos = posizioni[oid]
        val = valori.get(oid, 0.0)
        pygame.draw.circle(surface, _colore_attivazione(val), pos, 8)
        pygame.draw.circle(surface, (255, 255, 255), pos, 8, 1)
        label = ETICHETTE_OUTPUT[idx] if idx < len(ETICHETTE_OUTPUT) else f"O{idx}"
        txt = font_piccolo.render(f"{label}", True, (230, 235, 245))
        surface.blit(txt, (pos[0] + 12, pos[1] - 8))
