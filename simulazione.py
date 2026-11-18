import argparse
import os
import sys
import neat
import pygame

from auto import Auto, MAX_VELOCITA
from circuiti import (
    ALTEZZA,
    LARGHEZZA,
    Circuito,
    carica_circuito_da_png_originale,
    carica_tutti_i_circuiti,
)
from telemetria import TelemetriaEvoluzione, disegna_rete_neurale

# Cambia questo numero (1=Rapido, 2=Tecnico, 3=Misto, 4=GP di Monaco, 5=Originale)
# per scegliere con quale pista avviare subito la simulazione.
PISTA_INIZIALE = 1
MAX_FRAME_GENERAZIONE = 2600
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TASTI_PISTA = {
    pygame.K_1: 0,
    pygame.K_KP1: 0,
    pygame.K_2: 1,
    pygame.K_KP2: 1,
    pygame.K_3: 2,
    pygame.K_KP3: 2,
    pygame.K_4: 3,
    pygame.K_KP4: 3,
    pygame.K_5: 4,
    pygame.K_KP5: 4,
}


class Simulatore:
    """Gestisce il ciclo di addestramento NEAT, la grafica Pygame e i controlli."""

    def __init__(
        self,
        indice_pista: int = 0,
        percorso_pista_custom: str | None = None,
        headless: bool = False,
        turbo: bool = False,
    ):
        self.headless = headless
        self.turbo = turbo
        self.modo_radar = 1  # 0=Off, 1=Solo leader, 2=Tutte
        self.mostra_gates = False
        self.mostra_rete = True
        self.mostra_grafico = True

        self.generazione = 0
        self.record_fitness = 0.0
        self.record_giri = 0
        self.best_lap_sec: float | None = None
        self.popolazione: neat.Population | None = None
        self.telemetria = TelemetriaEvoluzione()

        if headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

        pygame.init()
        if headless:
            self.schermo = pygame.Surface((LARGHEZZA, ALTEZZA))
        else:
            self.schermo = pygame.display.set_mode((LARGHEZZA, ALTEZZA))
            pygame.display.set_caption("Addestramento NEAT Auto-Guidata")

        self.clock = pygame.time.Clock()
        self.font_titolo = pygame.font.SysFont("Arial", 19, bold=True)
        self.font_subtitolo = pygame.font.SysFont("Arial", 15, bold=True)
        self.font_hud = pygame.font.SysFont("Arial", 15)
        self.font_piccolo = pygame.font.SysFont("Arial", 13)

        self.circuiti: list[Circuito] = carica_tutti_i_circuiti()
        percorso_storico = os.path.join(BASE_DIR, "piste_originali", "pista.png")
        if os.path.exists(percorso_storico):
            self.circuiti.append(carica_circuito_da_png_originale(percorso_storico))

        if not headless:
            for c in self.circuiti:
                c.immagine = c.immagine.convert()

        if percorso_pista_custom:
            percorso_risolto = (
                percorso_pista_custom
                if os.path.isabs(percorso_pista_custom)
                else os.path.join(BASE_DIR, percorso_pista_custom)
            )
            circ_custom = carica_circuito_da_png_originale(percorso_risolto)
            if not headless:
                circ_custom.immagine = circ_custom.immagine.convert()
            self.circuiti.append(circ_custom)
            self.indice_circuito = len(self.circuiti) - 1
        else:
            self.indice_circuito = max(0, min(indice_pista, len(self.circuiti) - 1))

        self.bottoni_circuiti: list[tuple[pygame.Rect, int]] = self._crea_bottoni_circuiti()

    def _crea_bottoni_circuiti(self) -> list[tuple[pygame.Rect, int]]:
        """Crea i rettangoli cliccabili in alto a destra per cambiare pista col mouse."""
        bottoni: list[tuple[pygame.Rect, int]] = []
        larg_btn = 116
        alt_btn = 30
        spazio = 8
        totale = len(self.circuiti)
        x_inizio = LARGHEZZA - 14 - (totale * larg_btn + max(0, totale - 1) * spazio)
        for idx in range(totale):
            rect = pygame.Rect(x_inizio + idx * (larg_btn + spazio), 12, larg_btn, alt_btn)
            bottoni.append((rect, idx))
        return bottoni

    @property
    def circuito_corrente(self) -> Circuito:
        return self.circuiti[self.indice_circuito]

    def _cambia_circuito(self, idx: int) -> bool:
        """Cambia il circuito attivo e azzera i record della pista corrente."""
        if 0 <= idx < len(self.circuiti) and idx != self.indice_circuito:
            self.indice_circuito = idx
            self.record_fitness = 0.0
            self.record_giri = 0
            self.best_lap_sec = None
            self.telemetria.reset()
            return True
        return False

    def _gestisci_eventi(self) -> tuple[bool, bool, bool]:
        """Gestisce input utente. Restituisce (continua_gen, esci, cambiato_circuito)."""
        if self.headless:
            return True, False, False

        for evento in pygame.event.get():
            if evento.type == pygame.QUIT:
                return False, True, False
            if evento.type == pygame.MOUSEBUTTONDOWN and evento.button == 1:
                for rect, idx in self.bottoni_circuiti:
                    if rect.collidepoint(evento.pos):
                        if self._cambia_circuito(idx):
                            return False, False, True
            if evento.type == pygame.KEYDOWN:
                if evento.key == pygame.K_ESCAPE:
                    return False, True, False
                if evento.key == pygame.K_SPACE:
                    return False, False, False
                if evento.key == pygame.K_t:
                    self.turbo = not self.turbo
                elif evento.key == pygame.K_r:
                    self.modo_radar = (self.modo_radar + 1) % 3
                elif evento.key == pygame.K_c:
                    self.mostra_gates = not self.mostra_gates
                elif evento.key == pygame.K_n:
                    self.mostra_rete = not self.mostra_rete
                elif evento.key == pygame.K_g:
                    self.mostra_grafico = not self.mostra_grafico
                elif evento.key in TASTI_PISTA:
                    if self._cambia_circuito(TASTI_PISTA[evento.key]):
                        return False, False, True
        return True, False, False

    def _disegna_hud(
        self,
        auto_vive: int,
        totale_auto: int,
        tempo_rimasto: int,
        leader_fitness: float,
        leader_auto: Auto | None,
        leader_cervello: neat.nn.FeedForwardNetwork | None,
    ) -> None:
        pannello = pygame.Surface((365, 146), pygame.SRCALPHA)
        pannello.fill((12, 16, 22, 192))
        self.schermo.blit(pannello, (12, 12))
        pygame.draw.rect(self.schermo, (70, 82, 100), (12, 12, 365, 146), 1, border_radius=6)

        leader_giri = leader_auto.giri if leader_auto else 0
        leader_vel = leader_auto.velocita if leader_auto else 0.0
        leader_grip = leader_auto.stato_aderenza if leader_auto else "Grip"
        leader_deriva = abs(leader_auto.angolo_deriva) if leader_auto else 0.0
        giro_corrente_sec = (leader_auto.frame_giro_corrente / 60.0) if leader_auto else 0.0
        best_lap_txt = f"{self.best_lap_sec:.2f}s" if self.best_lap_sec is not None else "--"

        radar_label = ("Off", "Leader", "Tutte")[self.modo_radar]
        colore_grip = (
            (170, 245, 175)
            if leader_grip == "Grip"
            else ((255, 190, 90) if leader_grip == "Sottosterzo" else (255, 115, 115))
        )
        righe = [
            (self.font_titolo, self.circuito_corrente.nome, (255, 210, 60)),
            (
                self.font_hud,
                f"Gen: {self.generazione} | Vive: {auto_vive}/{totale_auto} | Frame: {tempo_rimasto}",
                (235, 240, 245),
            ),
            (
                self.font_hud,
                f"Fitness: {leader_fitness:.0f} (Rec: {self.record_fitness:.0f}) | Vel: {leader_vel:.1f}/{MAX_VELOCITA:.0f}",
                (140, 230, 255),
            ),
            (
                self.font_hud,
                f"Giri: {leader_giri} (Rec: {self.record_giri}) | Giro: {giro_corrente_sec:.1f}s | Best: {best_lap_txt}",
                (170, 245, 175),
            ),
            (
                self.font_hud,
                f"Assetto: {leader_grip} (Deriva: {leader_deriva:.1f}°)",
                colore_grip,
            ),
            (
                self.font_piccolo,
                f"Turbo[T]:{'ON' if self.turbo else 'OFF'} | Radar[R]:{radar_label} | Gate[C]:{'ON' if self.mostra_gates else 'OFF'} | Rete[N] Graf[G]",
                (195, 200, 210),
            ),
        ]

        y = 19
        for font, testo, colore in righe:
            surf_testo = font.render(testo, True, colore)
            self.schermo.blit(surf_testo, (22, y))
            y += 21

        # Bottoni cliccabili per selezionare il circuito
        etichette = ["1 Rapido", "2 Tecnico", "3 Misto", "4 Monaco", "5 Originale"]
        for rect, idx in self.bottoni_circuiti:
            attivo = idx == self.indice_circuito
            sfondo = (255, 195, 35, 230) if attivo else (18, 22, 30, 195)
            bordo = (255, 240, 160) if attivo else (110, 120, 135)
            colore_testo = (20, 24, 30) if attivo else (230, 235, 240)

            btn_surf = pygame.Surface((rect.width, rect.height), pygame.SRCALPHA)
            btn_surf.fill(sfondo)
            self.schermo.blit(btn_surf, rect.topleft)
            pygame.draw.rect(self.schermo, bordo, rect, 1, border_radius=4)

            label = etichette[idx] if idx < len(etichette) else f"{idx + 1} Custom"
            txt = self.font_piccolo.render(label, True, colore_testo)
            txt_rect = txt.get_rect(center=rect.center)
            self.schermo.blit(txt, txt_rect)

        # Pannello grafico evoluzione (in alto a destra sotto i bottoni)
        if self.mostra_grafico:
            rect_grafico = pygame.Rect(LARGHEZZA - 314, 52, 300, 164)
            self.telemetria.disegna(
                self.schermo, rect_grafico, self.font_subtitolo, self.font_piccolo
            )

        # Pannello visualizzatore rete neurale del leader (in basso a destra)
        if self.mostra_rete:
            rect_rete = pygame.Rect(LARGHEZZA - 314, ALTEZZA - 26 - 198, 300, 188)
            disegna_rete_neurale(
                self.schermo,
                rect_rete,
                leader_cervello,
                self.font_subtitolo,
                self.font_piccolo,
            )

        barra = pygame.Surface((LARGHEZZA, 26), pygame.SRCALPHA)
        barra.fill((12, 16, 22, 180))
        self.schermo.blit(barra, (0, ALTEZZA - 26))
        comandi = self.font_piccolo.render(
            "Circuiti [1-5] o clic | [T] Turbo | [R] Radar | [C] Gate | [N] Rete | [G] Grafico | [SPAZIO] Prossima Gen | [ESC] Esci",
            True,
            (215, 220, 230),
        )
        self.schermo.blit(comandi, (14, ALTEZZA - 20))

    def valuta_generazione(self, genomes, config) -> None:
        self.generazione += 1
        circuito = self.circuito_corrente

        auto_in_pista = []
        for _, genome in genomes:
            genome.fitness = 0.0
            cervello = neat.nn.FeedForwardNetwork.create(genome, config)
            macchina = Auto(circuito)
            auto_in_pista.append(
                {"macchina": macchina, "cervello": cervello, "genoma": genome}
            )

        tempo_rimasto = MAX_FRAME_GENERAZIONE
        frame_idx = 0
        cambiato_circuito = False

        while tempo_rimasto > 0:
            continua, esci, cambiato_circuito = self._gestisci_eventi()
            if esci:
                pygame.quit()
                sys.exit(0)
            if not continua:
                break

            auto_vive = 0
            leader_item = None
            leader_fitness = -1.0

            for item in auto_in_pista:
                auto: Auto = item["macchina"]
                if not auto.viva:
                    continue

                auto_vive += 1
                decisione = item["cervello"].activate(auto.input_rete())
                auto.applica_controllo(decisione)

                ricompensa = auto.aggiorna(circuito)
                item["genoma"].fitness += ricompensa

                if auto.miglior_giro_sec is not None and (
                    self.best_lap_sec is None or auto.miglior_giro_sec < self.best_lap_sec
                ):
                    self.best_lap_sec = auto.miglior_giro_sec

                if auto.viva and item["genoma"].fitness > leader_fitness:
                    leader_fitness = item["genoma"].fitness
                    leader_item = item

            if leader_fitness > self.record_fitness:
                self.record_fitness = leader_fitness
            if leader_item is not None and leader_item["macchina"].giri > self.record_giri:
                self.record_giri = leader_item["macchina"].giri

            if auto_vive == 0:
                break

            deve_disegnare = not self.headless and (not self.turbo or frame_idx % 5 == 0)
            if deve_disegnare:
                self.schermo.blit(circuito.immagine, (0, 0))

                if self.mostra_gates:
                    for idx_g, gate in enumerate(circuito.gates):
                        colore_gate = (
                            (255, 220, 40)
                            if leader_item and idx_g == leader_item["macchina"].target_cp
                            else (220, 70, 70)
                        )
                        pygame.draw.line(self.schermo, colore_gate, gate.a, gate.b, 2)

                for item in auto_in_pista:
                    auto = item["macchina"]
                    if not auto.viva or item is leader_item:
                        continue
                    mostra_r = self.modo_radar == 2
                    auto.disegna(self.schermo, is_leader=False, mostra_radar=mostra_r)

                if leader_item is not None:
                    leader_item["macchina"].disegna(
                        self.schermo,
                        is_leader=True,
                        mostra_radar=self.modo_radar >= 1,
                    )

                self._disegna_hud(
                    auto_vive=auto_vive,
                    totale_auto=len(auto_in_pista),
                    tempo_rimasto=tempo_rimasto,
                    leader_fitness=max(0.0, leader_fitness),
                    leader_auto=leader_item["macchina"] if leader_item else None,
                    leader_cervello=leader_item["cervello"] if leader_item else None,
                )
                pygame.display.flip()
                if not self.turbo:
                    self.clock.tick(60)

            tempo_rimasto -= 1
            frame_idx += 1

        if not cambiato_circuito and genomes:
            fitness_valori = [g.fitness for _, g in genomes]
            best_gen = max(fitness_valori)
            avg_gen = sum(fitness_valori) / len(fitness_valori)
            num_specie = (
                len(self.popolazione.species.species)
                if self.popolazione is not None
                else 1
            )
            self.telemetria.registra_generazione(
                self.generazione, best_gen, avg_gen, num_specie
            )


def run_neat(
    percorso_config: str = "config.txt",
    generazioni: int = 50,
    indice_pista: int = 0,
    percorso_pista_custom: str | None = None,
    headless: bool = False,
    turbo: bool = False,
    salva_checkpoint: bool = False,
) -> neat.Population:
    config_risolto = (
        percorso_config
        if os.path.isabs(percorso_config)
        else os.path.join(BASE_DIR, percorso_config)
    )
    config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        config_risolto,
    )

    simulatore = Simulatore(
        indice_pista=indice_pista,
        percorso_pista_custom=percorso_pista_custom,
        headless=headless,
        turbo=turbo,
    )

    popolazione = neat.Population(config)
    simulatore.popolazione = popolazione
    popolazione.add_reporter(neat.StdOutReporter(True))
    popolazione.add_reporter(neat.StatisticsReporter())

    if salva_checkpoint:
        cartella_cp = os.path.join(BASE_DIR, "checkpoints")
        os.makedirs(cartella_cp, exist_ok=True)
        popolazione.add_reporter(
            neat.Checkpointer(5, filename_prefix=os.path.join(cartella_cp, "neat-checkpoint-"))
        )

    try:
        popolazione.run(simulatore.valuta_generazione, generazioni)
    finally:
        pygame.quit()

    return popolazione


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulazione NEAT Auto-Guidata")
    parser.add_argument(
        "--pista",
        type=str,
        default=str(PISTA_INIZIALE),
        help="Numero circuito (1=Rapido, 2=Tecnico, 3=Misto, 4=Monaco, 5=Originale) o percorso PNG",
    )
    parser.add_argument("--generazioni", type=int, default=50, help="Numero massimo di generazioni")
    parser.add_argument("--turbo", action="store_true", help="Avvia in modalita Turbo (senza limite 60 FPS)")
    parser.add_argument("--headless", action="store_true", help="Esegue senza finestra grafica")
    parser.add_argument(
        "--salva-checkpoint",
        action="store_true",
        help="Salva checkpoint ogni 5 generazioni nella cartella checkpoints/ (ignorata da git)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if args.pista.isdigit():
        idx = max(0, int(args.pista) - 1)
        custom = None
    else:
        idx = 0
        custom = args.pista

    run_neat(
        percorso_config="config.txt",
        generazioni=args.generazioni,
        indice_pista=idx,
        percorso_pista_custom=custom,
        headless=args.headless,
        turbo=args.turbo,
        salva_checkpoint=args.salva_checkpoint,
    )
