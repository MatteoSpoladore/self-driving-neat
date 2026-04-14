import pygame
import math
import neat
import sys

# --- CONFIGURAZIONI GLOBALI ---
LARGHEZZA = 1152
ALTEZZA = 648
COLORE_ERBA = (34, 177, 76)  # Verde foresta

CHECKPOINTS = [
    pygame.Rect(388, 35, 60, 60),  # Checkpoint 1
    pygame.Rect(447, 440, 60, 60),  # Checkpoint 2
    pygame.Rect(820, 500, 60, 60),  # Checkpoint 3
    # Aggiungi gli altri...
]

# Inizializza Pygame
pygame.init()
schermo = pygame.display.set_mode((LARGHEZZA, ALTEZZA))
pygame.display.set_caption("Addestramento NEAT Auto-Guidata")
clock = pygame.time.Clock()

try:
    mappa = pygame.image.load(
        "pista.png"
    ).convert()  # Sostituisci con pista_2.png se serve
except:
    print("ERRORE: Immagine della pista non trovata!")
    sys.exit()


# --- CLASSE AUTO ---
class Auto:
    def __init__(self):
        self.x = 866
        self.y = 300
        self.angolo = 90
        self.velocita = 2.0
        self.viva = True
        self.radars = []
        self.distanza_percorsa = 0

        # Sistema Checkpoints
        self.target_cp = 0
        self.timer_vita = 400

    def calcola_radar(self, mappa_gioco):
        self.radars.clear()
        angoli_sensori = [-60, -30, 0, 30, 60]

        for angolo_offset in angoli_sensori:
            lunghezza = 0
            angolo_assoluto = math.radians(self.angolo + angolo_offset)
            x_ray = self.x
            y_ray = self.y

            while lunghezza < 200:
                x_ray += math.cos(angolo_assoluto)
                y_ray -= math.sin(angolo_assoluto)
                lunghezza += 1

                if x_ray <= 0 or x_ray >= LARGHEZZA or y_ray <= 0 or y_ray >= ALTEZZA:
                    break

                colore_pixel = mappa_gioco.get_at((int(x_ray), int(y_ray)))
                if colore_pixel == COLORE_ERBA:
                    break

            self.radars.append(lunghezza)

    def aggiorna(self, mappa_gioco):
        if not self.viva:
            return False

        # 1. Movimento base
        rad = math.radians(self.angolo)
        self.x += math.cos(rad) * self.velocita
        self.y -= math.sin(rad) * self.velocita

        # 2. Controllo Limiti Mappa e Collisioni con Erba (LA MORTE)
        if self.x <= 0 or self.x >= LARGHEZZA or self.y <= 0 or self.y >= ALTEZZA:
            self.viva = False
            return False

        elif mappa_gioco.get_at((int(self.x), int(self.y))) == COLORE_ERBA:
            self.viva = False
            return False

        # 3. Controllo Timer Lentezza (LA MORTE)
        self.timer_vita -= 1
        if self.timer_vita <= 0:
            self.viva = False
            return False

        # 4. Controllo Checkpoints (IL TRAGUARDO)
        ha_preso_checkpoint = False
        if self.target_cp < len(CHECKPOINTS):
            corpo_auto = pygame.Rect(self.x - 10, self.y - 10, 20, 20)

            # Se l'auto tocca il Checkpoint corretto
            if corpo_auto.colliderect(CHECKPOINTS[self.target_cp]):
                self.target_cp += 1
                self.timer_vita = 200  # Bonus tempo!
                ha_preso_checkpoint = True

                # Bonus EXTRA: Se completa il giro (raggiunge l'ultimo checkpoint)
                if self.target_cp == len(CHECKPOINTS):
                    # Rimetti a 0 per permetterle di fare infiniti giri
                    self.target_cp = 0

        self.calcola_radar(mappa_gioco)
        return ha_preso_checkpoint

    def disegna(self, surface):
        if not self.viva:
            return

        pygame.draw.circle(surface, (0, 150, 255), (int(self.x), int(self.y)), 10)

        for i, distanza in enumerate(self.radars):
            angoli_sensori = [-60, -30, 0, 30, 60]
            rad = math.radians(self.angolo + angoli_sensori[i])
            fine_x = self.x + math.cos(rad) * distanza
            fine_y = self.y - math.sin(rad) * distanza
            pygame.draw.line(
                surface, (255, 255, 0), (self.x, self.y), (fine_x, fine_y), 1
            )


# --- LOOP DI NEAT ---
def valuta_generazione(genomes, config):
    auto_in_pista = []

    for genome_id, genome in genomes:
        genome.fitness = 0
        cervello = neat.nn.FeedForwardNetwork.create(genome, config)
        macchina = Auto()
        auto_in_pista.append(
            {"macchina": macchina, "cervello": cervello, "genoma": genome}
        )

    in_esecuzione = True
    tempo_rimasto = 1000

    while in_esecuzione and tempo_rimasto > 0:
        for evento in pygame.event.get():
            if evento.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        schermo.blit(mappa, (0, 0))

        # Disegna temporaneamente i checkpoint in rosso SOTTO le auto
        for cp in CHECKPOINTS:
            pygame.draw.rect(schermo, (255, 0, 0), cp, 2)

        auto_vive = 0

        for item in auto_in_pista:
            auto = item["macchina"]
            if auto.viva:
                auto_vive += 1

                ha_preso_checkpoint = auto.aggiorna(mappa)

                # Se l'auto è morta dopo l'aggiornamento, saltiamo il resto (evita crash di calcolo)
                if not auto.viva:
                    continue

                input_sensori = [dist / 200.0 for dist in auto.radars]
                input_sensori.append(auto.velocita / 15.0)

                decisione = item["cervello"].activate(input_sensori)

                # Sterzo
                if decisione[0] > 0.5:
                    auto.angolo += 5
                if decisione[1] > 0.5:
                    auto.angolo -= 5

                # Gas e Freno
                if decisione[2] > 0.5:
                    auto.velocita += 0.5
                if decisione[3] > 0.5:
                    auto.velocita -= 0.5

                if auto.velocita > 15.0:
                    auto.velocita = 15.0
                if auto.velocita < 1.0:
                    auto.velocita = 1.0

                # FITNESS
                item["genoma"].fitness += auto.velocita * 0.1

                if ha_preso_checkpoint:
                    item["genoma"].fitness += 1000

                auto.disegna(schermo)

        if auto_vive == 0:
            in_esecuzione = False

        tempo_rimasto -= 1

        font = pygame.font.SysFont("Arial", 24)
        testo = font.render(
            f"Auto Vive: {auto_vive} | Tempo: {tempo_rimasto}", True, (255, 255, 255)
        )
        schermo.blit(testo, (10, 10))

        pygame.display.flip()
        clock.tick(60)


# --- AVVIO DEL PROGRAMMA ---
def run_neat(percorso_config):
    config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        percorso_config,
    )

    # Assicurati di cancellare i vecchi checkpoint se avevi num_inputs = 5!
    popolazione = neat.Population(config)
    popolazione.add_reporter(neat.StdOutReporter(True))
    statistiche = neat.StatisticsReporter()
    popolazione.add_reporter(statistiche)

    popolazione.add_reporter(neat.Checkpointer(5))
    popolazione.run(valuta_generazione, 50)


if __name__ == "__main__":
    run_neat("config.txt")
