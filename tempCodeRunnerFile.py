import pygame
import math
import neat
import sys

# --- CONFIGURAZIONI GLOBALI ---
LARGHEZZA = 1152
ALTEZZA = 648
COLORE_ERBA = (34, 177, 76)  # Verde foresta (Se il sensore tocca questo, è un muro)

# Inizializza Pygame
pygame.init()
schermo = pygame.display.set_mode((LARGHEZZA, ALTEZZA))
pygame.display.set_caption("Addestramento NEAT Auto-Guidata")
clock = pygame.time.Clock()

# Carichiamo la mappa (Assicurati di avere una 'pista.png' 800x600)
try:
    mappa = pygame.image.load("pista.png").convert()
except:
    print("ERRORE: Crea un'immagine 'pista.png' 800x600 e mettila nella cartella!")
    sys.exit()


# --- CLASSE AUTO ---
class Auto:
    def __init__(self):
        # Posizione iniziale (MODIFICALA IN BASE ALLA TUA PISTA)
        self.x = 863
        self.y = 297
        self.angolo = 0
        self.velocita = 5
        self.viva = True
        self.radars = []  # Conterrà le distanze lette dai sensori
        self.distanza_percorsa = 0

    def calcola_radar(self, mappa_gioco):
        """Spara 5 raggi per calcolare la distanza dai bordi"""
        self.radars.clear()
        angoli_sensori = [-60, -30, 0, 30, 60]  # Gradi rispetto al muso dell'auto

        for angolo_offset in angoli_sensori:
            lunghezza = 0
            # Calcoliamo l'angolo assoluto del raggio nel mondo
            angolo_assoluto = math.radians(self.angolo + angolo_offset)

            # x_ray e y_ray partono dal centro dell'auto
            x_ray = self.x
            y_ray = self.y

            # Estendiamo il raggio finché non tocca l'erba o supera i 200 pixel
            while lunghezza < 200:
                x_ray += math.cos(angolo_assoluto)
                y_ray -= math.sin(angolo_assoluto)  # Y invertita
                lunghezza += 1

                # Se usciamo dallo schermo o tocchiamo l'erba, fermiamo questo raggio
                if x_ray <= 0 or x_ray >= LARGHEZZA or y_ray <= 0 or y_ray >= ALTEZZA:
                    break

                # Leggiamo il colore del pixel sulla mappa
                colore_pixel = mappa_gioco.get_at((int(x_ray), int(y_ray)))
                if colore_pixel == COLORE_ERBA:
                    break

            # Salviamo la distanza misurata (sarà l'input per la rete neurale)
            self.radars.append(lunghezza)

    def aggiorna(self, mappa_gioco):
        if not self.viva:
            return

        # Movimento di base (avanza sempre)
        rad = math.radians(self.angolo)
        self.x += math.cos(rad) * self.velocita
        self.y -= math.sin(rad) * self.velocita
        self.distanza_percorsa += self.velocita

        # Controllo collisione corpo auto (Per semplicità controlliamo solo il centro)
        if self.x <= 0 or self.x >= LARGHEZZA or self.y <= 0 or self.y >= ALTEZZA:
            self.viva = False
        elif mappa_gioco.get_at((int(self.x), int(self.y))) == COLORE_ERBA:
            self.viva = False

        self.calcola_radar(mappa_gioco)

    def disegna(self, surface):
        if not self.viva:
            return  # Non disegniamo le auto morte per non fare confusione

        # Disegna l'auto
        pygame.draw.circle(surface, (0, 150, 255), (int(self.x), int(self.y)), 10)

        # Disegna i radar (linee verdi/gialle)
        for i, distanza in enumerate(self.radars):
            angoli_sensori = [-60, -30, 0, 30, 60]
            rad = math.radians(self.angolo + angoli_sensori[i])
            fine_x = self.x + math.cos(rad) * distanza
            fine_y = self.y - math.sin(rad) * distanza
            pygame.draw.line(
                surface, (255, 255, 0), (self.x, self.y), (fine_x, fine_y), 1
            )


# --- LOOP DI NEAT (LA GENERAZIONE) ---
def valuta_generazione(genomes, config):
    auto_in_pista = []

    # 1. Creiamo un'auto e una rete neurale per ogni genoma
    for genome_id, genome in genomes:
        genome.fitness = 0
        cervello = neat.nn.FeedForwardNetwork.create(genome, config)
        macchina = Auto()
        auto_in_pista.append(
            {"macchina": macchina, "cervello": cervello, "genoma": genome}
        )

    in_esecuzione = True
    tempo_rimasto = (
        600  # Limite di tempo per generazione (evita che girino in tondo all'infinito)
    )

    while in_esecuzione and tempo_rimasto > 0:
        for evento in pygame.event.get():
            if evento.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

        schermo.blit(mappa, (0, 0))  # Disegna la pista di sfondo

        auto_vive = 0

        # 2. Aggiorniamo ogni auto
        for item in auto_in_pista:
            auto = item["macchina"]
            if auto.viva:
                auto_vive += 1

                # A. Calcola i radar e la fisica
                auto.aggiorna(mappa)

                # B. Passa i 5 radar alla Rete Neurale
                # (Dividiamo per 200 per normalizzare i valori tra 0 e 1, aiuta l'IA a imparare meglio)
                input_sensori = [dist / 200.0 for dist in auto.radars]

                # C. Il cervello prende una decisione
                decisione = item["cervello"].activate(input_sensori)

                # decisione[0] = forza a sinistra, decisione[1] = forza a destra
                if decisione[0] > 0.5:
                    auto.angolo += 5
                if decisione[1] > 0.5:
                    auto.angolo -= 5

                # D. Aggiorna la fitness
                item["genoma"].fitness += 1  # 1 punto per ogni frame sopravvissuto

                auto.disegna(schermo)

        # Se sono tutte morte, finiamo questa generazione
        if auto_vive == 0:
            in_esecuzione = False

        tempo_rimasto -= 1

        # Testo a schermo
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

    popolazione = neat.Population(config)
    popolazione.add_reporter(neat.StdOutReporter(True))
    statistiche = neat.StatisticsReporter()
    popolazione.add_reporter(statistiche)

    # Chiama valuta_generazione per un massimo di 50 generazioni
    popolazione.run(valuta_generazione, 50)


if __name__ == "__main__":
    run_neat("config.txt")
