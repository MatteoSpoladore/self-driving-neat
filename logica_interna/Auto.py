import copy
import numpy as np
from logica_interna.Rete import ReteNeurale


class Auto:
    def __init__(self):
        # Ogni auto nasce con un suo cervello e statistiche azzerate
        self.cervello = ReteNeurale(n_input=5, n_output=2)
        self.fitness = 0.0
        self.viva = True  # se toccherà un muro sarà False

    def aggiorna_fitness(self, distanza_percorsa):
        """la fitness aumenta finché l'auto è viva"""

        if self.viva:
            self.fitness = distanza_percorsa

    def valuta_azione(self, input_sensori):
        """passa i dati dei sensori al cervello se l'auto è ancora in gara"""

        if not self.viva:
            return [0, 0]  # nessuna azione se è schiantata
        return self.cervello.forward(input_sensori)


def cra_figlio_mutato(auto_genitore, tasso_mutazione=0.15):
    """crea un clone dell'auto vincente e ne altera leggermente la genetica
    tasso di mutazione: probabilità (es 0.15) che un peso venga modificato"""

    # crea una copia del genitore
    auto_figlia = copy.deepcopy(auto_genitore)

    # reset delle statistiche del figlio per la nuova gara
    auto_figlia.fitness = 0.0
    auto_figlia.viva = True

    # mutazione dei pesi
    forma_pesi = auto_figlia.cervello.pesi.shape

    # matrice di piccole variazioni casuali (tra -0.5 e 0.5)

    variazioni = np.random.uniform(-0.5, 0.5, (forma_pesi))

    # decisione di quali pesi mutare, solo il 0.15 di essi
    # np.random.rand genera numeri tra 0 e 1, se è < 0.15 applichiamo la mutazione
    maschera_mutazione = np.random.rand(*forma_pesi) < tasso_mutazione

    # aggiungere le variazioni ai pesi originali del figlio
    auto_figlia.cervello.pesi += variazioni * maschera_mutazione

    # same logic per il bias
    forma_bias = auto_figlia.cervello.bias.shape
    variazioni_bias = np.random.uniform(-0.5, 0.5, forma_bias)
    maschera_bias = np.random.rand(*forma_bias) < tasso_mutazione
    auto_figlia.cervello.bias += variazioni_bias * maschera_bias

    return auto_figlia
