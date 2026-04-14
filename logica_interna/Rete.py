import numpy as np


class ReteNeurale:
    def __init__(self, n_input, n_output):
        """Inizializza la rete neurale per un'auto appena nata.
        n_input: numero di sensori (es:5)
        n_output: numero di azioni(es: 2 sinistra, destra)"""

        self.n_input = n_input
        self.n_output = n_output

        # generazione di pesi casuali tra -1 e 1
        # genetica iniziale dell'auto, all'inizio è totalmente casuale

        self.pesi = np.random.uniform(-1, 1, (self.n_input, self.n_output))

        # bias, valore extra che aiuta la rete a sbloccarsi
        # es nel caso tutti gli input siano 0
        self.bias = np.random.uniform(-1, 1, (1, self.n_output))

    def forward(self, input_sensori):
        """
        Funzione che viene chiamata ad ogni singolo frame
        L'auto "guarda" i sensori e decide come girare il volante
        """

        # convertiamo la listadei sensori in un array numpy

        input_array = np.array(input_sensori)

        # moltipllicare gli input per i pesi e aggiungere il bias
        # è il calcolo della forza totale che spinge i neuroni di output ad attivarsi
        output_grezzo = np.dot(input_array, self.pesi) + self.bias

        # funzione di attivazione (Tanh):
        # comprime il risultato grezzo in un numero pulito tra -1.0 e 1.0

        output_finale = np.tanh(output_grezzo)

        # restituiamo le decisioni :[forza_sinistra,forza_destra]
        return output_finale[0]




# 1. Creiamo un'auto con 5 sensori e 2 output (Sterza Sinistra, Sterza Destra)
cervello_auto = ReteNeurale(5, 2)

# 2. Simuliamo i sensori: l'auto sta per sbattere a destra!
# (Sensore estrema SX: libero, SX: libero, Centro: vicino, DX: vicinissimo, estrema DX: muro!)
valori_sensori = [100.0, 80.0, 40.0, 10.0, 1.0]

# 3. Chiediamo al cervello cosa vuole fare
decisione = cervello_auto.forward(valori_sensori)

print(f"Forza sterzata Sinistra: {decisione[0]:.2f}")
print(f"Forza sterzata Destra: {decisione[1]:.2f}")

# Valutazione di base
if decisione[0] > decisione[1]:
    print("Decisione finale: L'auto sta sterzando a SINISTRA.")
else:
    print("Decisione finale: L'auto sta sterzando a DESTRA.")