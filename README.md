# Self-Driving AI (NEAT + Pygame)

Un simulatore in Python dove un'Intelligenza Artificiale impara a guidare un'auto in un circuito 2D partendo da zero. Il progetto utilizza la libreria Pygame per la fisica e il rendering grafico, e la libreria NEAT-Python per l'addestramento tramite algoritmi genetici.

## Caratteristiche Principali

- Evoluzione Genetica: L'IA non è pre-programmata. Impara per tentativi, errori e selezione naturale tramite la mutazione dei pesi delle reti neurali.
- Sensori Raycasting: L'auto è dotata di radar frontali che calcolano in tempo reale la distanza dai bordi della pista (rappresentati dal colore verde).
- Guida Dinamica: Il modello controlla 4 output: Sterzo a Sinistra, Sterzo a Destra, Acceleratore e Freno.
- Sistema a Checkpoint: Implementa traguardi invisibili e un timer di sopravvivenza per costringere l'IA a completare il giro nel minor tempo possibile, evitando comportamenti stagnanti.

## Installazione e Configurazione

Il progetto è gestito tramite il package manager uv.

1. Inizializza il progetto (se non lo hai già fatto):

   ```bash
   uv init .
   ```

2. Aggiungi le dipendenze necessarie:

   ```bash
   uv add pygame neat-python
   ```

3. Assicurati che i seguenti file siano presenti nella cartella principale:
   - simulazione.py: Il codice sorgente principale.
   - config.txt: Il file di configurazione dei parametri NEAT.
   - pista.png: L'immagine del tracciato (dimensioni consigliate 1152x648). Il colore dell'erba deve corrispondere al codice RGB (34, 177, 76).

## Come avviare la simulazione

Per eseguire il progetto utilizzando l'ambiente gestito da uv, digita nel terminale:

```bash
uv run simulazione.py
```

Nella prima generazione, le auto avranno movimenti casuali e si schianteranno quasi subito. Attraverso le generazioni, i comportamenti migliori verranno selezionati per la riproduzione, portando alla nascita di piloti virtuali sempre più esperti.

## Architettura della Rete Neurale

Il "cervello" di ogni auto è una rete neurale Feed-Forward così strutturata:

Input:

- 5 distanze misurate dai radar (angolazioni: -60, -30, 0, 30, 60 gradi).
- Velocità attuale dell'auto.

Output:

- [0] Forza Sterzata a Sinistra.
- [1] Forza Sterzata a Destra.
- [2] Acceleratore.
- [3] Freno.

La fitness (punteggio di qualità) viene assegnata in base alla velocità mantenuta e al superamento dei checkpoint. Un bonus di 1000 punti viene assegnato per ogni traguardo raggiunto, ricaricando al contempo il tempo a disposizione dell'auto.

## Personalizzazione

Per adattare il codice a una nuova mappa, è necessario modificare i seguenti parametri in simulazione.py:

- self.x e self.y: Coordinate del punto di partenza.
- self.angolo: Direzione iniziale (es. 90 per il Nord).
- CHECKPOINTS: Lista di oggetti pygame.Rect che definiscono i traguardi lungo la pista.

---

### Nota tecnica su uv

Utilizzando `uv add`, il file `pyproject.toml` e il file `uv.lock` verranno aggiornati automaticamente, garantendo che l'ambiente di esecuzione sia sempre coerente e veloce da ripristinare.
