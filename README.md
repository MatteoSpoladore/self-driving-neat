# Self-Driving AI (NEAT + Pygame)

Un simulatore in Python dove un'Intelligenza Artificiale impara a guidare un'auto su circuiti 2D partendo da zero. Il progetto utilizza **Pygame** per la fisica e il rendering, **NumPy** per la maschera veloce del tracciato e **NEAT-Python** per l'evoluzione neuro-genetica.

## Caratteristiche Principali

- **Evoluzione Neuro-Genetica (NEAT)**: Le auto evolvono tramite selezione naturale, mutazione dei pesi e crescita della topologia della rete neurale.
- **Fisica con Aderenza, Sottosterzo e Sovrasterzo**: Frenare o entrare troppo veloci in curva genera deriva e tracce di pneumatici sull'asfalto; il gas in curva può innescare sovrasterzo.
- **Sensori Raycasting ad Alta Velocita**: 7 sensori radar frontali e laterali (`-75°`, `-45°`, `-20°`, `0°`, `+20°`, `+45°`, `+75°`) basati su maschera booleana precalcolata (risoluzione `1440x810`).
- **Controllo Continuo (Sterzo + Gas/Freno)**: Output continui `tanh` in `[-1, 1]` per curve morbide, frenate prima dei tornanti e accelerazioni sui rettilinei.
- **4 Nuovi Circuiti + Piste Originali**:
  - `1 - Circuito Rapido` (veloce con chicane)
  - `2 - Circuito Tecnico` (serpentina a S e doppio tornante)
  - `3 - Circuito Misto` (misto ad alta velocita)
  - `4 - GP di Monaco` (riproduzione del circuito cittadino di Monte Carlo)
  - Le piste originali restano archiviate in `piste_originali/` per storico.
- **Fitness basata su Progresso Reale**: Gate ordinati lungo tutto il circuito, progresso continuo tra un gate e il successivo, bonus velocita e timer anti-stagnazione.

## Struttura del Progetto

- `simulazione.py`: Punto di ingresso principale, loop NEAT, HUD e controlli interattivi.
- `auto.py`: Classe `Auto`, fisica, collisioni sui 4 angoli, raycasting radar, tempi sul giro e rendering.
- `circuiti.py`: Generatore spline dei circuiti (cordoli, erba a strisce, linea di partenza, gate e maschere) e caricamento piste originali.
- `telemetria.py`: Visualizzatore live della rete neurale del leader e grafico evoluzione fitness/specie.
- `config.txt`: Parametri dell'algoritmo NEAT (8 input, 2 output).
- `piste/`: Immagini PNG dei nuovi circuiti generati.
- `piste_originali/`: Tracce storiche `pista.png` e `pista_2.png`.

## Come avviare la simulazione

Con `uv`:

```bash
uv run simulazione.py
```

Opzioni da riga di comando:

```bash
uv run simulazione.py --pista 2 --turbo --generazioni 50
uv run simulazione.py --pista piste_originali/pista.png
uv run simulazione.py --headless --generazioni 30
uv run simulazione.py --salva-checkpoint
```

## Comandi durante la simulazione

- `1`, `2`, `3`, `4`: Cambia circuito (Rapido / Tecnico / Misto / GP di Monaco) o clicca i pulsanti in alto a destra
- `5`: Carica la pista originale storica (`piste_originali/pista.png`)
- `T`: Attiva/Disattiva modalita Turbo (senza limite 60 FPS)
- `R`: Cambia visualizzazione radar (`Leader` -> `Tutte` -> `Off`)
- `C`: Mostra/Nascondi i gate di checkpoint lungo il tracciato
- `N`: Mostra/Nascondi il visualizzatore live della rete neurale del leader
- `G`: Mostra/Nascondi il grafico dell'evoluzione (Best/Media fitness e specie)
- `SPAZIO`: Salta alla generazione successiva
- `ESC`: Esci

## Architettura della Rete Neurale

- **Input (9)**:
  - 7 distanze radar normalizzate `[0, 1]`
  - Velocita attuale normalizzata `[0, 1]`
  - Angolo di deriva normalizzato `[-1, 1]` (sottosterzo / sovrasterzo)
- **Output (2)**:
  - `[0]` Sterzo continuo (`-1` destra, `+1` sinistra)
  - `[1]` Acceleratore / Freno continuo (`-1` freno, `+1` gas)

I checkpoint NEAT non sono tracciati da git (`.gitignore` include `neat-checkpoint-*` e `checkpoints/`) e il salvataggio automatico su disco e disattivato di default (attivabile con `--salva-checkpoint`).
