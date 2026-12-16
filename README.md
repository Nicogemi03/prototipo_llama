# Demo C++ con le API di llama.cpp

Questo progetto è una demo separata dalla repository di `llama.cpp`.
Carica un modello GGUF, applica il suo chat template, tokenizza il prompt
formattato, genera fino a un numero massimo di token e stampa il testo prodotto.
Con l'opzione `-i` può ricevere più messaggi nella stessa esecuzione.

## Cosa fa

1. Legge il percorso del modello e il prompt dalla riga di comando.
2. Carica il modello tramite `llama_model_load_from_file`.
3. Recupera e applica il chat template dal GGUF tramite
   `llama_model_chat_template` e `llama_chat_apply_template`.
4. Converte il prompt formattato in token tramite `llama_tokenize`.
5. Crea un contesto di inferenza e un sampler greedy.
6. Elabora il prompt con `llama_decode`, seleziona un token alla volta e lo
   riconverte in testo.
7. In modalità interattiva conserva la cronologia dei messaggi e il contesto.
8. Libera sampler, contesto e modello prima di terminare.

La demo esegue una richiesta chat a un solo turno. Il template viene letto dal
GGUF, perciò il programma non dipende da stringhe di controllo specifiche di
Qwen, Llama, Gemma o Phi.

## Requisiti

- CMake 3.16 o superiore;
- compilatore C++17;
- una build di `llama.cpp` installata con CMake;
- un modello GGUF locale.

## Compilazione

Prima installare la build di `llama.cpp` in una directory scelta dall'utente:

```bash
cmake --install build --prefix /percorso/llama-install
```

Poi, dalla cartella di questa demo:

```bash
cmake -S . -B build -DCMAKE_PREFIX_PATH=/percorso/llama-install
cmake --build build
```

Dopo la compilazione la demo dovrebbe trovare automaticamente le librerie
condivise di `llama.cpp` nella build locale. Se un eseguibile già compilato
segnala una libreria `.so` mancante, ricompilare dopo aver configurato CMake.
La correzione del percorso runtime è stata verificata senza `LD_LIBRARY_PATH`.

## Esecuzione

La demo sopprime i messaggi ordinari di caricamento e inizializzazione,
incluso l'indicatore a puntini, per rendere leggibile il dialogo nel terminale.
Gli errori gestiti dal prototipo sono in italiano; eventuali diagnostiche
tecniche in inglese provengono direttamente da `llama.cpp`.

Per mostrare tutte le opzioni senza caricare un modello:

```bash
./build/stage-llama-demo --help
```

La guida integrata è stata verificata senza caricare un modello.

Per leggere i metadati di un GGUF senza generare testo:

```bash
./build/stage-llama-demo \
  -m /percorso/modelli/Phi-3-mini-4k-instruct-q4.gguf \
  --info
```

L'opzione stampa descrizione, parametri e dimensione del modello; è stata
verificata con Phi-3.

## Salvataggio delle conversazioni

Con `--output FILE` la demo aggiunge ogni coppia di messaggi utente/assistente
alla fine di un file di testo. Il file non viene sovrascritto. Se si usa anche
`--hide-thinking`, nel file viene salvata la risposta visibile, senza il blocco
di ragionamento di Qwen3. All'inizio di ogni esecuzione salva anche modello,
contesto, limite di token e parametri di sampling, per rendere il transcript
riproducibile. Se non viene passato `--threads`, il transcript indica
esplicitamente `threads: default`.

L'intestazione include anche descrizione, numero di parametri e dimensione del
modello, letti direttamente dal GGUF. La funzione è stata verificata con Phi-3.

```bash
./build/stage-llama-demo \
  -m /percorso/modelli/Phi-3-mini-4k-instruct-q4.gguf \
  --output /tmp/conversazione.txt \
  -n 32 \
  "Scrivi una frase sulla programmazione in C++."
```

La scrittura di messaggi, risposta e intestazione è stata verificata con Phi-3
in un file temporaneo esterno al vault.

## Tempi della demo

L'opzione `--timings` stampa al termine dell'esecuzione il tempo di caricamento
del motore, i token elaborati nel prompt e i token generati. I tempi vengono
misurati direttamente dal programma con un cronometro C++, quindi sono utili
come osservazione della demo e non sostituiscono `llama-bench`.

```bash
./build/stage-llama-demo \
  -m /percorso/modelli/Phi-3-mini-4k-instruct-q4.gguf \
  --timings \
  -n 32 \
  "Scrivi una frase sulla programmazione in C++."
```

Questa opzione è stata verificata con Phi-3: la demo ha riportato 35,22 token/s
nel prompt e 9,04 token/s in generazione in una prova singola.

```bash
./build/stage-llama-demo \
  -m /percorso/modelli/Qwen3-4B-Q4_K_M.gguf \
  -n 128 \
  "Spiega in una frase che cos'e un token."
```

## Prompt letto da file

Con `--prompt-file FILE` il testo del file viene usato come prompt singolo:

```bash
./build/stage-llama-demo \
  -m /percorso/modelli/Phi-3-mini-4k-instruct-q4.gguf \
  --prompt-file /tmp/prompt.txt \
  -n 32
```

Non usare questa opzione con `-i` oppure con un prompt scritto direttamente
nella riga di comando. Se il file non esiste o è vuoto, la demo termina prima
di caricare il modello con un messaggio esplicito. Sono verificati sia il caso
di file inesistente sia una generazione reale da file con Phi-3.

Quando viene usato anche `--output`, il transcript registra `prompt_file` con
il percorso del file sorgente.

## Prompt di sistema

`--system` aggiunge un'istruzione iniziale con ruolo `system`, mantenuta nella
cronologia per tutta l'esecuzione. Per esempio:

```bash
./build/stage-llama-demo \
  -m /percorso/modelli/Phi-3-mini-4k-instruct-q4.gguf \
  --system "Rispondi soltanto con una parola." \
  -n 16 \
  "Qual è la capitale d'Italia?"
```

Il supporto al prompt di sistema è stato verificato con Phi-3: con l'istruzione
di rispondere con una sola parola, il modello ha risposto `Roma.`.

Per un'istruzione lunga, `--system-file FILE` legge lo stesso testo da file. È
alternativo a `--system` e il percorso del file viene aggiunto al transcript.
La funzione è stata verificata con Phi-3 usando un file temporaneo in `/tmp`.

## Sessioni persistenti

Con `--session FILE` la demo salva la cronologia dopo ogni risposta e la
ricarica al successivo avvio con lo stesso modello. Il file è tecnico e distinto
dal transcript `--output`; la funzionalità è compilata e deve essere verificata
con due avvii consecutivi.

## Ragionamento esplicito di Qwen3

Qwen3 può produrre testo tra i tag `<think>` e `</think>` prima della risposta
finale. L'opzione `--hide-thinking` non disattiva il ragionamento, ma lo
nasconde nel terminale e lascia visibile solo la risposta finale. Il testo
completo resta nella cronologia interna per il turno successivo.

Il filtro elimina anche gli spazi e gli a-capo inseriti dal template subito
dopo `</think>`, in modo che la risposta inizi direttamente dopo `Assistente:`.

```bash
./build/stage-llama-demo \
  -m /percorso/modelli/Qwen3-4B-Q4_K_M.gguf \
  --hide-thinking \
  -n 512 \
  "Spiega che cos'è un token."
```

L'opzione è stata verificata con Qwen3: il terminale ha mostrato soltanto la
risposta finale in italiano, direttamente dopo `Assistente:`.

Per avviare una conversazione interattiva usare `-i` e non passare un prompt:

```bash
./build/stage-llama-demo \
  -m /percorso/modelli/Qwen3-4B-Q4_K_M.gguf \
  -c 2048 \
  -n 128 \
  -i
```

Terminare la conversazione con una riga vuota. `-c` imposta il numero massimo
di token conservabili nel contesto; `-ngl 0` e' il valore predefinito e
mantiene l'esecuzione sulla CPU. Usare un valore GPU diverso solo dopo aver
configurato e verificato un backend GPU.

Con `--threads N` si può fissare il numero di thread CPU usati per prompt e
generazione. Se l'opzione non viene passata, viene mantenuta la scelta
predefinita di `llama.cpp`. L'opzione è stata verificata con Phi-3 e 8 thread.

Durante una sessione interattiva, il comando `/reset` cancella la cronologia,
la cache del contesto e lo stato del sampler senza ricaricare il modello. Se è
stato impostato `--system`, il prompt di sistema resta attivo dopo il reset.
Questa funzione è stata verificata con Phi-3: dopo il reset il modello ha
ricordato una nuova parola, `cedro`, invece della parola precedente.

Sono disponibili anche `/help`, che riepiloga i comandi della sessione, e
`/info`, che mostra i metadati del modello già caricato. Entrambi sono stati
verificati con Phi-3.

## Sampling

Senza `-t`, oppure con `-t 0`, la demo usa un sampler greedy e produce la
scelta più probabile a ogni passo. Per usare il sampling probabilistico,
impostare una temperatura positiva e un seed numerico:

```bash
./build/stage-llama-demo \
  -m /percorso/modelli/Phi-3-mini-4k-instruct-q4.gguf \
  -n 64 \
  --top-k 40 \
  --top-p 0.9 \
  -t 0.8 \
  --seed 42 \
  "Scrivi una frase sulla programmazione."
```

`--top-k` limita la scelta ai token più probabili, mentre `--top-p` conserva
il più piccolo insieme di token con probabilità cumulata almeno uguale al valore
indicato. I valori predefiniti, rispettivamente 0 e 1, non applicano questi
filtri. Con lo stesso modello, prompt, parametri e seed, questa configurazione
è pensata per produrre una generazione riproducibile. Il sampling usa inoltre
`min_p` fisso a 0,05, temperatura e distribuzione pseudocasuale.
