# 📋 SignSight — To-Do List Giornaliera

**Progetto:** Riconoscimento di cartelli stradali con CNN, Transfer Learning e Vision Transformer
**Tempo disponibile:** 10 sere (~3h ciascuna) + 6 giorni interi (~8h ciascuno) = ~78 ore
**Strategia:** sere = sviluppo modulare e leggero · giorni interi = training pesante e scrittura
**Framework:** Keras 3.14 / TensorFlow 2.18
**Ambiente:** Locale su Mac M4 con `tensorflow-metal` · conda env `signsight` · VS Code
**Versione del piano:** Strategia 2 — 3 modelli obbligatori (CNN custom, ResNet50, ViT) + 2 stretch goals (MobileNetV2, mini-ViT da zero) promovibili a checkpoint
**Schema notebook:** separazione training (uno per modello) → evaluation (uno per domanda di ricerca), come da indicazioni del corso
**Deliverable finali:** Notebooks + relazione PDF + slide

---

## 🗓️ Calendario di massima

| Giorni | Tipologia | Focus |
|--------|-----------|-------|
| 1-10 | Sere (3h) | Setup, EDA, CNN custom, Transfer Learning |
| 11-16 | Giorni interi (8h) | ViT, robustezza, interpretabilità, relazione, slide |

---

## 🌙 SERE (giorni 1-10)

### 🌙 Sera 1 — Setup ambiente locale (Mac M4) — ✅ COMPLETATA
- [x] Clonare environment `deep_learning` in `signsight` con conda
- [x] Verificare che TensorFlow 2.18 + tensorflow-metal vedano la GPU Apple Silicon
- [x] Registrare kernel Jupyter `Python (signsight)` per VS Code
- [x] Creare cartella progetto in `~/Projects/signsight` (fuori da iCloud) e collegarla a GitHub
- [x] Decidere strategia del piano → Scelta: **Strategia 2** (3 obbligatori + 2 stretch goals)
- [x] Creare struttura sottocartelle (`assets/`, `data/`, `docs/`, `experiments/`, `notebooks/`, `results/`, `src/`)
- [x] Creare `.gitignore` (con eccezione per `DOWNLOAD_INSTRUCTIONS.md`)
- [x] Generare `requirements.txt` da `pip freeze`
- [x] Scaricare e configurare Kaggle CLI con API token
- [x] Scaricare il dataset GTSRB in `data/original/` (43 classi verificate)
- [x] Scrivere `data/original/DOWNLOAD_INSTRUCTIONS.md` a mano
- [x] Scrivere `README.md` completo a mano
- [x] Primo commit + push su GitHub
- [x] Aggiornare `docs/Piano_Progetto_SignSight.md` e `docs/SignSight_TodoList.md`

**Output:** ambiente pronto, repo strutturato e online su GitHub

---

### 🌙 Sera 2 — Dataset ed EDA (parte 1)
- [x] Dataset GTSRB già scaricato in `data/original/` (fatto nella Sera 1)
- [ ] Creare il notebook `notebooks/00_Preprocessing.ipynb` con kernel `Python (signsight)`
- [ ] Cella di setup: `PROJECT_ROOT`, import (pandas, numpy, matplotlib, seaborn, PIL/cv2), autoreload
- [ ] Leggere `data/original/Train.csv` e `data/original/Test.csv`
- [ ] Contare immagini per classe → istogramma distribuzione classi
- [ ] Visualizzare 5-10 campioni casuali per ogni classe (grid plot)
- [ ] Caricare i nomi descrittivi delle 43 classi (presenti in `Meta.csv` o da mappare manualmente)
- [ ] Salvare i primi 2-3 grafici in `results/figures/` (es. `class_distribution.png`, `samples_per_class.png`)
- [ ] Commit + push: `feat: EDA iniziale dataset GTSRB`

**Output:** prime statistiche e visualizzazioni del dataset

---

### 🌙 Sera 3 — EDA (parte 2) e preprocessing
- [ ] Analizzare dimensioni medie/minime/massime/distribuzione delle immagini (sono molto variabili in GTSRB)
- [ ] Decidere risoluzione target per CNN custom e ResNet50 (es. 48×48 o 64×64)
- [ ] **Nota**: il ViT pre-trainato richiede 224×224 — preprocessing diverso, lo gestirà l'`image_processor` di HuggingFace nella Sera 9
- [ ] Implementare pipeline di preprocessing: resize, normalizzazione, conversione in tensori `tf.data.Dataset`
- [ ] Split train/validation dal Train.csv (es. 80/20 stratificato per classe)
- [ ] Salvare i tensori pre-processati in `data/processed/` (es. `train.npz`, `val.npz`, `test.npz`) oppure mantenere `tf.data.Dataset` salvati
- [ ] Salvare le funzioni riutilizzabili in `src/preprocessing.py` e `src/data_loaders.py`
- [ ] Commit + push: `feat: pipeline preprocessing completa`

**Output:** dataset pronto per training, pipeline modulare riutilizzabile dai notebook successivi

---

### 🌙 Sera 4 — CNN custom (architettura)
- [ ] Creare il notebook `notebooks/01_Training_CNN_Custom.ipynb`
- [ ] Cella di setup standard (`PROJECT_ROOT`, import, autoreload)
- [ ] Caricare i dati pre-processati salvati in Sera 3
- [ ] Progettare prima architettura: 2-3 blocchi Conv + Pool + Dense
- [ ] Implementare in Keras (Sequential o Functional API), idealmente come funzione in `src/models/cnn_custom.py`
- [ ] Aggiungere callbacks: EarlyStopping, ReduceLROnPlateau, CSVLogger
- [ ] Fare un training di prova (5 epoche) per verificare che funzioni

**Output:** CNN che gira, anche se non ancora ottimizzata

---

### 🌙 Sera 5 — CNN custom (training e tuning)
- [ ] Training completo della CNN (30-50 epoche, con EarlyStopping)
- [ ] Provare varianti: più filtri, BatchNorm, Dropout
- [ ] Confrontare 2-3 varianti su validation accuracy
- [ ] **Salvare il modello migliore in `experiments/exp_YYYYMMDD_HHMMSS_cnn_custom/`** con:
  - `config.json` (iperparametri usati)
  - `model.keras` (pesi salvati)
  - `training_log.csv` (output di `fit()` via CSVLogger)
- [ ] Plottare loss curves e accuracy curves
- [ ] Calcolare metriche su test set: accuracy, F1, confusion matrix → salvati nello stesso esperimento
- [ ] Commit + push: `feat: CNN custom addestrata`

**Output:** CNN custom finalizzata con primo esperimento salvato secondo convenzione del corso

---

### 🌙 Sera 6 — Training ResNet50 (feature extraction)
- [ ] Creare il notebook `notebooks/02_Training_ResNet50.ipynb`
- [ ] Cella di setup standard + caricamento dati pre-processati
- [ ] Caricare ResNet50 pre-trainata (`tf.keras.applications.ResNet50` con `weights="imagenet"`)
- [ ] Adattare input shape al dataset GTSRB (es. 64×64 o 96×96, attenzione al `preprocess_input` specifico di ResNet)
- [ ] Sostituire l'ultimo layer denso con classificatore a 43 classi (Global Average Pooling + Dense)
- [ ] **Fase 1 — Feature extraction:** congelare i layer base, allenare solo il classificatore (10-15 epoche)
- [ ] Salvare modello intermedio in `experiments/exp_YYYYMMDD_HHMMSS_resnet50_fe/`
- [ ] Commit + push: `feat: ResNet50 feature extraction completata`

**Output:** ResNet50 con head adattata al GTSRB

---

### 🌙 Sera 7 — Training ResNet50 (fine-tuning)
- [ ] **Fase 2 — Fine-tuning:** sbloccare gli ultimi blocchi conv di ResNet50 e allenare con lr basso (5-10 epoche)
- [ ] Salvare modello finale in `experiments/exp_YYYYMMDD_HHMMSS_resnet50_ft/` con `config.json` + `model.keras` + `training_log.csv`
- [ ] Calcolare metriche su test set: accuracy, F1, confusion matrix
- [ ] Commit + push: `feat: ResNet50 fine-tuning completato`

**Nota stretch goal:** MobileNetV2 NON viene fatto qui — il checkpoint per la promozione è a fine Giorno 11

**Output:** ResNet50 finalizzata (CNN custom + ResNet50 = 2/3 modelli obbligatori pronti)

---

### 🌙 Sera 8 — Studio Vision Transformer (teoria + setup)
- [ ] Leggere/ripassare paper ViT (Dosovitskiy et al. 2020 — sezione architettura, abstract e Figura 1)
- [ ] Capire patch embedding, positional encoding, self-attention, CLS token
- [ ] Verificare che `transformers` di HuggingFace sia installata nell'env signsight
- [ ] Creare il notebook `notebooks/03_Training_ViT.ipynb`
- [ ] Cella di setup standard + caricamento dati (in formato compatibile con HF)
- [ ] Scrivere lo scheletro markdown del notebook

**Output:** chiarezza teorica + scheletro notebook pronto

---

### 🌙 Sera 9 — Training ViT (preparazione)
- [ ] Caricare il modello pre-trainato da HuggingFace:
  ```python
  from transformers import TFViTForImageClassification, ViTImageProcessor
  processor = ViTImageProcessor.from_pretrained("google/vit-base-patch16-224")
  model = TFViTForImageClassification.from_pretrained(
      "google/vit-base-patch16-224",
      num_labels=43,
      ignore_mismatched_sizes=True
  )
  ```
- [ ] **Importante:** il ViT richiede input 224×224 (mentre CNN/ResNet usano 64×64) → ridimensionare le immagini per il ViT
- [ ] Costruire una `tf.data.Dataset` adatta al ViT (input dict con `pixel_values`)
- [ ] Verificare con un forward pass su un batch piccolo che il modello accetti i dati senza errori

**Output:** ViT che riceve correttamente le immagini GTSRB

---

### 🌙 Sera 10 — Training ViT (training iniziale) + preparazione giornate
- [ ] Lanciare un training di prova (3-5 epoche) per verificare convergenza e tempi
- [ ] Stimare quanto tempo servirà per il training completo nel Giorno 11
- [ ] Salvare il modello iniziale in `experiments/exp_YYYYMMDD_HHMMSS_vit_init/`
- [ ] **Importante:** preparare il piano dei 6 giorni successivi, sapere cosa fare appena ti svegli
- [ ] Verificare che tutto sia su GitHub
- [ ] Commit + push: `wip: ViT training iniziale`

**Output:** ViT che inizia a imparare, tempi di training noti

---

## ☀️ GIORNI INTERI (giorni 11-16)

### ☀️ Giorno 11 — Completamento ViT + Evaluation D1 + 🔀 Checkpoint MobileNetV2
**Mattina (4h) — Completamento Notebook 3 (Training ViT)**
- [ ] Fine-tuning completo del ViT pre-trainato
- [ ] Salvare modello finale in `experiments/exp_YYYYMMDD_HHMMSS_vit/` con config, model, training_log
- [ ] Calcolare metriche su test set

**Pomeriggio (4h) — Notebook 4 (Evaluation D1)**
- [ ] Creare `notebooks/04_Evaluation_D1.ipynb`
- [ ] Caricare i 3 modelli salvati da `experiments/` (CNN custom, ResNet50, ViT)
- [ ] Calcolare metriche su test set per ciascuno: accuracy, F1 macro, precision/recall per classe
- [ ] Misurare # parametri, FLOPs (con `keras-flops` o stima manuale), tempo di inferenza per immagine
- [ ] Generare confusion matrix per ciascun modello → salvataggio in `results/figures/`
- [ ] Generare tabella comparativa → salvataggio in `results/tables/metrics_comparison.csv`
- [ ] Iniziare a scrivere la sezione D1 della relazione

**🔀 Checkpoint MobileNetV2:** se sei perfettamente in linea con il piano e ti restano almeno 4 ore di lavoro effettivo, promuovi MobileNetV2 a obbligatorio:
- [ ] Creare `notebooks/02b_Training_MobileNetV2.ipynb`
- [ ] Replicare lo schema di ResNet50 (feature extraction + fine-tuning)
- [ ] Salvare in `experiments/exp_YYYYMMDD_HHMMSS_mobilenetv2/`
- [ ] Aggiornare il README e Notebook 4 per includerlo nella tabella D1

- [ ] Commit + push: `feat: D1 completata`

**Output:** D1 chiusa al 100%, tabella comparativa pronta per la relazione

---

### ☀️ Giorno 12 — Evaluation D2 (Robustezza)
**Mattina (4h)**
- [ ] Creare `notebooks/05_Evaluation_D2.ipynb`
- [ ] Cella di setup standard + caricamento modelli da `experiments/`
- [ ] Implementare le **5 trasformazioni di degradazione** (come da proposta consegnata):
  1. **Variazioni di luminosità** (sovraesposizione + scarsa illuminazione)
  2. **Rotazioni** (es. ±15°, ±30°)
  3. **Sfocatura** (blur gaussiano)
  4. **Occlusioni parziali** (maschera random rettangolare)
  5. **Rumore gaussiano** (var configurabile)
- [ ] Salvare le funzioni in `src/augmentations.py` per riuso
- [ ] Generare i 5 test set degradati a partire dal test set originale

**Pomeriggio (4h)**
- [ ] Testare ognuno dei modelli (CNN custom, ResNet50, ViT) su ognuno dei 5 test set degradati → **3 × 5 = 15 esperimenti**
- [ ] Creare heatmap modello × degradazione con accuracy → `results/figures/robustness_heatmap.png`
- [ ] Salvare le predizioni in `results/predictions/`
- [ ] Analizzare quali classi sono più colpite da quale degradazione
- [ ] Iniziare a scrivere la sezione D2 della relazione
- [ ] Commit + push: `feat: D2 robustezza completata`

**Output:** D2 completa

---

### ☀️ Giorno 13 — Interpretabilità (D3)
**Mattina (4h)**
- [ ] Creare `notebooks/06_Evaluation_D3.ipynb`
- [ ] Cella di setup standard + caricamento modelli da `experiments/`
- [ ] Implementare Grad-CAM per CNN custom e ResNet50 (libreria `tf-keras-vis` o codice dal paper di Selvaraju et al. 2017)
- [ ] Salvare le funzioni in `src/interpretability.py`
- [ ] Generare Grad-CAM per i **4 criteri di selezione campioni** (come da proposta):
  1. Predizioni corrette ad alta confidenza
  2. Predizioni errate sulle classi più critiche emerse dalla matrice di confusione
  3. Predizioni sul test set degradato (confronto originale vs degradato)
  4. Casi di disaccordo tra modelli sullo stesso input

**Pomeriggio (4h)**
- [ ] Estrarre attention maps dal ViT (la libreria `transformers` le espone tramite `output_attentions=True`)
- [ ] Visualizzare le attention maps sui patch 16×16
- [ ] Confrontare visualmente Grad-CAM (CNN, ResNet50) vs attention maps (ViT) sugli stessi input
- [ ] Salvare le visualizzazioni in `results/figures/interpretability/`
- [ ] Iniziare a scrivere la sezione D3 della relazione
- [ ] Commit + push: `feat: D3 interpretabilità completata`

**🔀 Checkpoint mini-ViT da zero:** se sei perfettamente in linea con il piano e ti restano almeno 8 ore di lavoro effettivo, promuovi il mini-ViT da zero a obbligatorio:
- [ ] Creare `notebooks/03b_Training_MiniViT.ipynb`
- [ ] Implementare in `src/models/mini_vit.py`: patch embedding + positional encoding + 2-3 transformer blocks + CLS token + classification head
- [ ] Training su GTSRB (aspettativa: accuracy più bassa del ViT pre-trainato, ma è proprio quello il punto narrativo)
- [ ] Confronto con il ViT pre-trainato → si lega bene alla D1
- [ ] Aggiornare il README

**Output:** D3 completa con visualizzazioni; tutta la parte sperimentale del progetto è terminata

---

### ☀️ Giorno 14 — Buffer, pulizia notebook, eventuali ritardi recuperati
**Mattina (4h)**
- [ ] Pulizia di tutti i notebook: rimuovere celle inutili, aggiungere markdown esplicativi
- [ ] Verificare che ogni notebook abbia: titolo iniziale, descrizione dello scopo, sezioni interne riconoscibili (come da indicazioni prof)
- [ ] Verificare che ogni notebook giri da zero senza errori (Restart Kernel & Run All)
- [ ] Ottimizzare grafici per la relazione (font leggibili, colori coerenti tra notebook)

**Pomeriggio (4h)**
- [ ] Recupero di eventuali stretch goals NON ancora promossi (se hai saltato il checkpoint del Giorno 11 o 13)
- [ ] Verificare riproducibilità: clonare il repo in un'altra cartella e provare a far girare tutto da zero
- [ ] Aggiornare il README con eventuali stretch goals integrati durante il percorso
- [ ] Commit + push: `chore: pulizia e finalizzazione notebook`

**Output:** progetto sperimentale finalizzato, repo pronto per consegna

---

### ☀️ Giorno 15 — Relazione
**Mattina (4h)**
- [ ] Struttura della relazione (LaTeX o Word):
  1. Introduzione (scenario + obiettivi)
  2. Stato dell'arte (CNN, Transfer Learning, ViT) — breve
  3. Dataset e metodologia
  4. Esperimento D1 con risultati
  5. Esperimento D2 con risultati
  6. Esperimento D3 con risultati
  7. Discussione e conclusioni
  8. Riferimenti

**Pomeriggio (4h)**
- [ ] Scrivere introduzione, dataset, metodologia
- [ ] Inserire tabelle e grafici di D1
- [ ] Riferimenti bibliografici (ResNet, EfficientNet, ViT, Grad-CAM)

**Output:** prima metà della relazione

---

### ☀️ Giorno 16 — Slide + finalizzazione relazione
**Mattina (4h)**
- [ ] Completare la relazione (D2, D3, conclusioni)
- [ ] Rileggere tutto e correggere
- [ ] Esportare in PDF

**Pomeriggio (4h)**
- [ ] Creare presentazione (10-15 slide):
  1. Titolo + logo SignSight
  2. Scenario applicativo
  3. Le 3 domande di ricerca
  4. Dataset GTSRB
  5. Modelli confrontati
  6. Risultati D1 (tabella + grafico)
  7. Risultati D2 (heatmap robustezza)
  8. Risultati D3 (esempi Grad-CAM e attention maps)
  9. Conclusioni
  10. Sviluppi futuri / domande
- [ ] Backup finale di tutto: GitHub + PDF in locale
- [ ] **Rendere il repo pubblico** (se previsto dalla consegna)

**Output:** progetto completo e consegnabile 🎉

---

## ⚠️ Piano B — se rimani indietro

Il piano già adotta la **Strategia 2** (3 modelli obbligatori + 2 stretch goals promovibili). Se a fine Giorno 12 sei in ritardo:

1. **Niente promozioni stretch goals** ai checkpoint dei Giorni 11 e 13
2. **Ridurre le 5 trasformazioni di D2 a 3** — scegliere le più realistiche (es. luminosità + sfocatura + rumore), saltare rotazioni e occlusioni. Lo spieghi nella relazione.
3. **Limitare i campioni Grad-CAM** in D3 — 2 dei 4 criteri di selezione invece di tutti
4. **Sezione "discussione" della relazione più sintetica** — tieni il rigore ma riduci il word count

Meglio un progetto **completo e meno ricco** che uno ricco ma incompleto. **Non tagliare nulla che sia stato dichiarato nella proposta consegnata al prof** — le 3 domande di ricerca e i 4 criteri di D3 sono vincolanti.

---

## 📌 Regole d'oro

1. **Commit frequenti** (anche piccoli) — almeno uno per sera
2. **Push su GitHub a fine sessione** — il repo è il tuo backup
3. **Scrivi la relazione in parallelo, non alla fine** — annota risultati e osservazioni man mano
4. **Se un esperimento non converge, fissa un timer di 1 ora** — se non risolvi, passa avanti e torna dopo
5. **Non strafare la sera** — è meglio finire alle 23 lucidi che alle 2 sfatti

---

## 📂 File `.gitignore` consigliato (già implementato)

Il `.gitignore` effettivo del progetto (creato nella Sera 1) è il seguente:

```
# Dataset (troppo pesante per git, ma teniamo il file di istruzioni)
data/original/*
!data/original/DOWNLOAD_INSTRUCTIONS.md
data/processed/
*.zip
*.tar.gz

# Modelli salvati (pesanti) — convenzione experiments/exp_TIMESTAMP_nome/
*.h5
*.keras
*.ckpt
*.pth
experiments/*/model*
experiments/*/checkpoints/

# Python
__pycache__/
*.py[cod]
.ipynb_checkpoints/

# Ambienti virtuali
venv/
env/
.venv/

# macOS
.DS_Store
.AppleDouble
.LSOverride

# Editor
.vscode/
.idea/
*.swp

# Output grandi e log
results/large_outputs/
*.log
logs/
```

**Nota:** la riga `!data/original/DOWNLOAD_INSTRUCTIONS.md` è un'**eccezione**: tutto in `data/original/` è ignorato eccetto il file con le istruzioni di download, che invece deve essere su GitHub per riproducibilità.

---

**In bocca al lupo! 🚦🎯**
