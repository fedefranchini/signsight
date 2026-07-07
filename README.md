<p align="center">
  <img src="assets/logo_signsight.png" alt="SignSight logo" width="240"/>
</p>

<p align="center">
<b>SignSight</b> — confronto tra CNN, ResNet50 e Vision Transformer per il riconoscimento di cartelli stradali sul dataset GTSRB.
</p>

---

## Indice

- [Descrizione](#descrizione)
- [Domande di ricerca](#domande-di-ricerca)
- [Struttura della repository](#struttura-della-repository)
- [Materiali esterni](#materiali-esterni)
- [Installazione ambiente e dataset](#installazione-ambiente-e-dataset)
- [Struttura del dataset](#struttura-del-dataset)
- [Ordine di esecuzione dei notebook](#ordine-di-esecuzione-dei-notebook)
- [`00_preprocessing.ipynb`](#00_preprocessingipynb)
- [`01a_exploration_CNN.ipynb`](#01a_exploration_cnnipynb)
- [`01b_final_CNN.ipynb`](#01b_final_cnnipynb)
- [`02a_exploration_ResNet50.ipynb`](#02a_exploration_resnet50ipynb)
- [`02b_final_ResNet50.ipynb`](#02b_final_resnet50ipynb)
- [`03a_exploration_ViTcustom.ipynb`](#03a_exploration_vitcustomipynb)
- [`03b_final_ViTcustom.ipynb`](#03b_final_vitcustomipynb)
- [`04_training_ViTpretrained.ipynb`](#04_training_vitpretrainedipynb)
- [`05_evaluation_D1.ipynb`](#05_evaluation_d1ipynb)
- [`06_evaluation_D2.ipynb`](#06_evaluation_d2ipynb)
- [`07_interpretability_D3.ipynb`](#07_interpretability_d3ipynb)
- [`08_ensemble.ipynb`](#08_ensembleipynb)
- [Team](#team)
- [Acknowledgements](#acknowledgements)
- [Licenza](#licenza)

---

## Descrizione

SignSight nasce per rispondere a una domanda concreta nel contesto dei sistemi di assistenza alla guida (ADAS): quale architettura di rete neurale conviene usare per riconoscere i segnali stradali? Il progetto confronta quattro modelli molto diversi tra loro, una CNN  progettata da zero, una ResNet50 pre-addestrata su ImageNet e messa a punto tramite fine-tuning, un Vision Transformer addestrato interamente da zero, e un Vision Transformer pre-addestrato — sul dataset GTSRB (German Traffic Sign Recognition Benchmark), 43 classi di cartelli stradali tedeschi.

Il confronto non si ferma alla semplice accuratezza di classificazione: vengono analizzati anche la complessità computazionale (numero di parametri, tempo di training e di inferenza), la robustezza a condizioni realistiche di guida (sfocatura, rumore, occlusioni parziali, rotazioni, variazioni di luminosità), la capacità dei modelli di riconoscere le proprie incertezze tramite tecniche di uncertainty quantification, e l'interpretabilità delle decisioni tramite Grad-CAM e attention maps. Infine, le predizioni dei quattro modelli vengono combinate in un semplice ensemble.

L'intero progetto è organizzato in notebook Jupyter, dal preprocessing dei dati fino alla valutazione finale. Per ciascuna architettura (CNN, ResNet50, Mini-ViT) è disponibile un notebook di **esplorazione** (i vari esperimenti condotti prima di arrivare alla configurazione finale) e un notebook con il **modello finale** (il solo esperimento selezionato, riaddestrato con lo split corretto).

---

## Domande di ricerca

Il progetto è guidato da tre domande di ricerca, ciascuna affrontata in un notebook di valutazione dedicato:

- **D1 — Efficienza.** Quale architettura offre il miglior compromesso tra prestazioni e complessità? → risposta in `05_evaluation_D1.ipynb`, tramite confronto quantitativo di accuratezza, F1 macro, tempo di training/inferenza e numero di parametri sul test set.
- **D2 — Robustezza e incertezza.** Quanto sono robusti i modelli a condizioni reali di guida, e sanno riconoscere l'incertezza? → risposta in `06_evaluation_D2.ipynb`, applicando degradazioni sintetiche (blur, rumore, occlusione, rotazione, luminosità) e stimando l'incertezza predittiva con Monte Carlo Dropout.
- **D3 — Interpretabilità.** Cosa "guardano" i modelli quando decidono? → risposta in `07_interpretability_D3.ipynb`, tramite Grad-CAM (modelli convoluzionali) e mappe di attenzione CLS→patch (modelli transformer).

Un ulteriore approfondimento, la combinazione dei quattro modelli in un ensemble, è in `08_ensemble.ipynb`.

---

## Struttura della repository

```
signsight/
├── assets/              # Logo, slide, materiali di presentazione
├── data/
│   ├── original/        # Dataset GTSRB scaricato (gitignored)
│   └── processed/       # Dati pre-processati, pronti per il training (gitignored)
├── experiments/         # Una sottocartella per ogni run di training (pesi, log, config)
├── notebooks/           # Notebook Jupyter del progetto (vedi sezioni dedicate sotto)
├── results/
│   └──  figures/        # Grafici, diagrammi, matrici di confusione, predizioni salvate
├── src/                 # Codice condiviso tra i notebook (layer custom del Vision Transformer)
├── README.md
├── requirements.txt     # Librerie utilizzate
└── .gitignore           # File e cartelle escluse dal repository Git
```

---

## Materiali esterni

Il dataset GTSRB e i pesi dei modelli addestrati (`experiments/*/model.keras`) **non sono inclusi nel repository**, perché troppo pesanti per Git (vedi `.gitignore`):

- il dataset va scaricato seguendo le istruzioni nella sezione [Installazione ambiente e dataset](#installazione-ambiente-e-dataset);
- i modelli non hanno un link di download separato: si rigenerano eseguendo i notebook di training nell'ordine sotto indicato.

---

## Installazione ambiente e dataset

### Ambiente

**Opzione A — da terminale (conda, consigliato)**
```bash
conda create -n signsight python=3.11
conda activate signsight
pip install -r requirements.txt
```

**Opzione B — senza terminale**
- **Anaconda Navigator**: scheda *Environments* → crea un nuovo ambiente `signsight` con Python 3.11 → apri un terminale sull'ambiente dalla stessa schermata e lancia `pip install -r requirements.txt`.
- **VS Code**: `Cmd/Ctrl+Shift+P` → *Python: Create Environment* → *Conda* → Python 3.11 → seleziona `requirements.txt` quando richiesto per installare automaticamente le dipendenze.

> **Attenzione (Apple Silicon / tensorflow-metal)**: `requirements.txt` include `keras-hub` (necessario per il ViT pre-trainato in `04_training_ViTpretrained.ipynb`), ma `keras-hub` può tirare come dipendenza `tensorflow-text`, che forza l'upgrade di TensorFlow e **rompe tensorflow-metal** (errore `dlopen` su `libmetal_plugin.dylib`, l'import di `tensorflow` fallisce). Se succede: disinstallare `tensorflow-text` e reinstallare `tensorflow==2.18.0 ml-dtypes==0.4.1 tensorboard==2.18.0`. L'avviso "keras-hub requires tensorflow-text" a quel punto è innocuo (serve solo per l'NLP, non per il ViT usato qui). Evitare inoltre la *mixed precision* con il ViT pre-trainato: può causare instabilità con lo stack Metal.

### Dataset

**Opzione A — da browser (senza terminale)**
1. Apri il link Kaggle: https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign
2. Effettua il login con il tuo account Kaggle
3. Clicca su **Download** → **Download dataset as zip**
4. Estrai l'archivio scaricato dentro la cartella `data/original/` del progetto

**Opzione B — da terminale (Kaggle API)**
```bash
pip install kaggle
# genera un token da https://www.kaggle.com/settings → "Create New Token"
# scarica kaggle.json e posizionalo in ~/.kaggle/kaggle.json
chmod 600 ~/.kaggle/kaggle.json

kaggle datasets download -d meowmeowmeowmeowmeow/gtsrb-german-traffic-sign -p data/original --unzip
```

**Verifica** (in entrambi i casi):
```bash
ls data/original/Train/ | wc -l
```
L'output atteso è `43`.

---

## Struttura del dataset

**GTSRB — German Traffic Sign Recognition Benchmark**: ~640 MB, ~52.000 immagini, 43 classi di cartelli stradali tedeschi.

Dopo il download, `data/original/` contiene:
```
data/original/
├── Train/               # Immagini di training, una sottocartella per classe (0-42)
├── Test/                # Immagini di test
├── Meta/                # Immagine rappresentativa per ciascuna delle 43 classi
├── Train.csv            # Path immagine + ClassId per il training set
├── Test.csv             # Path immagine + ClassId per il test set
└── Meta.csv             # Metadati per classe (forma, colore, dimensione segnale)
```

Il notebook `00_preprocessing.ipynb` analizza i dati, applica lo split **a livello di track** (`GroupShuffleSplit` stratificato per classe — ogni cartello fisico è ripreso in una sequenza di ~30 fotogrammi consecutivi, quindi lo split avviene per traccia e non per singola immagine, per evitare che frame quasi identici finiscano sia in train sia in val/test), e salva gli array pre-processati in `data/processed/`:

```
data/processed/
├── X_train.npy / y_train.npy           # Training set, 48×48
├── X_val.npy   / y_val.npy             # Validation set, 48×48
├── X_test.npy  / y_test.npy            # Test set, 48×48
└── X_train_resnet.npy / X_val_resnet.npy   # Versioni a 224×224 per ResNet50 e ViT pre-trainato
```

---

## Ordine di esecuzione dei notebook

```
00_preprocessing.ipynb                       # EDA, split per traccia, salvataggio .npy
   │
   ├── 01a_exploration_CNN.ipynb              # CNN custom: esperimenti esplorativi
   │     └── 01b_final_CNN.ipynb              # CNN custom: modello finale (split corretto)
   ├── 02a_exploration_ResNet50.ipynb         # ResNet50: Feature Extraction + Fine-Tuning esplorativi
   │     └── 02b_final_ResNet50.ipynb         # ResNet50: modello finale (split corretto)
   ├── 03a_exploration_ViTcustom.ipynb        # Mini-ViT: esperimenti esplorativi
   │     └── 03b_final_ViTcustom.ipynb        # Mini-ViT: modello finale (split corretto)
   └── 04_training_ViTpretrained.ipynb        # ViT pre-trainato: Feature Extraction + Fine-Tuning
         │
         ├── 05_evaluation_D1.ipynb              # D1: confronto accuratezza / complessità
         │     └── 08_ensemble.ipynb                # Ensemble sui 4 modelli
         ├── 06_evaluation_D2.ipynb              # D2: robustezza + incertezza
         └── 07_interpretability_D3.ipynb        # D3: interpretabilità (Grad-CAM / attention)
```

I notebook `01a`/`02a`/`03a` documentano il percorso esplorativo (più esperimenti a confronto, incluse le run condotte prima della correzione dello split); i corrispondenti `01b`/`02b`/`03b` riaddestrano **solo** la configurazione finale selezionata con lo split per traccia corretto, e sono la fonte autorevole dei modelli usati nei notebook di valutazione (05-08).

**Tempi di esecuzione indicativi** (Apple M4, GPU via tensorflow-metal): i notebook `*_exploration_*` (01a/02a/03a) eseguono più esperimenti in sequenza e richiedono complessivamente da qualche decina di minuti (CNN) a un paio d'ore (ResNet50); i corrispondenti `*_final_*` (01b/02b/03b) riaddestrano una sola configurazione e sono più rapidi. `04_training_ViTpretrained.ipynb` resta il più lento del gruppo (diverse ore, Feature Extraction + Fine-Tuning del ViT-Base/16). I notebook di valutazione (05-08) sono rapidi (pochi minuti), a parte il Monte Carlo Dropout in `06_evaluation_D2.ipynb` che richiede più passaggi forward per modello.

---

## `00_preprocessing.ipynb`

- **Input:** `data/original/` (Train.csv, Test.csv, immagini)
- **Output:** `data/processed/*.npy`
- **Implementa:** analisi esplorativa del dataset, split a livello di track, resize e normalizzazione delle immagini

---

## `01a_exploration_CNN.ipynb`

- **Input:** `data/processed/X_train.npy, y_train.npy, X_val.npy, y_val.npy`
- **Output:** una sottocartella in `experiments/` per ciascun esperimento esplorativo + curve di training
- **Implementa:** confronto di più configurazioni della CNN custom (baseline, `GlobalAveragePooling`, data augmentation, combinata) per selezionare la configurazione finale

---

## `01b_final_CNN.ipynb`

- **Input:** `data/processed/X_train.npy, y_train.npy, X_val.npy, y_val.npy` (split per traccia)
- **Output:** modello in `experiments/exp_20260702_201001_cnn_custom_combined/model.keras` + log di training
- **Implementa:** riaddestramento della configurazione finale (GAP + Data Augmentation) con lo split per traccia corretto

---

## `02a_exploration_ResNet50.ipynb`

- **Input:** `data/processed/X_train_resnet.npy` (224×224) + label
- **Output:** una sottocartella in `experiments/` per ciascun esperimento (Feature Extraction, Fine-Tuning)
- **Implementa:** transfer learning in due fasi — Feature Extraction (backbone congelato) e Fine-Tuning (blocco `conv5_x` sbloccato) — a confronto

---

## `02b_final_ResNet50.ipynb`

- **Input:** `data/processed/X_train_resnet.npy` (224×224) + label (split per traccia)
- **Output:** modello in `experiments/exp_20260702_211741_resnet50_ft_224/`
- **Implementa:** riaddestramento della configurazione finale (Feature Extraction + Fine-Tuning a 224×224) con lo split per traccia corretto

---

## `03a_exploration_ViTcustom.ipynb`

- **Input:** `data/processed/X_train.npy` (48×48) + label
- **Output:** una sottocartella in `experiments/` per ciascun esperimento
- **Implementa:** implementazione da zero di un Vision Transformer (patch embedding, self-attention, token CLS) e confronto di più configurazioni di training

---

## `03b_final_ViTcustom.ipynb`

- **Input:** `data/processed/X_train.npy` (48×48) + label (split per traccia)
- **Output:** modello in `experiments/exp_20260703_171528_vit_adamw_warmup/`
- **Implementa:** riaddestramento della configurazione finale (Mini-ViT, AdamW + warmup cosine decay) con lo split per traccia corretto

---

## `04_training_ViTpretrained.ipynb`

- **Input:** `data/processed/X_train_resnet.npy` (224×224) + label
- **Output:** modello in `experiments/exp_*_vit_pretrained_fine_tuning/`
- **Implementa:** caricamento del backbone ViT-Base/16 pre-trainato (keras-hub) e fine-tuning degli ultimi blocchi transformer, con lo split per traccia corretto

---

## `05_evaluation_D1.ipynb`

- **Input:** i 4 modelli addestrati + `data/processed/X_test.npy, y_test.npy`
- **Output:** grafici/tabelle in `results/figures/d1_*`, predizioni `.npy` dei 4 modelli (usate anche da `08_ensemble.ipynb`)
- **Implementa:** valutazione comparativa sul test set (accuracy, F1, tempo di training/inferenza, tradeoff parametri)

---

## `06_evaluation_D2.ipynb`

- **Input:** i 4 modelli addestrati + test set
- **Output:** grafici in `results/figures/d2a_*` e `d2b_*`, entropie MC Dropout salvate (`*_uncertainty.npy`, usate anche da `07_interpretability_D3.ipynb`)
- **Implementa:** degradazioni sintetiche (blur, rumore, occlusione, rotazione, luminosità) e quantificazione dell'incertezza tramite MC Dropout, con curva Accuracy-Coverage

---

## `07_interpretability_D3.ipynb`

- **Input:** i 4 modelli addestrati + esempi dal test set + entropie salvate da `06_evaluation_D2.ipynb`
- **Output:** grafici in `results/figures/d3_*`
- **Implementa:** Grad-CAM (modelli convoluzionali) e mappe di attenzione (transformer) su più scenari: predizioni corrette, errori su classi critiche, input degradato, disaccordo tra modelli, e un confronto bonus tra bassa e alta incertezza MC Dropout

---

## `08_ensemble.ipynb`

- **Input:** le predizioni `.npy` dei 4 modelli, salvate da `05_evaluation_D1.ipynb`
- **Output:** `results/figures/ensemble_confronto.png`
- **Implementa:** aggregazione delle predizioni dei 4 modelli tramite voto di maggioranza (`scipy.stats.mode`)

---

## Team

| Nome | GitHub |
|---|---|
| Federico Franchini | [fedefranchini](https://github.com/fedefranchini) |

---

## Acknowledgements

Questo progetto è stato realizzato da Federico Franchini, nell'ambito dell'insegnamento Deep Learning, annualità 2026, erogato dal Corso di Laurea in Informatica Applicata e Data Analytics (IADA) dell'Università degli Studi di Cagliari.

---