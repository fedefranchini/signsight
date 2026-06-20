# SignSight

**Riconoscimento di cartelli stradali con CNN, Transfer Learning e Vision Transformer**

Progetto d'esame di **Deep Learning**, Corso di Laurea in Informatica Applicata e Data Analytics (IADA) — Università degli Studi di Cagliari.

## Le 3 domande di ricerca

1. **D1** — Quale approccio architetturale offre il miglior compromesso tra prestazioni e complessità nella classificazione di cartelli stradali?
2. **D2** — Quanto sono robusti i modelli a condizioni reali di guida?
3. **D3** — Cosa "vedono" i diversi modelli? Come si spiega la differenza di robustezza?

## Modelli confrontati

Il progetto confronta tre architetture di reti neurali per la classificazione di cartelli stradali.

- **CNN**: architettura progettata da zero, addestrata interamente sul GTSRB
- **ResNet50**: pre-trainata su ImageNet adattata tramite transfer learning
- **ViT**: Vision Transformer pre-trainato su ImageNet, adattato tramite transfer learning

Tempo permettendo, sono previsti anche confronti con MobileNetV2 (per 
valutare il trade-off tra accuracy e efficienza su dispositivi edge) e un 
Vision Transformer implementato da zero (per analizzare le differenze con 
la versione pre-addestrata).

## Dataset

- **Nome dataset**: **GTSRB — German Traffic Sign Recognition Benchmark**
- **Fonte ufficiale**:  https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign
- **Dimensione**: ~640 MB
- **Contenuto**: `43` classi di cartelli stradali tedeschi, ~50000 immagini

Per le istruzioni di download vedere `data/original/DOWNLOAD_INSTRUCTIONS.md`.

## Setup ambiente

L'ambiente di sviluppo è basato su conda con Python 3.11. Le dipendenze 
sono elencate in `requirements.txt`.

```bash
conda create -n signsight python=3.11
conda activate signsight
pip install -r requirements.txt
```

## Struttura del progetto

```
signsight/
├── assets/          # Logo, slide, materiali di presentazione
├── data/
│   ├── original/    # Dataset GTSRB scaricato (gitignored, vedi DOWNLOAD_INSTRUCTIONS.md)
│   └── processed/   # Dati pre-processati (gitignored)
├── docs/            # Documenti di pianificazione (piano del progetto, todolist)
├── experiments/     # Una sottocartella per ogni run di training
├── notebooks/       # Notebook Jupyter del progetto
├── results/         # Risultati finali
│   ├── figures/     # Grafici e visualizzazioni
│   ├── tables/      # Tabelle comparative
│   └── predictions/ # Predizioni dei modelli
├── src/             # Codice riutilizzato dai notebook
├── README.md
├── requirements.txt
└── .gitignore
```

Il progetto segue le indicazioni di organizzazione fornite nel corso (struttura cartelle, naming degli esperimenti, separazione training/evaluation).

## Ordine di esecuzione

I notebook devono essere eseguiti nel seguente ordine numerico:

1. `00_Preprocessing.ipynb` — analisi e preparazione del dataset
2. `01_Training_CNN_Custom.ipynb` — addestramento CNN custom
3. `02_Training_ResNet50.ipynb` — addestramento ResNet50
4. `03_Training_ViT.ipynb` — addestramento ViT
5. `04_Evaluation_D1.ipynb` — confronto modelli (D1)
6. `05_Evaluation_D2.ipynb` — analisi robustezza (D2)
7. `06_Evaluation_D3.ipynb` — interpretabilità (D3)

I modelli addestrati vengono salvati in `experiments/`, i risultati finali in `results/`.

## Dettagli tecnologici

- **Framework**: Keras 3.14 / TensorFlow 2.18
- **Editor**: VS Code con estensioni Python + Jupyter
- **Linguaggio**: Python 3.11
- **Versionamento**: Git + GitHub

Il progetto è sviluppato in locale su MacBook Pro M4 con tensorflow-metal per l'accelerazione GPU.

## Autore

Federico Franchini — Università degli Studi di Cagliari