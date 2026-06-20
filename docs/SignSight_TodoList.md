# 📋 SignSight — To-Do List Giornaliera

**Progetto:** Riconoscimento di cartelli stradali con CNN, Transfer Learning e Vision Transformer
**Tempo disponibile:** 10 sere (~3h ciascuna) + 6 giorni interi (~8h ciascuno) = ~78 ore
**Strategia:** sere = sviluppo modulare e leggero · giorni interi = training pesante e scrittura
**Framework:** Keras 3.14 / TensorFlow 2.18
**Ambiente:** Locale su Mac M4 con `tensorflow-metal` · conda env `signsight` · VS Code
**Versione del piano:** A — Snella (3 modelli obbligatori: CNN custom, ResNet50, ViT pre-trainato + stretch goals)
**Deliverable finali:** Notebooks + relazione PDF + slide

---

## 🗓️ Calendario di massima

| Giorni | Tipologia | Focus |
|--------|-----------|-------|
| 1-10 | Sere (3h) | Setup, EDA, CNN custom, Transfer Learning |
| 11-16 | Giorni interi (8h) | ViT, robustezza, interpretabilità, relazione, slide |

---

## 🌙 SERE (giorni 1-10)

### 🌙 Sera 1 — Setup ambiente locale (Mac M4) — ✅ FATTO
- [x] Clonare environment `deep_learning` in `signsight` con conda
- [x] Verificare che TensorFlow 2.18 + tensorflow-metal vedano la GPU Apple Silicon
- [x] Registrare kernel Jupyter `Python (signsight)` per VS Code
- [x] Creare cartella progetto in `~/Projects/signsight` e collegarla a GitHub
- [x] Decidere versione del piano (snella vs originale) → Scelta: **A snella con ResNet50**
- [ ] Creare struttura sottocartelle (`assets/`, `data/`, `experiments/`, `notebooks/`, `results/`, `src/`)
- [ ] Creare `.gitignore`, `README.md`, `requirements.txt`
- [ ] Creare i 6 notebook vuoti con kernel corretto
- [ ] Primo commit + push su GitHub

**Output:** ambiente pronto, repo con struttura base

---

### 🌙 Sera 2 — Dataset e EDA (parte 1)
- [ ] Scaricare GTSRB da Kaggle e caricarlo su Drive
- [ ] Aprire `00_EDA_Preprocessing.ipynb`
- [ ] Caricare il dataset e contare immagini per classe
- [ ] Visualizzare 5-10 campioni casuali per ogni classe
- [ ] Plottare distribuzione delle classi (istogramma)
- [ ] Salvare 2-3 grafici in `results/eda/`

**Output:** prime statistiche e visualizzazioni del dataset

---

### 🌙 Sera 3 — EDA (parte 2) e preprocessing
- [ ] Analizzare dimensioni medie/minime/massime delle immagini
- [ ] Decidere risoluzione target (es. 32x32 o 64x64)
- [ ] Implementare pipeline di preprocessing: resize, normalizzazione, conversione in tensori
- [ ] Splittare in train/val/test (se non già splittato)
- [ ] Salvare la pipeline come funzione riutilizzabile
- [ ] Commit + push

**Output:** dataset pronto per training, pipeline modulare

---

### 🌙 Sera 4 — CNN custom (architettura)
- [ ] Aprire `01_CNN_Custom.ipynb`
- [ ] Progettare prima architettura: 2-3 blocchi Conv + Pool + Dense
- [ ] Implementare in Keras (Sequential o Functional API)
- [ ] Aggiungere callbacks: EarlyStopping, ReduceLROnPlateau
- [ ] Fare un training di prova (5 epoche) per verificare che funzioni

**Output:** CNN che gira, anche se non ancora ottimizzata

---

### 🌙 Sera 5 — CNN custom (training e tuning)
- [ ] Training completo della CNN (30-50 epoche)
- [ ] Provare varianti: più filtri, BatchNorm, Dropout
- [ ] Confrontare 2-3 varianti su validation accuracy
- [ ] Salvare il modello migliore in `models/cnn_best.h5`
- [ ] Plottare loss curves e accuracy curves
- [ ] Calcolare metriche su test set: accuracy, F1, confusion matrix
- [ ] Commit + push

**Output:** CNN custom finalizzata con risultati

---

### 🌙 Sera 6 — Transfer Learning ResNet50 (feature extraction)
- [ ] Aprire `02_Transfer_Learning.ipynb`
- [ ] Caricare ResNet50 pre-trainata (`tf.keras.applications.ResNet50` con `weights="imagenet"`)
- [ ] Adattare input shape al dataset GTSRB (es. 64×64 o 96×96)
- [ ] Sostituire l'ultimo layer denso con classificatore a 43 classi
- [ ] **Fase 1 — Feature extraction:** congelare i layer base, allenare solo il classificatore (10-15 epoche)
- [ ] Salvare modello intermedio, plot e metriche
- [ ] Commit + push

**Output:** ResNet50 con head adattata al GTSRB

---

### 🌙 Sera 7 — Transfer Learning ResNet50 (fine-tuning) e confronto D1
- [ ] **Fase 2 — Fine-tuning:** sbloccare gli ultimi blocchi conv e allenare con lr basso (5-10 epoche)
- [ ] Salvare modello finale, plot e metriche su test set
- [ ] Creare tabella di confronto preliminare: CNN custom vs ResNet50 (accuracy, F1, # parametri, tempo training, tempo inferenza)
- [ ] **Stretch goal (opzionale):** se sei in anticipo, fare la stessa procedura con MobileNetV2 per confronto edge-vs-server
- [ ] Commit + push

**Output:** D1 parzialmente completata (manca solo ViT)

---

### 🌙 Sera 8 — Studio Vision Transformer (teoria + setup)
- [ ] Leggere/ripassare paper ViT (sezione architettura, abstract e Figura 1)
- [ ] Capire patch embedding, positional encoding, self-attention, CLS token
- [ ] Decidere il ViT pre-trainato da usare (consigliato: `google/vit-base-patch16-224` da HuggingFace)
- [ ] Aprire `03_Vision_Transformer.ipynb` e scrivere lo scheletro markdown
- [ ] Verificare che la libreria `transformers` sia installata nell'env signsight

**Output:** chiarezza su cosa implementare nelle prossime sere

---

### 🌙 Sera 9 — ViT pre-trainato (preparazione)
- [ ] Caricare il modello pre-trainato da HuggingFace (`TFViTModel` o `TFViTForImageClassification`)
- [ ] Adattare il classification head a 43 classi GTSRB
- [ ] Preparare il `image_processor` di HuggingFace per il preprocessing immagini (resize 224×224, normalizzazione)
- [ ] Verificare che la pipeline dati arrivi al modello senza errori (forward pass su un batch piccolo)

**Output:** ViT che riceve correttamente le immagini GTSRB

---

### 🌙 Sera 10 — ViT pre-trainato (training iniziale) + preparazione giornate
- [ ] Lanciare un training di prova (3-5 epoche) per verificare convergenza e tempi
- [ ] Stimare quanto tempo servirà per il training completo nel Giorno 11
- [ ] **Importante:** preparare il piano dei 6 giorni successivi, sapere cosa fare appena ti svegli
- [ ] Verificare che tutto sia su GitHub
- [ ] Commit + push

**Output:** ViT che inizia a imparare, tempi di training noti

---

## ☀️ GIORNI INTERI (giorni 11-16)

### ☀️ Giorno 11 — ViT pre-trainato + chiusura D1
**Mattina (4h)**
- [ ] Fine-tuning completo del ViT pre-trainato (HuggingFace `transformers`)
- [ ] Salvare modello e metriche su test set
- [ ] Generare confusion matrix per il ViT

**Pomeriggio (4h)**
- [ ] **Tabella comparativa finale di D1**: CNN custom, ResNet50, ViT pre-trainato (3 modelli)
- [ ] Colonne: accuracy, F1 macro, # parametri, FLOPs, tempo training, tempo inferenza
- [ ] Generare tutti i grafici di D1: loss curves, accuracy curves, confusion matrices
- [ ] Iniziare a scrivere la sezione D1 della relazione (introduzione + tabelle)
- [ ] Commit + push

**Output:** D1 chiusa al 100%

---

### ☀️ Giorno 12 — Robustezza (D2)
**Mattina (4h)**
- [ ] Aprire `04_Robustezza.ipynb`
- [ ] Implementare 5 trasformazioni di degradazione su immagini:
  - Blur gaussiano (sfocatura)
  - Riduzione luminosità (notte)
  - Rumore gaussiano
  - Occlusione parziale (mask random)
  - Compressione JPEG aggressiva
- [ ] Generare test set degradati per ogni trasformazione

**Pomeriggio (4h)**
- [ ] Testare ogni modello (CNN custom, ResNet50, ViT) su ogni test set degradato → **3 × 5 = 15 esperimenti**
- [ ] Creare heatmap modello × degradazione con accuracy
- [ ] Analizzare classi più colpite
- [ ] Iniziare a scrivere la sezione D2 della relazione
- [ ] Commit + push

**Output:** D2 completa

---

### ☀️ Giorno 13 — Interpretabilità (D3)
**Mattina (4h)**
- [ ] Aprire `05_Interpretabilita.ipynb`
- [ ] Implementare Grad-CAM per CNN custom e ResNet50 (libreria `tf-keras-vis` o codice da paper)
- [ ] Generare Grad-CAM per i 4 criteri di selezione campioni:
  - Predizioni corrette ad alta confidenza
  - Predizioni errate su classi critiche
  - Predizioni su test set degradato (originale vs degradato)
  - Casi di disaccordo tra modelli

**Pomeriggio (4h)**
- [ ] Estrarre attention maps dal ViT (la libreria `transformers` le espone)
- [ ] Visualizzare le attention maps sui patch
- [ ] Confrontare visualmente Grad-CAM (CNN, ResNet50) vs attention maps (ViT) sugli stessi input
- [ ] Sintesi finale dei risultati delle 3 domande (in chiusura del notebook)
- [ ] Iniziare a scrivere la sezione D3 della relazione
- [ ] Commit + push

**Output:** D3 completa con visualizzazioni; tutta la parte sperimentale del progetto è terminata

---

### ☀️ Giorno 14 — Buffer / Stretch goals / Pulizia notebook
**Mattina (4h) — scegli in base al tempo disponibile**

Opzione A — Se sei perfettamente in linea:
- [ ] Pulizia di tutti i notebook: rimuovere celle inutili, aggiungere markdown esplicativi
- [ ] Verificare che ogni notebook giri da zero senza errori (Restart Kernel & Run All)
- [ ] Ottimizzare grafici per la relazione (font leggibili, colori coerenti)

Opzione B — Stretch goal 1 (consigliata se hai 4+ ore avanzanti):
- [ ] Aggiungere **MobileNetV2** come secondo modello transfer learning nel Notebook 2
- [ ] Aggiungere riga nella tabella D1 e nella heatmap D2

Opzione C — Stretch goal 2 (ambizioso):
- [ ] Implementare **mini-ViT da zero** nel Notebook 3 (patch embedding + transformer blocks)
- [ ] Training di prova e confronto con ViT pre-trainato

**Pomeriggio (4h)**
- [ ] Comunque: rifinitura notebook
- [ ] Verificare riproducibilità: clonare il repo in un'altra cartella e provare a far girare tutto
- [ ] Commit + push finale del codice

**Output:** progetto sperimentale finalizzato, eventuali stretch goals aggiunti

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
- [ ] Backup finale di tutto: GitHub, Drive, PDF in locale
- [ ] **Rendere il repo pubblico** (se previsto dalla consegna)

**Output:** progetto completo e consegnabile 🎉

---

## ⚠️ Piano B — se rimani indietro

Il piano attuale è già nella versione "snella" (3 modelli obbligatori). Se a fine giorno 12 sei comunque in ritardo:

1. **Niente stretch goals** (MobileNetV2 e mini-ViT da zero diventano "no go")
2. **Ridurre tipi di degradazione in D2** — passa da 5 a 3 (blur, rumore, luminosità)
3. **Limitare campioni Grad-CAM** — 2 categorie invece di 4
4. **Sezione "discussione" della relazione più sintetica** — tieni il rigore ma riduci il word count

Meglio un progetto **completo e meno ricco** che uno ricco ma incompleto.

---

## 📌 Regole d'oro

1. **Commit frequenti** (anche piccoli) — almeno uno per sera
2. **Push su GitHub a fine sessione** — il repo è il tuo backup
3. **Scrivi la relazione in parallelo, non alla fine** — annota risultati e osservazioni man mano
4. **Se un esperimento non converge, fissa un timer di 1 ora** — se non risolvi, passa avanti e torna dopo
5. **Non strafare la sera** — è meglio finire alle 23 lucidi che alle 2 sfatti

---

## 📂 File `.gitignore` consigliato

```
# Dataset (troppo pesante)
data/
*.zip
*.tar.gz

# Modelli salvati (troppo pesanti)
models/*.h5
models/*.pth
models/*.ckpt

# Output Python
__pycache__/
*.pyc
.ipynb_checkpoints/

# Sistema
.DS_Store
.vscode/
.idea/

# Risultati grandi
results/large_outputs/
```

---

**In bocca al lupo! 🚦🎯**
