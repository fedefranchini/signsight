# 🚦 SignSight

## Riconoscimento di cartelli stradali con CNN, Transfer Learning e Vision Transformer

**Corso:** Deep Learning
**Università:** Università degli Studi di Cagliari — Corso di Laurea in Informatica Applicata e Data Analytics (IADA)

---

## 1. Scenario e Obiettivo

Si considera un sistema di assistenza alla guida in cui una videocamera di bordo acquisisce immagini della strada durante la marcia. Poiché i cartelli stradali possono apparire in condizioni eterogenee, il loro riconoscimento automatico e affidabile è una sfida per la sicurezza. Si propone un sistema basato sul deep learning che analizza l'immagine di un cartello e ne predice la categoria, confrontando approcci architetturali diversi per individuare la soluzione più accurata e robusta.

---

## 2. Le Tre Domande di Ricerca

### D1 — Quale approccio architetturale offre il miglior compromesso tra prestazioni e complessità nella classificazione di cartelli stradali?

L'obiettivo è confrontare diverse architetture di deep learning sul dataset in condizioni standard, per determinarne il miglior compromesso tra accuratezza e complessità. Sono incluse attività di preprocessing, addestramento, validazione e test.

**Modelli confrontati (nei notebook, non dichiarati nel titolo della domanda):**

| Modello | Tipo | Stato | Note |
|---------|------|-------|------|
| CNN Custom | Costruita da zero | ✅ Obbligatorio | Architettura progettata manualmente, sperimentazione su profondità, filtri, dropout, batch normalization |
| ResNet50 | Transfer Learning | ✅ Obbligatorio | Pesi pre-trainati su ImageNet, fine-tuning. Architettura citata nelle slide del corso |
| ViT pre-trainato | Vision Transformer | ✅ Obbligatorio | Fine-tuning da HuggingFace transformers |
| MobileNetV2 | Transfer Learning | ⭐ Stretch goal | Architettura leggera per edge/mobile, narrativa "modello da bordo veicolare". Aggiunta se a metà progetto si è in anticipo |
| Mini-ViT | Vision Transformer (da zero) | ⭐ Stretch goal | Implementazione semplificata di patch embedding, self-attention, classification token. Aggiunta se si è in anticipo |

**Metriche:** accuracy bilanciata, F1-score (macro), numero di parametri, FLOPs, tempo di inferenza, curve di training.

---

### D2 — Quanto sono robusti i modelli a condizioni reali di guida?

L'obiettivo è verificare se i modelli rimangono affidabili con immagini simili a quelle acquisite in condizioni di guida reali. Sono applicate trasformazioni alle immagini che simulano scenari concreti: variazioni di luminosità dovute a sovraesposizione solare o scarsa illuminazione notturna, rotazioni causate da videocamera non allineata o da cartelli inclinati per usura, sfocatura indotta dall'alta velocità o da condizioni meteorologiche avverse quali pioggia e nebbia, occlusioni parziali dovute ad adesivi, vegetazione o cartelli sovrapposti, e rumore introdotto da sensori di bassa qualità. Le prestazioni vengono confrontate tra test set originale e test set modificato tramite metriche di classificazione, al fine di quantificare l'effettiva affidabilità dei modelli in contesti non ideali.

**Output atteso:** heatmap modello × tipo di degradazione con valori di accuracy, analisi del calo per classe.

---

### D3 — Cosa "vedono" i diversi modelli? Come si spiega la differenza di robustezza?

L'obiettivo è interpretare e spiegare il comportamento dei diversi modelli per comprendere su quali regioni dell'immagine si basano le loro predizioni e per giustificare le differenze di accuratezza e robustezza emerse nelle domande precedenti. A tale scopo si applicano **mappe di attivazione (Grad-CAM)** alle architetture convoluzionali e la **visualizzazione delle attention maps** per le architetture attenzionali.

I campioni su cui verranno applicate tali tecniche saranno:

1. **Predizioni corrette ad alta confidenza** sul test set originale
2. **Predizioni errate** sulle classi più critiche emerse dalla matrice di confusione
3. **Predizioni sul test set degradato** confrontate con le corrispondenti immagini originali
4. **Casi di disaccordo tra modelli** sullo stesso input

In questo modo sarà possibile osservare come l'attenzione dei modelli si distribuisca in condizioni standard, come si modifichi quando le immagini in input vengono perturbate e come differisca tra architetture a parità di input.

---

## 3. Dataset

**GTSRB — German Traffic Sign Recognition Benchmark**

- **Fonte:** Kaggle (https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)
- **Dimensione:** ~50.000 immagini
- **Classi:** 43 categorie di cartelli stradali
- **Caratteristiche:** condizioni reali con variazioni di illuminazione, occlusione, distorsione prospettica e motion blur
- **Compatibilità:** i cartelli tedeschi seguono la Convenzione di Vienna, quindi sono altamente simili a quelli italiani

---

## 4. Stack tecnologico

| Componente | Strumento |
|-----------|-----------|
| Framework | **Keras 3.14 / TensorFlow 2.18** |
| Ambiente di esecuzione | **Locale su Mac M4** con `tensorflow-metal` (GPU Apple Silicon) |
| Editor | **VS Code** con estensioni Python + Jupyter |
| Gestore ambienti | **conda** (env dedicato `signsight`, Python 3.11) |
| Storage dati | **Filesystem locale** (cartella `~/Projects/signsight/data/`) |
| Versionamento codice | **Git + GitHub** (repository privato `signsight`) |
| Linguaggio | Python 3.11 |
| Librerie principali | tensorflow, keras, numpy, pandas, matplotlib, seaborn, scikit-learn, transformers (HuggingFace), tf-keras-vis (per Grad-CAM) |

---

## 5. Vincolo del 15% di codice pre-addestrato

| Componente | Codice proprio (85%) | Codice pre-addestrato (15%) |
|-----------|---------------------|---------------------------|
| Data pipeline, augmentation, preprocessing | ✅ | |
| CNN custom (architettura + training loop) | ✅ | |
| Training loop (loss, optimizer, scheduler, early stopping, logging) | ✅ | |
| Metriche, confusion matrix, visualizzazioni | ✅ | |
| Augmentation per robustezza (blur, rumore, occlusione) | ✅ | |
| Mini-ViT implementato da zero (se stretch goal) | ✅ | |
| Grad-CAM e visualizzazione attention maps | ✅ | |
| Pesi ImageNet per ResNet50 (e MobileNetV2 se stretch) | | ✅ |
| Pesi pre-trainati ViT (HuggingFace) | | ✅ |

---

## 6. Struttura dei Notebook

| # | Notebook | Contenuto | Domanda |
|---|----------|-----------|---------|
| 0 | `00_EDA_Preprocessing.ipynb` | Analisi esplorativa GTSRB: distribuzione classi, visualizzazione campioni, statistiche. Preprocessing: resize, normalizzazione, split train/val. | Preparatorio |
| 1 | `01_CNN_Custom.ipynb` | Progettazione CNN da zero. Esperimenti con profondità, kernel size, dropout, batch norm, learning rate. Training completo con early stopping e scheduler. | D1 |
| 2 | `02_Transfer_Learning.ipynb` | Fine-tuning di ResNet50. Confronto con CNN custom. (Stretch goal: aggiungere MobileNetV2 per confronto edge/server.) | D1 |
| 3 | `03_Vision_Transformer.ipynb` | Fine-tuning ViT pre-trainato (HuggingFace). Confronto con CNN custom e ResNet50. (Stretch goal: implementare mini-ViT da zero.) | D1 |
| 4 | `04_Robustezza.ipynb` | Test con augmentation degradate (blur, luminosità, rumore, occlusione, JPEG). Heatmap e grafici comparativi. | D2 |
| 5 | `05_Interpretabilita.ipynb` | Grad-CAM su CNN e ResNet50, attention maps su ViT. Analisi sui 4 criteri di selezione campioni. Sintesi finale dei risultati. | D3 + sintesi |

**Nota sulla versione "snella":** la sintesi finale delle 3 domande e le conclusioni del progetto vengono scritte direttamente nella **relazione PDF**, non in un notebook separato. Questo evita la duplicazione di tabelle/grafici già presenti nei notebook 0-5.

---

## 7. Timeline (10 sere + 6 giorni interi)

| Fase | Quando | Attività |
|------|--------|----------|
| Setup ambiente locale (Mac M4) | Sera 1 | Ambiente conda, TensorFlow+Metal, struttura cartelle, GitHub |
| EDA + Preprocessing | Sere 2-3 | Notebook 0 completo |
| CNN custom (architettura) | Sera 4 | Notebook 1 — design e prime prove |
| CNN custom (training e tuning) | Sera 5 | Notebook 1 — training completo, metriche |
| Transfer Learning ResNet50 (feature extraction) | Sera 6 | Notebook 2 — head training |
| Transfer Learning ResNet50 (fine-tuning) | Sera 7 | Notebook 2 — sblocco layer e fine-tuning |
| Studio ViT (teoria + setup) | Sera 8 | Lettura paper, scheletro Notebook 3 |
| ViT pre-trainato (preparazione) | Sera 9 | HuggingFace setup, data pipeline ViT |
| ViT pre-trainato (training iniziale) | Sera 10 | Primo training, debug |
| ViT pre-trainato + chiusura D1 | Giorno 11 | Notebook 3 completo, tabella comparativa D1 |
| Robustezza | Giorno 12 | Notebook 4 completo, heatmap |
| Interpretabilità | Giorno 13 | Notebook 5 completo (Grad-CAM + attention maps) |
| Buffer + pulizia notebook | Giorno 14 | Refinement, eventuali stretch goals (MobileNetV2 o mini-ViT) |
| Relazione | Giorno 15 | Documento PDF |
| Slide + finalizzazione | Giorno 16 | Presentazione finale, consegna |

(Vedi il documento separato `SignSight_TodoList.md` per la suddivisione dettagliata ora per ora.)

---

## 8. Deliverable finali

1. **Notebook Jupyter** — 7 notebook puliti e commentati, riproducibili
2. **Relazione PDF** — documento strutturato con introduzione, metodologia, risultati per ciascuna domanda, conclusioni
3. **Presentazione (10-15 slide)** — sintesi visiva del progetto per la difesa orale
4. **Repository GitHub** — pubblico a fine progetto, contenente tutto il codice

---

## 9. Collegamento con il Corso

| Argomento del corso | Dove nel progetto |
|--------------------|-------------------|
| Settimana 02: Deep Learning on Images | D1: CNN, architetture, Vision Transformer |
| Settimana 10: Responsible Deep Learning | D3: Grad-CAM, attention maps, interpretabilità |

---

## 10. Riferimenti

- Stallkamp, J. et al. (2012). *Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition.* Neural Networks.
- He, K. et al. (2016). *Deep Residual Learning for Image Recognition.* CVPR.
- Tan, M. & Le, Q. (2019). *EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks.* ICML.
- Dosovitskiy, A. et al. (2020). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR.
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV.
