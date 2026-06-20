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

Il progetto adotta la **Strategia 2** (3 modelli obbligatori + 2 stretch goals promovibili a checkpoint).

| Modello | Tipo | Stato | Note |
|---------|------|-------|------|
| CNN Custom | Costruita da zero | ✅ Obbligatorio | Architettura progettata manualmente, sperimentazione su profondità, filtri, dropout, batch normalization |
| ResNet50 | Transfer Learning (CNN) | ✅ Obbligatorio | Pesi pre-trainati su ImageNet (`keras.applications.ResNet50`), fine-tuning. Architettura citata nelle slide del corso |
| ViT pre-trainato | Transfer Learning (Transformer) | ✅ Obbligatorio | `google/vit-base-patch16-224` da Hugging Face Transformers, fine-tuning su GTSRB |
| MobileNetV2 | Transfer Learning (CNN) | ⭐ Stretch goal | Architettura leggera per edge/mobile, narrativa "modello da bordo veicolare". Promosso a obbligatorio a fine Giorno 11 se D1 è completata in orario |
| Mini-ViT | Vision Transformer (da zero) | ⭐ Stretch goal | Implementazione semplificata di patch embedding, self-attention, classification token. Promosso a obbligatorio a fine Giorno 13 se D2 e D3 sono completate in linea |

**Nota terminologica:** sia ResNet50 sia ViT pre-trainato applicano il paradigma del **transfer learning** — la differenza è nell'architettura sottostante (CNN convoluzionale vs Transformer attentivo), non nella tecnica di adattamento. La CNN Custom invece è addestrata da zero senza pesi pre-trainati.

**Metriche:** accuracy bilanciata, F1-score (macro), numero di parametri, FLOPs, tempo di inferenza, curve di training.

---

### D2 — Quanto sono robusti i modelli a condizioni reali di guida?

L'obiettivo è verificare se i modelli rimangono affidabili con immagini simili a quelle acquisite in condizioni di guida reali. Sono applicate trasformazioni alle immagini che simulano scenari concreti: variazioni di luminosità dovute a sovraesposizione solare o scarsa illuminazione notturna, rotazioni causate da videocamera non allineata o da cartelli inclinati per usura, sfocatura indotta dall'alta velocità o da condizioni meteorologiche avverse quali pioggia e nebbia, occlusioni parziali dovute ad adesivi, vegetazione o cartelli sovrapposti, e rumore introdotto da sensori di bassa qualità. Le prestazioni vengono confrontate tra test set originale e test set modificato tramite metriche di classificazione, al fine di quantificare l'effettiva affidabilità dei modelli in contesti non ideali.

**Output atteso:** heatmap modello × tipo di degradazione con valori di accuracy, analisi del calo per classe.

**Le 5 trasformazioni di degradazione applicate** (come da proposta consegnata):
1. **Variazioni di luminosità** (sovraesposizione / scarsa illuminazione)
2. **Rotazioni** (videocamera non allineata, cartelli inclinati)
3. **Sfocatura** (blur gaussiano per alta velocità / meteo avverso)
4. **Occlusioni parziali** (mask random per adesivi / vegetazione)
5. **Rumore gaussiano** (sensori di bassa qualità)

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

Il progetto segue lo schema **preprocessing → training (uno per modello) → evaluation (uno per domanda di ricerca)**, in coerenza con le indicazioni del corso che chiedono separazione tra notebook di training e di evaluation.

| # | Notebook | Contenuto | Domanda |
|---|----------|-----------|---------|
| 0 | `00_Preprocessing.ipynb` | Analisi esplorativa GTSRB: distribuzione classi, visualizzazione campioni, statistiche. Preprocessing: resize, normalizzazione, split train/val/test. Salvataggio in `data/processed/`. | Preparatorio |
| 1 | `01_Training_CNN_Custom.ipynb` | Progettazione CNN da zero. Esperimenti con profondità, kernel size, dropout, batch norm, learning rate. Training completo con early stopping e scheduler. Salvataggio in `experiments/exp_TIMESTAMP_cnn_custom/`. | D1 |
| 2 | `02_Training_ResNet50.ipynb` | Transfer learning di ResNet50: feature extraction + fine-tuning. Salvataggio in `experiments/exp_TIMESTAMP_resnet50/`. | D1 |
| 3 | `03_Training_ViT.ipynb` | Transfer learning di `google/vit-base-patch16-224` (Hugging Face). Salvataggio in `experiments/exp_TIMESTAMP_vit/`. | D1 |
| 4 | `04_Evaluation_D1.ipynb` | Lettura modelli da `experiments/`. Tabella comparativa: accuracy, F1 macro, # parametri, FLOPs, tempo training, tempo inferenza. Confusion matrices. Output in `results/`. | D1 |
| 5 | `05_Evaluation_D2.ipynb` | Generazione dei 5 test set degradati (luminosità, rotazioni, sfocatura, occlusioni, rumore). Valutazione dei 3 modelli. Heatmap modello × degradazione. | D2 |
| 6 | `06_Evaluation_D3.ipynb` | Grad-CAM su CNN custom e ResNet50, attention maps sul ViT. Analisi sui 4 criteri di selezione campioni come da proposta. | D3 |

**Sintesi finale**: le conclusioni complessive del progetto e la risposta formale alle 3 domande vengono presentate direttamente nella **relazione PDF**, che ha le sezioni D1, D2, D3 con tabelle e grafici importati da `results/`.

---

## 7. Timeline (10 sere + 6 giorni interi)

| Fase | Quando | Attività | Stato |
|------|--------|----------|-------|
| Setup ambiente locale (Mac M4) | Sera 1 | Ambiente conda, TensorFlow+Metal, struttura cartelle, GitHub, dataset scaricato, README | ✅ Completata |
| EDA + Preprocessing | Sere 2-3 | Notebook 0 — analisi e preparazione dati, split, salvataggio in `data/processed/` | ⬜ |
| Training CNN custom (architettura) | Sera 4 | Notebook 1 — design e prime prove | ⬜ |
| Training CNN custom (tuning) | Sera 5 | Notebook 1 — training completo, salvataggio esperimento | ⬜ |
| Training ResNet50 (feature extraction) | Sera 6 | Notebook 2 — head training | ⬜ |
| Training ResNet50 (fine-tuning) | Sera 7 | Notebook 2 — sblocco layer e fine-tuning, salvataggio esperimento | ⬜ |
| Studio ViT (teoria + setup) | Sera 8 | Lettura paper, scheletro Notebook 3, setup HuggingFace | ⬜ |
| Training ViT (preparazione) | Sera 9 | Image processor HF, data pipeline ViT, primo forward pass | ⬜ |
| Training ViT (training iniziale) | Sera 10 | Prime epoche, stima tempi, salvataggio iniziale | ⬜ |
| Training ViT (completamento) + Evaluation D1 | Giorno 11 | Notebook 3 completo, Notebook 4 (confronto D1), output in `results/`. **🔀 Checkpoint MobileNetV2** | ⬜ |
| Evaluation D2 (Robustezza) | Giorno 12 | Notebook 5 completo, 5 trasformazioni × 3 modelli, heatmap | ⬜ |
| Evaluation D3 (Interpretabilità) | Giorno 13 | Notebook 6 completo (Grad-CAM + attention maps). **🔀 Checkpoint mini-ViT** | ⬜ |
| Buffer / Stretch goals / Pulizia | Giorno 14 | Eventuale promozione stretch goals, pulizia notebook, verifica riproducibilità | ⬜ |
| Relazione | Giorno 15 | Documento PDF — sezioni D1, D2, D3 + conclusioni | ⬜ |
| Slide + finalizzazione | Giorno 16 | Presentazione finale, consegna | ⬜ |

**Checkpoint di promozione stretch goals (Strategia 2):**
- **Fine Giorno 11**: se D1 è completata in orario e restano ~4 ore di lavoro, si promuove **MobileNetV2** a modello obbligatorio (si aggiunge un notebook `02b_Training_MobileNetV2.ipynb` e una riga in tabella D1).
- **Fine Giorno 13**: se D2 e D3 sono completate in linea e restano ~8 ore di lavoro, si promuove **mini-ViT da zero** a modello obbligatorio (si aggiunge un notebook `03b_Training_MiniViT.ipynb`).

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
