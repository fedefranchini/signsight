# 🚦 SignSight

## Riconoscimento di cartelli stradali con CNN, Transfer Learning e Vision Transformer

**Corso:** Deep Learning
**Università:** Università degli Studi di Cagliari — Corso di Laurea in Informatica Applicata e Data Analytics (IADA)

---

## 1. Scenario e Obiettivo

Si considera un sistema di assistenza alla guida (ADAS) in cui una videocamera di bordo acquisisce immagini della strada durante la marcia. Poiché i cartelli stradali possono apparire in condizioni eterogenee, il loro riconoscimento automatico e affidabile è una sfida critica per la sicurezza. Si propone un sistema basato sul deep learning che analizza l'immagine di un cartello e ne predice la categoria, confrontando approcci architetturali diversi per individuare la soluzione più accurata, robusta e adatta a un contesto safety-critical reale.

Un aspetto distintivo del progetto è l'analisi della **capacità dei modelli di riconoscere i propri limiti operativi**: in un veicolo autonomo, un classificatore che sa astenersi in condizioni di incertezza è più sicuro di uno ad alta accuratezza ma overconfident.

---

## 2. Le Tre Domande di Ricerca

### D1 — Quale approccio architetturale offre il miglior compromesso tra prestazioni e complessità nella classificazione di cartelli stradali?

L'obiettivo è confrontare diverse architetture di deep learning sul dataset in condizioni standard, per determinarne il miglior compromesso tra accuratezza e complessità. Sono incluse attività di preprocessing, addestramento, validazione e test.

**Modelli confrontati:**

| Modello | Tipo | Note |
|---------|------|------|
| CNN Custom (GAP + Aug) | Costruita da zero | 3 blocchi Conv+Pool+BN+Dropout, GAP, 138K parametri |
| ResNet50 | Transfer Learning | Pesi ImageNet, fine-tuning conv5_x |
| Mini-ViT | Vision Transformer (da zero) | Patch embedding, multi-head self-attention, CLS token |
| ViT pre-trainato | Vision Transformer | Fine-tuning da HuggingFace `google/vit-base-patch16-224` |

**Metriche:** accuracy, F1-score (macro), numero di parametri, curve di training, confusion matrix, per-class accuracy.

---

### D2 — Quanto sono robusti i modelli a condizioni reali di guida, e sanno riconoscere quando non sono affidabili?

L'obiettivo è duplice:

**D2a — Robustezza:** verificare se i modelli rimangono affidabili con immagini degradate che simulano scenari concreti di guida: variazioni di luminosità (sovraesposizione solare, notte), rotazioni (videocamera non allineata, cartelli usurati), sfocatura (alta velocità, pioggia, nebbia), occlusioni parziali (adesivi, vegetazione), rumore (sensori di bassa qualità). Le prestazioni sono confrontate tra test set originale e test set degradato tramite una heatmap modello × tipo di degradazione.

**D2b — Uncertainty Quantification:** analizzare se i modelli sono in grado di segnalare incertezza nelle situazioni in cui sono meno affidabili. Si applica **Monte Carlo Dropout** (attivazione del dropout anche in inferenza, N=30 forward pass) per stimare l'incertezza predittiva, e si definisce una **soglia di rifiuto** oltre la quale il sistema si astiene dalla classificazione. Si misura la curva **Accuracy-Coverage**: al variare della percentuale di immagini accettate, come cambia l'accuracy su quelle accettate? Un sistema ideale per ADAS massimizza l'accuracy sulle predizioni che emette, cedendo il controllo al driver sulle restanti.

**Output atteso:** heatmap robustezza, curva Accuracy-Coverage per ogni modello, analisi delle classi più incerte.

---

### D3 — Cosa "vedono" i diversi modelli? Come si spiega la differenza di robustezza?

L'obiettivo è interpretare e spiegare il comportamento dei diversi modelli per comprendere su quali regioni dell'immagine si basano le predizioni e per giustificare le differenze emerse in D1 e D2. Si applicano **mappe di attivazione (Grad-CAM)** alle architetture convoluzionali e la **visualizzazione delle attention maps** per le architetture attenzionali. Si analizza anche la correlazione tra incertezza (D2b) e pattern di attivazione: i modelli con alta incertezza su un campione attivano regioni meno discriminative?

**Criteri di selezione campioni:**
1. Predizioni corrette ad alta confidenza sul test set originale
2. Predizioni errate sulle classi più critiche emerse dalla matrice di confusione
3. Predizioni sul test set degradato (originale vs degradato, confronto diretto)
4. Casi di disaccordo tra modelli sullo stesso input

---

## 3. Dataset

**GTSRB — German Traffic Sign Recognition Benchmark**

- **Fonte:** Kaggle (https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)
- **Dimensione:** ~50.000 immagini
- **Classi:** 43 categorie di cartelli stradali
- **Split usato:** train 31.367 / val 7.842 / test 12.630 — pixel [0,1] float32, label sparse int [0,42]
- **Risoluzione preprocessata:** 48×48 (base), 160×160 (ResNet50), 224×224 (ViT pre-trainato)
- **Compatibilità:** i cartelli tedeschi seguono la Convenzione di Vienna, altamente simili a quelli italiani

---

## 4. Stack tecnologico

| Componente | Strumento |
|-----------|-----------|
| Framework | **Keras / TensorFlow 2.x** |
| Ambiente di esecuzione | **Mac M4 con tensorflow-metal** (training principale) |
| Storage dati | **Google Drive** + locale |
| Versionamento codice | **Git + GitHub** (repo privato `signsight`) |
| Linguaggio | Python 3 |
| Librerie principali | tensorflow, keras, numpy, pandas, matplotlib, seaborn, scikit-learn, transformers (HuggingFace), tf-keras-vis (Grad-CAM) |

---

## 5. Vincolo del 15% di codice pre-addestrato

| Componente | Codice proprio (85%) | Codice pre-addestrato (15%) |
|-----------|---------------------|---------------------------|
| Data pipeline, augmentation, preprocessing | ✅ | |
| CNN custom (architettura + training loop) | ✅ | |
| Training loop (loss, optimizer, scheduler, early stopping, logging) | ✅ | |
| Metriche, confusion matrix, visualizzazioni | ✅ | |
| Augmentation per robustezza (blur, rumore, occlusione, luminosità, rotazione) | ✅ | |
| Mini-ViT implementato da zero | ✅ | |
| Grad-CAM e visualizzazione attention maps | ✅ | |
| MC Dropout (uncertainty quantification) | ✅ | |
| Temperature Scaling (calibrazione) | ✅ | |
| Curva Accuracy-Coverage | ✅ | |
| Pesi ImageNet per ResNet50 | | ✅ |
| Pesi pre-trainati ViT (HuggingFace) | | ✅ |

---

## 6. Struttura dei Notebook

| # | Notebook | Contenuto | Domanda |
|---|----------|-----------|---------|
| 0 | `00_preprocessing.ipynb` | EDA GTSRB: distribuzione classi, statistiche, visualizzazioni. Preprocessing: resize, normalizzazione, split train/val/test. | Preparatorio |
| 1 | `01_training_CNN_1.ipynb` | CNN custom da zero: 4 esperimenti (baseline, +aug, +GAP, GAP+aug). Modello selezionato: Esp.4 GAP+Aug. | D1 |
| 2 | `02_training_ResNet50.ipynb` | ResNet50: feature extraction (testa minimale, testa potenziata) + fine-tuning conv5_x. Ablation a 160×160 e 224×224. | D1 |
| 3 | `03_training_ViT.ipynb` | Mini-ViT da zero (patch embedding, MHA, CLS token). ViT pre-trainato HuggingFace fine-tuning. | D1 |
| 4 | `04_evaluation_D1.ipynb` | Evaluation comparativa su test set: tutti i modelli, confusion matrix, per-class accuracy, tabella riepilogativa D1. | D1 |
| 5 | `05_robustezza_uncertainty.ipynb` | D2a: 5 degradazioni, heatmap modello×degradazione. D2b: MC Dropout, soglia di rifiuto, curva Accuracy-Coverage. | D2 |
| 6 | `06_interpretabilita.ipynb` | Grad-CAM su CNN e ResNet50, attention maps su ViT. Correlazione con incertezza D2b. 4 criteri di selezione campioni. | D3 |
| 7 | `07_confronto_finale.ipynb` | Sintesi risultati D1+D2+D3, Temperature Scaling post-processing, risposta formale alle 3 domande, conclusioni. | Tutte |

---

## 7. Timeline (giorni 28 giugno — 8 luglio 2026)

| Data | Giorno | Attività | Notebook | Output |
|------|--------|----------|----------|--------|
| 27 giu | **Oggi** | Sera 8: chiusura ResNet50 (Esp.3 a 224×224 FE+FT) | 02 | ResNet50 completo |
| 28 giu | Giorno 1 | Mini-ViT da zero | 03a | mini-ViT funzionante |
| 29 giu | Giorno 2 | ViT pre-trainato HuggingFace | 03b | ViT fine-tuned |
| 30 giu | Giorno 3 | Evaluation D1 comparativa: test set, confusion matrix, tabella | 04 | D1 chiusa |
| 1 lug | Giorno 4 | D2a: robustezza (5 degradazioni, heatmap) | 05 | heatmap robustezza |
| 2 lug | Giorno 5 | **D2b: MC Dropout + soglia rifiuto + curva Accuracy-Coverage** | 05 | curva A-C per ogni modello |
| 3 lug | Giorno 6 | D3: Grad-CAM + attention maps + correlazione uncertainty | 06 | visualizzazioni interpretabilità |
| 4 lug | Giorno 7 | Confronto finale + Temperature Scaling + pulizia notebook | 07 | tutti i notebook finalizzati |
| 5 lug | Giorno 8 | Relazione — prima metà (intro, dataset, D1, D2) | — | bozza relazione p.1 |
| 6 lug | Giorno 9 | Relazione — seconda metà (D3, uncertainty, conclusioni) | — | bozza relazione p.2 |
| 7 lug | Giorno 10 | Slide (12-15) + revisione relazione + backup | — | presentazione completa |
| 8 lug | Giorno 11 | Buffer: fix finali, pulizia repo, **consegna entro 23:59** | — | 🎯 consegna |

### 🚀 Bonus (se una giornata va veloce)

| Priorità | Bonus | Stima | Dove si inserisce |
|----------|-------|-------|-------------------|
| ⭐⭐⭐ | **Per-class uncertainty analysis** — quali classi generano più incertezza? Sovrapposizione con classi con Grad-CAM peggiore | ~2h | Giorno 6, sezione aggiuntiva 06 |
| ⭐⭐ | **Out-of-Distribution detection** — cartelli americani o immagini random: il sistema ha alta incertezza? | ~4h | Giorno 5, sezione aggiuntiva 05 |
| ⭐ | **Deep Ensemble informale** — aggrega le predizioni dei 3 modelli principali, confronta con singolo modello | ~2h | Giorno 7, sezione aggiuntiva 07 |

---

## 8. Deliverable finali

1. **Notebook Jupyter** — 8 notebook puliti, commentati e riproducibili
2. **Relazione PDF** — strutturata su 3 domande di ricerca + sezione uncertainty
3. **Presentazione (12-15 slide)** — sintesi visiva per la difesa orale
4. **Repository GitHub** — pubblico a fine progetto

---

## 9. Collegamento con il Corso

| Argomento del corso | Dove nel progetto |
|--------------------|-------------------|
| Settimana S02: Deep Learning on Images | D1: CNN, Transfer Learning, Vision Transformer |
| Settimana S08: Deep Generative Learning | Background concettuale per uncertainty (distribuzioni latenti) |
| Settimana S10: Responsible Deep Learning | D2b: MC Dropout, calibrazione, selective prediction; D3: Grad-CAM, attention maps |

---

## 10. Cose importanti da ricordare

- Federico scrive a mano README, DOWNLOAD_INSTRUCTIONS e relazione (no contenuto generato da Claude)
- La proposta consegnata al prof è vincolante per le 3 domande di ricerca e i 4 criteri D3 — l'uncertainty si inserisce dentro D2 senza modificare la struttura formale
- Possibile contaminazione D2 (rotation in augmentation CNN) ancora in sospeso con il prof → se confermato, usare Esp.3 CNN (GAP senza aug) come modello di riferimento per D2
- Cartelle esperimenti ResNet da pulire: `exp_20260626_125726_*` e `exp_20260626_130331_*` (abortiti, sostituiti)
- Valori >99% su val_accuracy vicini al limite umano GTSRB (~98.4%): documentare come segnale di rigore metodologico, verificare definitivamente su test set in notebook 04
- Convenzione esperimenti: `experiments/exp_YYYYMMDD_HHMMSS_nome/` con `config.json` + `model.keras` + `training_log.csv`

---

## 11. Riferimenti

- Stallkamp, J. et al. (2012). *Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition.* Neural Networks.
- He, K. et al. (2016). *Deep Residual Learning for Image Recognition.* CVPR.
- Dosovitskiy, A. et al. (2020). *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale.* ICLR.
- Gal, Y. & Ghahramani, Z. (2016). *Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning.* ICML.
- Geifman, Y. & El-Yaniv, R. (2017). *Selective Prediction in Deep Neural Networks.* NeurIPS.
- Guo, C. et al. (2017). *On Calibration of Modern Neural Networks.* ICML.
- Selvaraju, R. R. et al. (2017). *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization.* ICCV.
