# 📋 SignSight — To-Do List Giornaliera

**Progetto:** Riconoscimento di cartelli stradali con CNN, Transfer Learning, ViT e Uncertainty Quantification
**Tempo disponibile:** 11 giorni interi (≥8h) + 1 sera finale — consegna 8 luglio 2026 ore 23:59
**Framework:** Keras / TensorFlow — Mac M4 con tensorflow-metal
**Repo:** https://github.com/fedefranchini/signsight

---

## ✅ COMPLETATO

### ✅ Sera 1 (21 giu) — Setup ambiente
- [x] Repo GitHub creato (`signsight`, privato)
- [x] Struttura cartelle: `data/`, `notebooks/`, `experiments/`, `results/`, `src/`
- [x] `.gitignore` con eccezione `!data/original/DOWNLOAD_INSTRUCTIONS.md`
- [x] GTSRB scaricato su Drive e locale
- [x] README scritto a mano

### ✅ Sere 2-3 (EDA + Preprocessing) → `00_preprocessing.ipynb`
- [x] EDA: distribuzione classi, visualizzazioni, statistiche dimensioni
- [x] Preprocessing: resize 48×48, normalizzazione [0,1], split train/val/test
- [x] Salvati in `data/processed/`: X_train (31367,48,48,3), X_val (7842,48,48,3), X_test (12630,48,48,3)
- [x] Label sparse int [0,42], 43 classi

### ✅ Sere 4-5 (CNN Custom) → `01_training_CNN_1.ipynb`
- [x] Esp.1: Baseline Flatten — 1.285K params, val_acc 98.70%
- [x] Esp.2: + Data Augmentation — 1.285K params, val_acc 99.25%
- [x] Esp.3: + GAP — 138K params, val_acc 99.32%
- [x] Esp.4: GAP + Aug (selezionato) — 138K params, val_acc **99.67%**
- [x] Architettura: 3×(Conv2D+MaxPool+BN+Dropout(0.25)), GAP, Dense(43,softmax)
- [x] Funzione `setup_experiment()` definita inline
- [x] Curve salvate in `results/figures/`
- [x] ⚠️ Possibile contaminazione D2 (rotation in aug) — in sospeso con prof

### ✅ Sere 6-7 (ResNet50 FE) → `02_training_ResNet50.ipynb`
- [x] Esp.1: FE testa minimale 160×160 — 262K params, val_acc 96.26%
- [x] Esp.1bis: FE testa potenziata 160×160 — 268K params, val_acc 97.92%
- [x] Esp.2: Fine-tuning conv5_x 160×160 — 15.2M params, val_acc **99.53%** ← vincitore
- [x] Pattern `base_model(x, training=False)` per BN fisse su ImageNet
- [x] Testa: GAP→Dense(128)→BN→LeakyReLU→Dropout(0.5)→Dense(43,softmax)
- [x] Pipeline `tf.data` con `with tf.device("/CPU:0")` per evitare OOM Metal
- [x] X_train_resnet.npy e X_val_resnet.npy salvati (160×160, ~12GB)
- [x] Decisione: EfficientNetB0 tagliato, tempo al ViT
- [x] ⚠️ Da pulire: `exp_20260626_125726_*` e `exp_20260626_130331_*` (abortiti)

### 🟡 Sera 8 (27 giu, IN CORSO) → `02_training_ResNet50.ipynb`
- [x] Esp.3-A: FE 224×224 (testa potenziata, tf.data resize on-the-fly) — in training
- [ ] Esp.3-B: FT 224×224 (conv5_x, lr=1e-5)
- [ ] Salvare risultati Esp.3, aggiornare tabella comparativa ResNet50
- [ ] Pulire cartelle esperimenti abortiti
- [ ] Commit + push — chiusura notebook 02

---

## 🗓️ CALENDARIO FUTURO

---

### ☀️ Giorno 1 — 28 giugno — Mini-ViT da zero

**Mattina (4h)**
- [ ] Aprire `03_training_ViT.ipynb` (o `03a_training_MiniViT.ipynb`)
- [ ] Ripasso teorico rapido: patch embedding, positional encoding, Q/K/V, CLS token
- [ ] Decidere configurazione Mini-ViT: patch_size=6 (→ 64 patch su 48×48), embed_dim=64, num_heads=4, depth=4
- [ ] Implementare `PatchEmbedding` layer (Conv2D stride=patch_size o reshape manuale)
- [ ] Implementare `TransformerBlock` (LayerNorm → MHA → residual → LayerNorm → MLP → residual)
- [ ] Assemblare modello: input → patch_embed → pos_encoding → N×TransformerBlock → CLS → Dense(43)

**Pomeriggio (4h)**
- [ ] Training di prova (10 epoche) — verificare che loss scenda
- [ ] Training completo con EarlyStopping(patience=5) su val_loss
- [ ] Salvare in `experiments/exp_<TS>_minivit/`
- [ ] Plot curve training
- [ ] Commit + push

**Output:** Mini-ViT funzionante con risultati (anche se inferiori a CNN/ResNet)

---

### ☀️ Giorno 2 — 29 giugno — ViT pre-trainato HuggingFace

**Mattina (4h)**
- [ ] Verificare compatibilità `transformers` + `tf-keras` su Apple Silicon (potrebbe servire backend PyTorch)
- [ ] Caricare `google/vit-base-patch16-224` da HuggingFace
- [ ] Costruire pipeline: immagini 48×48 → resize 224×224 on-the-fly → ViTFeatureExtractor → classificatore Dense(43)
- [ ] Fase 1 — Feature extraction: congelare backbone, training solo testa (10-15 epoche, lr=1e-3)

**Pomeriggio (4h)**
- [ ] Fase 2 — Fine-tuning: sbloccare ultimi transformer blocks, lr=1e-5, EarlyStopping
- [ ] Salvare in `experiments/exp_<TS>_vit_pretrained/`
- [ ] Plot curve training
- [ ] Aggiornare tabella comparativa D1 (CNN custom, ResNet50, mini-ViT, ViT pre-trainato)
- [ ] Commit + push

**Output:** ViT pre-trainato fine-tuned, notebook 03 chiuso

---

### ☀️ Giorno 3 — 30 giugno — Evaluation D1 comparativa

**Mattina (4h)**
- [ ] Aprire `04_evaluation_D1.ipynb`
- [ ] Caricare tutti i modelli selezionati (CNN GAP+Aug, ResNet50 FT, mini-ViT, ViT pre-trainato)
- [ ] Valutare tutti su test set (X_test, y_test) — accuracy, F1 macro, per-class accuracy
- [ ] Confusion matrix per ogni modello (seaborn heatmap)
- [ ] Identificare classi problematiche (per-class accuracy più bassa)

**Pomeriggio (4h)**
- [ ] Tabella riepilogativa D1: modello, params, val_acc, test_acc, F1, tempo inferenza
- [ ] Grafico comparativo (bar chart o radar chart)
- [ ] Risposta preliminare a D1: quale modello vince e perché
- [ ] Note per la relazione: sezione D1
- [ ] Commit + push

**Output:** `04_evaluation_D1.ipynb` completo, D1 chiusa al 100%

---

### ☀️ Giorno 4 — 1 luglio — Robustezza D2a

**Mattina (4h)**
- [ ] Aprire `05_robustezza_uncertainty.ipynb`
- [ ] Implementare le 5 funzioni di degradazione su immagini 48×48:
  - `apply_blur(img, sigma)` — blur gaussiano (sfocatura, pioggia, nebbia)
  - `apply_brightness(img, factor)` — variazione luminosità (notte, sole)
  - `apply_noise(img, std)` — rumore gaussiano (sensori scarsi)
  - `apply_occlusion(img, size)` — patch nero random (occlusione parziale)
  - `apply_rotation(img, angle)` — rotazione (cartello inclinato)
- [ ] Generare 3 livelli di intensità per ogni degradazione (lieve, media, forte)
- [ ] Creare test set degradati (X_test degradato per ogni tipo×livello)

**Pomeriggio (4h)**
- [ ] Testare ogni modello su ogni test set degradato
- [ ] Costruire heatmap modello × degradazione (accuracy, con colore = calo rispetto al baseline)
- [ ] Analisi per classe: quali classi calano di più per ogni tipo di degradazione?
- [ ] Note per la relazione: sezione D2a
- [ ] Commit + push

**Output:** heatmap robustezza completa

---

### ☀️ Giorno 5 — 2 luglio — Uncertainty Quantification D2b 🔑

**Mattina (4h)**
- [ ] Implementare `mc_dropout_predict(model, X, n_iter=30)`:
  - Forzare dropout attivo anche in inferenza (`training=True`)
  - Eseguire N=30 forward pass sullo stesso input
  - Calcolare media (predizione) e varianza (incertezza) delle probabilità
- [ ] Calcolare incertezza su tutto il test set originale
- [ ] Calcolare incertezza su test set degradato (confronto: l'incertezza sale con la degradazione?)

**Pomeriggio (4h)**
- [ ] Implementare soglia di rifiuto: campioni con varianza > soglia → "rifiutato" (non classificato)
- [ ] Costruire curva **Accuracy-Coverage**:
  - Asse X: % immagini accettate (dal 100% al 50%)
  - Asse Y: accuracy sulle immagini accettate
  - Una curva per ogni modello
- [ ] Trovare il punto ottimale: massima accuracy con copertura accettabile (es. >80%)
- [ ] [BONUS ⭐⭐⭐] Per-class uncertainty: quali classi generano più incertezza? Correlazione con per-class accuracy D1?
- [ ] Note per la relazione: sezione D2b
- [ ] Commit + push

**Output:** curva Accuracy-Coverage, sistema di selective prediction funzionante

---

### ☀️ Giorno 6 — 3 luglio — Interpretabilità D3

**Mattina (4h)**
- [ ] Aprire `06_interpretabilita.ipynb`
- [ ] Implementare Grad-CAM per CNN custom e ResNet50:
  - Identificare ultimo layer Conv2D
  - Calcolare gradienti rispetto alle feature maps
  - Generare heatmap sovrapposta all'immagine originale
- [ ] Applicare ai 4 criteri di selezione campioni:
  1. Predizioni corrette ad alta confidenza (top-5 per confidence)
  2. Predizioni errate su classi critiche (dalla confusion matrix D1)
  3. Predizioni su test set degradato (originale vs degradato affiancati)
  4. Casi di disaccordo tra modelli (stessa immagine, predizioni diverse)

**Pomeriggio (4h)**
- [ ] Estrarre attention maps dal ViT pre-trainato (attention rollout o raw attention ultimo layer)
- [ ] Visualizzare attention maps sui patch (heatmap 14×14 → upscale a 224×224)
- [ ] Confronto visivo Grad-CAM (CNN) vs attention maps (ViT) sugli stessi input
- [ ] [BONUS ⭐⭐⭐] Correlazione uncertainty-interpretabilità: i campioni ad alta incertezza hanno Grad-CAM su regioni non discriminative?
- [ ] Note per la relazione: sezione D3
- [ ] Commit + push

**Output:** `06_interpretabilita.ipynb` completo con tutte le visualizzazioni

---

### ☀️ Giorno 7 — 4 luglio — Confronto finale + Temperature Scaling

**Mattina (4h)**
- [ ] Aprire `07_confronto_finale.ipynb`
- [ ] Implementare Temperature Scaling post-processing:
  - Trovare temperatura T ottimale su validation set (minimizzare NLL)
  - Applicare a tutti i modelli: logits / T → softmax
  - Confrontare reliability diagram prima/dopo (confidence calibrata?)
  - Calcolare ECE (Expected Calibration Error) prima/dopo
- [ ] Tabella riepilogativa finale: modello × (test_acc, F1, params, incertezza media, ECE, AUC curva A-C)

**Pomeriggio (4h)**
- [ ] Risposta formale alle 3 domande di ricerca (in markdown nel notebook)
- [ ] Pulizia di tutti i notebook: rimuovere celle di debug, aggiungere markdown esplicativi
- [ ] Verificare che ogni notebook giri da zero senza errori
- [ ] [BONUS ⭐] Deep Ensemble informale: aggrega CNN+ResNet+ViT, confronta con singolo modello
- [ ] Backup completo su Drive + GitHub
- [ ] Commit + push finale

**Output:** tutti gli 8 notebook puliti e finalizzati, codice consegnabile

---

### ☀️ Giorno 8 — 5 luglio — Relazione (prima metà)

**Struttura relazione:**
1. Introduzione (scenario ADAS, obiettivi, contributo uncertainty)
2. Stato dell'arte (CNN, Transfer Learning, ViT, Uncertainty in DL)
3. Dataset e metodologia
4. D1: architetture e risultati comparativi
5. D2: robustezza e uncertainty quantification
6. D3: interpretabilità e correlazione con incertezza
7. Discussione e conclusioni
8. Riferimenti

**Mattina (4h)**
- [ ] Scrivere sezioni 1-3 (introduzione, stato dell'arte, dataset)
- [ ] Inserire tabella D1 con tutti i modelli

**Pomeriggio (4h)**
- [ ] Scrivere sezione 4 (D1 completa con grafici)
- [ ] Iniziare sezione 5 (D2a robustezza)
- [ ] Raccogliere tutti i grafici generati nei notebook in cartella `results/relazione/`

**Output:** prima metà relazione scritta

---

### ☀️ Giorno 9 — 6 luglio — Relazione (seconda metà)

**Mattina (4h)**
- [ ] Completare sezione 5 (D2b uncertainty: MC Dropout, curva A-C, interpretazione ADAS)
- [ ] Scrivere sezione 6 (D3: Grad-CAM, attention maps, correlazione uncertainty)

**Pomeriggio (4h)**
- [ ] Scrivere sezione 7 (discussione, conclusioni, sviluppi futuri)
- [ ] Aggiungere tutti i riferimenti bibliografici
- [ ] Rileggere tutto e correggere
- [ ] Esportare in PDF

**Output:** relazione completa in PDF

---

### ☀️ Giorno 10 — 7 luglio — Slide + finalizzazione

**Mattina (4h)**
- [ ] Creare presentazione (12-15 slide):
  1. Titolo + logo SignSight
  2. Scenario ADAS — perché è un problema safety-critical
  3. Le 3 domande di ricerca
  4. Dataset GTSRB
  5. D1: architetture confrontate
  6. D1: risultati (tabella + grafico)
  7. D2a: robustezza (heatmap degradazioni)
  8. D2b: Uncertainty — MC Dropout + curva Accuracy-Coverage
  9. D2b: "Il sistema sa quando non sa" — implicazioni ADAS
  10. D3: Grad-CAM su CNN vs attention maps su ViT
  11. D3: correlazione uncertainty-interpretabilità
  12. Conclusioni e risposta alle 3 domande
  13. Sviluppi futuri (OOD detection, ensemble, ISO 21448 SOTIF)
  14. Domande

**Pomeriggio (4h)**
- [ ] Revisione finale relazione PDF
- [ ] Pulizia repo: README aggiornato, cartelle ordinate
- [ ] Verificare che tutti i notebook girino da zero
- [ ] Backup triplo: GitHub + Drive + locale
- [ ] Rendere repo pubblico (se previsto dalla consegna)

**Output:** progetto completo e pronto per la consegna

---

### 🌙 Sera finale — 8 luglio — Consegna

- [ ] Ultima lettura della relazione
- [ ] Ultimo controllo notebook (nessun errore, output visibili)
- [ ] **Consegna entro le 23:59** 🎯

---

## ⚠️ Piano B — se rimani indietro

Priorità di taglio in ordine:

1. **Tagliare mini-ViT** → usa solo ViT pre-trainato (risparmi ~1 giorno)
2. **Tagliare Temperature Scaling** → lascialo come "sviluppo futuro" (risparmi ~2h)
3. **Ridurre degradazioni D2** → da 5 a 3 (blur, rumore, luminosità) (risparmi ~2h)
4. **Tagliare Bonus** → per-class uncertainty e OOD sono enrichment, non core
5. **Limitare campioni D3** → 2 criteri invece di 4

**Non tagliare mai:** MC Dropout + curva Accuracy-Coverage — è il contributo distintivo del progetto.

---

## 📌 Regole d'oro

1. **Commit dopo ogni sessione** — almeno uno al giorno
2. **Salva su Drive E GitHub** — doppia ridondanza
3. **Annota risultati man mano** — una riga nel notebook è materiale per la relazione
4. **Timer da 1h per problemi bloccanti** — se non risolvi, vai avanti e torna
5. **I bonus si fanno solo se il core è chiuso** — non il contrario
6. **La curva Accuracy-Coverage è il grafico da mostrare in presentazione** — curarla bene

---

## 📊 Risultati ottenuti (aggiornato 30 giugno)

| Modello | Params | val_loss | val_accuracy | Esperimento |
|---------|--------|----------|-------------|-------------|
| CNN Baseline (Flatten) | 1.285K | 0.0680 | 98.70% | `exp_20260623_215000_cnn_baseline` |
| CNN + Augmentation | 1.285K | 0.0517 | 99.25% | `exp_20260624_182910_cnn_custom_augmentation` |
| CNN + GAP | 138K | 0.0170 | 99.32% | `exp_20260624_125541_cnn_custom_gap` |
| **CNN GAP+Aug ← selezionato** | **138K** | **0.0161** | **99.67%** | `exp_20260625_142021_cnn_custom_combined` |
| ResNet50 FE minimale 160 | 262K | 0.1500 | 96.26% | `exp_20260626_131622_resnet50_feature_extraction` |
| ResNet50 FE potenziata 160 | 268K | 0.0678 | 97.92% | `exp_20260626_165254_resnet50_feature_extraction_v2` |
| **ResNet50 FT conv5_x 160 ← selezionato** | **15.2M** | **0.0159** | **99.53%** | `exp_20260626_194308_resnet50_fine_tuning` |
| ResNet50 FE 224 | ~268K | TODO | TODO | in corso |
| ResNet50 FT 224 | ~15.2M | TODO | TODO | da fare |
| Mini-ViT baseline | TBD | 0.0610 | 98.27% | `exp_20260627_190752_vit_baseline` |
| **Mini-ViT + Aug ← selezionato** | **TBD** | **0.0441** | **98.71%** | `exp_20260627_202900_vit_augmented` |
| ViT pre-trainato — FE (testa lineare) | 33K | 0.449 | 85.58% | `exp_20260628_134119_vit_pretrained_feature_extraction` |
| **ViT pre-trainato — FT (4 blocchi) ← selezionato** | **28.4M** | **0.0107** | **99.69%** | `exp_20260629_021256_vit_pretrained_fine_tuning` |

**In bocca al lupo! 🚦🎯**
