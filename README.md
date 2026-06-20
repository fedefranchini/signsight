# 🚦 SignSight

**Riconoscimento di cartelli stradali con CNN, Transfer Learning e Vision Transformer**

Progetto d'esame di **Deep Learning**, Corso di Laurea in Informatica Applicata e Data Analytics (IADA) — Università degli Studi di Cagliari.

## 📋 Le 3 domande di ricerca

1. **D1** — Quale approccio architetturale offre il miglior compromesso tra prestazioni e complessità nella classificazione di cartelli stradali?
2. **D2** — Quanto sono robusti i modelli a condizioni reali di guida?
3. **D3** — Cosa "vedono" i diversi modelli? Come si spiega la differenza di robustezza?

## 🧠 Modelli confrontati

**Obbligatori:**
- CNN custom (da zero)
- ResNet50 (transfer learning da ImageNet)
- ViT pre-trainato (HuggingFace)

**Stretch goals (opzionali):**
- MobileNetV2 (transfer learning leggero per confronto edge-vs-server)
- Mini-ViT da zero (per approfondimento didattico)

## 📁 Struttura del progetto

## 📊 Dataset

**GTSRB — German Traffic Sign Recognition Benchmark**
- 43 classi di cartelli stradali
- ~50.000 immagini
- Fonte: [Kaggle](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign)

## ⚙️ Setup ambiente (Mac Apple Silicon)

```bash
# Clona environment esistente di Deep Learning (o crealo da zero con Python 3.10/3.11)
conda create -n signsight --clone deep_learning
conda activate signsight

# Pacchetti aggiuntivi richiesti
pip install transformers tf-keras-vis seaborn

# Kernel Jupyter
python -m ipykernel install --user --name signsight --display-name "Python (signsight)"

# Verifica GPU
python -c "import tensorflow as tf; print('GPU:', tf.config.list_physical_devices('GPU'))"
```

## 🛠️ Stack tecnologico

- **Framework**: Keras 3.14 / TensorFlow 2.18
- **Hardware**: Apple Silicon (M4) con `tensorflow-metal`
- **Editor**: VS Code con estensioni Python + Jupyter
- **Linguaggio**: Python 3.11
- **Versionamento**: Git + GitHub

## 📚 Documenti di pianificazione

Vedi la cartella `docs/`:
- `Piano_Progetto_SignSight.md` — piano completo del progetto
- `SignSight_TodoList.md` — to-do list giornaliera dettagliata

## 👨‍🎓 Autore

Federico Franchini — Università degli Studi di Cagliari
