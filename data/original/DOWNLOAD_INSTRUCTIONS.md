# Come scaricare il dataset GTSRB

Il dataset originale **non è incluso nel repository** perché troppo pesante.
Questo file spiega come scaricarlo.


## Dataset
- **Nome dataset**: **GTSRB — German Traffic Sign Recognition Benchmark**
- **Fonte ufficiale**:  https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign
- **Dimensione**: ~640 MB
- **Contenuto**: `43` classi di cartelli stradali tedeschi, ~50000 immagini

## Come scaricarlo

1. Aprire il link kaggle: https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign
2. Effettuare login
3. Cliccare sul bottone **Download** -> cliccare **Download dataset as zip**
4. Mettere e unzippare l'archivo scaricato dentro 'data/original/':

```bash
   unzip -q ~/Downloads/archive.zip -d data/original/
```
5. Verificarne la struttura per assicurarsi che il procedimento sia avvenuto correttamente:

```bash
   ls data/original/Train/ | wc -l
```
   L'output deve essere `43`.

