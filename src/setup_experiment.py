import os
import json
from datetime import datetime
from tensorflow import keras

# Funzione per la gestione degli esperimenti: Crea la cartella dell'esperimento, salva la configurazione in config.json e costruisce le callback per il training.


def setup_experiment(label, experiments_dir, architecture_config, training_config,
                     data_info, seed=42, monitor="val_loss", patience=4):
    """
    Parametri:
    - label: etichetta esperimento
    - experiments_dir: path della cartella experiments/
    - architecture_config: configurazione dell'architettura
    - training_config: configurazione del training
    - data_info: informazioni sui dati 
    - seed: per la riproducibilità
    - monitor: metrica da monitorare per le callbacks
    - patience: numero di epoche senza miglioramento prima dello stop

    """
    # Identificativo dell'esperimento
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"exp_{timestamp}_{label}"
    exp_dir = os.path.join(experiments_dir, exp_name)
    os.makedirs(exp_dir, exist_ok=True)

    # Configurazione dell'esperimento
    config = {
        "experiment_name": exp_name,
        "architecture": architecture_config,
        "training": training_config,
        "data": data_info,
        "seed": seed,
    }
    with open(os.path.join(exp_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    # Callback
    callbacks = [
        keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(exp_dir, "model.keras"),
            monitor=monitor,
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.EarlyStopping(
            monitor=monitor,
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.CSVLogger(
            filename=os.path.join(exp_dir, "training_log.csv"),
            append=False,
        ),
    ]

    print(f"Esperimento: {exp_name}")
    print(f"Cartella:    {exp_dir}")

    return exp_dir, exp_name, callbacks