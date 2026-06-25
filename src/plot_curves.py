import os
import matplotlib.pyplot as plt

# Funzione per la visualizzazione delle curve di training, loss e accuracy, affiancate

def plot_training_curves(history, exp_name, figures_dir):
    """
    Parametri:
    - history: restituito da model.fit()
    - exp_name: nome dell'esperimento 
    - figures_dir: path della cartella results/figures/
    
    """
    # Estrazione delle metriche dalla history
    acc      = history.history['accuracy']
    val_acc  = history.history['val_accuracy']
    loss     = history.history['loss']
    val_loss = history.history['val_loss']

    epochs_range = range(1, len(acc) + 1)
    
    # Figura con due grafici affiancati
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot accuracy
    axes[0].plot(epochs_range, acc, 'bo', label='Accuratezza in addestramento')
    axes[0].plot(epochs_range, val_acc, 'b', label='Accuratezza in validazione')
    axes[0].set_title('Accuratezza di addestramento e validazione')
    axes[0].set_xlabel('Epoca')
    axes[0].set_ylabel('Accuratezza')
    axes[0].legend()

    # Plot loss
    axes[1].plot(epochs_range, loss, 'bo', label='Loss di addestramento')
    axes[1].plot(epochs_range, val_loss, 'b', label='Loss di validazione')
    axes[1].set_title('Loss di addestramento e validazione')
    axes[1].set_xlabel('Epoca')
    axes[1].set_ylabel('Loss')
    axes[1].legend()

    plt.tight_layout()

    # Salva la figura
    os.makedirs(figures_dir, exist_ok=True)
    plt.savefig(
        os.path.join(figures_dir, f'{exp_name}_training_curves.png'),
        dpi=150,
        bbox_inches='tight'
    )

    plt.show()