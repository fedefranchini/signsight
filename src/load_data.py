import os
import numpy as np

# Funzione che carica gli array preprocessati da data/processed/

def load_processed_data(data_dir, include_test=False):

    """
    Parametri:
    - data_dir: path di data/processed/
    - include_test: booleano di default settato a false, se vero carica anche test set
    """

    # Carica array di train
    X_train = np.load(os.join.path(data_dir, 'X_train.np'))
    y_train = np.load(os.join.path(data_dir, 'y_train.np'))

    # Carica array di validation
    X_val = np.load(os.join.path(data_dir, 'X_val.np'))
    y_val = np.load(os.join.path(data_dir, 'y_val.np'))

    if include_test:

        X_test = np.load(os.join.path(data_dir, 'X_test.np'))
        y_test = np.load(os.join.path(data_dir, 'y_train.np'))
        
        return X_train, y_train, X_val, y_val, X_test, y_test
    
    return X_train, y_train, X_val, y_val