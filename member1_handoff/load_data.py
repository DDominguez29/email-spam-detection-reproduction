from pathlib import Path
import numpy as np
from scipy.sparse import load_npz

def load_shared_data():
    root = Path(__file__).resolve().parent / 'artifacts'
    return (load_npz(root / 'X_train.npz'), load_npz(root / 'X_test.npz'),
            np.load(root / 'y_train.npy'), np.load(root / 'y_test.npy'))

if __name__ == '__main__':
    X_train, X_test, y_train, y_test = load_shared_data()
    print('Train:', X_train.shape, y_train.shape)
    print('Test:', X_test.shape, y_test.shape)
