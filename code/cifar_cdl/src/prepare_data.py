import pickle
from torchvision.datasets import CIFAR10
import tarfile
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[1] / 'data'
root.mkdir(parents=True, exist_ok=True)
CIFAR10(root=str(root), train=True, download=True)
with tarfile.open(root / 'cifar-10-python.tar.gz', 'r:gz') as archive:
    def read(name):
        with archive.extractfile('cifar-10-batches-py/' + name) as handle:
            item = pickle.load(handle, encoding='bytes')
        return item[b'data'].reshape(-1, 3, 32, 32), np.asarray(item[b'labels'], dtype=np.int64)
    training = [read(f'data_batch_{index}') for index in range(1, 6)]
    test_x, test_y = read('test_batch')
    np.savez(root / 'cifar10.npz', train_x=np.concatenate([item[0] for item in training]), train_y=np.concatenate([item[1] for item in training]), test_x=test_x, test_y=test_y)
