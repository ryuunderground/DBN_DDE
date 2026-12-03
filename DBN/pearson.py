import numpy as np
from data_loader import Dataset

class PearsonPreprocessor:
    """
    NumPy-based (CPU) Pearson correlation
    - Correlation between genes (rows) -> C matrix
    - Linearly maps Pearson r from [-1,1] to [0,1] via (r+1)/2
    """

    def __init__(self, scale: bool = True):
        self.scale = scale
        self.C: np.ndarray = None
        self.genes = None
        self.n_genes = None

    def fit(self, dataset: Dataset) -> np.ndarray:
        self.genes = dataset.genes
        self.n_genes = dataset.n_genes

        arr = dataset.df.values  # (n_genes, T)
        
        # Compute Pearson r with NumPy
        corr = np.corrcoef(arr)

        # r in [-1,1] → [0,1]
        corr = (corr + 1.0) / 2.0
        
        # Remove diagonal
        # Set to 0 to suppress self-loops
        np.fill_diagonal(corr, 0.0)

        self.C = corr
        return self.C

    def get_matrix(self):
        return self.C

