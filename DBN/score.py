# score.py

from sklearn.linear_model import LinearRegression
from data_loader import Dataset
from graph import DBNGraph
import numpy as np

class BICLPScorer:
    """
    BIC-LP scorer
    - Gaussian likelihood
    - BIC penalty
    - Prior score based on A (Lasso) / C (Pearson)
    """

    def __init__(self, dataset: Dataset, A_matrix, C_matrix, m=0.8, gamma=0.05):
        self.df = dataset.df
        self.genes = dataset.genes
        self.n_genes = dataset.n_genes
        self.time_values = dataset.time_values
        self.T = self.df.shape[1]

        self.A = A_matrix
        self.C = C_matrix
        self.m = m
        self.gamma = gamma

    def _log_likelihood_i(self, graph: DBNGraph, gene_i: int):
        parents = graph.parents_of(gene_i)
        Xi = self.df.values[gene_i]
        # No parents: simple Gaussian model
        if len(parents) == 0:
            # Add a small constant to avoid zero variance
             
            var = np.var(Xi) + 1e-8
            ll = -0.5 * self.T * np.log(2 * np.pi * var) \
                - 0.5 * np.sum((Xi - Xi.mean())**2) / var
            return ll
            
        # With parents: build regression design
        X_reg = []
        y_reg = []
        for t in range(self.T):
            row = []
            lag_has_no_problem = True
            for (parent, lag) in parents:
                if t - lag < 0:
                    lag_has_no_problem = False
                    break
                row.append(self.df.values[parent, t - lag])
            if lag_has_no_problem:
                X_reg.append(row)
                y_reg.append(Xi[t])

        # Too few samples for a valid regression under this graph
        #    -> treat as a parentless model (fallback)
        if len(y_reg) < 2:
            var = np.var(Xi) + 1e-8
            ll = -0.5 * self.T * np.log(2 * np.pi * var) \
                - 0.5 * np.sum((Xi - Xi.mean())**2) / var
            return ll

        X_reg = np.array(X_reg)
        y_reg = np.array(y_reg)
        # Gaussian regression likelihood
        model = LinearRegression().fit(X_reg, y_reg)
        pred = model.predict(X_reg)
        residual = y_reg - pred
        var = np.var(residual) + 1e-8
        ll = -0.5 * len(y_reg) * np.log(2 * np.pi * var) \
            - 0.5 * np.sum(residual**2) / var
        return ll

    # Structural complexity penalty
    # Second term inside the sum of Score_BIC-LP in the paper
    def _bic_penalty_i(self, graph: DBNGraph, gene_i: int):
        k = len(graph.parents_of(gene_i))
        return (k + 2) / 2 * np.log(self.T)
    # Score_exist in the paper
    # Score increases with beta = A[lag, j, i] from lasso.py, i.e. with the Lasso effect size
    def _score_exist(self, graph: DBNGraph):
        total = 0.0
        # inter-slice
        L = self.A.shape[0]
        for lag in range(L):
            for i in range(self.n_genes):
                parents = graph.parents_of(i)
                parents_lag = [p for p in parents if p[1] == lag + 1]
                for (j, _) in parents_lag:
                    beta = self.A[lag, j, i]
                    total += np.log(self.m * beta + self.gamma)

        # intra-slice
        for i in range(self.n_genes):
            parents0 = [p for p in graph.parents_of(i) if p[1] == 0]
            for (j, _) in parents0:
                cij = self.C[j, i]
                total += np.log(self.m * cij + self.gamma)
        return total
    # Score_nonexist in the paper
    # Large beta: an edge that should exist was removed.
    # Small beta: an unnecessary edge was removed.
    def _score_nonexist(self, graph: DBNGraph):
        total = 0.0
        L = self.A.shape[0]

        # inter-slice
        for lag in range(L):
            for i in range(self.n_genes):
                parents = graph.parents_of(i)
                parents_lag = {p[0] for p in parents if p[1] == lag + 1}
                for j in range(self.n_genes):
                    if j not in parents_lag:
                        beta = self.A[lag, j, i]
                        total += np.log(self.m * (1 - beta) + self.gamma)

        # intra-slice
        for i in range(self.n_genes):
            parents0 = {p[0] for p in graph.parents_of(i) if p[1] == 0}
            for j in range(self.n_genes):
                if j not in parents0:
                    cij = self.C[j, i]
                    total += np.log(self.m * (1 - cij) + self.gamma)

        return total
    # Combine all terms
    def score(self, graph: DBNGraph):
        score = 0.0
        for i in range(self.n_genes):
            ll = self._log_likelihood_i(graph, i)
            bic_penalty = self._bic_penalty_i(graph, i)
            score += ll - bic_penalty

        scorebp = self._score_exist(graph) + self._score_nonexist(graph)
        return score + scorebp
