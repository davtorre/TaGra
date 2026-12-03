"""
K-Nearest Neighbors graph constructor.

This module provides graph construction using K-nearest neighbors algorithm.
"""

from datetime import datetime
from typing import Optional, Tuple
import numpy as np
import networkx as nx
from scipy.spatial import cKDTree

from .base import GraphConstructor


class KNNConstructor(GraphConstructor):
    """
    Graph constructor using K-Nearest Neighbors.

    Creates edges between each node and its k nearest neighbors based on
    Euclidean distance in the feature space.

    Parameters
    ----------
    k : int, default=5
        Number of nearest neighbors to connect
    verbose : bool, default=True
        Whether to print progress messages

    Examples
    --------
    >>> constructor = KNNConstructor(k=5)
    >>> constructor.construct(G, values)
    """

    def __init__(self, k: int = 5, verbose: bool = True):
        super().__init__(verbose=verbose)
        self.k = k

    @property
    def method_name(self) -> str:
        return "knn"

    def edge_index(
        self,
        values: np.ndarray,
        k: Optional[int] = None,
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Edges from each node to its k nearest neighbours (Euclidean).

        Each node is queried for its ``k + 1`` nearest points and the first
        one, normally the node itself, is dropped.

        Notes
        -----
        With exact duplicate rows the first returned point can be a duplicate
        instead of the node itself; the node then keeps itself as a neighbour
        (a self-loop, which NetworkX counts twice in the degree) and loses the
        duplicate.  This reproduces the behaviour of TaGra <= 2.0.

        Parameters
        ----------
        values : np.ndarray
            Numeric values array of shape (n_nodes, n_features)
        k : int, optional
            Override the default k value
        **kwargs
            Additional parameters (ignored)
        """
        self.validate_input(values)

        k_use = k if k is not None else self.k
        self.params = {'k': k_use, 'method': 'knn'}

        if self.verbose:
            print(f"{datetime.now()}: Building KNN graph with k={k_use}...")

        n = len(values)
        _, indices = cKDTree(values).query(values, k=k_use + 1)
        indices = np.asarray(indices).reshape(n, -1)
        rows = np.repeat(np.arange(n), indices.shape[1] - 1)
        cols = indices[:, 1:].ravel()
        keep = cols < n          # cKDTree pads with index n when k + 1 > n
        return rows[keep], cols[keep]

    def construct(
        self,
        G: nx.Graph,
        values: np.ndarray,
        k: Optional[int] = None,
        **kwargs
    ) -> None:
        """
        Add edges based on k-nearest neighbors.

        Parameters
        ----------
        G : nx.Graph
            NetworkX graph with nodes already added
        values : np.ndarray
            Numeric values array of shape (n_nodes, n_features)
        k : int, optional
            Override the default k value
        **kwargs
            Additional parameters (ignored)
        """
        rows, cols = self.edge_index(values, k=k)
        self._add_edges(G, rows, cols)
