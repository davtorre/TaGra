"""
Base class for graph constructors.

This module defines the abstract base class that all graph construction
methods must implement.
"""

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Optional, Dict, Any, Tuple
import numpy as np
import networkx as nx
import scipy.sparse as sp


def edges_to_adjacency(n: int, rows: np.ndarray, cols: np.ndarray) -> sp.csr_matrix:
    """
    Symmetric 0/1 adjacency matrix of an undirected graph on nodes 0..n-1.

    Each pair (rows[t], cols[t]) is one undirected edge; duplicates and the
    two orientations of the same edge collapse to a single entry.  A pair
    (i, i) is a self-loop and is stored on the diagonal.

    Returns
    -------
    scipy.sparse.csr_matrix, shape (n, n), dtype int8
    """
    rows = np.asarray(rows, dtype=np.int64).ravel()
    cols = np.asarray(cols, dtype=np.int64).ravel()
    both_r = np.concatenate([rows, cols])
    both_c = np.concatenate([cols, rows])
    A = sp.csr_matrix(
        (np.ones(both_r.size, dtype=np.int32), (both_r, both_c)), shape=(n, n)
    )
    A.sum_duplicates()
    A.data[:] = 1
    return A.astype(np.int8)


class GraphConstructor(ABC):
    """
    Abstract base class for graph construction methods.

    All graph construction methods (KNN, distance threshold, similarity threshold,
    Gower) inherit from this class and implement the `construct` method.

    The built-in constructors also implement :meth:`edge_index`, which returns
    the edges as index arrays.  On it rest two outputs:

    - :meth:`construct` adds the edges to a NetworkX graph (graph analysis,
      visualisation, export);
    - :meth:`adjacency` returns them as a ``scipy.sparse`` matrix, the fast path
      used by :func:`tagra.clustering.density_clustering`.

    A custom constructor that implements only ``construct`` still works with
    :meth:`adjacency`, through a slower NetworkX fallback.

    Parameters
    ----------
    verbose : bool, default=True
        Whether to print progress messages

    Attributes
    ----------
    verbose : bool
        Verbosity flag
    params : Dict[str, Any]
        Parameters used for construction (set during construct())
    """

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.params: Dict[str, Any] = {}

    @property
    @abstractmethod
    def method_name(self) -> str:
        """Return the name of this construction method."""
        pass

    @abstractmethod
    def construct(
        self,
        G: nx.Graph,
        values: np.ndarray,
        **kwargs
    ) -> None:
        """
        Add edges to the graph based on the construction method.

        Parameters
        ----------
        G : nx.Graph
            NetworkX graph with nodes already added
        values : np.ndarray
            Numeric values array of shape (n_nodes, n_features)
        **kwargs
            Method-specific parameters

        Notes
        -----
        This method modifies the graph in place by adding edges.
        """
        pass

    def edge_index(
        self,
        values: np.ndarray,
        **kwargs
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Edges of the graph on nodes ``0 .. len(values)-1`` as two index arrays.

        Returns
        -------
        rows, cols : np.ndarray of int
            Edge ``t`` joins ``rows[t]`` and ``cols[t]`` (undirected).

        Raises
        ------
        NotImplementedError
            In this base class; built-in constructors override it.
        """
        raise NotImplementedError

    def _add_edges(self, G: nx.Graph, rows: np.ndarray, cols: np.ndarray) -> int:
        """Add edges to ``G`` in one call; return how many were new."""
        before = G.number_of_edges()
        G.add_edges_from(zip(np.asarray(rows).tolist(), np.asarray(cols).tolist()))
        n_new = G.number_of_edges() - before
        if self.verbose:
            print(f"{datetime.now()}: Added {n_new} edges ({self.method_name}).")
        return n_new

    def adjacency(self, values: np.ndarray, **kwargs) -> sp.csr_matrix:
        """
        Build the graph as a sparse adjacency matrix, without NetworkX.

        Same edges as :meth:`construct` on an empty graph with nodes
        ``0 .. len(values)-1``.

        Parameters
        ----------
        values : np.ndarray
            Array of shape (n_nodes, n_features).
        **kwargs
            Passed to :meth:`edge_index` (method-specific overrides).

        Returns
        -------
        scipy.sparse.csr_matrix, shape (n_nodes, n_nodes)
            Symmetric 0/1 matrix; self-loops, if any, on the diagonal.
        """
        n = len(values)
        try:
            rows, cols = self.edge_index(values, **kwargs)
        except NotImplementedError:
            G = nx.Graph()
            G.add_nodes_from(range(n))
            self.construct(G, values, **kwargs)
            if G.number_of_edges():
                rows, cols = (np.array(e) for e in zip(*G.edges()))
            else:
                rows = cols = np.empty(0, dtype=np.int64)
        return edges_to_adjacency(n, rows, cols)

    def validate_input(self, values: np.ndarray) -> None:
        """
        Validate input values array.

        Parameters
        ----------
        values : np.ndarray
            Input values to validate

        Raises
        ------
        ValueError
            If values are invalid
        """
        if values is None or len(values) == 0:
            raise ValueError("Values array cannot be empty")
        if len(values.shape) != 2:
            raise ValueError(f"Values must be 2D array, got shape {values.shape}")
        if values.shape[1] == 0:
            raise ValueError("No features in values array")

    def get_params(self) -> Dict[str, Any]:
        """
        Get parameters used for construction.

        Returns
        -------
        Dict[str, Any]
            Parameters dictionary
        """
        return self.params.copy()
