"""
Graph-based density clustering: degree filter + connected components.

The TaGra density-clustering pipeline has three stages:

1. a constructor builds a proximity graph on the rows of a table;
2. nodes with degree below ``min_degree`` (the degree filter, delta) are noise;
3. the connected components of the remaining nodes are the clusters.

With :class:`~tagra.construction.DistanceThresholdConstructor` and
``min_degree = min_samples - 1`` this is exactly DBSCAN* (Campello et al.
2013).  Stages 2 and 3 run on a ``scipy.sparse`` adjacency matrix with
``scipy.sparse.csgraph.connected_components``; no NetworkX graph is built.

Examples
--------
>>> from tagra.construction import GowerDistanceConstructor
>>> from tagra.clustering import density_clustering
>>> labels = density_clustering(
...     X_raw,
...     GowerDistanceConstructor(distance_threshold=0.1,
...                              feature_types=feature_types, verbose=False),
...     min_degree=5,
... )                                              # -1 = noise

Several degree filters on one graph (the graph is built once):

>>> A = constructor.adjacency(X_raw)
>>> labels = {d: degree_filter_components(A, d) for d in range(1, 21)}
"""

from typing import Union

import numpy as np
import networkx as nx
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from .construction.base import GraphConstructor


def node_degrees(A: sp.spmatrix) -> np.ndarray:
    """
    Degree of every node of an undirected graph given as adjacency matrix.

    A self-loop counts twice, as in NetworkX (``G.degree``).
    """
    A = sp.csr_matrix(A)
    nonzero = np.diff(A.indptr)                 # stored entries per row
    loops = (A.diagonal() != 0).astype(np.int64)
    return nonzero + loops


def degree_filter_components(
    A: Union[sp.spmatrix, np.ndarray, nx.Graph],
    min_degree: int,
) -> np.ndarray:
    """
    Cluster labels from a proximity graph: degree filter + connected components.

    Parameters
    ----------
    A : scipy.sparse matrix, dense array or networkx.Graph
        Symmetric adjacency matrix of the graph on nodes ``0 .. n-1`` (any
        non-zero entry is an edge), e.g. from ``constructor.adjacency(values)``.
        A NetworkX graph with nodes ``0 .. n-1`` is converted first.
    min_degree : int
        Degree filter delta: nodes with degree ``< min_degree`` are noise.

    Returns
    -------
    labels : np.ndarray of int, shape (n,)
        ``-1`` for noise, ``0, 1, ...`` for clusters, numbered by the smallest
        node index they contain (the order NetworkX's ``connected_components``
        gives on a graph whose nodes were added as ``0 .. n-1``).
    """
    if isinstance(A, nx.Graph):
        A = nx.to_scipy_sparse_array(A, nodelist=range(A.number_of_nodes()),
                                     format='csr')
    A = sp.csr_matrix(A)
    A.eliminate_zeros()
    n = A.shape[0]
    if A.shape != (n, n):
        raise ValueError(f"Adjacency matrix must be square, got {A.shape}.")

    labels = np.full(n, -1, dtype=np.int64)
    keep = np.flatnonzero(node_degrees(A) >= min_degree)
    if keep.size:
        _, comp = connected_components(A[keep][:, keep], directed=False)
        # Renumber by smallest member (``keep`` is sorted): stable, documented order.
        _, first = np.unique(comp, return_index=True)
        rank = np.empty(first.size, dtype=np.int64)
        rank[np.argsort(first)] = np.arange(first.size)
        labels[keep] = rank[comp]
    return labels


def density_clustering(
    values: np.ndarray,
    constructor: GraphConstructor,
    min_degree: int,
) -> np.ndarray:
    """
    Run the three-stage pipeline on a data matrix.

    Parameters
    ----------
    values : np.ndarray, shape (n, p)
        Data matrix in the form the constructor expects (preprocessed for
        Dist / KNN / Sim, raw mixed-type for Gower).
    constructor : GraphConstructor
        Any TaGra constructor, e.g. ``GowerDistanceConstructor(...)``.
    min_degree : int
        Degree filter delta.

    Returns
    -------
    labels : np.ndarray of int, shape (n,)
        ``-1`` for noise, cluster ids otherwise.
    """
    return degree_filter_components(constructor.adjacency(values), min_degree)
