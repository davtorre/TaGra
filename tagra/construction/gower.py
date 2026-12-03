"""
Gower distance graph constructor.

This module provides graph construction using Gower distance, which handles
mixed-type feature matrices (continuous, binary, ordinal, nominal) natively.
The decisions a preprocessing pipeline would make (feature types, continuous
kernel, missing-value handling) become explicit constructor parameters.

Gower distance between two points is the mean of per-feature partial
distances, each normalised to [0, 1], over the features observed for both
points (pairwise deletion of missing values):

- Binary   features  : 1 if values differ, 0 if equal
- Nominal  features  : 1 if values differ, 0 if equal (any unordered category)
- Ordinal  features  : numeric codes under the selected ``continuous_metric``
- Continuous features: pluggable — see ``continuous_metric`` parameter

References
----------
Gower, J.C. (1971). A General Coefficient of Similarity and Some of Its
Properties. *Biometrics*, 27(4), 857–871.
"""

from datetime import datetime
from typing import List, Optional, Tuple
import warnings
import numpy as np
import networkx as nx

from .base import GraphConstructor


CONTINUOUS_METRICS = ('range', 'quadratic', 'gaussian', 'laplacian')


class GowerDistanceConstructor(GraphConstructor):
    """
    Graph constructor using Gower distance for mixed-type data.

    Handles heterogeneous EHR feature types natively:

    - **Binary** features (0/1 flags): partial distance = 1 if values differ,
      0 if equal.
    - **Nominal** features (unordered categories, e.g. chest pain type,
      thalassemia code): partial distance = 1 if values differ, 0 if equal.
      Semantically identical to binary but accepts any hashable value, not
      just 0/1.  Use this instead of one-hot encoding to keep the feature
      space compact.
    - **Ordinal** features (e.g. ASA score, AJCC stage): treated as their
      numeric codes under the same ``continuous_metric`` as continuous
      features; no rank transformation is applied.
    - **Continuous** features (e.g. Age, AnesTime): pluggable partial distance
      controlled by ``continuous_metric``.

    The overall Gower distance is the mean of the per-feature partial
    distances over the features observed (non-NaN) for both points, and lies
    in [0, 1]; pairs with no feature in common get distance 1.  Nodes are
    connected when their Gower distance is at or below
    ``distance_threshold``.

    Parameters
    ----------
    distance_threshold : float
        Maximum Gower distance for connecting two nodes.  Must be in (0, 1].
        Typical useful range for EHR data: 0.1 – 0.5.
    feature_types : list of str or None entries, optional
        Per-column type labels.  Each entry must be one of
        ``'continuous'``, ``'binary'``, ``'ordinal'``, ``'nominal'``,
        or ``None``.  A ``None`` entry means "infer this column from data"
        (see :meth:`_infer_feature_types` for inference rules).
        If the argument itself is ``None``, all columns are inferred.
        Pass an explicit ``'ordinal'`` for columns that require ordinal
        semantics, which cannot be inferred automatically.

        Examples::

            # Infer everything
            feature_types=None

            # Specify two columns, infer the rest
            feature_types=['ordinal', None, None, 'binary', None]

            # Specify everything explicitly
            feature_types=['continuous', 'binary', 'ordinal', 'nominal']
    continuous_metric : str, default ``'range'``
        Partial distance function applied to continuous (and ordinal) features:

        ``'range'``
            ``d = |x_i - x_j| / range_k``  — standard Gower partial distance.
            Linear, bounded, scale-invariant.

        ``'quadratic'``
            ``d = (|x_i - x_j| / range_k) ** 2``  — quadratic penalty,
            emphasises large differences; suppresses small ones.

        ``'gaussian'``
            ``d = 1 - exp(-(x_i - x_j)^2 / (2 * σ_k^2))``  where
            ``σ_k`` is the feature standard deviation.  Rapidly saturates
            at 1 for large differences; emphasises local structure.

        ``'laplacian'``
            ``d = 1 - exp(-|x_i - x_j| / σ_k)``  where ``σ_k`` is the
            feature standard deviation.  Slower saturation than Gaussian;
            robust to outliers.

        For ``'gaussian'`` and ``'laplacian'``, features with zero standard
        deviation fall back to binary treatment (0 if equal, 1 if unequal).
        For ``'range'`` and ``'quadratic'``, zero-range features fall back
        the same way.

    verbose : bool, default ``True``
        Whether to print progress messages.

    Raises
    ------
    ValueError
        If ``distance_threshold`` is not in (0, 1], ``continuous_metric``
        is unknown, or ``feature_types`` contains unknown type labels.

    Examples
    --------
    All features continuous (standard Gower):

    >>> constructor = GowerDistanceConstructor(distance_threshold=0.3)
    >>> constructor.construct(G, values)

    Mixed types, Gaussian metric for continuous features:

    >>> ftypes = ['continuous', 'binary', 'binary', 'ordinal', 'continuous']
    >>> constructor = GowerDistanceConstructor(
    ...     distance_threshold=0.25,
    ...     feature_types=ftypes,
    ...     continuous_metric='gaussian',
    ... )
    >>> constructor.construct(G, values)
    """

    def __init__(
        self,
        distance_threshold: float,
        feature_types: Optional[List[str]] = None,
        continuous_metric: str = 'range',
        verbose: bool = True,
    ):
        super().__init__(verbose=verbose)
        if distance_threshold <= 0 or distance_threshold > 1:
            raise ValueError(
                "distance_threshold must be in (0, 1] for Gower distance."
            )
        if continuous_metric not in CONTINUOUS_METRICS:
            raise ValueError(
                f"Unsupported continuous_metric '{continuous_metric}'. "
                f"Choose from: {list(CONTINUOUS_METRICS)}."
            )
        if feature_types is not None:
            valid = {'continuous', 'binary', 'ordinal', 'nominal', None}
            unknown = set(feature_types) - valid
            if unknown:
                raise ValueError(
                    f"Unknown feature type(s): {unknown}. "
                    f"Each entry must be one of 'continuous', 'binary', "
                    f"'ordinal', 'nominal', or None (infer from data)."
                )
        self.distance_threshold = distance_threshold
        self.feature_types = feature_types
        self.continuous_metric = continuous_metric

    @property
    def method_name(self) -> str:
        return "gower"

    def edge_index(
        self,
        values: np.ndarray,
        **kwargs,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Pairs of distinct nodes with Gower distance ``<= distance_threshold``.

        Parameters
        ----------
        values : np.ndarray
            Feature matrix of shape ``(n_nodes, n_features)``.
        **kwargs
            Additional parameters (ignored).

        Raises
        ------
        ValueError
            If ``feature_types`` length does not match the number of columns.
        """
        self.validate_input(values)

        n, p = values.shape

        if self.feature_types is None or None in self.feature_types:
            n_inf = p if self.feature_types is None else sum(
                t is None for t in self.feature_types)
            warnings.warn(
                f"GowerDistanceConstructor: {n_inf} feature type(s) inferred from "
                f"the data. Integer columns with at most 10 distinct values are "
                f"inferred as 'nominal', so ordinal scores and counts lose their "
                f"order, and 'ordinal' is never inferred. Pass feature_types "
                f"explicitly, one entry per column.",
                UserWarning, stacklevel=3,
            )

        if self.feature_types is None:
            feature_types = GowerDistanceConstructor._infer_feature_types(values)
            if self.verbose:
                counts = {t: feature_types.count(t) for t in set(feature_types)}
                print(f"[GowerDistanceConstructor] inferred feature types: {counts}")
        elif None in self.feature_types:
            inferred = GowerDistanceConstructor._infer_feature_types(values)
            feature_types = [
                t if t is not None else inferred[k]
                for k, t in enumerate(self.feature_types)
            ]
            if self.verbose:
                n_inferred = sum(1 for t in self.feature_types if t is None)
                print(
                    f"[GowerDistanceConstructor] partial specification: "
                    f"{n_inferred} column(s) inferred, "
                    f"{len(self.feature_types) - n_inferred} explicit."
                )
        else:
            feature_types = self.feature_types

        if len(feature_types) != p:
            raise ValueError(
                f"feature_types has {len(feature_types)} entries "
                f"but data has {p} features."
            )

        self.params = {
            'distance_threshold': self.distance_threshold,
            'continuous_metric': self.continuous_metric,
            'feature_types': list(feature_types),
            'method': 'gower',
        }

        if self.verbose:
            counts = {t: feature_types.count(t)
                      for t in ('continuous', 'ordinal', 'binary', 'nominal')
                      if t in feature_types}
            print(
                f"{datetime.now()}: Building Gower graph "
                f"(threshold={self.distance_threshold}, "
                f"continuous_metric={self.continuous_metric}, "
                f"feature_types={counts})..."
            )

        D = self._gower_matrix(values.astype(float), feature_types)

        # Lower triangle (i > j): each undirected pair once, no self-loops.
        return np.nonzero(np.tril(D <= self.distance_threshold, k=-1))

    def construct(
        self,
        G: nx.Graph,
        values: np.ndarray,
        **kwargs,
    ) -> None:
        """
        Add undirected edges based on Gower distance threshold.

        Parameters
        ----------
        G : nx.Graph
            NetworkX graph with nodes already added.
        values : np.ndarray
            Feature matrix of shape ``(n_nodes, n_features)``.
        **kwargs
            Additional parameters (ignored).
        """
        rows, cols = self.edge_index(values)
        self._add_edges(G, rows, cols)


    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _infer_feature_types(values: np.ndarray) -> List[str]:
        """Infer Gower feature types from data.

        Rules applied column by column (NaN values are ignored):

        - **binary**   : exactly 2 or fewer unique non-NaN values, both in {0, 1}.
        - **nominal**  : non-binary column whose unique non-NaN values are all
                         integers AND the number of unique values is ≤ 10.
        - **continuous**: all other numeric columns.

        ``'ordinal'`` is not inferred automatically; users who need ordinal
        semantics must supply ``feature_types`` explicitly.

        Parameters
        ----------
        values : np.ndarray, shape (n, p)
            Data matrix; may contain NaN.

        Returns
        -------
        list of str, length p
        """
        _, p = values.shape
        types = []
        for k in range(p):
            col = values[:, k]
            observed = col[~np.isnan(col)]

            if len(observed) == 0:
                types.append('continuous')
                continue

            unique_vals = np.unique(observed)
            n_unique = len(unique_vals)

            if n_unique <= 2 and set(unique_vals).issubset({0.0, 1.0}):
                types.append('binary')
                continue

            all_integer = np.all(observed == np.floor(observed))
            if all_integer and n_unique <= 10:
                types.append('nominal')
                continue

            types.append('continuous')

        return types

    def _gower_matrix(
        self,
        values: np.ndarray,
        feature_types: List[str],
    ) -> np.ndarray:
        """
        Compute the full n×n Gower distance matrix with native NaN handling.

        For each pair (i, j) and feature k, the feature is included in the
        distance only if both x_ik and x_jk are observed (not NaN).  The
        denominator counts only the observed features for each pair, following
        Gower (1971).  Pairs that share no observed features are assigned the
        maximum distance of 1.0.

        Returns
        -------
        D : np.ndarray, shape (n, n), dtype float64
            Symmetric matrix with values in [0, 1].
        """
        n, p = values.shape
        D_sum   = np.zeros((n, n), dtype=np.float64)
        D_count = np.zeros((n, n), dtype=np.float64)

        for k, ftype in enumerate(feature_types):
            col = values[:, k]

            # Pairwise validity mask: both values must be non-NaN
            observed   = ~np.isnan(col)                          # shape (n,)
            valid_pair = observed[:, None] & observed[None, :]   # shape (n, n)

            if ftype in ('binary', 'nominal'):
                # Replace NaN with a sentinel that never compares equal to any
                # real value, so the comparison result is well-defined.
                # (The result for NaN positions is zeroed out by valid_pair.)
                col_safe = np.where(observed, col, np.inf)
                d_k = (col_safe[:, None] != col_safe[None, :]).astype(np.float64)
            else:
                # 'continuous' and 'ordinal'
                d_k = self._continuous_partial(col, observed)

            D_sum   += np.where(valid_pair, d_k,  0.0)
            D_count += valid_pair.astype(np.float64)

        # Pairs with no features in common: assign maximum distance
        no_common = D_count == 0
        D = np.where(no_common, 1.0, D_sum / np.where(no_common, 1.0, D_count))
        return D

    def _continuous_partial(
        self,
        col: np.ndarray,
        observed: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """
        Partial distance matrix for a single continuous or ordinal feature.

        Parameters
        ----------
        col : np.ndarray, shape (n,)
            Raw feature values; may contain NaN.
        observed : np.ndarray of bool, shape (n,), optional
            Mask of non-NaN entries.  If None, all entries are treated as
            observed (backward-compatible behaviour).

        All returned values are in [0, 1].
        """
        if observed is None:
            observed = ~np.isnan(col)

        # Replace NaN with 0 for arithmetic; these positions are masked out
        # by the valid_pair matrix in _gower_matrix.
        col_safe = np.where(observed, col, 0.0)
        col_obs  = col[observed]   # observed values only — for range / sigma

        abs_diff = np.abs(col_safe[:, None] - col_safe[None, :])

        if self.continuous_metric in ('range', 'quadratic'):
            r = (col_obs.max() - col_obs.min()) if len(col_obs) > 1 else 0.0
            if r == 0:
                return (abs_diff > 0).astype(np.float64)
            d = abs_diff / r
            return d ** 2 if self.continuous_metric == 'quadratic' else d

        sigma = col_obs.std() if len(col_obs) > 1 else 0.0
        if sigma == 0:
            return (abs_diff > 0).astype(np.float64)

        if self.continuous_metric == 'gaussian':
            diff_sq = (col_safe[:, None] - col_safe[None, :]) ** 2
            return 1.0 - np.exp(-diff_sq / (2.0 * sigma ** 2))

        # laplacian
        return 1.0 - np.exp(-abs_diff / sigma)
