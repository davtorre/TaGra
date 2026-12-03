"""
Unit tests for GowerDistanceConstructor._infer_feature_types.
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

import numpy as np
from tagra.construction.gower import GowerDistanceConstructor

infer = GowerDistanceConstructor._infer_feature_types


def test_binary():
    col = np.array([[0.0], [1.0], [0.0], [np.nan]])
    assert infer(col) == ['binary'], f"Expected binary, got {infer(col)}"
    print("PASS: binary column inferred correctly")


def test_binary_single_value():
    """A column with only 0s is also binary (degenerate case)."""
    col = np.array([[0.0], [0.0], [0.0]])
    assert infer(col) == ['binary'], f"Expected binary, got {infer(col)}"
    print("PASS: single-value binary column inferred correctly")


def test_nominal():
    col = np.array([[1.0], [2.0], [3.0], [2.0], [1.0]])
    assert infer(col) == ['nominal'], f"Expected nominal, got {infer(col)}"
    print("PASS: nominal column inferred correctly")


def test_continuous():
    col = np.array([[0.1], [0.5], [1.7], [3.2], [2.8]])
    assert infer(col) == ['continuous'], f"Expected continuous, got {infer(col)}"
    print("PASS: continuous column inferred correctly")


def test_many_integer_levels_is_continuous():
    """Integer column with > 10 unique values should be treated as continuous."""
    col = np.arange(1, 20).reshape(-1, 1).astype(float)
    assert infer(col) == ['continuous'], f"Expected continuous, got {infer(col)}"
    print("PASS: high-cardinality integer column treated as continuous")


def test_fully_missing_column():
    col = np.array([[np.nan], [np.nan], [np.nan]])
    assert infer(col) == ['continuous'], f"Expected continuous fallback, got {infer(col)}"
    print("PASS: fully missing column defaults to continuous")


def test_mixed_columns():
    values = np.array([
        [0.0, 1.0, 0.5],
        [1.0, 2.0, 1.3],
        [0.0, 3.0, 2.1],
        [1.0, 2.0, 0.8],
    ])
    result = infer(values)
    assert result == ['binary', 'nominal', 'continuous'], \
        f"Expected ['binary', 'nominal', 'continuous'], got {result}"
    print("PASS: mixed column types inferred correctly")


def test_construct_uses_inference_when_no_types_given():
    """construct() with feature_types=None should not raise and should produce
    a valid graph using inferred types."""
    import networkx as nx
    values = np.array([
        [0.0, 1.0, 0.5],
        [1.0, 2.0, 1.3],
        [0.0, 3.0, 2.1],
    ], dtype=float)
    G = nx.Graph()
    G.add_nodes_from(range(3))
    ctor = GowerDistanceConstructor(
        distance_threshold=0.6,
        feature_types=None,  # trigger inference
        verbose=True,
    )
    ctor.construct(G, values)
    assert G.number_of_nodes() == 3
    print(f"PASS: construct() with inferred types — {G.number_of_edges()} edge(s)")


def test_partial_spec_none_entries_inferred():
    """None entries in feature_types should be inferred from data."""
    values = np.array([
        [0.0, 1.0, 0.5],
        [1.0, 2.0, 1.3],
        [0.0, 3.0, 2.1],
        [1.0, 2.0, 0.8],
    ], dtype=float)
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(range(4))
    ctor = GowerDistanceConstructor(
        distance_threshold=0.6,
        feature_types=['ordinal', None, None],
        verbose=True,
    )
    ctor.construct(G, values)
    resolved = ctor.params['feature_types']
    assert resolved[0] == 'ordinal',    f"Expected ordinal, got {resolved[0]}"
    assert resolved[1] == 'nominal',    f"Expected nominal, got {resolved[1]}"
    assert resolved[2] == 'continuous', f"Expected continuous, got {resolved[2]}"
    print(f"PASS: partial spec resolved correctly: {resolved}")


def test_partial_spec_all_explicit_unchanged():
    """A list with no None entries should behave exactly as before."""
    values = np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 0.0]], dtype=float)
    import networkx as nx
    G = nx.Graph()
    G.add_nodes_from(range(3))
    ctor = GowerDistanceConstructor(
        distance_threshold=0.5,
        feature_types=['binary', 'binary'],
        verbose=False,
    )
    ctor.construct(G, values)
    assert ctor.params['feature_types'] == ['binary', 'binary']
    print("PASS: fully explicit list unchanged by partial-spec logic")


def test_init_rejects_invalid_type():
    """Unknown type strings should still raise ValueError."""
    try:
        GowerDistanceConstructor(
            distance_threshold=0.3,
            feature_types=['continuous', 'unknown_type'],
        )
        assert False, "Expected ValueError"
    except ValueError:
        print("PASS: invalid type string raises ValueError")


if __name__ == "__main__":
    test_binary()
    test_binary_single_value()
    test_nominal()
    test_continuous()
    test_many_integer_levels_is_continuous()
    test_fully_missing_column()
    test_mixed_columns()
    test_construct_uses_inference_when_no_types_given()
    test_partial_spec_none_entries_inferred()
    test_partial_spec_all_explicit_unchanged()
    test_init_rejects_invalid_type()
    print("\nAll tests passed.")
