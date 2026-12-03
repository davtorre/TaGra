"""
Shared visual utilities for TaGra paper figures.
"""

# Uniform font-size scaling: multiply every fontsize= argument by this value.
FONTSCALE = 1.3

# Six-colour palette ordered dark-to-light blue, then warm tones.
# Sequential assignment to methods: DBSCAN, HDBSCAN, Dist, KNN, Sim, Gower.
PALETTE = {
    "deep_space_blue":  "#173753",
    "steel_blue":       "#4682B4",
    "cornflower_ocean": "#1D70A2",
    "classic_crimson":  "#DC143C",
    "fiery_terracotta": "#E55934",
    "golden_pollen":    "#FFC857",
}


def get_palette() -> list:
    """Return the TaGra paper palette as an ordered list of hex colour strings."""
    return list(PALETTE.values())
