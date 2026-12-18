import pytest

from vanthex_algorithm import FeatureSpec, MultiDomainFusion
from vanthex_algorithm.spatial import GridCell, OccupancyGrid2D, path_risk_signals


def test_spatial_path_adapter_feeds_fusion_core():
    grid = OccupancyGrid2D(5, 2, 1.0)
    grid.update(GridCell(2, 0), occupied=True)
    signals = path_risk_signals(grid, {
        "safe": [GridCell(0, 1), GridCell(1, 1)],
        "blocked": [GridCell(1, 0), GridCell(2, 0), GridCell(3, 0)],
    })
    fusion = MultiDomainFusion([
        FeatureSpec("path_occupancy_risk", "spatial", 0, 1, "lower")
    ])
    ranked = fusion.rank(signals)
    assert ranked[0].candidate_id == "safe"
    assert ranked[1].candidate_id == "blocked"


def test_path_adapter_rejects_empty_path_and_invalid_confidence():
    grid = OccupancyGrid2D(2, 2, 1.0)
    with pytest.raises(ValueError):
        path_risk_signals(grid, {"empty": []})
    with pytest.raises(ValueError):
        path_risk_signals(grid, {"p": [GridCell(0, 0)]}, confidence=1.2)
