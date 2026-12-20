from pathlib import Path
import hashlib
import pytest
from vanthex_algorithm.runtime.source_index import SourceIndex

def test_catalog_provenance_and_exact_lookup():
    root=Path(__file__).resolve().parents[1]
    idx=SourceIndex(root)
    assert idx.summary()["files"]>50 and idx.summary()["symbols"]>100
    hit=idx.lookup("dijkstra")[0]
    assert hit["symbol"]=="dijkstra"
    assert hit["sha256"]==hashlib.sha256((root/hit["path"]).read_bytes()).hexdigest()
    assert "def dijkstra(" in hit["source"]
    assert idx.lookup("BM25Index")[0]["symbol"]=="BM25Index"
    with pytest.raises(ValueError):idx.lookup("dijkstra",11)
