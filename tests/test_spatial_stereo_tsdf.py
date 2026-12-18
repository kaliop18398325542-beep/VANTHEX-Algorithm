import pytest
from vanthex_algorithm.spatial.stereo import stereo_sad_disparity, disparity_to_depth
from vanthex_algorithm.spatial.tsdf import TSDFVolume

def test_disparity_to_metric_depth():
    assert disparity_to_depth([[10, 5, 0]], fx=100, baseline=0.1) == ((1.0, 2.0, 0.0),)

def test_disparity_rejects_invalid_camera():
    with pytest.raises(ValueError):
        disparity_to_depth([[1]], fx=0, baseline=0.1)

def test_stereo_sad_finds_known_shift():
    left = [[float((x*17+y*13+x*y*3)%251) for x in range(24)] for y in range(12)]
    shift=2
    right = [[left[y][min(23,x+shift)] for x in range(24)] for y in range(12)]
    disparity=stereo_sad_disparity(left,right,min_disparity=0,max_disparity=4,block_radius=1,uniqueness_ratio=0)
    assert any(row[x] == shift for row in disparity for x in range(8,20))

def test_tsdf_integrates_surface_band_and_exports_surface_points():
    volume=TSDFVolume(voxel_size=0.1,truncation=0.2)
    volume.integrate((0,0,0),[(0,0,1)])
    assert len(volume)>0
    assert volume.surface_points(max_abs_distance=0.5)

def test_tsdf_accumulates_and_clears():
    volume=TSDFVolume(voxel_size=0.1,truncation=0.2)
    volume.integrate((0,0,0),[(0,0,1)])
    count=len(volume)
    volume.integrate((0,0,0),[(0,0,1)])
    assert len(volume)==count
    volume.clear()
    assert len(volume)==0

def test_tsdf_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        TSDFVolume(voxel_size=0.1,truncation=0.01)
