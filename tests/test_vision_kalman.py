import pytest
from vanthex_algorithm.vision import Detection, KalmanBoxFilter, KalmanIoUTracker

def det(name,box,label="person"):
    return Detection(name,label,*box,0.9)

def test_kalman_filter_predicts_and_corrects():
    f=KalmanBoxFilter((0,0,10,10),measurement_variance=1)
    f.update((2,0,12,10))
    predicted=f.predict()
    assert predicted[0]>2
    corrected=f.update((4,0,14,10))
    assert corrected[0]>predicted[0]

def test_kalman_filter_validates_input():
    with pytest.raises(ValueError): KalmanBoxFilter((0,0,0,10))
    f=KalmanBoxFilter((0,0,10,10))
    with pytest.raises(ValueError): f.predict(0)
    with pytest.raises(ValueError): f.update((0,0,0,10))
    with pytest.raises(ValueError): KalmanBoxFilter((0,0,1,1),process_variance=0)

def test_kalman_tracker_associates_and_retains_lost_track():
    t=KalmanIoUTracker(iou_threshold=0.1,max_age=1)
    a=t.update([det("a",(0,0,10,10))])[0]
    b=t.update([det("b",(2,0,12,10))])[0]
    assert a.track_id==b.track_id and b.hits==2
    lost=t.update([])
    assert lost[0].missed==1
    recovered=t.update([det("c",(6,0,16,10))])
    assert recovered[0].track_id==a.track_id

def test_kalman_tracker_class_aware_and_reset():
    t=KalmanIoUTracker(min_hits=2)
    first=t.update([det("a",(0,0,10,10))])[0]
    assert t.confirmed_tracks()==()
    other=t.update([det("b",(0,0,10,10),"car")])
    assert other[0].track_id!=first.track_id
    t.reset()
    assert t.update([det("c",(0,0,10,10))])[0].track_id=="kalman-000001"

def test_kalman_tracker_rejects_invalid_configuration():
    with pytest.raises(ValueError): KalmanIoUTracker(iou_threshold=float("nan"))
    with pytest.raises(ValueError): KalmanIoUTracker(max_age=-1)
    with pytest.raises(ValueError): KalmanIoUTracker(min_hits=0)
