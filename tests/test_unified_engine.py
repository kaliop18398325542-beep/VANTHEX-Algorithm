import pytest
from vanthex_algorithm.core.engine import AlgorithmSpec, VANTHEXEngine
from vanthex_algorithm.core.fusion import FeatureSpec, MultiDomainFusion, Signal

def test_engine_runs_dependencies_in_order_and_exposes_outputs():
    engine=VANTHEXEngine()
    engine.register(AlgorithmSpec("depth","spatial",lambda c:[(0,0,1)],"points"))
    engine.register(AlgorithmSpec("map","spatial",lambda c:len(c["points"]),"map_size",consumes=("points",),depends_on=("depth",)))
    report=engine.run({"frame":"depth-frame"},algorithms=("map",))
    assert report.outputs["map_size"]==1
    assert [x.name for x in report.executions]==["depth","map"]
    assert report.succeeded

def test_engine_isolates_failure_and_runs_independent_stages():
    engine=VANTHEXEngine()
    def fail(_): raise RuntimeError("sensor failure")
    engine.register(AlgorithmSpec("sensor","vision",fail,"detections"))
    engine.register(AlgorithmSpec("track","vision",lambda c:[],"tracks",depends_on=("sensor",)))
    engine.register(AlgorithmSpec("audio","audio",lambda c:"ok","speech"))
    report=engine.run({})
    states={x.name:x.status for x in report.executions}
    assert states=={"audio":"success","sensor":"failed","track":"skipped"}
    assert report.outputs["speech"]=="ok"

def test_engine_validates_dependencies_and_missing_inputs():
    engine=VANTHEXEngine()
    with pytest.raises(ValueError):
        engine.register(AlgorithmSpec("bad","vision",lambda c:None,"x",depends_on=("missing",)))
    engine.register(AlgorithmSpec("needs","spatial",lambda c:None,"y",consumes=("depth",)))
    report=engine.run({})
    assert report.executions[0].status=="failed"

def test_engine_integrates_fusion_and_coverage():
    fusion=MultiDomainFusion([FeatureSpec("latency","server",0,10),FeatureSpec("quality","vision",0,1,direction="higher")])
    engine=VANTHEXEngine(fusion)
    report=engine.run({},signals=[Signal("candidate-a","latency",2,1),Signal("candidate-a","quality",0.9,0.8)],minimum_coverage=0.5)
    assert len(report.fusion)==1
    assert report.fusion[0].candidate_id=="candidate-a"

def test_engine_rejects_unconfigured_fusion():
    with pytest.raises(ValueError):
        VANTHEXEngine().run({},signals=[Signal("a","x",1)])
