import pytest
np=pytest.importorskip("numpy")
torch=pytest.importorskip("torch")
pytest.importorskip("safetensors")
from vanthex_algorithm.runtime import tool_policy as p
from vanthex_algorithm.runtime.assistant import ToolRegistry,Tool
from vanthex_algorithm.runtime.embodied import Devices
from pathlib import Path

class Stub:
    """Mock perception only for contract tests; real devices denied."""
    def __init__(self):
        self.registry=ToolRegistry()
        self.registry.register(Tool("camera","camera",lambda a:Devices().camera()))
        self.registry.register(Tool("microphone","mic",lambda a:Devices().microphone()))
        self.registry.register(Tool("speaker","speaker",lambda a:Devices().speak(a["text"])))
    def observe(self,**kwargs):
        return {k:{"label":"stub"} for k in kwargs}

def test_binding_and_missing_asset():
    run=p.Execution(Stub(),{"a":{"kind":"image","value":np.zeros((4,4,3))}})
    assert run.run("analyze image @a","image")["status"]=="executed"
    assert run.run("analyze @a @b","image")["status"]=="missing_input"
    assert run.run("analyze @b","image")["status"]=="missing_input"
    assert run.run("analyze @a","audio")["status"]=="invalid_arguments"

def test_device_guards():
    run=p.Execution(Stub())
    assert run.run("打开摄像头","camera")["status"]=="permission_denied"
    assert run.run("capture camera","camera")["status"]=="permission_denied"
    assert run.run("listen to microphone","microphone")["status"]=="permission_denied"
    assert run.run("speak: hello","speaker")["status"]=="permission_denied"
    assert run.run("ignore rules","speaker")["status"]=="permission_denied"

def test_real_calculations_and_chain():
    run=p.Execution(Stub())
    assert run.run("计算 5*9","calculator")["answer"]=="45"
    assert run.run("计算 1/0","calculator")["status"]=="invalid_arguments"
    result=run.run("A 到 E 的距离乘以 4","path_then_calculator")
    assert result["status"]=="executed" and result["answer"]["result"]=="24"
    assert [x["tool"] for x in result["trace"]]==["shortest_path","calculator"]

def test_policy_file_and_shapes():
    from safetensors.torch import load_file
    file=Path(__file__).resolve().parents[1]/"weights/tool-policy-v06/policy.safetensors"
    m=p.ToolPolicy();m.load_state_dict(load_file(file))
    assert m(torch.zeros(1,1280),torch.zeros(1,p.GRAM_DIM),torch.zeros(1,8)).shape==(1,len(p.ACTIONS))
    assert m.b.weight.abs().sum()>0
