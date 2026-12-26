# SPDX-License-Identifier: Apache-2.0
"""R27 audit-only tests. The exported candidate and its tests are frozen."""
from types import SimpleNamespace
import pytest
import torch
import torch.fx as fx
import vllm.config
from vllm.compilation.backends import _specialize_skinny_gemm
from vllm.config.compilation import CUDAGraphMode
from vllm.model_executor.kernels.linear.cute_dsl import skinny_gemm_plans as plans
from vllm.model_executor.layers.utils import maybe_use_skinny_gemm


def configuration(monkeypatch, endpoints):
    comp = SimpleNamespace(
        cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE,
        compile_ranges_endpoints=endpoints,
    )
    monkeypatch.setattr(
        vllm.config, "get_current_vllm_config_or_none",
        lambda: SimpleNamespace(compilation_config=comp),
    )
    return comp


@pytest.mark.parametrize("cc", [(9,0),(10,0),(10,3),(12,1),(8,0)])
def test_table_isolation(monkeypatch,cc):
    table = plans.SKINNY_GEMM_PLANS_BY_CAPABILITY.get(cc,{})
    monkeypatch.setattr(plans,"get_skinny_gemm_plan",lambda n,k:table.get((n,k)))
    config=configuration(monkeypatch,[16,8192])
    for shape in plans.SM90_DECODE_MLP_PLANS:
        layer=SimpleNamespace(weight=torch.empty(*shape,dtype=torch.bfloat16,device="meta"))
        maybe_use_skinny_gemm(layer)
        assert getattr(layer,"use_skinny_gemm",False)==(cc==(9,0))
    assert config.compile_ranges_endpoints==([4,16,8192] if cc==(9,0) else [16,8192])


@pytest.mark.parametrize("mode",["bias","fp16","unrelated","invariant"])
def test_skip(monkeypatch,mode):
    import vllm.envs as envs
    monkeypatch.setattr(envs,"VLLM_BATCH_INVARIANT",mode=="invariant")
    monkeypatch.setattr(plans,"get_skinny_gemm_plan",lambda n,k:plans.SM90_SKINNY_GEMM_PLANS.get((n,k)))
    config=configuration(monkeypatch,[8192])
    shape=(1024,8192) if mode=="unrelated" else (3584,18944)
    layer=SimpleNamespace(weight=torch.empty(*shape,dtype=torch.float16 if mode=="fp16" else torch.bfloat16,device="meta"),bias=1 if mode=="bias" else None)
    maybe_use_skinny_gemm(layer)
    assert not getattr(layer,"use_skinny_gemm",False)
    assert config.compile_ranges_endpoints==[8192]


@pytest.mark.parametrize("m",[1,2,3,4,5,64])
def test_other_axis(m):
    # Even when the graph interval starts at five but local M is smaller,
    # ordinary linear should compute the projection within the same tolerance.
    shape=(3584,18944)
    g=fx.Graph()
    x,w=g.placeholder("x"),g.placeholder("weight")
    w.meta["example_value"]=torch.empty(*shape,device="meta")
    out=g.call_function(torch.ops.vllm.cuda_skinny_unquantized_gemm.default,(x,w))
    g.output(out)
    base=fx.GraphModule({},g)
    spec=_specialize_skinny_gemm(base,5)
    assert spec is not base and _specialize_skinny_gemm(base,1) is base
    torch.manual_seed(27000+m)
    torch.backends.cuda.matmul.allow_tf32=False
    v=torch.randn(m,shape[1],device="cuda",dtype=torch.bfloat16)
    weight=torch.randn(*shape,device="cuda",dtype=torch.bfloat16)*0.01
    ref=torch.nn.functional.linear(v.float(),weight.float())
    torch.testing.assert_close(spec(v,weight).float(),ref,rtol=.02,atol=.2)
    torch.testing.assert_close(base(v,weight).float(),ref,rtol=.02,atol=.2)
    assert torch.equal(spec(v,weight),torch.nn.functional.linear(v,weight))
    if m>4 or m==3:
        assert torch.equal(base(v,weight),spec(v,weight))
