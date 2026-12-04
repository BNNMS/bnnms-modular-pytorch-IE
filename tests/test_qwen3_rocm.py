import os

import pytest
import torch
from test_qwen3_modules import tiny_model, write_module

from bananamilkshakes.runtime.qwen3_inference import Qwen3InferenceSession


@pytest.mark.skipif(
    os.environ.get("BNNMS_RUN_ROCM_TESTS") != "1"
    or torch.version.hip is None
    or not torch.cuda.is_available(),
    reason="Set BNNMS_RUN_ROCM_TESTS=1 to run an explicit ROCm device check",
)
def test_rocm_keeps_fp32_branches_with_bf16_foundation(tmp_path):
    device = torch.device("cuda:0")
    free_bytes, _ = torch.cuda.mem_get_info(device)
    if free_bytes < 3 * 1024**3:
        pytest.skip(f"Only {free_bytes} bytes of ROCm VRAM are free")
    model = tiny_model().to(device)
    session = Qwen3InferenceSession(model)
    checkpoint, _ = write_module(tmp_path / "assistant.safetensors", model, "assistant")
    status = session.load_module(checkpoint, module_id="assistant")
    assert status.dtype is torch.float32 and status.device == device
    session.activate_module("assistant")
    logits = session.forward(torch.tensor([[1, 2, 3]], device=device))
    assert logits.device == device and logits.dtype is torch.bfloat16
    dense = [
        parameter
        for name, parameter in model.named_parameters()
        if ".branches." not in name
    ]
    branch = [
        parameter
        for name, parameter in model.named_parameters()
        if ".branches." in name
    ]
    assert all(parameter.dtype is torch.bfloat16 for parameter in dense)
    assert branch and all(parameter.dtype is torch.float32 for parameter in branch)
    session.close()
