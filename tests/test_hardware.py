"""Half precision only where it is fast (sili_quartz/hardware.py)."""

import pytest
import torch

from sili_quartz.hardware import check_dtype, fastest_dtype, half_ok


def test_cpu_and_fp32_always_pass():
    assert check_dtype("cpu", torch.float16) == torch.float16
    assert fastest_dtype("cpu") == torch.float32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_every_gpu_by_capability():
    for i in range(torch.cuda.device_count()):
        d = f"cuda:{i}"
        assert check_dtype(d, torch.float32) == torch.float32
        if torch.cuda.get_device_capability(i) >= (7, 0):
            assert half_ok(d) and fastest_dtype(d) == torch.float16
        else:  # e.g. the Tesla P40 (6.1): fp32 only
            assert fastest_dtype(d) == torch.float32
            with pytest.raises(ValueError):
                check_dtype(d, torch.float16)
