import pytest
import torch

from hwclone.model.device import select_device
from hwclone.saber import HandwritingOCR


def test_pascal_needs_a_compatible_wheel(monkeypatch):
    monkeypatch.delenv("HWCLONE_DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (6, 1))
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_70", "sm_120"])
    assert select_device() == "cpu"
    with pytest.raises(ValueError, match="unsupported"):
        select_device("cuda")
    monkeypatch.setattr(torch.cuda, "get_arch_list", lambda: ["sm_60", "sm_70"])
    assert select_device() == "cuda"
    monkeypatch.setenv("HWCLONE_DEVICE", "cpu")
    assert select_device() == "cpu"


def test_ocr_batch_reduction_keeps_every_line_in_order():
    class LimitedOCR(HandwritingOCR):
        def __init__(self):
            self.torch = torch
            self.batch_size = 8

        def _generate(self, images):
            if len(images) > 2:
                raise torch.cuda.OutOfMemoryError()
            return [(image, 0.9) for image in images]

    engine = LimitedOCR()
    rows = [str(i) for i in range(19)]
    assert engine.batch(rows) == rows
    assert engine.batch_size == 2
