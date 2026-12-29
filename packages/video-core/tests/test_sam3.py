"""Run our SAM 3 code against the real mlx-vlm library, with a tiny untrained model.

This checks that the pieces fit together, not that the masks are good.
"""

import json

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")


@pytest.fixture
def tiny_model(tmp_path):
    from mlx.utils import tree_flatten
    from mlx_vlm.models.sam3 import Model, ModelConfig

    config = {
        "model_type": "sam3_video",
        "detector_config": {
            "vision_config": {
                "backbone_config": {
                    "hidden_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2,
                    "intermediate_size": 64, "global_attn_indexes": [0],
                },
            },
            "text_config": {
                "hidden_size": 64, "num_hidden_layers": 1, "num_attention_heads": 2, "intermediate_size": 64,
            },
            "detr_encoder_config": {"num_layers": 1},
            "detr_decoder_config": {"num_layers": 1},
        },
    }  # fmt: skip
    model = Model(ModelConfig.from_dict(config))
    mx.save_safetensors(str(tmp_path / "model.safetensors"), dict(tree_flatten(model.parameters())), {"format": "mlx"})
    (tmp_path / "config.json").write_text(json.dumps(config))
    return tmp_path


def test_masks_match_the_frame(tiny_model, monkeypatch):
    from mlx_vlm.models.sam3.processing_sam3 import Sam3Processor
    from video_core import segment

    def tokenizer(text, max_length, **_):
        ids = np.ones((1, max_length), np.int32)
        return {"input_ids": ids, "attention_mask": ids}

    monkeypatch.setattr(Sam3Processor, "tokenizer", staticmethod(tokenizer))
    monkeypatch.setattr(segment.Sam3, "MODEL", str(tiny_model))
    monkeypatch.setattr(segment, "MIN_AREA", 0)

    find = segment.Sam3(resolution=672, threshold=1e-9)
    masks = find(np.random.default_rng(0).integers(0, 255, (90, 160, 3), np.uint8))
    assert masks
    assert all(m.shape == (90, 160) and m.dtype == bool for m in masks)

    find = segment.Sam3(resolution=672, threshold=0.999999)
    assert find(np.zeros((90, 160, 3), np.uint8)) == []


def test_works_again_and_again_from_a_background_thread(tiny_model, monkeypatch):
    """The web app loads and runs the model on one worker thread, once per clip."""
    from concurrent.futures import ThreadPoolExecutor

    from mlx_vlm.models.sam3.processing_sam3 import Sam3Processor
    from video_core import segment

    ids = {"input_ids": np.ones((1, 32), np.int32), "attention_mask": np.ones((1, 32), np.int32)}
    monkeypatch.setattr(Sam3Processor, "tokenizer", staticmethod(lambda *_, **__: ids))
    monkeypatch.setattr(segment.Sam3, "MODEL", str(tiny_model))

    def look():
        return segment.Sam3(resolution=672, threshold=0.999999)(np.zeros((90, 160, 3), np.uint8))

    with ThreadPoolExecutor(max_workers=1) as worker:
        assert worker.submit(look).result() == []
        assert worker.submit(look).result() == []
