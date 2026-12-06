from pathlib import Path

import pytest

pytest.importorskip('torch')
mmcv = pytest.importorskip('mmcv')
pytest.importorskip('mmdet')

import gs_fpn  # noqa: F401,E402
from mmdet.models import build_detector  # noqa: E402


CONFIG_DIR = Path(__file__).parents[1] / 'configs' / 'gs_fpn'
CONFIGS = sorted(CONFIG_DIR.glob('*_dota.py'))


def test_release_contains_all_manuscript_dota_configs():
    assert len(CONFIGS) == 8


@pytest.mark.parametrize('config_path', CONFIGS, ids=lambda path: path.stem)
def test_dota_config_builds_with_15_classes(config_path):
    cfg = mmcv.Config.fromfile(str(config_path))
    detector = build_detector(cfg.model)

    if hasattr(detector, 'bbox_head'):
        assert detector.bbox_head.num_classes == 15
    else:
        bbox_head = detector.roi_head.bbox_head
        if hasattr(bbox_head, '__iter__') and not hasattr(
                bbox_head, 'num_classes'):
            assert all(head.num_classes == 15 for head in bbox_head)
        else:
            assert bbox_head.num_classes == 15

    assert detector.neck.__class__.__name__ == 'GS_FPN'
    assert all(offset == 2.0 for offset in detector.neck.max_offset_list)
    if len(cfg.model.neck.in_channels) == 3:
        assert cfg.model.neck.use_long_p5_p3 is True
        assert detector.neck.long_relay_53 is not None
        assert detector.neck.long_relay_42 is None
