"""Dependency-light GS-FPN smoke test for an MMDetection 2.28.2 host."""

from pathlib import Path

import torch
from mmcv import Config
from mmdet.models import build_detector

import gs_fpn  # noqa: F401
from gs_fpn import GS_FPN


ROOT = Path(__file__).resolve().parents[1]


def make_features(channels, sizes, device):
    return [
        torch.randn(
            1, channel, size, size, device=device, requires_grad=True)
        for channel, size in zip(channels, sizes)
    ]


def check_neck(channels, sizes, offsets, long_relays, device):
    neck = GS_FPN(
        in_channels=channels,
        out_channels=8,
        num_outs=5,
        norm_cfg=dict(type='GN', num_groups=4, requires_grad=True),
        act_cfg=dict(type='Swish'),
        flow_groups=4,
        max_offset_list=offsets,
        proto_channels=8,
        relay_pool_size=2,
        use_long_p5_p3=long_relays[0],
        use_long_p4_p2=long_relays[1]).to(device)
    assert (neck.long_relay_53 is not None) == long_relays[0]
    assert (neck.long_relay_42 is not None) == long_relays[1]
    features = make_features(channels, sizes, device)
    outputs = neck(features)
    assert len(outputs) == 5
    assert all(output.shape[1] == 8 for output in outputs)
    sum(output.mean() for output in outputs).backward()
    assert all(feature.grad is not None for feature in features)
    return [tuple(output.shape) for output in outputs]


def detector_num_classes(detector):
    if hasattr(detector, 'bbox_head'):
        return [detector.bbox_head.num_classes]
    bbox_head = detector.roi_head.bbox_head
    if hasattr(bbox_head, '__iter__') and not hasattr(
            bbox_head, 'num_classes'):
        return [head.num_classes for head in bbox_head]
    return [bbox_head.num_classes]


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    torch.manual_seed(0)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(0)

    three_shapes = check_neck(
        [8, 16, 32], [32, 16, 8], (2.0, 2.0), (True, False), device)
    four_shapes = check_neck(
        [8, 16, 32, 64],
        [32, 16, 8, 4],
        (2.0, 2.0, 2.0),
        (True, True),
        device)
    print('GSFPN_WITNESS', device, three_shapes, four_shapes)

    config_dir = ROOT / 'configs' / 'gs_fpn'
    config_paths = sorted(config_dir.glob('*_dota.py'))
    assert len(config_paths) == 8
    for config_path in config_paths:
        cfg = Config.fromfile(str(config_path))
        detector = build_detector(cfg.model)
        class_counts = detector_num_classes(detector)
        assert class_counts and set(class_counts) == {15}
        assert detector.neck.__class__.__name__ == 'GS_FPN'
        print('CONFIG_WITNESS', config_path.name, class_counts)

    print('SMOKE_TEST_OK')


if __name__ == '__main__':
    main()
