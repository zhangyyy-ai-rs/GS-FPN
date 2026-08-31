import pytest

torch = pytest.importorskip('torch')
pytest.importorskip('mmcv')
pytest.importorskip('mmdet')

from gs_fpn import GS_FPN  # noqa: E402


def _make_features(channels, sizes):
    return [
        torch.randn(1, channel, size, size, requires_grad=True)
        for channel, size in zip(channels, sizes)
    ]


@pytest.mark.parametrize(
    'channels,sizes,max_offsets,long_53,long_42', [
        ([8, 16, 32], [32, 16, 8], (2.0, 3.0), False, False),
        # Paper-default four-level path: one P5-to-P3 CSR relay.
        ([8, 16, 32, 64], [32, 16, 8, 4], (2.0, 3.0, 4.0), True,
         False),
        # Optional second relay remains covered as an extension.
        ([8, 16, 32, 64], [32, 16, 8, 4], (2.0, 3.0, 4.0), True,
         True),
    ])
def test_forward_backward(channels, sizes, max_offsets, long_53, long_42):
    neck = GS_FPN(
        in_channels=channels,
        out_channels=8,
        num_outs=5,
        norm_cfg=dict(type='GN', num_groups=4, requires_grad=True),
        flow_groups=4,
        max_offset_list=max_offsets,
        proto_channels=8,
        relay_pool_size=2,
        use_long_p5_p3=long_53,
        use_long_p4_p2=long_42)
    features = _make_features(channels, sizes)
    outputs = neck(features)

    assert len(outputs) == 5
    expected_sizes = sizes + [sizes[-1] // (2**index)
                              for index in range(1, 6 - len(sizes))]
    for output, expected_size in zip(outputs, expected_sizes):
        assert output.shape == (1, 8, expected_size, expected_size)

    sum(output.mean() for output in outputs).backward()
    assert all(feature.grad is not None for feature in features)


def test_invalid_configuration():
    with pytest.raises(ValueError):
        GS_FPN(in_channels=[8], out_channels=8)
    with pytest.raises(ValueError):
        GS_FPN(
            in_channels=[8, 16, 32],
            out_channels=8,
            num_outs=2,
            max_offset_list=(2.0, 3.0))
    with pytest.raises(ValueError):
        GS_FPN(
            in_channels=[8, 16, 32],
            out_channels=8,
            max_offset_list=(2.0, ))
