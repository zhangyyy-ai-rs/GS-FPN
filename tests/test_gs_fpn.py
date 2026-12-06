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
        ([8, 16, 32], [32, 16, 8], (2.0, 2.0), False, False),
        ([8, 16, 32], [32, 16, 8], (2.0, 2.0), True, False),
        ([8, 16, 32, 64], [32, 16, 8, 4], (2.0, 2.0, 2.0), True,
         False),
        ([8, 16, 32, 64], [32, 16, 8, 4], (2.0, 2.0, 2.0), True,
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
    assert (neck.long_relay_53 is not None) == long_53
    assert (neck.long_relay_42 is not None) == long_42
    relay_calls = []
    if neck.long_relay_53 is not None:
        def record_relay(module, inputs, output):
            relay_calls.append((tuple(inputs[0].shape), tuple(inputs[1].shape)))

        neck.long_relay_53.register_forward_hook(record_relay)
    features = _make_features(channels, sizes)
    outputs = neck(features)

    assert len(outputs) == 5
    expected_sizes = sizes + [sizes[-1] // (2**index)
                              for index in range(1, 6 - len(sizes))]
    for output, expected_size in zip(outputs, expected_sizes):
        assert output.shape == (1, 8, expected_size, expected_size)

    sum(output.mean() for output in outputs).backward()
    assert all(feature.grad is not None for feature in features)
    if long_53:
        assert len(relay_calls) == 1
        target_index = 0 if len(channels) == 3 else 1
        assert relay_calls[0][0][-2:] == (sizes[target_index], ) * 2
        assert relay_calls[0][1][-2:] == (sizes[-1], ) * 2
        assert neck.long_relay_53.out_proj.weight.grad is not None


def test_invalid_configuration():
    with pytest.raises(ValueError):
        GS_FPN(in_channels=[8], out_channels=8)
    with pytest.raises(ValueError):
        GS_FPN(
            in_channels=[8, 16, 32],
            out_channels=8,
            num_outs=2,
            max_offset_list=(2.0, 2.0))
    with pytest.raises(ValueError):
        GS_FPN(
            in_channels=[8, 16, 32],
            out_channels=8,
            max_offset_list=(2.0, ))
