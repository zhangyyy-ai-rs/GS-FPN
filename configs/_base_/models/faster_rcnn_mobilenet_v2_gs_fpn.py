_base_ = ['./faster_rcnn_r50_gs_fpn.py']

model = dict(
    backbone=dict(
        _delete_=True,
        type='MobileNetV2',
        out_indices=(1, 2, 4, 6),
        act_cfg=dict(type='ReLU6'),
        init_cfg=dict(
            type='Pretrained',
            checkpoint='open-mmlab://mmdet/mobilenet_v2')),
    neck=dict(
        _delete_=True,
        type='GS_FPN',
        in_channels=[24, 32, 96, 320],
        out_channels=256,
        num_outs=5,
        flow_groups=64,
        max_offset_list=(2.0, 3.0, 4.0),
        proto_channels=64,
        relay_pool_size=4,
        use_long_p5_p3=True,
        use_long_p4_p2=True,
        norm_cfg=dict(type='GN', num_groups=32, requires_grad=True),
        act_cfg=dict(type='Swish')))
