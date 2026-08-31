_base_ = ['./cascade_rcnn_r101_gs_fpn.py']

model = dict(
    backbone=dict(
        depth=50,
        init_cfg=dict(
            type='Pretrained', checkpoint='torchvision://resnet50')))
