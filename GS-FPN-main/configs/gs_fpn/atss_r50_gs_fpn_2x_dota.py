_base_ = [
    '../_base_/models/atss_r50_gs_fpn.py',
    '../_base_/datasets/dota_coco_detection.py',
    '../_base_/schedules/schedule_2x.py',
    '../_base_/default_runtime.py',
]

custom_imports = dict(imports=['gs_fpn'], allow_failed_imports=False)
seed = 0

load_from = (
    'https://download.openmmlab.com/mmdetection/v2.0/atss/'
    'atss_r50_fpn_1x_coco/'
    'atss_r50_fpn_1x_coco_20200209-985f7bd0.pth')
