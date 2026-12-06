_base_ = [
    '../_base_/models/retinanet_r50_gs_fpn.py',
    '../_base_/datasets/dota_coco_detection.py',
    '../_base_/schedules/schedule_2x.py',
    '../_base_/default_runtime.py',
]

custom_imports = dict(imports=['gs_fpn'], allow_failed_imports=False)
seed = 0

load_from = (
    'https://download.openmmlab.com/mmdetection/v2.0/retinanet/'
    'retinanet_r50_fpn_1x_coco/'
    'retinanet_r50_fpn_1x_coco_20200130-c2398f9e.pth')
