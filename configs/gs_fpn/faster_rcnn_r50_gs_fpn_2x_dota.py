_base_ = [
    '../_base_/models/faster_rcnn_r50_gs_fpn.py',
    '../_base_/datasets/dota_coco_detection.py',
    '../_base_/schedules/schedule_2x.py',
    '../_base_/default_runtime.py',
]

custom_imports = dict(imports=['gs_fpn'], allow_failed_imports=False)
seed = 0

load_from = (
    'https://download.openmmlab.com/mmdetection/v2.0/faster_rcnn/'
    'faster_rcnn_r50_fpn_2x_coco/'
    'faster_rcnn_r50_fpn_2x_coco_bbox_mAP-0.384_20200504_210434-'
    'a5d8aa15.pth')
