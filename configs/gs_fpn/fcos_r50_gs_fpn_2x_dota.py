_base_ = [
    '../_base_/models/fcos_r50_gs_fpn.py',
    '../_base_/datasets/dota_coco_detection.py',
    '../_base_/schedules/schedule_2x.py',
    '../_base_/default_runtime.py',
]

custom_imports = dict(imports=['gs_fpn'], allow_failed_imports=False)
seed = 0

load_from = None
optimizer_config = dict(
    _delete_=True, grad_clip=dict(max_norm=35, norm_type=2))
