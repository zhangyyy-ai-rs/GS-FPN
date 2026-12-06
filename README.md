<h1 align="center">
GS-FPN: Aligning Local Geometry and Relaying Global Semantics for Remote Sensing Object Detection
</h1>

<hr>

<p align="center">
  <strong><em>Jiajin Wu<sup>*</sup>, Yao Zhang<sup>*</sup>, Haobo Xu,
 Zaiyan Zhang, Honggang Li<sup>†</sup>, Jie Zhang<sup>†</sup>, and Nianyin Zeng</em></strong>
</p>

<p align="center"><sup>*</sup> Equal contribution.</p>
<p align="center"><sup>†</sup> Corresponding authors.</p>

## News

- **2026.08** — We released the GS-FPN code.

## Abstract
<p align="justify">
Feature Pyramid Networks (FPNs) are widely used in remote sensing object
detection to fuse multi-scale features. However, conventional FPNs still suffer
from ineffective cross-scale communication in complex remote sensing scenes.
Specifically, adjacent level fusion is vulnerable to geometric misalignment
after upsampling, while progressive cross-layer propagation may weaken the
delivery of discriminative high level semantics to shallow features. To address
these issues, we propose GS-FPN, which performs differentiated geometric and
semantic communication across pyramid levels. First, a Dynamic Geometric
Alignment (DGA) module uses high level semantic responses to condition bounded
offset estimation and aligns upsampled high level features before adjacent level
fusion. Second, a Contextual Semantic Retrieval (CSR) module compresses deep
features into compact semantic contexts and selectively retrieves relevant
high level information through query based matching. Experimental results show
that GS-FPN achieves superior detection performance over the traditional FPN
and various advanced FPN variants on the DOTA-v1.0, DIOR, and NWPU VHR-10
datasets. Specifically, GS-FPN improves the Average Precision (AP) by up to
2.1%, 1.9%, and 2.0% on the three datasets, respectively, verifying its
effectiveness in remote sensing multi-scale object detection.
</p>

## Architecture

<p align="center">
  <img src="assets/gs_fpn_overview.png" alt="Overall architecture of GS-FPN" width="60%">
</p>

The three-level FCOS, RetinaNet, and ATSS configurations use CSR from P5 to
P3. The released configurations bound the DGA offset to 2.0 target-feature
pixels in each spatial direction at every fusion level.

## Environment

```text
Ubuntu 20.04.6       
Python 3.8.20
PyTorch 1.11.0      
TorchVision 0.12.0
CUDA 11.3           
MMCV-Full 1.7.1
MMDetection 2.28.2  
```

## Installation

```bash
conda create -n gs-fpn python=3.8.20 -y
conda activate gs-fpn
conda install pytorch=1.11.0 torchvision=0.12.0 \
  cudatoolkit=11.3 -c pytorch -y

pip install -U openmim
mim install "mmcv-full==1.7.1"

git clone -b v2.28.2 https://github.com/open-mmlab/mmdetection.git
pip install -v -e ./mmdetection

cd GS-FPN
pip install -v -e . --no-deps
```

## Dataset

DOTA 1.0 images are cropped to 1024×1024 with a 200-pixel overlap. Oriented
annotations are converted to minimum enclosing horizontal boxes in COCO format.

```text
data/dota/
├── annotations/
│   ├── instances_train2017.json
│   └── instances_val2017.json
├── train2017/
└── val2017/
```

## Training

<p align="justify">
Run commands from the GS-FPN root and replace `MMDET_ROOT` with the path to
MMDetection 2.28.2.
</p>

```bash
bash MMDET_ROOT/tools/dist_train.sh \
  configs/gs_fpn/faster_rcnn_r50_gs_fpn_2x_dota.py 4 \
  --work-dir work_dirs/faster_rcnn_r50_gs_fpn_2x_dota \
  --seed 0 --deterministic
```


## Evaluation

```bash
python MMDET_ROOT/tools/test.py \
  configs/gs_fpn/faster_rcnn_r50_gs_fpn_2x_dota.py \
  work_dirs/faster_rcnn_r50_gs_fpn_2x_dota/latest.pth \
  --eval bbox
```

## Results on DOTA 1.0

<p align="justify">
DOTA 1.0 validation results using horizontal COCO metrics:
</p>

| Detector | Backbone | AP | AP50 | AP75 |
|---|---:|---:|---:|---:|
| FCOS | R50 | 32.3 | 60.2 | 29.9 |
| RetinaNet | R50 | 34.1 | 60.7 | 32.3 |
| ATSS | R50 | 34.9 | 61.5 | 34.5 |
| Faster R-CNN | MobileNetV2 | 31.0 | 59.1 | 28.6 |
| Faster R-CNN | R50 | 33.6 | 61.1 | 32.6 |
| Faster R-CNN | R101 | 34.1 | 61.5 | 32.8 |
| Cascade R-CNN | R50 | 35.0 | 61.7 | 34.0 |
| Cascade R-CNN | R101 | **35.6** | **61.9** | **34.6** |

Experiment configs are provided in [`configs/gs_fpn`](configs/gs_fpn). The
three-level CSR and uniform offset settings have changed; reproduce the results
with matching checkpoints before attributing the table above to these settings.
DIOR and NWPU VHR-10 dataset templates are provided in
[`configs/_base_/datasets`](configs/_base_/datasets).


## License

This project is released under the [Apache License 2.0](LICENSE).
