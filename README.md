# BEACON: Language-Conditioned Navigation Affordance Prediction under Occlusion [IROS 2026]

[![arXiv](https://img.shields.io/badge/arXiv-2603.09961-b31b1b.svg)](https://arxiv.org/abs/2603.09961)
[![Web](https://img.shields.io/badge/Web-BEACON-cc0099.svg)](https://xin-yu-gao.github.io/beacon/)
[![Habitat](https://img.shields.io/static/v1?label=Environment&message=Habitat%20Sim&color=informational)](https://github.com/facebookresearch/habitat-sim)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

![BEACON overview](assets/images/overview.jpg)

[Xinyu Gao](https://xin-yu-gao.github.io), [Gang Chen](https://g-ch.github.io/), [Javier Alonso-Mora](https://autonomousrobots.nl/people/)

## 📄 Abstract

Language-conditioned local navigation requires a robot to infer a nearby traversable target location from its current observation and an open-vocabulary, relational instruction. Existing vision-language spatial grounding methods usually rely on vision-language models (VLMs) to reason in image space, producing 2D predictions tied to visible pixels. As a result, they struggle to infer target locations in occluded regions, typically caused by furniture or moving humans. To address this issue, we propose BEACON, which predicts an ego-centric Bird's-Eye View (BEV) affordance heatmap over a bounded local region including occluded areas. Given an instruction and surround-view RGB-D observations from four directions around the robot, BEACON predicts the BEV heatmap by injecting spatial cues into a VLM and fusing the VLM's output with depth-derived BEV features. Using an occlusion-aware dataset built in the Habitat simulator, we conduct detailed experimental analysis to validate both our BEV space formulation and the design choices of each module. Our method improves the accuracy averaged across geodesic thresholds by 22.74 percentage points over the state-of-the-art image-space baseline on the validation subset with occluded target locations.

| ![BEACON architecture](assets/images/architecture.jpg) |
|:--:|
| **BEACON overview.** Stage 1 performs auto-derived ego-centric instruction tuning with ego-centric 3D position encoding to train the Ego-Aligned VLM. Stage 2 initializes from Stage 1, fuses the instruction-conditioned output with Geometry-Aware BEV features, and predicts an ego-centric BEV navigation affordance heatmap via a Post-Fusion Affordance Decoder. |

## ✅ Release

- ✅ Model, training and evaluation code
- ✅ Configs for every BEACON experiment in the paper (Tables I–III)
- ✅ Zero-shot baseline adapters (RoboPoint, GPT-4o, RoboRefer), scored with the same metric
- ✅ Dataset: annotations + RGB-D captures ([Hugging Face](https://huggingface.co/datasets/HsinyuG/BEACON-Data))
- ✅ Checkpoints: BEACON and all ablations ([Hugging Face](https://huggingface.co/HsinyuG/BEACON))

## 🚀 Quick Start: reproduce the main result

This evaluates the released BEACON checkpoint on the validation split
(`val_unseen`, 11,656 samples) and should print **57.72** GeoAcc on all samples and
**42.83** on the occluded-target subset (Table I). It needs one GPU with ≥ 24 GB.

**1. Workspace.** Code, data, models and outputs live side by side; the repository
goes into `code/beacon/`.

```bash
mkdir -p beacon_workspace/{code,data,models,outputs} && cd beacon_workspace
git clone https://github.com/HsinyuG/BEACON.git code/beacon
```

```
beacon_workspace/
├── code/beacon/   # this repository
├── data/          # val_unseen.pkl, train.pkl, annotations/, captures/
├── models/        # OpenGVLab/InternVL2-2B, DINOv2/, beacon/ (our checkpoints)
└── outputs/       # everything written by new runs: work_dir/<config_name>/
```

**2. Environment** (Python 3.10, PyTorch 2.1.2 + CUDA 12.1; the pinned versions
are the ones the paper's models were trained with).

```bash
conda create -n beacon python=3.10 -y
conda activate beacon
cd code/beacon
pip install torch==2.1.2+cu121 torchvision==0.16.2+cu121 triton==2.1.0 --index-url https://download.pytorch.org/whl/cu121
pip install mmcv==2.1.0 -f https://download.openmmlab.com/mmcv/dist/cu121/torch2.1/index.html
pip install -r environment/beacon.txt
pip install flash-attn==2.5.6 --no-build-isolation
pip install -e model --no-deps
```

**3. Paths.** `scripts/env.sh` points the code at the workspace by setting
`BEACON_DATA_ROOT`, `BEACON_MODEL_ROOT` and `BEACON_WORK_ROOT`
([details](#-paths-and-environment-variables)). Source it in every new shell.

```bash
source scripts/env.sh
export WANDB_MODE=disabled   # the configs log to Weights & Biases by default
```

**4. Base models and BEACON checkpoint.**

```bash
# InternVL2-2B at the revision we used
hf download OpenGVLab/InternVL2-2B --revision e4f6747bd20f139e637642c6a058c6bd00b36919 \
    --local-dir $BEACON_MODEL_ROOT/OpenGVLab/InternVL2-2B

# DINOv2 ViT-B/14 with registers, loaded through a local torch.hub clone
git clone https://github.com/facebookresearch/dinov2.git $BEACON_MODEL_ROOT/DINOv2/facebookresearch_dinov2_main
git -C $BEACON_MODEL_ROOT/DINOv2/facebookresearch_dinov2_main checkout b8931f7bf91576930313be2c6d6af376033b35f0
wget -P $BEACON_MODEL_ROOT/DINOv2/hub/checkpoints \
    https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_reg4_pretrain.pth

# BEACON Stage-1 and Stage-2 checkpoints
hf download HsinyuG/BEACON --include "stage1/*" "stage2/*" --local-dir $BEACON_MODEL_ROOT/beacon
```

**5. Validation data.** The dataset is derived from Matterport3D, so the
Hugging Face page asks you to accept the
[Matterport3D Terms of Use](https://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf)
before downloading (access is granted immediately). Then log in once with
`hf auth login`.

```bash
hf download HsinyuG/BEACON-Data --repo-type dataset --include "val_unseen.pkl" "val/*" --local-dir $BEACON_DATA_ROOT/_download
mv $BEACON_DATA_ROOT/_download/val_unseen.pkl $BEACON_DATA_ROOT/
for f in $BEACON_DATA_ROOT/_download/val/*.tar.gz; do tar -xzf "$f" -C $BEACON_DATA_ROOT; done
```

**6. Evaluate.**

```bash
cd model
CFG=xtuner/configs/internvl/v2_custom
xtuner test $CFG/catbev_PE3D_True_batch4x2_lr2e-05x5_epoch1.py \
    --checkpoint $BEACON_MODEL_ROOT/beacon/stage2/catbev_PE3D_True_batch4x2_lr2e-05x5_epoch1_/iter_18779.pth
```

The log ends with GeoAcc, EucAcc, SIR (structural invalid rate) and SnapGeo for
all samples, followed by the same metrics for the occluded-target subset. Passing
`--checkpoint` is what switches the config to the validation split.

**7. Look at the predictions.** Every test run saves its predictions to
`$BEACON_WORK_ROOT/work_dir/<config_name>/predictions.npz`. This draws a few
samples, each as one image with the four input views, the instruction, and the
predicted versus ground-truth goal on the BEV map:

```bash
python tools/visualize_predictions.py \
    --pred $BEACON_WORK_ROOT/work_dir/catbev_PE3D_True_batch4x2_lr2e-05x5_epoch1_/predictions.npz \
    --ann $BEACON_DATA_ROOT/val_unseen.pkl --captures $BEACON_DATA_ROOT/captures \
    --num 8 --out $BEACON_WORK_ROOT/vis
```

Use `--tokens <token> ...` to draw specific samples.

## 🤖 Zero-Shot Baselines

<details>
<summary>RoboPoint, GPT-4o and RoboRefer on the same validation split</summary>

The image-space baselines run on exported shards (`shard_*.npz`, four views plus
instruction per sample) and are scored with the same metric as BEACON:

```
shards (.npz) ─▶ baseline_*.py ─▶ candidate points (.npz) ─▶ sharded_npz_evaluator.py ─▶ GeoAcc / EucAcc / SIR / SnapGeo
```

**Export shards** (in the `beacon` environment, after Quick Start steps 1–5;
about 45 GB):

```bash
cd beacon_workspace/code/beacon/model
python tools/export_shards.py   # writes $BEACON_DATA_ROOT/processed_val_unseen_for_baselines/N11656_size200_full
```

**Baseline environment.**

```bash
conda create -n beacon-baselines python=3.10 -y
conda activate beacon-baselines
cd beacon_workspace/code/beacon
pip install torch==2.1.2+cu121 torchvision==0.16.2+cu121 --index-url https://download.pytorch.org/whl/cu121
pip install -r environment/beacon-baselines.txt
pip install -e evaluation --no-deps
source scripts/env.sh
```

**Run a baseline** (in `beacon-baselines`):

```bash
cd beacon_workspace/code/beacon/evaluation
SHARDS=$BEACON_DATA_ROOT/processed_val_unseen_for_baselines/N11656_size200_full
OUT=$BEACON_WORK_ROOT/baselines

# RoboPoint-13B
python baseline_adaptors/baseline_robopoint.py --data-root "$SHARDS" \
    --output-dir "$OUT/robopoint_candidates" \
    --model-path wentao-yuan/robopoint-v1-vicuna-v1.5-13b --temperature 0

# GPT-4o (oracle single view; or --view-mode model_select_view)
python baseline_adaptors/baseline_chatgpt.py --data-root "$SHARDS" \
    --output-dir "$OUT/chatgpt_oracle" --view-mode oracle_single_view \
    --model-name gpt-4o-2024-05-13 --api-key-path /path/to/openai_key.txt --temperature 0

# RoboRefer-8B-SFT: start the upstream RoboRefer server first (its own environment)
#   python API/api.py --port 25547 --depth_model_path /path/to/depth_anything_v2_vitl.pth \
#                     --vlm_model_path /path/to/RoboRefer-8B-SFT
python baseline_adaptors/baseline_roborefer.py --data-root "$SHARDS" \
    --output-dir "$OUT/roborefer_candidates" --server-url http://127.0.0.1:25547 --enable-depth 1
```

**Score** (back in `beacon`):

```bash
python baseline_adaptors/sharded_npz_evaluator.py \
    --candidate-dir "$OUT/robopoint_candidates" --dataset-root "$SHARDS" \
    --mode best --match-mode order --pattern "*.robopoint_candidates.npz"
```

`--mode` selects which candidate is scored (`first`, `best` or `all`); use the
matching `--pattern` for each adapter (`*.chatgpt_candidates.npz`,
`*.roborefer_candidates.npz`). `--match-mode order` is required on the full split,
where instruction tokens repeat.

`evaluation/robopoint/` is the upstream [RoboPoint](https://github.com/wentao-yuan/robopoint)
package (Apache-2.0, see `evaluation/robopoint/LICENSE`).

</details>

<a id="training"></a>

## 🧑‍💻 Training

<details>
<summary>Train BEACON from scratch (two stages, one epoch each)</summary>

Download the training split into the same `data/` directory (about 11 GB
compressed; the layout is the same as for validation):

```bash
hf download HsinyuG/BEACON-Data --repo-type dataset --include "train.pkl" "train/*" --local-dir $BEACON_DATA_ROOT/_download
mv $BEACON_DATA_ROOT/_download/train.pkl $BEACON_DATA_ROOT/
for f in $BEACON_DATA_ROOT/_download/train/*.tar.gz; do tar -xzf "$f" -C $BEACON_DATA_ROOT; done
```

Each stage was trained on a single A40 (batch 4 × gradient accumulation 2).
Checkpoints and logs go to `$BEACON_WORK_ROOT/work_dir/<config_name>/`.

```bash
cd beacon_workspace/code/beacon/model
CFG=xtuner/configs/internvl/v2_custom

# Stage 1: ego-centric instruction tuning
xtuner train $CFG/QA_PE3D_True_batch4x2_lr3e-05_epoch1.py

# Stage 2: affordance decoder, initialized from
# $BEACON_WORK_ROOT/work_dir/QA_PE3D_True_batch4x2_lr3e-05_epoch1_/iter_18779.pth
xtuner train $CFG/catbev_PE3D_True_batch4x2_lr2e-05x5_epoch1.py

# ...or start Stage 2 from the released Stage-1 checkpoint
xtuner train $CFG/catbev_PE3D_True_batch4x2_lr2e-05x5_epoch1.py \
    --cfg-options load_from=$BEACON_MODEL_ROOT/beacon/stage1/QA_PE3D_True_batch4x2_lr3e-05_epoch1_/iter_18779.pth
```

</details>

## 🔬 Ablations

<details>
<summary>Configs and checkpoints for Tables I–III</summary>

All configs are in `model/xtuner/configs/internvl/v2_custom/`. Stage-2 configs
start from the Stage-1 checkpoint with the matching `PE3D` setting; `_fromnone`
configs skip Stage 1. The numbers are from our original runs (GeoAcc averaged over
0.5 / 1.0 / 1.5 m; SIR = structural invalid rate).

| Paper entry | Config | All GeoAcc / SIR | Occluded GeoAcc / SIR |
|---|---|---|---|
| **BEACON** (Tab. I) | `QA_PE3D_True_…_epoch1` → `catbev_PE3D_True_…x5_epoch1` | **57.72 / 2.13** | **42.83 / 2.60** |
| VLM + point head (Tab. I) | `mlpxy_PE3D_False_batch4x2_lr2e-05_epoch1` | 41.25 / 19.81 | 32.15 / 20.00 |
| Tab. II: no Stage 1, no 3D pos. | `catbev_PE3D_False_…_epoch1_fromnone` | 54.76 / 2.30 | 40.06 / 2.37 |
| Tab. II: no 3D pos. | `QA_PE3D_False_…_epoch1` → `catbev_PE3D_False_…_epoch1` | 54.36 / 2.64 | 40.22 / 2.62 |
| Tab. II: no Stage 1 | `catbev_PE3D_True_…_epoch1_fromnone` | 53.59 / 2.03 | 37.93 / 2.50 |
| Tab. II: no BEV enc., no BEV out. | `mlpxy_PE3D_True_batch4x2_lr2e-05x1_epoch1` | 48.40 / 14.58 | 37.26 / 16.53 |
| Tab. II: no BEV out. | `attnxy_PE3D_True_…x5_epoch1` | 48.57 / 14.27 | 37.45 / 15.73 |
| Tab. II: no BEV enc. | `plainbev_PE3D_True_…x5_epoch1` | 52.80 / 8.12 | 36.97 / 11.08 |
| Tab. III: image features only | `catlss_PE3D_True_…x5_epoch1` | 55.99 / 3.22 | 41.52 / 3.77 |
| Tab. III: geometry features only | `catpoint_PE3D_True_…x5_epoch1` | 51.67 / 9.54 | 36.93 / 12.51 |
| Tab. III: image + geometry, no gate | `catnogate_PE3D_True_…x5_epoch1` | 56.96 / 2.12 | 42.34 / 2.62 |

The checkpoint of every row is on Hugging Face under `ablations/<config_name>_/`
(about 24 GB for all of them). To evaluate one:

```bash
cd beacon_workspace/code/beacon/model
CFG=xtuner/configs/internvl/v2_custom
NAME=catlss_PE3D_True_batch4x2_lr2e-05x5_epoch1      # any config name from the table
hf download HsinyuG/BEACON --include "ablations/${NAME}_/*" --local-dir $BEACON_MODEL_ROOT/beacon
xtuner test $CFG/$NAME.py --checkpoint $BEACON_MODEL_ROOT/beacon/ablations/${NAME}_/iter_18779.pth
```

To retrain a row, run `xtuner train` on its config as in [Training](#training);
Stage-2 rows need the Stage-1 checkpoint with the same `PE3D` setting.

</details>

## 📁 Paths and Environment Variables

<details>
<summary>Full workspace layout and how paths are resolved</summary>

```
beacon_workspace/
├── code/beacon/
│   ├── model/                      # BEACON (XTuner fork)
│   │   ├── xtuner/configs/internvl/v2_custom/   # all experiment configs
│   │   ├── xtuner/model/internvl.py              # BEACON model
│   │   ├── xtuner/perception_modules/            # BEV encoder and affordance decoder
│   │   ├── xtuner/dataset/                       # data loading
│   │   ├── xtuner/evaluation/metrics/            # GeoAcc / EucAcc / SIR / SnapGeo
│   │   └── tools/                  # export_shards.py, visualize_predictions.py
│   ├── evaluation/                 # zero-shot baseline adapters + upstream RoboPoint
│   ├── environment/                # beacon.txt, beacon-baselines.txt (pinned pip requirements)
│   └── scripts/env.sh
├── data/
│   ├── val_unseen.pkl  train.pkl   # one entry per sample: instruction, pose, target, ...
│   ├── annotations/<scene>/        # traversable / visible / goal-region masks per sample
│   └── captures/captures_v3_{split}_{scene}/dynamic_mp3d_viewpoints/{rgb,depth}/
├── models/
│   ├── OpenGVLab/InternVL2-2B/
│   ├── DINOv2/                     # facebookresearch_dinov2_main/, hub/checkpoints/
│   └── beacon/                     # stage1/, stage2/, ablations/
└── outputs/
    └── work_dir/<config_name>/     # checkpoints, logs, predictions.npz
```

| Variable | Set by `scripts/env.sh` to | Default if unset | Used for |
|---|---|---|---|
| `BEACON_DATA_ROOT` | `beacon_workspace/data` | `/data` | pkls, annotations, captures |
| `BEACON_MODEL_ROOT` | `beacon_workspace/models` | `/model` | InternVL2-2B, DINOv2, our checkpoints |
| `BEACON_WORK_ROOT` | `beacon_workspace/outputs` | `/workspace` | everything new runs write |
| `BEACON_DINOV2_ROOT` | — | `$BEACON_MODEL_ROOT/DINOv2` | DINOv2 torch.hub clone and weights |

To keep data or models elsewhere, set the variables yourself instead of sourcing
`scripts/env.sh`, or run `BEACON_WORKSPACE=/abs/path source scripts/env.sh`.

</details>

## 🗂️ Dataset

The captures were rendered in [Habitat](https://github.com/facebookresearch/habitat-sim)
with crowds from [Falcon](https://github.com/Zeying-Gong/Falcon) / Social-MP3D,
on Matterport3D scenes with instructions from
[Landmark-RxR](https://github.com/hekj/Landmark-RxR). We release the rendered data
directly instead of the generation pipeline. Use of the data is subject to the
[Matterport3D Terms of Use](https://kaldir.vc.in.tum.de/matterport/MP_TOS.pdf).

## 📚 Citation

```bibtex
@article{gao2026beacon,
  title={BEACON: Language-Conditioned Navigation Affordance Prediction under Occlusion},
  author={Gao, Xinyu and Chen, Gang and Alonso-Mora, Javier},
  journal={arXiv preprint arXiv:2603.09961},
  year={2026}
}
```

## ⭐ Acknowledgements

[XTuner](https://github.com/InternLM/xtuner) ·
[InternVL](https://github.com/OpenGVLab/InternVL) ·
[DINOv2](https://github.com/facebookresearch/dinov2) ·
[BEVFusion](https://github.com/mit-han-lab/bevfusion) ·
[Falcon](https://github.com/Zeying-Gong/Falcon) ·
[Habitat-Lab](https://github.com/facebookresearch/habitat-lab) ·
[Habitat-Sim](https://github.com/facebookresearch/habitat-sim) ·
[RoboPoint](https://github.com/wentao-yuan/robopoint) ·
[RoboRefer](https://github.com/Alice-yli/RoboRefer) ·
[Landmark-RxR](https://github.com/hekj/Landmark-RxR)
