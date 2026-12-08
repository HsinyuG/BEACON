# Source this file to point BEACON at a workspace laid out as:
#
#   beacon_workspace/
#   ├── code/beacon/        # this repository
#   ├── data/               # train.pkl, val_unseen.pkl, annotations/, captures/
#   ├── models/             # OpenGVLab/InternVL2-2B, DINOv2/, beacon/ (released checkpoints)
#   └── outputs/            # everything produced by new runs (work_dir/<config_name>/...)
#
# Usage:  source scripts/env.sh            (workspace = three levels above this file)
#         BEACON_WORKSPACE=/abs/path source scripts/env.sh
_beacon_here="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export BEACON_WORKSPACE="${BEACON_WORKSPACE:-$(cd "${_beacon_here}/../../.." && pwd)}"
export BEACON_DATA_ROOT="${BEACON_WORKSPACE}/data"
export BEACON_MODEL_ROOT="${BEACON_WORKSPACE}/models"
export BEACON_WORK_ROOT="${BEACON_WORKSPACE}/outputs"
unset _beacon_here
echo "BEACON_WORKSPACE=${BEACON_WORKSPACE}"
