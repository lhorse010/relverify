#!/usr/bin/env bash
set -euo pipefail

if [[ "${1:-}" == "--help" ]]; then
  cat <<'USAGE'
Create a conda environment for semantic_eval_client.

Common usage:
  bash semantic_eval_client/setup/create_conda_env.sh

Useful overrides:
  ENV_NAME=semantic_eval_cuda bash semantic_eval_client/setup/create_conda_env.sh
  PYTHON_VERSION=3.10 TORCH_FLAVOR=cu113 bash semantic_eval_client/setup/create_conda_env.sh
  TORCH_FLAVOR=cu130 bash semantic_eval_client/setup/create_conda_env.sh
  TORCH_FLAVOR=cpu bash semantic_eval_client/setup/create_conda_env.sh
  TORCH_FLAVOR=skip bash semantic_eval_client/setup/create_conda_env.sh
  TORCH_INSTALL='torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121' \
    bash semantic_eval_client/setup/create_conda_env.sh

Local dependency discovery:
  LIBERO_ROOT=$HOME/LIBERO bash semantic_eval_client/setup/create_conda_env.sh
  OPENPI_ROOT=$HOME/openpi bash semantic_eval_client/setup/create_conda_env.sh
  OPENPI_CLIENT_ROOT=$HOME/openpi/packages/openpi-client \
    bash semantic_eval_client/setup/create_conda_env.sh

Environment variables:
  ENV_NAME              Conda env name. Default: semantic_eval
  PYTHON_VERSION        Python version. Default: 3.10
  TORCH_FLAVOR          cu113, cuXXX, cpu, or skip. Default: cu130
  TORCH_INSTALL         Full custom pip arguments for torch packages.
  LIBERO_ROOT           Local LIBERO checkout. Default: $HOME/LIBERO
  INSTALL_LIBERO        auto, 1, or 0. Default: auto
  OPENPI_ROOT           Local OpenPI repo root. Optional.
  OPENPI_CLIENT_ROOT    Local openpi-client package root. Optional.
USAGE
  exit 0
fi

ENV_NAME="${ENV_NAME:-semantic_eval}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
TORCH_FLAVOR="${TORCH_FLAVOR:-cu130}"
TORCH_INSTALL="${TORCH_INSTALL:-}"
LIBERO_ROOT="${LIBERO_ROOT:-$HOME/LIBERO}"
INSTALL_LIBERO="${INSTALL_LIBERO:-auto}"
OPENPI_ROOT="${OPENPI_ROOT:-}"
OPENPI_CLIENT_ROOT="${OPENPI_CLIENT_ROOT:-}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CLIENT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$CLIENT_ROOT/.." && pwd)"

if ! command -v conda >/dev/null 2>&1; then
  echo "[error] conda is not available on PATH." >&2
  exit 1
fi

CONDA_BASE="$(conda info --base)"
# shellcheck source=/dev/null
source "$CONDA_BASE/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "[env] using existing conda env: $ENV_NAME"
else
  echo "[env] creating conda env: $ENV_NAME python=$PYTHON_VERSION"
  conda create -y -n "$ENV_NAME" "python=$PYTHON_VERSION"
fi

conda activate "$ENV_NAME"

python -m pip install --upgrade pip setuptools wheel

echo "[deps] installing semantic_eval_client runtime packages"
python -m pip install \
  "numpy==1.22.4" \
  "imageio[ffmpeg]" \
  "tqdm" \
  "tyro" \
  "PyYAML" \
  "opencv-python==4.6.0.66" \
  "robosuite==1.4.1" \
  "mujoco==3.2.3" \
  "matplotlib==3.5.3" \
  "openai" \
  "httpx" \
  "requests" \
  "websockets" \
  "msgpack" \
  "pillow"

install_torch() {
  if [[ -n "$TORCH_INSTALL" ]]; then
    echo "[deps] installing torch with custom TORCH_INSTALL"
    # shellcheck disable=SC2086
    python -m pip install $TORCH_INSTALL
    return
  fi

  case "$TORCH_FLAVOR" in
    cu113)
      echo "[deps] installing PyTorch cu113 packages"
      python -m pip install \
        "torch==1.11.0+cu113" \
        "torchvision==0.12.0+cu113" \
        "torchaudio==0.11.0+cu113" \
        --extra-index-url https://download.pytorch.org/whl/cu113
      ;;
    cu*)
      if [[ ! "$TORCH_FLAVOR" =~ ^cu[0-9][0-9][0-9]$ ]]; then
        echo "[error] unsupported CUDA torch flavor: $TORCH_FLAVOR. Expected cuXXX, for example cu121 or cu130." >&2
        exit 2
      fi
      echo "[deps] installing latest PyTorch packages from $TORCH_FLAVOR wheel index"
      python -m pip install \
        torch \
        torchvision \
        torchaudio \
        --index-url "https://download.pytorch.org/whl/$TORCH_FLAVOR"
      ;;
    cpu)
      echo "[deps] installing PyTorch CPU packages"
      python -m pip install \
        "torch==1.11.0" \
        "torchvision==0.12.0" \
        "torchaudio==0.11.0" \
        --extra-index-url https://download.pytorch.org/whl/cpu
      ;;
    skip)
      echo "[deps] skipping torch install because TORCH_FLAVOR=skip"
      ;;
    *)
      echo "[error] unsupported TORCH_FLAVOR=$TORCH_FLAVOR. Use cu113, cuXXX, cpu, or skip." >&2
      exit 2
      ;;
  esac
}

site_packages_dir() {
  python - <<'PY'
import site
print(site.getsitepackages()[0])
PY
}

add_python_path_file() {
  local path_to_add="$1"
  local file_name="$2"
  local site_dir
  site_dir="$(site_packages_dir)"
  mkdir -p "$site_dir"
  printf '%s\n' "$(cd "$path_to_add" && pwd)" > "$site_dir/$file_name"
  echo "[path] added $(cd "$path_to_add" && pwd) to $site_dir/$file_name"
}

install_editable_or_path() {
  local package_root="$1"
  local package_label="$2"
  local pth_name="$3"

  if [[ ! -d "$package_root" ]]; then
    echo "[warn] $package_label not found at $package_root"
    return 1
  fi

  if [[ -f "$package_root/setup.py" || -f "$package_root/pyproject.toml" ]]; then
    echo "[deps] installing $package_label from $package_root"
    python -m pip install -e "$package_root"
  elif [[ -d "$package_root/src" ]]; then
    echo "[deps] $package_label has no setup.py/pyproject.toml; adding src to python path"
    add_python_path_file "$package_root/src" "$pth_name"
  else
    echo "[deps] $package_label has no setup.py/pyproject.toml; adding it to python path"
    add_python_path_file "$package_root" "$pth_name"
  fi
}

discover_openpi_client_root() {
  if [[ -n "$OPENPI_CLIENT_ROOT" ]]; then
    printf '%s\n' "$OPENPI_CLIENT_ROOT"
    return
  fi

  if [[ -n "$OPENPI_ROOT" && -d "$OPENPI_ROOT/packages/openpi-client" ]]; then
    printf '%s\n' "$OPENPI_ROOT/packages/openpi-client"
    return
  fi

  if [[ -d "$REPO_ROOT/packages/openpi-client" ]]; then
    printf '%s\n' "$REPO_ROOT/packages/openpi-client"
    return
  fi

  if [[ -d "$HOME/openpi/packages/openpi-client" ]]; then
    printf '%s\n' "$HOME/openpi/packages/openpi-client"
    return
  fi

  printf '\n'
}

install_torch

echo "[deps] adding the semantic_eval_client bundle to the environment"
add_python_path_file "$REPO_ROOT" "semantic_eval_client_parent.pth"
add_python_path_file "$CLIENT_ROOT/vendor" "semantic_eval_client_vendor.pth"

case "$INSTALL_LIBERO" in
  auto)
    if [[ -d "$LIBERO_ROOT" ]]; then
      install_editable_or_path "$LIBERO_ROOT" "LIBERO" "libero_repo.pth" || true
    else
      echo "[warn] LIBERO_ROOT not found at $LIBERO_ROOT"
    fi
    ;;
  1)
    install_editable_or_path "$LIBERO_ROOT" "LIBERO" "libero_repo.pth"
    ;;
  0)
    echo "[deps] skipping LIBERO install because INSTALL_LIBERO=0"
    ;;
  *)
    echo "[error] unsupported INSTALL_LIBERO=$INSTALL_LIBERO. Use auto, 1, or 0." >&2
    exit 2
    ;;
esac

OPENPI_CLIENT_CANDIDATE="$(discover_openpi_client_root)"
if [[ -n "$OPENPI_CLIENT_CANDIDATE" ]]; then
  install_editable_or_path "$OPENPI_CLIENT_CANDIDATE" "OpenPI client" "openpi_client_repo.pth" || true
else
  echo "[warn] OpenPI client package was not found."
  echo "       Set OPENPI_CLIENT_ROOT=/path/to/openpi/packages/openpi-client or OPENPI_ROOT=/path/to/openpi and rerun."
fi

echo "[check] verifying Python packages"
python - <<'PY'
import importlib.util
import sys

required = [
    "cv2",
    "imageio",
    "matplotlib",
    "mujoco",
    "numpy",
    "openai",
    "PIL",
    "robosuite",
    "torch",
    "tqdm",
    "tyro",
    "yaml",
]
missing = [name for name in required if importlib.util.find_spec(name) is None]
if missing:
    print("[missing required]", ", ".join(missing))
    sys.exit(1)
print("[ok] required Python packages found")

runtime = ["semantic_eval_client", "vla_runtime", "libero", "openpi_client"]
missing_runtime = [name for name in runtime if importlib.util.find_spec(name) is None]
if missing_runtime:
    print("[warn] runtime modules not found:", ", ".join(missing_runtime))
    print("       Online collection requires libero and openpi_client.")
else:
    print("[ok] repository, LIBERO, and OpenPI client modules found")
PY

cat <<EOF

[done] Environment is ready.

Activate it with:
  conda activate $ENV_NAME

For online collection, run from the repo root:
  python semantic_eval_client/dataset/build_manifest.py --help
  PYTHONPATH=$LIBERO_ROOT python semantic_eval_client/collection/run_plan_spec_fault_rollouts_all_tasks.py --help
EOF
