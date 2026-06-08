#!/usr/bin/env bash
# Setup do ambiente de reprodução (sem sudo): Miniforge + Python 3.12 + stack ML/emulação.
# Loga tudo e é seguro re-executar.
set -euo pipefail

MF_DIR="$HOME/miniforge3"
ENV_NAME="tcc"
MF_URL="https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh"

echo "==== [1/5] Miniforge ===="
if [ ! -d "$MF_DIR" ]; then
  echo "Baixando Miniforge..."
  curl -fL -o /tmp/miniforge.sh "$MF_URL"
  echo "Instalando em $MF_DIR ..."
  bash /tmp/miniforge.sh -b -p "$MF_DIR"
else
  echo "Miniforge já existe em $MF_DIR (pulando)."
fi

# shellcheck disable=SC1091
source "$MF_DIR/etc/profile.d/conda.sh"

echo "==== [2/5] Ambiente conda '$ENV_NAME' (Python 3.12) ===="
if ! conda env list | grep -q "^$ENV_NAME "; then
  conda create -y -n "$ENV_NAME" python=3.12
else
  echo "Ambiente '$ENV_NAME' já existe (pulando)."
fi
conda activate "$ENV_NAME"
python --version

echo "==== [3/5] Toolchain LLVM/clang (backend RISC-V) via conda-forge ===="
conda install -y -c conda-forge clang lld llvm

echo "==== [4/5] PyTorch (CPU) ===="
pip install --no-input torch --index-url https://download.pytorch.org/whl/cpu

echo "==== [5/5] Stack RL + emulação + utilidades ===="
pip install --no-input \
  unicorn \
  capstone \
  gymnasium \
  stable-baselines3 \
  tensorboard \
  numpy \
  pandas \
  matplotlib \
  rich

echo "==== Verificação ===="
python - <<'PY'
import importlib
mods = ["unicorn","capstone","gymnasium","stable_baselines3","torch","numpy","pandas","matplotlib"]
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"OK  {m:20s} {getattr(mod,'__version__','?')}")
    except Exception as e:
        print(f"ERR {m:20s} {e}")
# Checa suporte RISC-V no Unicorn
try:
    import unicorn
    print("Unicorn RISCV32 const:", hasattr(unicorn, "UC_ARCH_RISCV"))
except Exception as e:
    print("Unicorn check err:", e)
PY
echo "clang RISC-V targets:"; clang --print-targets 2>/dev/null | grep -i riscv || echo "  (sem riscv no clang!)"
echo "==== SETUP CONCLUIDO ===="
