#!/bin/bash
# Merge a LoRA checkpoint of Qwen4-35B-A3B into a full bf16 model directory and restore the files required by vLLM:
#   - custom tokenizer/encoder files for --trust-remote-code
#   - the MTP head tensors (mtp.* -> model-mtp.safetensors) for speculative decoding
#   - the released config.json (preserving any exported config as config.exported.json)
#
# Usage:
#   scripts/train/merge_lora_qwen4.sh <adapter_ckpt_dir> <out_dir>
#   scripts/train/merge_lora_qwen4.sh fix <out_dir>
#
# Environment overrides:
#   SWIFT_BIN (swift), PYTHON_BIN (python), BASE_MODEL_DIR (auto-detected from HF_HOME)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

SWIFT_BIN="${SWIFT_BIN:-swift}"
PYTHON_BIN="${PYTHON_BIN:-python}"
HF_DIR="${HF_HOME:-$HOME/.cache/huggingface}"

MODE_OR_ADAPTER="${1:?adapter_ckpt_dir_or_fix}"
OUT="${2:?out_dir}"

if [ "$MODE_OR_ADAPTER" != "fix" ]; then
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}" "$SWIFT_BIN" export \
      --adapters "$MODE_OR_ADAPTER" --merge_lora true --output_dir "$OUT" --safe_serialization true
fi

BASE="${BASE_MODEL_DIR:-$(ls -dt "$HF_DIR"/hub/models--Qwen--Qwen4-35B-A3B/snapshots/*/ 2>/dev/null | head -1)}"
[ -n "$BASE" ] && [ -d "$BASE" ] || { echo "Set BASE_MODEL_DIR or cache Qwen/Qwen4-35B-A3B in HF_HOME ($HF_DIR)" >&2; exit 1; }

(cd "$BASE" && find . \( -type f -o -type l \) ! -name "*.safetensors" ! -name "model.safetensors.index.json" ! -name ".gitattributes") | while read -r f; do
  [ -e "$OUT/$f" ] && continue
  mkdir -p "$(dirname "$OUT/$f")" && cp -L "$BASE/$f" "$OUT/$f" && echo "copied from base checkpoint: $f"
done

if ! cmp -s "$BASE/config.json" "$OUT/config.json"; then
  [ -e "$OUT/config.exported.json" ] || mv "$OUT/config.json" "$OUT/config.exported.json"
  cp -L "$BASE/config.json" "$OUT/config.json" && echo "config.json: restored base config (exported config saved as config.exported.json)"
fi

CUDA_VISIBLE_DEVICES= "$PYTHON_BIN" - "$BASE" "$OUT" <<'PYE'
import json, os, sys
from safetensors import safe_open
from safetensors.torch import save_file

base, out = sys.argv[1], sys.argv[2]
src = json.load(open(os.path.join(base, "model.safetensors.index.json")))["weight_map"]
ipath = os.path.join(out, "model.safetensors.index.json")
index = json.load(open(ipath))
mtp = sorted(k for k in src if k.startswith("mtp."))
have = set(index["weight_map"])
if mtp and all(k in have for k in mtp) and os.path.exists(os.path.join(out, "model-mtp.safetensors")):
    sys.exit(0)
tensors = {}
for f in sorted({src[k] for k in mtp}):
    with safe_open(os.path.join(base, f), "pt") as h:
        for k in mtp:
            if src[k] == f:
                tensors[k] = h.get_tensor(k)
assert len(tensors) == len(mtp) > 0, (len(tensors), len(mtp))
save_file(tensors, os.path.join(out, "model-mtp.safetensors"), metadata={"format": "pt"})
for k in mtp:
    index["weight_map"][k] = "model-mtp.safetensors"
json.dump(index, open(ipath + ".tmp", "w"), indent=2)
os.replace(ipath + ".tmp", ipath)
print(f"MTP head: {len(mtp)} tensors, {sum(t.numel() for t in tensors.values()) / 1e6:.0f} M parameters -> model-mtp.safetensors")
PYE
