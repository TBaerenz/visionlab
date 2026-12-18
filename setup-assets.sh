#!/usr/bin/env bash
set -euo pipefail

TFJS_VERSION="4.22.0"
MOBILENET_VERSION="2.1.1"
MODEL_BASE_URL="https://tfhub.dev/google/imagenet/mobilenet_v2_050_224/classification/2"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENDOR_DIR="${SCRIPT_DIR}/vendor"
MODEL_DIR="${SCRIPT_DIR}/models/mobilenet"

mkdir -p "${VENDOR_DIR}" "${MODEL_DIR}"

echo "Lade TensorFlow.js (${TFJS_VERSION}, ES2017 ohne eval/Function) herunter..."
curl -fsSL "https://cdn.jsdelivr.net/npm/@tensorflow/tfjs@${TFJS_VERSION}/dist/tf.es2017.min.js" \
  -o "${VENDOR_DIR}/tf.min.js"

echo "Lade MobileNet-Wrapper (${MOBILENET_VERSION}) herunter..."
curl -fsSL "https://cdn.jsdelivr.net/npm/@tensorflow-models/mobilenet@${MOBILENET_VERSION}/dist/mobilenet.min.js" \
  -o "${VENDOR_DIR}/mobilenet.min.js"

echo "Lade MobileNetV2 (alpha 0.5) model.json herunter..."
curl -fsSL -A "Mozilla/5.0" "${MODEL_BASE_URL}/model.json?tfjs-format=file" \
  -o "${MODEL_DIR}/model.json"

echo "Lese Weight-Shards aus model.json und lade alle .bin-Dateien..."
SHARDS=$(python3 - "${MODEL_DIR}/model.json" <<'EOF'
import json
import sys

with open(sys.argv[1], "r", encoding="utf-8") as f:
    manifest = json.load(f)

seen = set()
for group in manifest.get("weightsManifest", []):
    for p in group.get("paths", []):
        if p not in seen:
            seen.add(p)
            print(p)
EOF
)

if [ -z "${SHARDS}" ]; then
  echo "Fehler: Keine Weight-Shards in model.json gefunden." >&2
  exit 1
fi

for shard in ${SHARDS}; do
  echo "Lade Weight-Shard ${shard}..."
  curl -fsSL -A "Mozilla/5.0" "${MODEL_BASE_URL}/${shard}?tfjs-format=file" \
    -o "${MODEL_DIR}/${shard}"
done

echo "Prüfe heruntergeladene Dateien..."
test -s "${VENDOR_DIR}/tf.min.js"
test -s "${VENDOR_DIR}/mobilenet.min.js"
test -s "${MODEL_DIR}/model.json"
for shard in ${SHARDS}; do
  test -s "${MODEL_DIR}/${shard}"
done

echo "Fertig! Alle lokalen Assets liegen in ./vendor/ und ./models/mobilenet/."
