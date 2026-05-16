#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH= cd "$(dirname "$0")" && pwd)
DIR="$SCRIPT_DIR/Toxic"
mkdir -p "$DIR"
cd "$DIR"

download() {
  url="$1"
  output="$2"

  if command -v wget >/dev/null 2>&1; then
    wget -O "$output" "$url"
  elif command -v curl >/dev/null 2>&1; then
    curl -L "$url" -o "$output"
  else
    echo "Neither wget nor curl is available." >&2
    exit 1
  fi
}

rm -rf offenseval
download "https://cloud.tsinghua.edu.cn/f/ce557cadfe0343a7b849/?dl=1" offenseval.zip
unzip -o offenseval.zip
rm -rf offenseval.zip

rm -rf jigsaw
download "https://cloud.tsinghua.edu.cn/f/fe23ef717d374f1993b8/?dl=1" jigsaw.zip
unzip -o jigsaw.zip
rm -rf jigsaw.zip

rm -rf twitter
download "https://cloud.tsinghua.edu.cn/f/32f576b3a61048ed8106/?dl=1" twitter.zip
unzip -o twitter.zip
rm -rf twitter.zip

rm -rf hsol
download "https://cloud.tsinghua.edu.cn/f/26a8b1c7477d4c0897e2/?dl=1" hsol.zip
unzip -o hsol.zip
rm -rf hsol.zip
