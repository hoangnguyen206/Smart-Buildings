#!/usr/bin/env bash
# Chạy 10 kịch bản dev (8640 bước) song song trên máy.
#   experiments/run_dev.sh <tag> <policy> [TEAM_VERSION] [jobs]
# Kết quả: results_local/<tag>/<building>/<weather>/<policy>/summary.json
set -euo pipefail
tag="$1"; policy="$2"; version="${3:-}"; jobs="${4:-4}"
cd "$(dirname "$0")/.."
grep -v '^#' experiments/dev_scenarios.txt | grep . | \
  xargs -P "$jobs" -L 1 bash -c 'TEAM_VERSION='"$version"' MPLBACKEND=Agg python -m smart_buildings.evaluate \
     --policies '"$policy"' --buildings "$0" --weathers "$1" --results-dir results_local/'"$tag"' > /dev/null 2>&1 \
     && echo "xong $0 $1" || echo "LOI $0 $1"'
