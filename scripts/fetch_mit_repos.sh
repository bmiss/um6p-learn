#!/usr/bin/env bash
# Guide section 4: clone the candidate MIT repositories into vendor/ and
# record the audited commit of each. Do NOT install them into the app's
# environment; audit each one separately (see integrations/mit/README.md).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p vendor
for repo in open-learning-ai-tutor learn-ai mit-learn; do
  if [ ! -d "vendor/$repo" ]; then
    git clone --depth 1 "https://github.com/mitodl/$repo.git" "vendor/$repo"
  fi
  echo "$repo $(git -C "vendor/$repo" rev-parse HEAD)"
done | tee vendor/PINNED_COMMITS.txt
