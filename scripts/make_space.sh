#!/usr/bin/env bash
# Assemble the files of the Hugging Face Space into an empty folder:
#   scripts/make_space.sh /path/to/tactiq-space
# Then upload that folder to a Docker Space (sdk: docker, port 7860).
set -euo pipefail
out="${1:?usage: scripts/make_space.sh OUT_DIR}"
root="$(cd "$(dirname "$0")/.." && pwd)"
if [ -e "$out" ] && [ -n "$(ls -A "$out")" ]; then
  echo "$out is not empty; give an empty or new folder" >&2
  exit 1
fi
mkdir -p "$out/web" "$out/models"
cp "$root/space/README.md" "$root/space/Dockerfile" "$root/space/.dockerignore" "$out/"
cp "$root/pyproject.toml" "$root/LICENSE" "$out/"
cp -r "$root/src" "$out/src"
find "$out/src" \( -name __pycache__ -o -name "*.egg-info" \) -type d -prune -exec rm -rf {} +
cp "$root/web/package.json" "$root/web/package-lock.json" "$root/web/index.html" "$out/web/"
for f in tsconfig.json tsconfig.app.json tsconfig.node.json vite.config.ts; do
  [ -f "$root/web/$f" ] && cp "$root/web/$f" "$out/web/"
done
cp -r "$root/web/src" "$out/web/src"
[ -d "$root/web/public" ] && cp -r "$root/web/public" "$out/web/public"
cp "$root/models/bestfootball.pt" "$out/models/"
echo "Space files in $out:"
(cd "$out" && find . -type f | sort)
