#!/usr/bin/env bash
# Install the exact packing API used by the connector and its hardware tests.
set -euo pipefail
version=2.0.0-alpha.1
archive="meshforge-$version-maven.zip"
stage=$(mktemp -d "${RUNNER_TEMP:-/tmp}/meshforge.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
cd "$stage"
curl -fsSL --retry 3 -o "$archive" "https://github.com/ljramones/MeshForge/releases/download/v$version/$archive"
echo "144500e4dcfe0682de3e277bdbb8fed0f261529f0af80af0c864ccc671c9b226  $archive" | shasum -a 256 -c -
unzip -q "$archive"
sh "meshforge-$version/install.sh" "-Dmaven.repo.local=$MAVEN_REPOSITORY"
