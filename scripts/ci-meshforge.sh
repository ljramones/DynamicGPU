#!/usr/bin/env bash
# Install the exact packing API used by the connector and its hardware tests.
set -euo pipefail
version=2.0.0-alpha.2
archive="meshforge-$version-maven.zip"
stage=$(mktemp -d "${RUNNER_TEMP:-/tmp}/meshforge.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
cd "$stage"
curl -fsSL --retry 3 -o "$archive" "https://github.com/ljramones/MeshForge/releases/download/v$version/$archive"
echo "2d201c833c3bb7e9ea3457b54c04806611bcd33c92644ae6c106fd173a051df1  $archive" | shasum -a 256 -c -
unzip -q "$archive"
sh "meshforge-$version/install.sh" "-Dmaven.repo.local=$MAVEN_REPOSITORY"
