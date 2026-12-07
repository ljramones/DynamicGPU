#!/usr/bin/env bash
# Install DynamisTexture from its digest-pinned release bundle.
set -euo pipefail
version=0.2.0
archive="dynamis-texture-$version-maven.zip"
stage=$(mktemp -d "${RUNNER_TEMP:-/tmp}/dynamis-texture.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
cd "$stage"
curl -fsSL --retry 3 -o "$archive" "https://github.com/ljramones/DynamisTexture/releases/download/v$version/$archive"
echo "dc6c98df745ee841e0eef1e06d124298f272b77d9ff090692376513defee3630  $archive" | shasum -a 256 -c -
unzip -q "$archive"
sh "dynamis-texture-$version/install.sh" "-Dmaven.repo.local=$MAVEN_REPOSITORY"
