#!/usr/bin/env bash
# Install DynamisTexture from its digest-pinned release bundle.
set -euo pipefail
version=0.2.1
archive="dynamis-texture-$version-maven.zip"
stage=$(mktemp -d "${RUNNER_TEMP:-/tmp}/dynamis-texture.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
cd "$stage"
curl -fsSL --retry 3 -o "$archive" "https://github.com/ljramones/DynamisTexture/releases/download/v$version/$archive"
echo "68032d8885615585b81430a963d49f38d1d775ec2593e43be94b84a0ce737082  $archive" | shasum -a 256 -c -
unzip -q "$archive"
sh "dynamis-texture-$version/install.sh" "-Dmaven.repo.local=$MAVEN_REPOSITORY"
