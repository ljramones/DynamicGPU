#!/usr/bin/env bash
# The upstream release ships the binary JAR with its own POM embedded.
set -euo pipefail
version=1.3.0
base="${MAVEN_REPOSITORY:?Set MAVEN_REPOSITORY to the isolated Maven repository}/com/cognitivedynamics"
lib="$base/fastnoiselitenouveau/$version"
parent="$base/fastnoiselitenouveau-parent/$version"
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
cd "$scratch"
curl -fsSL --retry 3 -o library.jar "https://github.com/ljramones/fastnoiselitenouveau/releases/download/v$version/fastnoiselitenouveau-$version.jar"
# The release's source archive contains the parent of the embedded library POM.
curl -fsSL --retry 3 -o release.tar.gz "https://github.com/ljramones/fastnoiselitenouveau/archive/refs/tags/v$version.tar.gz"
tar -xzOf release.tar.gz "fastnoiselitenouveau-$version/pom.xml" > parent.pom
echo '7ff7fd3e03d950ee1b7822fae67a09187bb4ab5aa3e12b0d8e273607316e34a0  library.jar' | shasum -a 256 -c -
echo '8b7c4b1f5a11c67813c710b0c009ec1d76203595ffe23f692949cbf29ed6be83  parent.pom' | shasum -a 256 -c -
unzip -p library.jar META-INF/maven/com.cognitivedynamics/fastnoiselitenouveau/pom.xml > library.pom
mkdir -p "$lib" "$parent"
cp library.jar "$lib/fastnoiselitenouveau-$version.jar"
cp library.pom "$lib/fastnoiselitenouveau-$version.pom"
cp parent.pom "$parent/fastnoiselitenouveau-parent-$version.pom"
