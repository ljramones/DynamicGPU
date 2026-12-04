#!/usr/bin/env bash
set -euo pipefail
build_dir=$(mktemp -d "$RUNNER_TEMP/maven.XXXXXXXX")
repo="$build_dir/repository"
# This Maven version supports an allow-all rule with group exclusions.
archive=apache-maven-3.10.2-bin.tar.gz
if ! curl -fsSL --retry 2 -o "$build_dir/$archive" "https://repo.maven.apache.org/maven2/org/apache/maven/apache-maven/3.10.2/$archive"; then
  curl -fsSL --retry 3 -o "$build_dir/$archive" "https://archive.apache.org/dist/maven/maven-3/3.10.2/binaries/$archive"
fi
(cd "$build_dir" && echo "57d2db6b37e7582119137ade544557bba741b29e62109ef81539a2bdfd6d0e641fdd5d8edb014af1816d0510deac6fac8f347433b3a1aa36316ba85aa77b8119  $archive" | shasum -a 512 -c -)
tar -xzf "$build_dir/$archive" -C "$build_dir"
echo "$build_dir/apache-maven-3.10.2/bin" >> "$GITHUB_PATH"
filters="$repo/.remoteRepositoryFilters"
mkdir -p "$filters"
printf '%s\n' '*' '!org.dynamisengine' '!org.animis' '!com.cognitivedynamics' > "$filters/groupId-third-party.txt"
# Choose a reachable Central endpoint before a fresh install needs the install plugin.
# Both URLs share the third-party repository ID and its Dynamis namespace exclusions.
central=https://repo.maven.apache.org/maven2
plugin=org/apache/maven/plugins/maven-install-plugin/3.2.0/maven-install-plugin-3.2.0.pom
if ! curl -fsSI --max-time 15 "$central/$plugin" >/dev/null; then
  central=https://maven-central.storage-download.googleapis.com/maven2
  curl -fsSI --retry 2 "$central/$plugin" >/dev/null
fi
printf '<settings><mirrors><mirror><id>third-party</id><mirrorOf>*</mirrorOf><url>%s</url></mirror></mirrors></settings>\n' "$central" > "$repo/ci-settings.xml"
echo "MAVEN_REPOSITORY=$repo" >> "$GITHUB_ENV"
echo "MAVEN_OPTS=${MAVEN_OPTS:-} -Dmaven.repo.local=$repo -Daether.remoteRepositoryFilter.groupId=true" >> "$GITHUB_ENV"
echo "MAVEN_ARGS=--settings $repo/ci-settings.xml" >> "$GITHUB_ENV"
