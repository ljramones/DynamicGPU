#!/usr/bin/env python3
"""Keep CPU library dependencies in their designated GPU adapters."""
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

root = Path(__file__).resolve().parents[1]
violations = []
for pom in sorted(root.glob("dynamis-gpu-*/pom.xml")):
    module = pom.parent.name
    descriptor = pom.parent / "src/main/java/module-info.java"
    dependencies = []
    if descriptor.exists():
        java = re.sub(r"/\*.*?\*/|//[^\n]*", " ", descriptor.read_text(), flags=re.S)
        for name in re.findall(r"\brequires\s+(?:(?:static|transitive)\s+)*([\w.]+)\s*;", java):
            dependencies.append((descriptor, name, name.startswith("com.cognitivedynamics.noisegen"),
                                 name.startswith("org.dynamisengine.meshforge")))
    # The connector may have an automatic module descriptor. Check Maven dependencies as well.
    for dep in ET.parse(pom).findall(".//{*}dependencies/{*}dependency"):
        group = dep.findtext("{*}groupId", "")
        artifact = dep.findtext("{*}artifactId", "")
        dependencies.append((pom, f"{group}:{artifact}", group == "com.cognitivedynamics",
                             group in ("org.dynamisengine", "${project.groupId}") and artifact.startswith("meshforge")))
    for file, name, noise, mesh in dependencies:
        if name in {"org.dynamisengine.texture", "org.dynamisengine:dynamis-texture", "${project.groupId}:dynamis-texture"} and module not in {
                "dynamis-gpu-texture", "dynamis-gpu-bench", "dynamis-gpu-test"}:
            violations.append(f"{file.relative_to(root)}: forbidden dependency {name}")
        if noise and module != "dynamis-gpu-noise" or mesh and module not in {
                "dynamis-gpu-meshforge", "dynamis-gpu-bench", "dynamis-gpu-test"}:
            violations.append(f"{file.relative_to(root)}: forbidden dependency {name}")
if violations:
    sys.exit("\n".join(violations))
print("PASS: DynamisGPU adapter dependencies")
