#!/usr/bin/env python3
"""Unit tests for check-gpu-steps-locked.py: what counts as GPU work, and what doesn't."""
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location("guard", Path(__file__).with_name("check-gpu-steps-locked.py"))
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


class TouchesGpu(unittest.TestCase):
    def test_gpu_commands(self):
        for line in ["python3 scripts/validate-gpu-run.py mvn -B -pl dynamis-gpu-metal -am -Pmetal-native,metal-hardware test",
                     "mvn -B verify",
                     "mvn -B -pl x -am -Dtest=CrossBackendTest -Dsurefire.failIfNoSpecifiedTests=false test",
                     "mvn -B install -DskipTests=false",
                     "system_profiler SPDisplaysDataType | head -3",
                     "python3 scripts/check-graphics-shaders.py shaders --metal",
                     "python3 scripts/check-graphics-shaders.py shaders --metal --metal-define a.frag N=7"]:
            self.assertTrue(guard.touches_gpu(line), line)

    def test_commands_that_never_touch_the_gpu(self):
        for line in ["mvn -v | head -1",
                     "mvn -B -DskipTests install",
                     "mvn -B -Dmaven.test.skip=true package",
                     "mvn -B dependency:tree",
                     "mvn -B -q help:evaluate -Dexpression=project.version",
                     "java -version",
                     "javac -d classes Shader.java",
                     "sh dynamis-parent-1.0.1/install.sh -Dmaven.repo.local=$MAVEN_REPOSITORY",
                     "bash scripts/ci-maven.sh",
                     "python3 scripts/check-graphics-shaders.py shaders"]:
            self.assertFalse(guard.touches_gpu(line), line)

    def test_wrapped_commands_and_continuations(self):
        job = "\n".join(["run: |",
                         "  python3 scripts/validate-gpu-run.py python3 scripts/with-benchmark-lock.py -- mvn -B -Pmetal-hardware \\",
                         "    -Dtest=X test",
                         "  python3 scripts/validate-gpu-run.py mvn -B -Pvulkan-hardware \\",
                         "    -Dtest=Y test",
                         "  mvn -v",
                         "  # system_profiler in a comment is not a command"])
        self.assertEqual(["python3 scripts/validate-gpu-run.py mvn -B -Pvulkan-hardware      -Dtest=Y test"], guard.unlocked(job))

    def test_this_workflow(self):
        workflow = Path(__file__).resolve().parents[1] / ".github/workflows/ci.yml"
        text = workflow.read_text()
        self.assertEqual([], guard.unlocked(text[text.index("name: Apple GPU (Metal, MoltenVK)"):]))


if __name__ == "__main__":
    unittest.main()
