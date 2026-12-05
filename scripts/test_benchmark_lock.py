import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

LAUNCHER = Path(__file__).with_name("with-benchmark-lock.py")


class BenchmarkLockTest(unittest.TestCase):
    def test_separate_runner_tempdirs_wait_for_the_holder(self):
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            def launch(tmp, code):
                return subprocess.Popen(
                    [sys.executable, str(LAUNCHER), "--", sys.executable, "-u", "-c", code],
                    env={**os.environ, "TMPDIR": tmp}, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    text=True)

            holder = launch(first, "print('entered'); input()")
            try:
                self.assertEqual(holder.stdout.readline(), "entered\n")
                contender = launch(second, "print('entered')")
                try:
                    with self.assertRaises(subprocess.TimeoutExpired):
                        contender.wait(timeout=0.4)
                    holder.communicate("\n", timeout=5)
                    self.assertEqual(contender.communicate(timeout=5)[0], "entered\n")
                    self.assertEqual(contender.returncode, 0)
                finally:
                    contender.kill()
                    contender.communicate()
            finally:
                holder.kill()
                holder.communicate()


if __name__ == "__main__":
    unittest.main()
