"""Print machine context for an Apple GPU timing run, without process arguments."""
import os
from pathlib import Path
import subprocess

loads = os.getloadavg()
print("Load average (1, 5, 15 min): %.2f %.2f %.2f" % loads)
rows = subprocess.check_output(["ps", "-A", "-o", "pid=,pcpu=,comm="], text=True)
processes = []
docker_vm = []
for row in rows.splitlines():
    pid, cpu, executable = row.strip().split(None, 2)
    name = Path(executable).name
    processes.append((float(cpu), int(pid), name))
    if name in {"com.docker.virtualization", "com.docker.hyperkit", "com.docker.vmm", "DockerVMM"} or (
            name.startswith("qemu-system-") and "docker" in executable.lower()):
        docker_vm.append(f"{name} (PID {pid})")

print("Top five processes by CPU:")
for cpu, pid, name in sorted(processes, reverse=True)[:5]:
    print(f"  {cpu:6.1f}% {pid:6d} {name}")
print("Docker VM:", ", ".join(docker_vm) if docker_vm else "no Docker VM process running")
