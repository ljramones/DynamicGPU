from pathlib import Path
import os,subprocess,json,datetime
root=Path(__file__).resolve().parent
env={**os.environ,'MAVEN_ARGS':'-Dmaven.repo.local=/private/tmp/step18-joint/m2','VULKAN_SDK':str(Path.home()/'VulkanSDK/1.4.341.0/macOS')}
cmd=['sh','scripts/build-slang-kernels.sh'];start=datetime.datetime.now(datetime.timezone.utc).isoformat()
with (root/'replay-build.log').open('w') as out:
 p=subprocess.run(cmd,env=env,cwd=root/'replay-exact',stdout=out,stderr=subprocess.STDOUT)
(root/'replay-build.json').write_text(json.dumps(dict(command=cmd,start=start,finished=datetime.datetime.now(datetime.timezone.utc).isoformat(),exit=p.returncode),indent=2))
raise SystemExit(p.returncode)
