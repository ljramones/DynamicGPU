"""Run the frozen source's five conformance profiles with an inherited exclusive benchmark lock."""
from pathlib import Path
import hashlib,sys,os,subprocess,json,shutil
r=Path(__file__).resolve().parent
if len(sys.argv)!=2 or sys.argv[1] not in ('exact','wide','replay-exact'):raise SystemExit('Supply exact, wide or replay-exact')
arm='exact' if sys.argv[1]=='replay-exact' else sys.argv[1]
meta=r/'v2/provenance.json'
if not (r/'v2/ready.json').is_file():raise SystemExit('V2 candidate has not been sealed')
source=json.loads(meta.read_text())['sources'][arm];repo=Path(source['repo']);rev=source['revision']
if subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()!=rev:raise SystemExit('Source pin mismatch')
fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
dest=r/'qualification'/arm;dest.mkdir(parents=True,exist_ok=True)
checkout=dest/'qualified-source'
if not checkout.exists():subprocess.run(['git','clone','--quiet','--no-local',str(repo),str(checkout)],check=True)
subprocess.run(['git','-C',str(checkout),'checkout','--quiet','--detach',rev],check=True)
if not (dest/'m2').exists():(dest/'m2').symlink_to('/private/tmp/step18-joint/m2',target_is_directory=True)
for name in ['qualify.py','all-profiles.py']:
 shutil.copy2(Path('/private/tmp/step18-joint')/name,dest/name)
(dest/'revisions.json').write_text(json.dumps({'gpu':rev},indent=2))
base=(dest/'qualify.py').read_text()
base=base.replace("smoke={'metal':'MetalInferenceTest','moltenvk':'VulkanInferenceTest','lavapipe':'VulkanInferenceTest'}","smoke={'metal':'MetalAttentionTest','moltenvk':'VulkanAttentionTest','lavapipe':'VulkanAttentionTest'}")
base=base.replace("names=['batchedRopeReportsFirstErrorAndIsolatesSubmissions','batchedErrorsValidateCapacityOwnershipAndAbandonment']","names=['fusedMatchesTheReference','pagedCopyOnWriteReleasesPools']")
if arm=='exact':
 base=base.replace("if backend in smoke:\n    cls=smoke[backend]", "if backend in smoke:\n    if backend=='metal': names.append('mutatedFullPartitionRecordingMatchesOrdinaryDecode')\n    cls=smoke[backend]")
base=base.replace("primitives.VulkanInferenceTest.xml","primitives.VulkanAttentionTest.xml")
(dest/'qualify.py').write_text(base)
raise SystemExit(subprocess.run([sys.executable,'-B',str(dest/'all-profiles.py')],pass_fds=(fd,)).returncode)
