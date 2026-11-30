"""Run the frozen source's five conformance profiles with an inherited exclusive benchmark lock."""
from pathlib import Path
import hashlib,sys,os,subprocess,json,shutil
r=Path(__file__).resolve().parent
if len(sys.argv)!=1:raise SystemExit("The RC runner takes no arguments")
arm='exact'; meta=r/'package/provenance.json'
if not (r/'package/ready.json').is_file():raise SystemExit('Release candidate has not been sealed')
source=json.loads(meta.read_text())['sources'][arm];repo=Path(source['repo']);rev=source['revision']
if subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()!=rev:raise SystemExit('Source pin mismatch')
fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
dest=r/'qualification'/'exact';dest.mkdir(parents=True,exist_ok=True)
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
# Verify that the portable suite actually ran both newly added ordinary-API selector regressions.
base=base.replace("elif backend=='cross':", """    route=repo/'dynamis-gpu-primitives/target/surefire-reports/TEST-org.dynamisengine.gpu.primitives.DecodePipelineFallbackTest.xml'
    cases=ET.parse(route).getroot().findall('testcase') if route.is_file() else []
    for name in ['exactPagedDecodeChecksBoundsLayoutsAndCreationMode','exactPagedDecodeRespectsAdapterAndPipelineSupport']:
        match=[c for c in cases if c.get('name')==name]
        specific[name]=len(match)==1 and not any(match[0].find(tag) is not None for tag in ('error','failure','skipped'))
elif backend=='cross':""")
(dest/'qualify.py').write_text(base)
raise SystemExit(subprocess.run([sys.executable,'-B',str(dest/'all-profiles.py')],pass_fds=(fd,)).returncode)
