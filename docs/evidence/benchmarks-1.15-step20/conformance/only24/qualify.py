"""Run a frozen Step 18 RoPE qualification profile under the shared exclusive GPU lock."""
from pathlib import Path
import argparse, datetime as dt, hashlib, json, os, re, subprocess, sys, tempfile
import xml.etree.ElementTree as ET

root=Path(__file__).resolve().parent
repo=root/'qualified-source'
revision=(root/'revisions.json').read_text()
revision=json.loads(revision)['gpu']
if subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()!=revision:
    sys.exit('Qualification checkout changed')
subprocess.run(['git','diff','--exit-code','--quiet','HEAD','--'],cwd=repo,check=True)
fd=int(os.environ['DYNAMISGPU_BENCHMARK_LOCK_FD'])
lock=Path(tempfile.gettempdir())/f'dynamisgpu-step5-{os.getuid()}.lock'
if not os.path.samestat(os.fstat(fd),lock.stat()):sys.exit('Wrong benchmark lock')
sdk=Path.home()/'VulkanSDK/1.4.341.0/macOS'
loader='-Ddynamisgpu.vk.loader='+str(sdk/'lib/libvulkan.1.dylib')
maven=['mvn','-o','-B','-Dmaven.repo.local='+str(root/'m2')]
opts=['-pl','dynamis-gpu-primitives','-am','-Dsurefire.failIfNoSpecifiedTests=false']
smoke={'metal':'MetalAttentionTest','moltenvk':'VulkanAttentionTest','lavapipe':'VulkanAttentionTest'}
names=['fusedMatchesTheReference','pagedCopyOnWriteReleasesPools']
cmds=dict(portable=maven+['clean','verify'],
          metal=maven+['-Pmetal-native,metal-hardware','test'],
          moltenvk=maven+['-Pvulkan-hardware',loader,'test'],
          cross=maven+['-Pmetal-native,metal-hardware,vulkan-hardware',loader,'-Dtest=CrossBackend*Test','-Dsurefire.failIfNoSpecifiedTests=false','test'],
          lavapipe=['sh','scripts/test-lavapipe.sh'])
for kind,cls in smoke.items():
   args=[*opts,'-Dtest='+cls+'#'+'+'.join(names)]
   cmds['fault-'+kind]=['sh','scripts/test-lavapipe.sh',*args] if kind=='lavapipe' else cmds[kind][:-1]+args+['test']
p=argparse.ArgumentParser(description=__doc__);p.add_argument('profile',choices=cmds);a=p.parse_args()
profile=a.profile;backend=profile.removeprefix('fault-')
cmd=cmds[profile]
if backend=='lavapipe':
    # The container deletes its temporary checkout. Emit the class XML with its ordinary log.
    script=(repo/'scripts/test-lavapipe.sh').read_text()
    script=script.replace('repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)', 'repo='+str(repo))
    marker='exit '+chr(92)+'$status'
    assert script.count(marker)==1
    xml='dynamis-gpu-primitives/target/surefire-reports/TEST-org.dynamisengine.gpu.primitives.VulkanAttentionTest.xml'
    script=script.replace(marker,'echo STEP18_XML_START\ncat '+xml+' || true\necho STEP18_XML_END\n'+marker)
    generated=root/'test-lavapipe-xml.sh';generated.write_text(script)
    cmd=['sh',str(generated),*cmd[2:]]
out=root/'conformance'/profile
out.mkdir(parents=True,exist_ok=True)
i=1
while (out/str(i)).exists():i+=1
out/=str(i);out.mkdir()
env=os.environ.copy()
if backend in ('moltenvk','cross'):env['VK_DRIVER_FILES']=str(sdk/'share/vulkan/icd.d/MoltenVK_icd.json')
start=dt.datetime.now(dt.timezone.utc).isoformat()
with (out/'stdout.log').open('wb') as stream:
    proc=subprocess.run(cmd,cwd=repo,env=env,pass_fds=(fd,),stdout=stream,stderr=subprocess.STDOUT)
raw=(out/'stdout.log').read_bytes();log=raw.decode(errors='replace')
pattern=r'Tests run: (\d+), Failures: (\d+), Errors: (\d+), Skipped: (\d+).*? -- in ([\w.$]+)'
counts={m[5]:tuple(map(int,m.groups()[:4])) for m in re.finditer(pattern,log)}
totals=dict(zip(('tests','failures','errors','skipped'),map(sum,zip(*counts.values()))))
specific={}
if backend in smoke:
    if backend=='metal': names.append('mutatedFullPartitionRecordingMatchesOrdinaryDecode')
    cls=smoke[backend]
    classkey='org.dynamisengine.gpu.primitives.'+cls
    if backend=='lavapipe':
        n,f,e,s=counts.get(classkey,(0,1,1,1))
        specific[cls]=f==e==0 and n-s>=len(names) and 'llvmpipe' in log
        xml=log.partition('STEP18_XML_START')[2].partition('STEP18_XML_END')[0].strip()
        cases=ET.fromstring(xml).findall('testcase') if xml else []
        for name in names:
            match=[c for c in cases if c.get('name')==name]
            specific[name]=len(match)==1 and not any(match[0].find(tag) is not None for tag in ('error','failure','skipped'))
    else:
        xml=repo/'dynamis-gpu-primitives/target/surefire-reports'/('TEST-'+classkey+'.xml')
        cases=ET.parse(xml).getroot().findall('testcase') if xml.is_file() else []
        for name in names:
            match=[c for c in cases if c.get('name')==name]
            specific[name]=len(match)==1 and not any(match[0].find(tag) is not None for tag in ('error','failure','skipped'))
elif backend=='portable':
    xml=repo/'dynamis-gpu-test/target/surefire-reports/TEST-org.dynamisengine.gpu.test.compute.MockComputeTest.xml'
    cases=ET.parse(xml).getroot().findall('testcase') if xml.is_file() else []
    for name in ('partiallyUsedErrorBatchCompletesAndAbandonedBatchReleasesStorage',
                 'shortErrorReadbackFailsAndReleasesPendingJobs', 'interleavedErrorSnapshotsRetainRegistrationOrder'):
        match=[c for c in cases if c.get('name')==name]
        specific[name]=len(match)==1 and not any(match[0].find(tag) is not None for tag in ('error','failure','skipped'))
    route=repo/'dynamis-gpu-primitives/target/surefire-reports/TEST-org.dynamisengine.gpu.primitives.DecodePipelineFallbackTest.xml'
    cases=ET.parse(route).getroot().findall('testcase') if route.is_file() else []
    for name in ['exactPagedDecodeChecksBoundsLayoutsAndCreationMode','exactPagedDecodeRespectsAdapterAndPipelineSupport']:
        match=[c for c in cases if c.get('name')==name]
        specific[name]=len(match)==1 and not any(match[0].find(tag) is not None for tag in ('error','failure','skipped'))
elif backend=='cross':
    n,f,e,s=counts.get('org.dynamisengine.gpu.primitives.CrossBackendPrimitivesTest',(0,1,1,1))
    specific['CrossBackendPrimitivesTest']=n>s and f==e==0
passed=proc.returncode==0 and totals.get('failures')==totals.get('errors')==0 and bool(specific) and all(specific.values())
receipt=dict(profile=profile,revision=revision,start=start,end=dt.datetime.now(dt.timezone.utc).isoformat(),
             command=cmd,exit_code=proc.returncode,reported=totals,specific=specific,passed=passed,log_sha256=hashlib.sha256(raw).hexdigest())
(out/'result.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt),flush=True);sys.exit(0 if passed else 1)
