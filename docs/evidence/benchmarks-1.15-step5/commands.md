# Step 5 commands (run from the DynamisGPU checkout; one GPU process at a time)

Baseline, the nine launcher stages (writes manifest.jsonl, environment.json and per-stage command.txt):

    python3 scripts/run-step5-baseline.py --out ~/Dynamis/Layer2-Geometry-Animation/DynamisGPU-step5-runs/baseline-20261126-1414-serial

Every stage's exact Maven command is in its `command.txt` in the run directory.

Common prefixes:

    METAL = mvn -o -pl dynamis-gpu-metal,dynamis-gpu-primitives -am -Pmetal-native,metal-hardware test
    MVK   = VK_DRIVER_FILES=$SDK/share/vulkan/icd.d/MoltenVK_icd.json mvn -o -pl dynamis-gpu-vulkan,dynamis-gpu-primitives -am \
            -Pvulkan-hardware -Ddynamisgpu.vk.loader=$SDK/lib/libvulkan.1.dylib test        # SDK=~/VulkanSDK/1.4.341.0/macOS
    PROBE = -Dtest=MetalPerfProbeTest (or VulkanPerfProbeTest) -Dperf.probe=true -Dperf.rounds=12 -Dbench.runId=<job> -Dsurefire.failIfNoSpecifiedTests=false

Routing discovery, one job per backend and format (F in Q4K/256 Q4M/32 Q4M/128 Q5K/256 Q6K/256 Q4/32 Q8/32):

    $METAL $PROBE -Dperf.only=route -Dperf.routeFormats=F                       # M = 16,17,32,63,64,65,127,128; seed 1515
    $METAL $PROBE -Dperf.only=route -Dperf.routeM=13,14,15 -Dperf.routeSection=route-low
    $METAL $PROBE -Dperf.only=route -Dperf.routeFormats=Q4/32,Q8/32 -Dperf.routeM=2048 -Dperf.routeSection=route-large
    $MVK   $PROBE -Dperf.only=route -Dperf.routeFormats=Q6K/256 -Dperf.routeM=256,512,1024 -Dperf.routeSection=route-q6k
    $METAL $PROBE -Dperf.only=bridge -Dperf.bridgeFormats=Q4K/256,Q4/32,Q8/32,Q6K/256
    $METAL $PROBE -Dperf.only=heldout -Dperf.rounds=10

Second-seed validation (per backend and format):

    $METAL $PROBE -Dperf.only=route -Dperf.routeFormats=F -Dperf.routeM=31,66,129,193 -Dperf.routeSeed=2727 -Dperf.routeSection=route-val

Routed 32-layer stack:

    $METAL -Dtest=MetalTransformerBlockTest -Dblock.benchmark=true -Dblock.weights=Q4K -Dblock.layers=32 -Dblock.rounds=12 \
        -Dblock.quantPrefill=compare -Dblock.compareModes=0,2,4,3 -Dblock.route=q=17,k=17,v=17,o=17,up=17,gate=17,down=17 \
        -Dblock.prefill=15,17,31,128,193 -Dblock.decode=512
    $MVK -Dtest=VulkanTransformerBlockTest ... -Dblock.route=q=14,k=17,v=17,o=14,up=13,gate=13,down=15 (same otherwise)
    $MVK -Dtest=VulkanTransformerBlockTest ... -Dblock.compareModes=0,4 -Dblock.prefill=13,15,16       # short prompts

Selector repeat:

    python3 scripts/run-step5-baseline.py --out <dir> --only metal-selector   (and vulkan-selector)

Analysis scripts (Python 3, standard library) read the raw-* records from suite XML or Maven logs; their outputs are the
CSV/markdown files in this folder.

Conformance after the timed work: see conformance.txt (portable `mvn -o clean verify`, Metal and MoltenVK hardware
suites as in AGENTS.md, `sh scripts/test-lavapipe.sh`, cross-backend tests).
