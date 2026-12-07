[[vk::binding(0,0)]] StructuredBuffer<uint> partial;
[[vk::binding(1,0)]] RWStructuredBuffer<uint> state;
struct Params { uint count, baseCount, groups, probe; };
[[vk::push_constant]] ConstantBuffer<Params> p;

// state = base hits, lower scale, upper scale, best scale, best hits.
[shader("compute")][numthreads(1,1,1)]
void mip_coverage_select(uint3 tid : SV_DispatchThreadID) {
    uint hits = 0;
    for (uint i = 0; i < p.groups; ++i) hits += partial[i];
    if (p.probe == 0) {
        state[0] = hits;
    } else if (p.probe == 1) {
        state[1] = 0;
        state[2] = 1u << 24;
        state[3] = 0;
        state[4] = hits;
    } else {
        uint scale = p.probe == 2 ? (1u << 24) : (state[1]+state[2])/2;
        uint64_t target = uint64_t(p.count) * state[0];
        uint64_t actual = uint64_t(hits) * p.baseCount;
        uint64_t best = uint64_t(state[4]) * p.baseCount;
        uint64_t err = actual >= target ? actual-target : target-actual;
        uint64_t prior = best >= target ? best-target : target-best;
        if (err < prior || (err == prior && scale < state[3])) {
            state[3] = scale;
            state[4] = hits;
        }
        if (p.probe > 2) {
            if (actual >= target) state[2] = scale;
            else state[1] = scale;
        }
    }
}
