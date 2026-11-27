#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wreturn-type"
#define main step10_capture_main
#include "capture.cpp"
#undef main
#pragma clang diagnostic pop
#include <map>
#include <numeric>

void clock_scope(int index);
void install_metal_clock();
void flush_metal_clock(std::ostream &out, int phase, int pos);
using Clock = std::chrono::steady_clock;
static long long nanos(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count();
}
using Index = std::map<int, int>;
struct Node {
    std::string name, op, w, a;
    ggml_op code;
    ggml_type weight_type;
    int64_t n0, n1, wn0, wn1;
    const ggml_tensor *tensor, *src0, *src1;
};
struct Segment {
    int id, layer, start, end;
    std::string role, members;
};
struct Observed {
    int phase = 0, pos = -1, order = 0, mode = 0, active = -1;
    bool survey = false;
    std::vector<Node> nodes;
    std::vector<Segment> all;
    Index begin, end, fences;
    Clock::time_point begin_time;
    std::map<int, long long> host;
    std::string issue;
    const std::set<int> samples{4097, 4111, 4127, 4143, 4159, 4160, 4191, 4223};
    void record_issue(const std::string &s) {
        if (issue.empty())
            issue = s;
    }
    static bool callback(ggml_tensor *t, bool ask, void *user) {
        auto &v = *static_cast<Observed *>(user);
        if (!v.survey && !v.mode)
            return !ask;
        if (ask) {
            int i = v.order++;
            if (v.survey) {
                auto w = t->src[0], a = t->src[1];
                v.nodes.push_back({t->name, ggml_op_desc(t), w ? w->name : "", a ? a->name : "", t->op,
                                   w ? w->type : GGML_TYPE_COUNT, t->ne[0], t->ne[1], w ? w->ne[0] : 0,
                                   w ? w->ne[1] : 0, t, w, a});
                return false;
            }
            if (i >= int(v.nodes.size()) || v.nodes[i].name != t->name || v.nodes[i].code != t->op) {
                v.record_issue("GGML scheduler topology changed at node " + std::to_string(i));
                return false;
            }
            if (auto it = v.begin.find(i); it != v.begin.end()) {
                if (v.active != -1)
                    v.record_issue("Overlapping collection scopes");
                v.active = it->second;
                v.begin_time = Clock::now();
                clock_scope(v.active);
            }
            return v.fences.count(i);
        }
        int i = v.order - 1;
        if (auto it = v.end.find(i); it != v.end.end()) {
            v.host[it->second] = nanos(v.begin_time, Clock::now());
            clock_scope(-1);
            if (v.active != it->second)
                v.record_issue("Unmatched completion");
            v.active = -1;
        }
        return true;
    }
    void catalog(const fs::path &out) {
        std::ofstream graph(out / "nodes.csv");
        graph << "ordinal,name,op,operand0,operand1,output_ne0,output_ne1,weight_ne0,weight_ne1,weight_type\n";
        for (int i = 0; i < int(nodes.size()); ++i) {
            auto &n = nodes[i];
            graph << i << ',' << n.name << ',' << n.op << ',' << n.w << ',' << n.a << ',' << n.n0 << ',' << n.n1
                  << ',' << n.wn0 << ',' << n.wn1 << ','
                  << (n.weight_type == GGML_TYPE_COUNT ? "" : ggml_type_name(n.weight_type)) << '\n';
        }
        graph.close();
        auto seg = [&](int l, int first, int last, std::string role) {
            require(first > 0 && last < int(nodes.size()), "Invalid grouping");
            std::string members;
            for (int j = first; j <= last; ++j)
                members += (j == first ? "" : ";") + nodes[j].name;
            all.push_back({(int)all.size(), l, first, last, role, members});
        };
        for (int layer = 0; layer < 32; layer++) {
            int up = -1, gate = -1, glu = -1;
            std::string prefix = "blk." + std::to_string(layer) + ".";
            for (int j = 0; j < int(nodes.size()); ++j) {
                auto &n = nodes[j];
                if (n.code != GGML_OP_MUL_MAT || n.weight_type != GGML_TYPE_Q4_K || n.wn0 != 4096 ||
                    n.wn1 != 14336 || n.n0 != 14336 || n.n1 != 1)
                    continue;
                if (n.w == prefix + "ffn_up.weight")
                    up = j;
                if (n.w == prefix + "ffn_gate.weight")
                    gate = j;
            }
            require(up >= 0 && gate >= 0,
                    "Could not identify independent Q4_K up and gate graph nodes in layer " +
                        std::to_string(layer));
            auto &u = nodes[up], &g = nodes[gate];
            for (int j = std::max(up, gate) + 1; j < int(nodes.size()); ++j) {
                auto &n = nodes[j];
                if (n.code == GGML_OP_GLU && ((n.src0 == u.tensor && n.src1 == g.tensor) ||
                                              (n.src0 == g.tensor && n.src1 == u.tensor))) {
                    glu = j;
                    break;
                }
            }
            require(glu >= 0 && ggml_get_glu_op(nodes[glu].tensor) == GGML_GLU_OP_SWIGLU,
                    "Missing consuming SwiGLU at layer " + std::to_string(layer));
            seg(layer, up, up, "up_mul_mat");
            seg(layer, gate, gate, "gate_mul_mat");
            seg(layer, glu, glu, "swiglu");
            seg(layer, std::min(up, gate), glu, "joint");
        }
        std::ofstream ss(out / "scopes.csv");
        ss << "scope,layer,role,start_ordinal,end_ordinal,nodes\n";
        for (auto &s : all)
            ss << s.id << ',' << s.layer << ',' << s.role << ',' << s.start << ',' << s.end << ',' << s.members
               << '\n';
    }
    void start(int token, int collection) {
        pos = token;
        mode = 0;
        survey = (phase == 1 && pos == 4096);
        order = 0;
        active = -1;
        host.clear();
        begin.clear();
        end.clear();
        fences.clear();
        if (phase == 0 || !samples.count(pos))
            return;
        mode = collection;
        for (auto &s : all)
            if ((s.role == "joint") == (mode == 1)) {
                begin.emplace(s.start, s.id);
                end.emplace(s.end, s.id);
                fences.emplace(s.start - 1, s.id);
                fences.emplace(s.end, s.id);
            }
    }
};

int main(int argc, char **argv) {
    try {
        require(argc == 5, "usage: role CHECKPOINT TOKENS.csv STEP10_LLAMA_OUTPUT_DIR OUTPUT_DIR");
        const fs::path model_path = argv[1], id_path = argv[2], reference = argv[3], out = argv[4];
        require(fs::is_directory(out) && !fs::exists(out / "tokens-wall.csv"), "expected new output directory");
        const char *fd = std::getenv("DYNAMISGPU_BENCHMARK_LOCK_FD");
        require(fd && std::atoi(fd) > 2 && fcntl(std::atoi(fd), F_GETFD) != -1, "missing inherited lock");
        ggml_backend_load_all_from_path("/opt/homebrew/opt/ggml/libexec");
        llama_backend_init();
        ggml_backend_dev_t metal = nullptr;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto d = ggml_backend_dev_get(i);
            std::string reg = ggml_backend_reg_name(ggml_backend_dev_backend_reg(d));
            if ((reg == "Metal" || reg == "MTL") &&
                std::string(ggml_backend_dev_description(d)).find("M4 Max") != std::string::npos)
                metal = d;
        }
        require(metal, "40-core M4 Max reference device unavailable");
        ggml_backend_dev_t devices[]{metal, nullptr};
        auto mp = llama_model_default_params();
        mp.devices = devices;
        mp.n_gpu_layers = -1;
        using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
        Model model(llama_model_load_from_file(model_path.c_str(), mp), llama_model_free);
        require(model && llama_model_n_layer(model.get()) == 32, "Expected 32-layer model");
        const auto *vocab = llama_model_get_vocab(model.get());
        require(llama_vocab_n_tokens(vocab) == width, "Wrong vocabulary");
        auto ids = read_ids(id_path, vocab);
        std::vector<float> stock(size_t(decode_steps) * width), values(width);
        std::ofstream wall(out / "tokens-wall.csv"), roles(out / "roles-host.csv"),
            gpu(out / "command-buffers.csv");
        std::ofstream parity(out / "parity.csv"), ledger(out / "consumed.csv");
        wall << "phase,position,input_token,mode,wall_ns\n";
        roles << "phase,position,scope,host_ns\n";
        gpu << "phase,position,scope,ordinal,gpu_start_s,gpu_end_s,status\n";
        parity << "phase,position,vs,bit_differences,max_abs,rms,top1_match\n";
        ledger << "phase,position,input_token\n";
        auto compare = [&](int ph, int pos, const char *tag, const float *expected) {
            int dif = 0, best = 0, ebest = 0;
            double maxabs = 0, ms = 0;
            for (int j = 0; j < width; ++j) {
                require(std::isfinite(expected[j]) && std::isfinite(values[j]), "nonfinite logit");
                dif += (std::memcmp(&expected[j], &values[j], sizeof(float)) != 0);
                double delta = double(values[j]) - expected[j];
                maxabs = std::max(maxabs, std::abs(delta));
                ms += delta * delta;
                if (values[j] > values[best])
                    best = j;
                if (expected[j] > expected[ebest])
                    ebest = j;
            }
            parity << ph << ',' << pos << ',' << tag << ',' << dif << ',' << std::setprecision(10) << maxabs
                   << ',' << std::sqrt(ms / width) << ',' << (best == ebest) << '\n';
        };
        Observed obs;
        for (int phase = 0; phase < 3; ++phase) {
            if (phase == 1)
                install_metal_clock();
            obs.phase = phase;
            obs.survey = false;
            obs.mode = 0;
            obs.active = -1;
            auto cp = llama_context_default_params();
            cp.n_ctx = prompt_size + decode_steps;
            cp.n_batch = cp.n_ubatch = chunk_size;
            cp.n_seq_max = 1;
            cp.type_k = cp.type_v = GGML_TYPE_F16;
            cp.offload_kqv = true;
            cp.n_threads = cp.n_threads_batch = 12;
            if (phase > 0) {
                cp.cb_eval = Observed::callback;
                cp.cb_eval_user_data = &obs;
            }
            using Ctx = std::unique_ptr<llama_context, decltype(&llama_free)>;
            Ctx ctx(llama_init_from_model(model.get(), cp), llama_free);
            require(ctx && llama_n_ctx_seq(ctx.get()) >= ids.size(), "insufficient context");
            auto batch = llama_batch_init(chunk_size, 0, 1);
            int sample = 0;
            for (int pos = 0; pos < int(ids.size());) {
                int count = pos < prompt_size ? chunk_size : 1;
                int mode = 0;
                if (phase && obs.samples.count(pos)) {
                    mode = 1 + ((phase - 1 + sample) % 2);
                    ++sample;
                }
                obs.start(pos, mode);
                auto start = Clock::now();
                batch.n_tokens = count;
                for (int j = 0; j < count; ++j) {
                    int p = pos + j;
                    batch.token[j] = ids[p];
                    batch.pos[j] = p;
                    batch.n_seq_id[j] = 1;
                    batch.seq_id[j][0] = 0;
                    batch.logits[j] = j == count - 1;
                }
                require(llama_decode(ctx.get(), batch) == 0, "decode failed at " + std::to_string(pos));
                llama_synchronize(ctx.get());
                float *val = llama_get_logits_ith(ctx.get(), count - 1);
                require(val, "Missing complete vocabulary output");
                std::memcpy(values.data(), val, width * sizeof(float));
                asm volatile("" ::"r"(values.data()) : "memory");
                require(std::isfinite(values[0]), "nonfinite first logit");
                auto spent = nanos(start, Clock::now());
                require(llama_memory_seq_pos_max(llama_get_memory(ctx.get()), 0) == pos + count - 1,
                        "position mismatch");
                for (int j = 0; j < count; ++j)
                    ledger << phase << ',' << batch.pos[j] << ',' << batch.token[j] << '\n';
                if (obs.survey) {
                    obs.catalog(out);
                    obs.survey = false;
                }
                if (pos >= prompt_size) {
                    wall << phase << ',' << pos << ',' << ids[pos] << ','
                         << (mode == 1    ? "joint"
                             : mode == 2  ? "split"
                             : phase == 0 ? "stock"
                                          : "observer-off")
                         << ',' << spent << '\n';
                    float *baseline = stock.data() + size_t(pos - prompt_size) * width;
                    if (phase == 0) {
                        std::memcpy(baseline, values.data(), width * sizeof(float));
                        if (selected.count(pos)) {
                            std::ifstream old(reference / ("logits-" + std::to_string(pos) + ".f32"),
                                              std::ios::binary);
                            std::vector<float> row(width);
                            old.read(reinterpret_cast<char *>(row.data()), width * sizeof(float));
                            require(old && old.peek() == EOF, "bad Step 10 archived logits");
                            compare(phase, pos, "step10", row.data());
                        }
                    } else
                        compare(phase, pos, "stock", baseline);
                }
                if (mode) {
                    require(obs.issue.empty(), obs.issue);
                    require(obs.order == int(obs.nodes.size()) && obs.active == -1 &&
                                obs.host.size() == (mode == 1 ? 32 : 96),
                            "missing observed graph nodes");
                    for (auto &x : obs.host)
                        roles << phase << ',' << pos << ',' << x.first << ',' << x.second << '\n';
                    flush_metal_clock(gpu, phase, pos);
                }
                pos += count;
            }
            llama_batch_free(batch);
            std::cout << "phase-complete " << phase << " 4224 consumed 128 advancing" << std::endl;
        }
        model.reset();
        llama_backend_free();
        std::cout << "step11-llama-complete" << std::endl;
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
