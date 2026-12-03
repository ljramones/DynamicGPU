#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include <atomic>
#include <mutex>
#include <vector>
#include <unordered_set>
#include <fstream>
#include <iomanip>
#include <string>
#include <stdexcept>
#include <algorithm>

// The measurement process owns these callbacks. Its installed libggml and Metal driver are unmodified.
namespace {
std::atomic<int> scope{-1};
std::mutex store_lock;
struct Saved {
    int scope;
    void *retained;
};
std::vector<Saved> saved;
} // namespace
void clock_scope(int index) { scope.store(index, std::memory_order_release); }
void install_metal_clock() {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev)
            throw std::runtime_error("No Metal device");
        id<MTLCommandQueue> q = [dev newCommandQueue];
        std::unordered_set<Class> classes;
        std::unordered_set<IMP> wrappers;
        for (id<MTLCommandBuffer> b in @[ [q commandBuffer], [q commandBufferWithUnretainedReferences] ]) {
            Class cls = object_getClass(b);
            if (!classes.insert(cls).second)
                continue;
            SEL sel = @selector(commit);
            Method method = class_getInstanceMethod(cls, sel);
            if (!method)
                throw std::runtime_error("Missing Metal command-buffer commit");
            IMP original = method_getImplementation(method);
            if (wrappers.count(original))
                continue;
            IMP intercept = imp_implementationWithBlock(^(id<MTLCommandBuffer> command) {
              int index = scope.load(std::memory_order_acquire);
              if (index >= 0) {
                  std::lock_guard<std::mutex> lk(store_lock);
                  saved.push_back({index, (__bridge_retained void *)command});
              }
              ((void (*)(id, SEL))original)(command, sel);
            });
            wrappers.insert(intercept);
            class_replaceMethod(cls, sel, intercept, method_getTypeEncoding(method));
        }
    }
}
void flush_metal_clock(std::ostream &out, int phase, int pos) {
    @autoreleasepool {
        std::vector<Saved> done;
        {
            std::lock_guard<std::mutex> lk(store_lock);
            done.swap(saved);
        }
        int ordinal = 0;
        for (auto &entry : done) {
            id<MTLCommandBuffer> b = (__bridge_transfer id<MTLCommandBuffer>)entry.retained;
            auto s = b.GPUStartTime, e = b.GPUEndTime;
            out << phase << ',' << pos << ',' << entry.scope << ',' << ordinal++ << ',' << std::fixed
                << std::setprecision(9) << s << ',' << e << ',' << (long)b.status << '\n';
        }
    }
}
