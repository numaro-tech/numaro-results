#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstring>
#include <initializer_list>

struct Level { unsigned side, nodes; };

struct Context {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> expand, leaves, contract;
    id<MTLBuffer> coeff[3], schemes[3], permutation[2], restore[3];
    id<MTLBuffer> a[3], b[3], products[3], result;
    unsigned cases;
};

static id<MTLBuffer> shared(Context *c, const void *data, unsigned count) {
    return [c->device newBufferWithBytes:data length:count * 4 options:MTLResourceStorageModeShared];
}

extern "C" Context *horizon_create(const char *shader, unsigned cases, unsigned numSchemes,
                                  const float *u, const float *v, const float *w,
                                  const unsigned **schemes, const unsigned **permutation,
                                  const unsigned **restore) {
    @autoreleasepool {
        auto *c = new Context{};
        c->device = MTLCreateSystemDefaultDevice();
        if (!c->device) return nullptr;
        c->queue = [c->device newCommandQueue];
        c->cases = cases;
        NSError *error = nil;
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.fastMathEnabled = NO;
        id<MTLLibrary> lib = [c->device newLibraryWithSource:@(shader) options:options error:&error];
        if (!lib) {
            fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
            delete c;
            return nullptr;
        }
        const auto pipeline = [&](NSString *name) {
            id<MTLComputePipelineState> p = [c->device newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:&error];
            if (!p) fprintf(stderr, "%s\n", error.localizedDescription.UTF8String);
            return p;
        };
        c->expand = pipeline(@"expand"); c->leaves = pipeline(@"leaves"); c->contract = pipeline(@"contract");
        if (!c->expand || !c->leaves || !c->contract) { delete c; return nullptr; }
        c->coeff[0] = shared(c, u, numSchemes * 23 * 9);
        c->coeff[1] = shared(c, v, numSchemes * 23 * 9);
        c->coeff[2] = shared(c, w, numSchemes * 23 * 9);
        const unsigned lengths[] = {1, 23, 529}, sides[] = {27, 9, 3};
        for (unsigned i=0; i<3; i++) {
            const unsigned n = sides[i], count = lengths[i];
            c->schemes[i] = shared(c, schemes[i], count);
            c->restore[i] = shared(c, restore[i], count * 2 * n);
            if (i != 2) c->permutation[i] = shared(c, permutation[i], count * 23 * 2 * (n / 3));
            const unsigned bytes = cases * count * n*n * 4;
            const auto storage = i == 0 ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate;
            c->a[i] = [c->device newBufferWithLength:bytes options:storage];
            c->b[i] = [c->device newBufferWithLength:bytes options:storage];
            const unsigned productBytes = cases * count * 23 * (n/3)*(n/3) * 4;
            c->products[i] = [c->device newBufferWithLength:productBytes options:MTLResourceStorageModePrivate];
        }
        c->result = [c->device newBufferWithLength:cases*729*4 options:MTLResourceStorageModeShared];
        return c;
    }
}

static void dispatch(id<MTLComputeCommandEncoder> enc, id<MTLComputePipelineState> p,
                     unsigned count, Level level, std::initializer_list<id<MTLBuffer>> buffers) {
    [enc setComputePipelineState:p];
    unsigned i = 0;
    for (auto b: buffers) [enc setBuffer:b offset:0 atIndex:i++];
    [enc setBytes:&level length:sizeof(level) atIndex:i];
    [enc dispatchThreads:MTLSizeMake(count,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
}

extern "C" bool horizon_run(Context *c, const float *a, const float *b, float *out) {
    @autoreleasepool {
        unsigned count = c->cases, bytes = count * 729 * 4;
        memcpy(c->a[0].contents, a, bytes); memcpy(c->b[0].contents, b, bytes);
        id<MTLCommandBuffer> command = [c->queue commandBuffer];
        const auto expand = [&](unsigned i, Level level) {
            auto enc = [command computeCommandEncoder];
            unsigned k = level.side / 3;
            dispatch(enc, c->expand, count * level.nodes * 23 * k*k, level,
                     {c->a[i],c->b[i],c->a[i+1],c->b[i+1],c->coeff[0],c->coeff[1],c->permutation[i],c->schemes[i]});
            [enc endEncoding];
        };
        expand(0, {27, 1}); expand(1, {9, 23});
        auto enc = [command computeCommandEncoder];
        dispatch(enc, c->leaves, count * 12167, {3,529},
                 {c->a[2],c->b[2],c->products[2],c->coeff[0],c->coeff[1],c->schemes[2]});
        [enc endEncoding];
        const auto contract = [&](unsigned i, Level level, id<MTLBuffer> dest) {
            auto stage = [command computeCommandEncoder];
            dispatch(stage, c->contract, count * level.nodes * level.side * level.side, level,
                     {c->products[i],dest,c->coeff[2],c->schemes[i],c->restore[i]});
            [stage endEncoding];
        };
        contract(2, {3,529}, c->products[1]);
        contract(1, {9,23}, c->products[0]);
        contract(0, {27,1}, c->result);
        [command commit];
        [command waitUntilCompleted];
        if (command.status != MTLCommandBufferStatusCompleted) return false;
        memcpy(out, c->result.contents, bytes);
        return true;
    }
}

extern "C" void horizon_destroy(Context *c) { delete c; }
