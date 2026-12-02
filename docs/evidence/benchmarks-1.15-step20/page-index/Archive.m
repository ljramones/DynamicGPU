#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>

// Compile the same specialized Metal function and archive it with identical program options.
int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc != 3) return 1;
        NSError *error = nil;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (![device.name isEqualToString:@"Apple M4 Max"]) return 2;
        NSString *path = [NSString stringWithUTF8String:argv[1]];
        NSString *msl = [NSString stringWithContentsOfFile:path encoding:NSUTF8StringEncoding error:&error];
        if (!msl) { fprintf(stderr,"%s\n",error.localizedDescription.UTF8String); return 3; }
        MTLCompileOptions *options = [MTLCompileOptions new];
        options.mathMode = MTLMathModeSafe;
        options.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        NSString *text = [@"#pragma METAL fp contract(off)\n#line 1\n" stringByAppendingString:msl];
        id<MTLLibrary> library = [device newLibraryWithSource:text options:options error:&error];
        if (!library) { fprintf(stderr,"%s\n",error.localizedDescription.UTF8String); return 4; }
        MTLFunctionConstantValues *constants = [MTLFunctionConstantValues new];
        uint32_t tier = 4, lengths = 0;
        [constants setConstantValue:&tier type:MTLDataTypeUInt atIndex:0];
        [constants setConstantValue:&lengths type:MTLDataTypeUInt atIndex:1];
        NSString *entry = @"attn_decode_wave_128_full256";
        id<MTLFunction> f = [library newFunctionWithName:entry constantValues:constants error:&error];
        if (!f) { fprintf(stderr,"%s\n",error.localizedDescription.UTF8String); return 5; }
        MTLComputePipelineDescriptor *p = [MTLComputePipelineDescriptor new];
        p.computeFunction = f;
        MTLBinaryArchiveDescriptor *desc = [MTLBinaryArchiveDescriptor new];
        id<MTLBinaryArchive> archive = [device newBinaryArchiveWithDescriptor:desc error:&error];
        if (!archive || ![archive addComputePipelineFunctionsWithDescriptor:p error:&error]) {
            fprintf(stderr,"%s\n",error.localizedDescription.UTF8String); return 6;
        }
        NSString *out = [NSString stringWithUTF8String:argv[2]];
        if (![archive serializeToURL:[NSURL fileURLWithPath:out] error:&error]) {
            fprintf(stderr,"%s\n",error.localizedDescription.UTF8String); return 7;
        }
        printf("%s %s ROW_TIER=4 USE_LENGTHS=0 math=safe functions=precise contraction=off\n",device.name.UTF8String,entry.UTF8String);
    }
    return 0;
}
