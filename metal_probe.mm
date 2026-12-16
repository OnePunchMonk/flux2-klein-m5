#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
int main() { @autoreleasepool {
 id<MTLDevice> d = MTLCreateSystemDefaultDevice();
 if (!d) { fprintf(stderr, "No Metal device accessible in this process.\n"); return 2; }
 printf("Metal device: %s\nrecommendedMaxWorkingSetSize: %.2f GiB\n", d.name.UTF8String, (double)d.recommendedMaxWorkingSetSize/(1024*1024*1024));
 NSError *e=nil; id<MTLLibrary> l=[d newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal; kernel void ping(device uint *x [[buffer(0)]]) { x[0] = 42; }" options:nil error:&e];
 if(!l){fprintf(stderr,"Runtime Metal compilation failed: %s\n",e.localizedDescription.UTF8String);return 3;}
 id<MTLComputePipelineState> p=[d newComputePipelineStateWithFunction:[l newFunctionWithName:@"ping"] error:&e];
 if(!p){fprintf(stderr,"Pipeline error: %s\n",e.localizedDescription.UTF8String);return 4;}
 id<MTLBuffer> b=[d newBufferWithLength:sizeof(uint32_t) options:MTLResourceStorageModeShared];
 id<MTLCommandQueue> q=[d newCommandQueue]; id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> enc=[cb computeCommandEncoder];
 [enc setComputePipelineState:p]; [enc setBuffer:b offset:0 atIndex:0]; [enc dispatchThreads:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(1,1,1)]; [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
 if(cb.status != MTLCommandBufferStatusCompleted){fprintf(stderr,"GPU execution failed: %s\n",cb.error.localizedDescription.UTF8String);return 5;}
 printf("GPU result: %u\n",*(uint32_t*)b.contents); return *(uint32_t*)b.contents==42?0:6;
} }
