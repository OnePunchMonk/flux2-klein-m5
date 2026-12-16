#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <algorithm>
#include <vector>
#include <cstdlib>
#include <cstdio>
#include <cmath>
static int run(id<MTLDevice> d, int m, int n, int k, int reps) {
 auto desc=^(int rows,int cols){ return [MPSMatrixDescriptor matrixDescriptorWithRows:rows columns:cols rowBytes:(NSUInteger)cols*2 dataType:MPSDataTypeFloat16]; };
 id<MTLBuffer> a=[d newBufferWithLength:(NSUInteger)m*k*2 options:MTLResourceStorageModeShared];
 id<MTLBuffer> b=[d newBufferWithLength:(NSUInteger)k*n*2 options:MTLResourceStorageModeShared];
 id<MTLBuffer> c=[d newBufferWithLength:(NSUInteger)m*n*2 options:MTLResourceStorageModeShared];
 if(!a||!b||!c){fprintf(stderr,"Allocation failed\n");return 1;}
 // Exactly representable values; expected result is 1 for all outputs.
 __fp16 *ap=(__fp16*)a.contents, *bp=(__fp16*)b.contents;
 for(size_t i=0;i<(size_t)m*k;i++) ap[i]=1.0f;
 for(size_t i=0;i<(size_t)k*n;i++) bp[i]=1.0f/k;
 MPSMatrix *am=[[MPSMatrix alloc] initWithBuffer:a descriptor:desc(m,k)], *bm=[[MPSMatrix alloc] initWithBuffer:b descriptor:desc(k,n)], *cm=[[MPSMatrix alloc] initWithBuffer:c descriptor:desc(m,n)];
 MPSMatrixMultiplication *op=[[MPSMatrixMultiplication alloc] initWithDevice:d transposeLeft:NO transposeRight:NO resultRows:m resultColumns:n interiorColumns:k alpha:1 beta:0];
 id<MTLCommandQueue> q=[d newCommandQueue]; std::vector<double> times;
 for(int i=-2;i<reps;i++) { id<MTLCommandBuffer> cb=[q commandBuffer]; [op encodeToCommandBuffer:cb leftMatrix:am rightMatrix:bm resultMatrix:cm]; [cb commit]; [cb waitUntilCompleted]; if(cb.status!=MTLCommandBufferStatusCompleted){fprintf(stderr,"GPU error: %s\n",cb.error.localizedDescription.UTF8String);return 2;} if(i>=0) times.push_back((cb.GPUEndTime-cb.GPUStartTime)*1000); }
 float expected=(float)((__fp16)(1.0f/k))*k, maxerr=0; __fp16 *cp=(__fp16*)c.contents;
 for(size_t i=0;i<(size_t)m*n;i++) maxerr=std::max(maxerr,std::fabs((float)cp[i]-expected));
 std::sort(times.begin(),times.end()); double median=times[times.size()/2];
 printf("M=%d N=%d K=%d FP16 GPU median=%.3f ms min=%.3f ms max=%.3f ms TFLOPS=%.2f max_abs_err=%.6g reps=%d\n",m,n,k,median,times.front(),times.back(),2.0*m*n*k/(median*1e9),maxerr,reps);
 return maxerr>0.01?3:0;
}
int main(int argc,const char **argv){ @autoreleasepool { if(argc!=5){fprintf(stderr,"usage: %s M N K reps\n",argv[0]);return 1;} int m=atoi(argv[1]),n=atoi(argv[2]),k=atoi(argv[3]),r=atoi(argv[4]); if(m<=0||n<=0||k<=0||r<=0|| k>16384){fprintf(stderr,"invalid dimensions\n");return 1;} id<MTLDevice> d=MTLCreateSystemDefaultDevice(); if(!d){fprintf(stderr,"No Metal device accessible\n");return 2;} printf("device=%s\n",d.name.UTF8String); return run(d,m,n,k,r); }}
