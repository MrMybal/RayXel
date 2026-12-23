// Compiled only: the smallest host of CyNDOF.slang, with the two functions and the call that hosts had in 0.1.0.
[[vk::binding(0,0)]] Texture2D<float4> image;
[[vk::binding(1,0)]] RWTexture2D<float4> result;
float3 ndColor(int2 q){return image.Load(int3(q,0)).rgb;}
float ndCoc(int2 q){return image.Load(int3(q,0)).a;}
#include "CyNDOF.slang"
[shader("compute")]
[numthreads(8,8,1)]
void csHost(uint3 tid:SV_DispatchThreadID){
    int2 p=int2(tid.xy);
    NdOutput o=ndSpatial(p,int2(1919,1079),clamp(ndCoc(p),-7,7),7,0,0,nullptr,0,nullptr,0,0,0);
    result[p]=float4(o.color,o.alpha*o.confidence);
}
