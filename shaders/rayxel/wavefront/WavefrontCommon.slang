module WavefrontCommon;

import rayxel.common.RayXelScene;
import rayxel.material.OpenPbrBsdf;
import cynrc;
import cynpg_math;
import cynvc_common;
import cyncc;
import cybssrdf;

// Primary Surface G-Buffer Record (96 bytes per pixel, shared by ReSTIR DI/GI, CyNKP, Cy3DGNE, CyNFI)
public struct GpuPrimarySurface {
    public float4 posAndDepth;        // xyz = cam-rel pos, w = linear tHit (0 = sky/miss)
    public float4 normalAndMatId;     // xyz = shading normal, w = asfloat(matIdx)
    public float4 diffAlbedoAndRough; // rgb = diffuseAlbedo, w = roughness
    public float4 specAlbedoAndMeta;  // rgb = specularAlbedo, w = metallic
    public float4 emissionAndObjId;   // rgb = primary emission, w = asfloat(objectId)
    public float4 geomNormalAndFlags; // xyz = geom normal, w = asfloat(flags: bit0=frontFace, bits1..4=matClass, bits5..28=ReSTIR instance)
};

// SoA Wavefront Path State (212 bytes per active pixel path)
public struct WavefrontPathState {
    public float3 radiance;
    public uint rngState;
    public float3 throughput;
    public uint flags;       // bit0=alive, bit1=prevDelta, bit2=sawDiffuse, bit3=causticChain, bit4=converged
    public float3 rayOrigin;
    public float prevBsdfPdf;
    public float3 rayDir;
    public uint bounce;
    public float4 aovAlbedo; // rgb = primary base albedo, w = roughness
    public float4 aovNormal; // xyz = primary world normal, w = linear depth (m)
    public float4 aovExtra;  // rgb = diffuse fraction at primary, w = objectId (asfloat)
    public float2 aovMotion; // screen-space motion vector (prevUV - currUV)
    public uint pixelIndex;
    public uint trainSlot;   // 0xFFFFFFFFu = not a training path
    public float3 diffRadiance;
    public float primaryHitDist;
    public float3 specRadiance;
    public uint primaryFlags;
    public float3 primaryEmission;
    public float padPath0;
    public float3 directDiffuse;
    public float padPath1;
    public float3 directSpecular;
    public float padPath2;
    public float rayTMin; // start of the segment along the ray, past the sheets already crossed
};

// Scattering events before the current vertex. Zero as long as the camera ray goes straight.
public uint pathDepth(WavefrontPathState st) { return st.bounce - ((st.flags >> 16u) & 0xFFu); }

public static const uint kPathAlive = 1u << 0u;
public static const uint kPathPrevDelta = 1u << 1u;
public static const uint kPathSawDiffuse = 1u << 2u;
public static const uint kPathCausticChain = 1u << 3u;
public static const uint kPathConverged = 1u << 4u;
public static const uint kNdlTransmitted = 1u << 5u;
public static const uint kPathNccCovered = 1u << 6u; // the last diffuse vertex has queried CyNCC
// Sheets crossed without scattering (coverage, particles). They are path vertices for the AOVs but
// not bounces, and the light they let through keeps the MIS state of the last scattering vertex.
public static const uint kPathStraightShift = 16u;
public static const uint kNdlQuality = 1u << 13u;
public static const uint kNdlProbeHistory = 1u << 14u;
public static const uint kNdlBackface = 1u << 31u; // primaryFlags of probe paths only
public static const uint kInvalidTrainSlot = 0xFFFFFFFFu;

// Neural feature flags (WavefrontNeuralParams::flags)
public static const uint kNeuralNrc          = 1u << 0u;
public static const uint kNeuralNrcTrain     = 1u << 1u;
public static const uint kNeuralNpg          = 1u << 2u;
public static const uint kNeuralNpgTrain     = 1u << 3u;
public static const uint kNeuralNvc          = 1u << 4u;
public static const uint kNeuralNvcTrain     = 1u << 5u;
public static const uint kNeuralNcc          = 1u << 6u;
public static const uint kNeuralNccTrain     = 1u << 7u;
public static const uint kNeuralBssrdf       = 1u << 8u;
public static const uint kNeuralBssrdfBurley = 1u << 9u;

// 256-byte BDA descriptor for CyBSSRDF inline evaluation (matches NeuralHub.cpp GpuBssrdfDeviceData)
public struct RayXelBssrdfDeviceData {
    public CynnlInlineEvalDesc desc;
    public CynnlInlineAddresses net;
    public float piMin;
    public float sigmaMin;
    public float deltaMax;
    public float energyCap;
    public uint flags;
    public uint pad[5];
};

// Compact Hit Payload (32 bytes)
public struct WavefrontHit {
    public uint pathIndex;
    public uint instanceIndex;
    public uint primitiveIndex;
    public uint frontFace;
    public float2 bary;
    public float tHit;
    public uint pad0;
};

// Compact Shadow Ray Payload (96 bytes)
public struct WavefrontShadowRay {
    public float3 origin;
    public float tMax;
    public float3 dir;
    public uint pathIndex;
    public float3 radiance;        // throughput * localDirect (added to path.radiance)
    public uint trainSlot;         // kInvalidTrainSlot if not a training path
    public float3 localDirect;     // un-multiplied direct radiance at vertex (for CyNRC/CyNPG training)
    public uint meta;              // bits 0..7 = bounce, bits 8..15 = lightClusterId, bit 16 = recordNvc, 17 = NDL transmitted, 18 = no shadow, 19 = sky, 20 = the same path has a second ray
    public float3 worldPos;        // world-space shading position (for CyNVC training)
    public float pad0;
    public float3 diffuseRadiance; // diffuse share of radiance (for AOV split & CyNKP demodulation)
    public float pad1;
};

// Training path vertex history (128 bytes per vertex)
public struct WavefrontTrainVertex {
    public float3 posWorld;
    public float roughness;
    public float3 wo;
    public uint flags;          // bit0=valid, bit1=delta, bit2=hasContinuation
    public float3 normal;
    public float wiPdf;
    public float3 diffuseAlbedo;
    public float emissionR;     // of the surface itself, not in directRadiance
    public float3 specularAlbedo;
    public float emissionG;
    public float3 directRadiance;
    public float emissionB;
    public float3 bounceThroughput;
    public float pad3;
    public float3 wi;
    public float pad4;
};

public static const uint kTrainVertValid = 1u << 0u;
public static const uint kTrainVertDelta = 1u << 1u;
public static const uint kTrainVertHasNext = 1u << 2u;
public static const uint kMaxTrainPathVerts = 8u;

// Per-training-path history (32 + 8 * 128 = 1056 bytes)
public struct WavefrontTrainHistory {
    public uint pathIndex;
    public uint vertexCount;
    public uint pad0;
    public uint pad1;
    public float3 tailEnvRadiance;
    public uint pad2;
    public WavefrontTrainVertex vertices[kMaxTrainPathVerts];
};

// Neural hub GPU parameter block (192 bytes, scalar layout)
public struct WavefrontNeuralParams {
    public uint64_t cynrcData;        // NrcDeviceData*
    public float4* nrcAccumBuf;       // float4[width*height]
    public CynpgQuery* npgQueries;    // CynpgQuery[width*height]
    public CynpgLobe* npgLobes;       // CynpgLobe[width*height * npgLobeCount]
    public CynpgTrainingSample* npgTrainSamples;
    public uint* npgTrainCount;
    public CynvcQuery* nvcQueries;    // CynvcQuery[width*height]
    public float* nvcVisOut;          // float[width*height * nvcClusterCount]
    public CynvcTrainSample* nvcTrainSamples;
    public uint* nvcTrainCount;
    public WavefrontTrainHistory* trainHistory;
    public uint* trainHistoryCount;
    public uint64_t cynccData;        // NccDeviceData*
    public float4* nccAccumBuf;       // float4[width*height]
    public uint64_t bssrdfData;       // RayXelBssrdfDeviceData*

    public float3 cameraWorld;        // world camera position (metres)
    public uint flags;                // kNeural* bitmask
    public uint nrcCacheBounce;
    public uint trainStride;
    public float npgGuideFraction;
    public float npgMinRoughness;
    public uint npgLobeCount;
    public uint nvcClusterCount;
    public uint maxNpgTrainSamples;
    public uint maxNvcTrainSamples;
    public uint maxTrainPaths;
    public float nvcMinVisibility;
    public uint frameSeed;
    public uint nccPhotonCount;
    public uint nccCasterCount;
    public uint queryBatchSize;
    public float4 nccCasters[16];
};

// Indirect Dispatch Command (matches VkDispatchIndirectCommand: 12 bytes + 4 pad = 16 bytes)
public struct IndirectDispatchCmd {
    public uint x;
    public uint y;
    public uint z;
    public uint pad;
};

// Wavefront counters and dispatch arguments. Each indirect count has a 256-byte aligned slot.
// surfaceHitCount sits at offset 0 so any Vulkan minStorageBufferOffsetAlignment is satisfied.
public struct WavefrontCounters {
    public uint surfaceHitCount;
    public uint activeRayCount;
    public uint nextRayCount;
    public uint missCount;
    public uint shadowRayCount;
    public uint shadowDispatchCount; // rays of the shadow pass in flight
    public uint pad1;
    public uint pad2;
    public IndirectDispatchCmd intersectCmd;
    public IndirectDispatchCmd missCmd;
    public IndirectDispatchCmd surfaceCmd;
    public IndirectDispatchCmd shadowCmd;
    public uint reserved[40];
};

// Uniform parameter block passed by BDA pointer in push constants (336 bytes)
public struct RxLensSample {
    public float3 rgb; public float z;
    public float2 subpixel, lens;
    public uint index; public float weight;
};
public struct WavefrontParams {
    public GpuCamera* camera;
    public GpuMesh* meshes;
    public GpuInstance* instances;
    public GpuMaterial* materials;
    public GpuLight* lights;
    public GpuEnvironment* environment;

    public WavefrontPathState* pathStates;
    public uint* activeQueue;
    public uint* nextQueue;
    public uint* missQueue;
    public WavefrontHit* hitQueue;
    public WavefrontShadowRay* shadowQueue;
    public WavefrontCounters* counters;
    public WavefrontNeuralParams* neural; // nullptr when neural disabled
    public GpuPrimarySurface* primarySurfaces;

    public uint width;
    public uint height;
    public uint lightCount;
    public uint tlasIndex;
    public uint maxBounces;
    public uint sampleIndex;
    public uint frameIndex;
    public uint bounceIndex;
    public float fireflyClamp; // 0 = strictly unbiased (disabled)
    public uint accumHdrIndex;
    public uint aovAlbedoIndex;
    public uint aovNormalIndex;
    public uint aovEmissionIndex;
    public uint aovMotionIndex;
    public uint varianceIndex;
    public uint flags;
    public uint aovDiffuseIndex;
    public uint aovSpecularIndex;
    public float adaptiveThreshold;   // 0 = disabled (strictly uniform)
    public uint adaptiveMinSamples;
    public uint hasMotion;
    public uint production[7];
    public float2 jitter;
    public float indirectClamp;
    public uint stableFrames;
    public uint64_t ptReplay; // RestirParams*, sampleIndex is the proposal batch when nonzero.
    public uint64_t ndlGbuffer, ndlSamples, ndlHdr, ndlLobes;
    public float3 ndlCameraWorld;
    public uint ndlCount;
    public uint64_t ndlDirect, ndlGuide, ndlProbes;
    public uint ndlDim, ndlRays;
    public uint64_t ndlPrevious, ndlCurrent;
    public uint ndlResolvedIndex, ndlScreen;
    public uint lensFrame, areaLightCount; // lights a ray can hit are all below this index
    public RxLensSample* lensSamples;
    public uint lensSpp, lensSlot;
    public uint64_t neuralMaterials; // RxNeuralMaterial*, read by WavefrontShadeNeural only
    public WavefrontShadowRay* skyShadowQueue; // second rays, same slots as shadowQueue (bit 20 of its meta)
};

// Host-side test volume for RayXel's two built-in scenes, in metres.
// The probe index and sample direction never depend on the camera.
public float3 ndlProbeOrigin(uint i, uint dim) {
    uint3 xyz = uint3(i % dim, (i / dim) % dim, i / (dim * dim));
    return float3(-1,0,-1) + (float3(xyz) + .5f) * (2.f / float(dim));
}
public float3 ndlProbeDirection(uint i, uint rays, uint frame) {
    uint probe = i / rays;
    float r = float(i % rays);
    float turn = frac(float(probe) * .41421356f + float(frame & 4095u) * .75487767f);
    float shift = frac(float(probe) * .7320508f + float(frame & 4095u) * .5698403f);
    float y = 1.f - 2.f * (r + shift) / float(rays);
    float phi = 6.283185307f * frac(r * .61803399f + turn);
    float radius = sqrt(max(0.f, 1.f - y*y));
    return float3(radius*cos(phi), y, radius*sin(phi));
}

// Flags 8..12 store paths per learning point minus one. ndlCount is the
// total number of paths, including independent samples of the same point.
public uint ndlSpp(WavefrontParams* p) { return 1u + ((p.flags >> 8u) & 31u); }

// One rotating pixel in each stratum. Only these compact paths enter
// the queues. CyNDL still receives a full-resolution primary G-buffer.
public uint ndlPixel(WavefrontParams* p, uint i) {
    // The selection list occupies the lobe buffer until the lighting pass.
    if ((p.flags & kNdlQuality) != 0u) return ((uint*)p.ndlLobes)[i];
    uint size = p.width * p.height;
    uint points = p.ndlCount / ndlSpp(p);
    uint stride = size / points;
    uint extra = size % points;
    uint span = stride + uint(i < extra);
    uint key = i * 0x9E3779B9u + p.frameIndex * 0x85EBCA77u;
    key = (key ^ (key >> 16u)) * 0x7feb352du;
    key = (key ^ (key >> 15u)) * 0x846ca68bu;
    return i * stride + min(i, extra) + (key ^ (key >> 16u)) % span;
}

public struct WavefrontPushConstants {
    public WavefrontParams* params;
};

public float rayOffset(float3 p) {
    return max(1e-4, 1e-5 * max(abs(p.x), max(abs(p.y), abs(p.z))));
}

public float3 offsetRayOrigin(float3 p, float3 geomN, float signDir) {
    return p + geomN * (signDir * rayOffset(p));
}

// Length of a visibility ray from offsetRayOrigin(p) to a point at this distance. The offset can bring the
// origin closer to that point: without the margin, every target within 10 cm would occlude itself.
public float segmentLength(float3 p, float dist) {
    return max(dist * (1.0 - 1e-3) - 3.0 * rayOffset(p), 1e-4);
}

// Full-resolution queues can exceed Vulkan's 65535 workgroups per axis.
static const uint kQueueGroupsPerRow = 65535u;
public IndirectDispatchCmd wavefrontDispatch(uint count) {
    uint groups = (count + 63u) >> 6u;
    IndirectDispatchCmd cmd;
    cmd.x = min(groups, kQueueGroupsPerRow);
    cmd.y = max(1u, (groups + kQueueGroupsPerRow - 1u) / kQueueGroupsPerRow);
    cmd.z = 1u;
    cmd.pad = 0u;
    return cmd;
}

public uint wavefrontQueueIndex(uint3 tid) {
    return tid.x + tid.y * (64u * kQueueGroupsPerRow);
}
