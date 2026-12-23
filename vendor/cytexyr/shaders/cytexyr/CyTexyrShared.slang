// CyTexyr Slang shared entry point (Sparse Virtual Texturing helpers for Cyveyl).
// Compile with:  -I <CyTexyr_SHARED_HEADERS_DIR>   (i.e. <prefix>/include/cytexyr/shared)
//
// The structs and 32-bit packing helpers come from the C++20 headers themselves
// (GpuCommon.h / GpuSvtDesc.h), so CPU and GPU layouts can never drift apart.

#include "GpuCommon.h"
#include "GpuSvtDesc.h"

namespace cytexyr {
namespace gpu {

/// Result of a virtual -> physical address translation.
struct SvtTranslation {
    float2 physicalUv; ///< UV inside the physical tile cache (valid when mapped != 0).
    uint mappedMip;    ///< Mip level actually held by the slot.
    uint mapped;       ///< 0 -> sample the resident mip-tail texture instead.
};

/// Isotropic mip selection from UV gradients (matches CyTexyr::SvtPageTable::computeMipLevel).
float svtComputeMipFromGradients(float2 dUVdx, float2 dUVdy, GpuSvtTextureDesc desc) {
    float2 size = float2(float(desc.virtualWidth), float(desc.virtualHeight));
    float2 dx = dUVdx * size;
    float2 dy = dUVdy * size;
    float rho2 = max(dot(dx, dx), dot(dy, dy));
    return max(0.0f, 0.5f * log2(max(rho2, 1e-12f)));
}

/// Translates a virtual UV at integer mip `mip` through the page table.
/// `mipInfos` / `pageTable` are the buffers produced by CyTexyr::SvtPageTable.
SvtTranslation svtTranslate(float2 uv, uint mip, GpuSvtTextureDesc desc,
                            StructuredBuffer<GpuSvtMipInfo> mipInfos,
                            StructuredBuffer<uint> pageTable) {
    SvtTranslation r;
    r.physicalUv = float2(0.0f, 0.0f);
    r.mappedMip = mip;
    r.mapped = 0u;
    if (mip >= desc.tiledMipCount) {
        return r; // Mip tail: always resident in the tail texture.
    }
    GpuSvtMipInfo mi = mipInfos[mip];
    float2 mipSize = float2(float(max(desc.virtualWidth >> mip, 1u)),
                            float(max(desc.virtualHeight >> mip, 1u)));
    float2 texel = saturate(uv) * mipSize;
    uint2 tile = min(uint2(texel / float(desc.tileSize)), uint2(mi.tilesX - 1u, mi.tilesY - 1u));
    uint entry = pageTable[mi.entryOffset + tile.y * mi.tilesX + tile.x];
    if (svtPageEntryResident(entry) == 0u) {
        return r;
    }
    uint heldMip = svtPageEntryMip(entry);
    // Re-derive the in-tile position at the (possibly coarser) mip held by the slot.
    float2 heldSize = float2(float(max(desc.virtualWidth >> heldMip, 1u)),
                             float(max(desc.virtualHeight >> heldMip, 1u)));
    // Measured from the ancestor of `tile`, the one the entry names. In a mip of odd size the UV can
    // fall up to one texel before it: that texel is in the border of the slot.
    GpuSvtMipInfo heldInfo = mipInfos[heldMip];
    uint2 heldTile = min(tile >> (heldMip - mip), uint2(heldInfo.tilesX - 1u, heldInfo.tilesY - 1u));
    float2 inTile = saturate(uv) * heldSize - float2(heldTile) * float(desc.tileSize);
    float2 slot = float2(float(svtPageEntrySlotX(entry)), float(svtPageEntrySlotY(entry)));
    float2 physTexel = slot * float(desc.tilePayloadSize) + float(desc.borderSize) + inTile;
    r.physicalUv = physTexel * float2(desc.invPhysicalWidth, desc.invPhysicalHeight);
    r.mappedMip = heldMip;
    r.mapped = 1u;
    return r;
}

/// Feedback word for the tile needed at `uv` / `mip` (write into an R32_UINT target).
uint svtMakeFeedbackWord(float2 uv, uint mip, uint textureSlot, GpuSvtTextureDesc desc,
                         StructuredBuffer<GpuSvtMipInfo> mipInfos) {
    uint m = min(mip, max(desc.tiledMipCount, 1u) - 1u);
    GpuSvtMipInfo mi = mipInfos[m];
    float2 mipSize = float2(float(max(desc.virtualWidth >> m, 1u)),
                            float(max(desc.virtualHeight >> m, 1u)));
    uint2 tile = min(uint2(saturate(uv) * mipSize / float(desc.tileSize)),
                     uint2(mi.tilesX - 1u, mi.tilesY - 1u));
    return svtPackFeedback(tile.x, tile.y, m, textureSlot);
}

} // namespace gpu
} // namespace cytexyr
