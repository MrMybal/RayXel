#ifndef CYTEXYR_SHARED_GPU_SVT_DESC_H
#define CYTEXYR_SHARED_GPU_SVT_DESC_H

#include "GpuCommon.h"

// Sparse Virtual Texturing descriptors shared by CyTexyr (CPU) and Cyveyl shaders (Slang).
// Every struct is 16-byte aligned with sizes that are multiples of 16 bytes.

CYTEXYR_SHARED_NAMESPACE_BEGIN

// --- Page table entry: one 32-bit word per virtual tile (StructuredBuffer<uint> / R32_UINT) ---
//   bits  0..11  physical tile slot X in the physical cache (0..4095)
//   bits 12..23  physical tile slot Y in the physical cache (0..4095)
//   bits 24..28  mip level whose data the slot holds (may be coarser than the requested level)
//   bit  31      1 = mapped (slot valid), 0 = not mapped: sample the resident mip-tail texture
#define CYTEXYR_SVT_PAGE_RESIDENT_BIT 0x80000000u
#define CYTEXYR_SVT_MAX_MIPS 16u
#define CYTEXYR_SVT_INVALID_TEXTURE 0xFFFFFFFFu

CYTEXYR_FN CYTEXYR_U32 svtPackPageEntry(CYTEXYR_U32 slotX, CYTEXYR_U32 slotY, CYTEXYR_U32 mip,
                                        CYTEXYR_U32 resident) {
    return (slotX & 0xFFFu) | ((slotY & 0xFFFu) << 12u) | ((mip & 0x1Fu) << 24u) |
           (resident != 0u ? CYTEXYR_SVT_PAGE_RESIDENT_BIT : 0u);
}
CYTEXYR_FN CYTEXYR_U32 svtPageEntrySlotX(CYTEXYR_U32 entry) {
    return entry & 0xFFFu;
}
CYTEXYR_FN CYTEXYR_U32 svtPageEntrySlotY(CYTEXYR_U32 entry) {
    return (entry >> 12u) & 0xFFFu;
}
CYTEXYR_FN CYTEXYR_U32 svtPageEntryMip(CYTEXYR_U32 entry) {
    return (entry >> 24u) & 0x1Fu;
}
CYTEXYR_FN CYTEXYR_U32 svtPageEntryResident(CYTEXYR_U32 entry) {
    return (entry & CYTEXYR_SVT_PAGE_RESIDENT_BIT) != 0u ? 1u : 0u;
}

// --- Compact 32-bit feedback word (optional R32_UINT feedback target) ---
//   bits  0..11 tile X, bits 12..23 tile Y, bits 24..27 mip, bits 28..31 texture slot (0..15).
//   0xFFFFFFFF = empty (cleared) feedback texel.
#define CYTEXYR_SVT_FEEDBACK_EMPTY 0xFFFFFFFFu

CYTEXYR_FN CYTEXYR_U32 svtPackFeedback(CYTEXYR_U32 tileX, CYTEXYR_U32 tileY, CYTEXYR_U32 mip,
                                       CYTEXYR_U32 textureSlot) {
    return (tileX & 0xFFFu) | ((tileY & 0xFFFu) << 12u) | ((mip & 0xFu) << 24u) |
           ((textureSlot & 0xFu) << 28u);
}
CYTEXYR_FN CYTEXYR_U32 svtFeedbackTileX(CYTEXYR_U32 word) {
    return word & 0xFFFu;
}
CYTEXYR_FN CYTEXYR_U32 svtFeedbackTileY(CYTEXYR_U32 word) {
    return (word >> 12u) & 0xFFFu;
}
CYTEXYR_FN CYTEXYR_U32 svtFeedbackMip(CYTEXYR_U32 word) {
    return (word >> 24u) & 0xFu;
}
CYTEXYR_FN CYTEXYR_U32 svtFeedbackTextureSlot(CYTEXYR_U32 word) {
    return (word >> 28u) & 0xFu;
}

/// Number of tiles covering `texels` (ceil division).
CYTEXYR_FN CYTEXYR_U32 svtTileCount(CYTEXYR_U32 texels, CYTEXYR_U32 tileSize) {
    return (texels + tileSize - 1u) / tileSize;
}

/// Wide feedback record written by shaders into an append buffer (16 bytes).
struct CYTEXYR_ALIGN16 GpuSvtFeedbackEntry {
    CYTEXYR_U32 tileX;
    CYTEXYR_U32 tileY;
    CYTEXYR_U32 mipLevel;
    CYTEXYR_U32 textureId;
};

/// Virtual tile address (16 bytes).
struct CYTEXYR_ALIGN16 GpuSvtTileCoord {
    CYTEXYR_U32 tileX;
    CYTEXYR_U32 tileY;
    CYTEXYR_U32 mipLevel;
    CYTEXYR_U32 layer;
};

/// Per-mip page table layout inside the flat page-table buffer (16 bytes).
struct CYTEXYR_ALIGN16 GpuSvtMipInfo {
    CYTEXYR_U32 tilesX;
    CYTEXYR_U32 tilesY;
    CYTEXYR_U32 entryOffset; ///< Index of entry (0, 0) of this mip in the page-table buffer.
    CYTEXYR_U32 mipWidth;    ///< Texel width of the virtual mip (tile coordinates derive from it).
};

/// Virtual texture + physical cache description (64 bytes).
struct CYTEXYR_ALIGN16 GpuSvtTextureDesc {
    CYTEXYR_U32 virtualWidth;
    CYTEXYR_U32 virtualHeight;
    CYTEXYR_U32 mipCount;        ///< Total mips of the virtual texture (tiled + tail).
    CYTEXYR_U32 tiledMipCount;   ///< Mips [0, tiledMipCount) are paged; the rest is the mip tail.

    CYTEXYR_U32 tileSize;        ///< Useful texels per tile side (128 or 256).
    CYTEXYR_U32 borderSize;      ///< Border texels on each side (4 or 8).
    CYTEXYR_U32 tilePayloadSize; ///< tileSize + 2 * borderSize.
    CYTEXYR_U32 pageEntryCount;  ///< Total entries in the page-table buffer.

    CYTEXYR_U32 physicalTilesX;  ///< Physical cache slots horizontally.
    CYTEXYR_U32 physicalTilesY;  ///< Physical cache slots vertically.
    CYTEXYR_U32 physicalWidth;   ///< physicalTilesX * tilePayloadSize texels.
    CYTEXYR_U32 physicalHeight;  ///< physicalTilesY * tilePayloadSize texels.

    CYTEXYR_F32 invPhysicalWidth;
    CYTEXYR_F32 invPhysicalHeight;
    CYTEXYR_U32 tailWidth;  ///< Width of mip `tiledMipCount` (first mip of the tail texture).
    CYTEXYR_U32 tailHeight;
};

CYTEXYR_STATIC_ASSERT(sizeof(GpuSvtFeedbackEntry) == 16, "GpuSvtFeedbackEntry must be 16 bytes");
CYTEXYR_STATIC_ASSERT(alignof(GpuSvtFeedbackEntry) == 16, "GpuSvtFeedbackEntry must be 16B aligned");
CYTEXYR_STATIC_ASSERT(sizeof(GpuSvtTileCoord) == 16, "GpuSvtTileCoord must be 16 bytes");
CYTEXYR_STATIC_ASSERT(alignof(GpuSvtTileCoord) == 16, "GpuSvtTileCoord must be 16B aligned");
CYTEXYR_STATIC_ASSERT(sizeof(GpuSvtMipInfo) == 16, "GpuSvtMipInfo must be 16 bytes");
CYTEXYR_STATIC_ASSERT(alignof(GpuSvtMipInfo) == 16, "GpuSvtMipInfo must be 16B aligned");
CYTEXYR_STATIC_ASSERT(sizeof(GpuSvtTextureDesc) == 64, "GpuSvtTextureDesc must be 64 bytes");
CYTEXYR_STATIC_ASSERT(alignof(GpuSvtTextureDesc) == 16, "GpuSvtTextureDesc must be 16B aligned");

CYTEXYR_SHARED_NAMESPACE_END

#endif // CYTEXYR_SHARED_GPU_SVT_DESC_H
