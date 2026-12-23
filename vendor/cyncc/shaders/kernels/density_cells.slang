// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// Cells of the two spatial hash grids, shared by hash_accumulate.slang (writer) and
// resolve_targets.slang (reader). Every sum is an integer: InterlockedAdd never loses a photon, however
// many of them land in one cell, costs one memory access each, and gives the same bits whatever the order
// in which the photons arrive. The scales are chosen by the session from maxPhotons, so that no sum can
// overflow (see densityFixedPoint() in session_vk.cpp).

import cyncc;

public static const uint CYNCC_MAX_PROBES = 32u; // kMaxProbeSteps in density_estimator.cpp

// Slot of one step of the search of a cell (probeSlot() in density_estimator.cpp)
public uint cynccProbeSlot(uint base, uint step, uint mask) {
    return (base + (step * (step + 1u)) / 2u) & mask;
}

// 72 bytes (kGpuFineCellBytes). `cell` and `normalBucket` are written once, by the photon that claims the cell.
public struct GpuFineCell {
    public uint tag;             // 0: free
    public uint count;
    public uint normalBucket;
    public int  cell[3];
    public uint fluxLo[3];       // 64-bit sum of round(flux * fluxToFixed)
    public uint fluxHi[3];
    public int  offset[3];       // sum of round((position - cell center) / cell size * offsetToFixed)
    public int  normal[3];       // sum of round(unit normal * normalToFixed)
};

// 32 bytes (kGpuCoarseCellBytes)
public struct GpuCoarseCell {
    public uint tag;
    public uint count;
    public uint fluxLo[3];
    public uint fluxHi[3];
};

public float cynccFixed64ToFloat(uint lo, uint hi, float fromFixed) {
    return (float(hi) * 4294967296.0 + float(lo)) * fromFixed;
}
