// CySkalyr - lwc/Sectors.h
// Sector coordinates: the world cut into cubes of one size, each named by three 64-bit integers.
//
//   const SectorCoord sector = sectorOf(worldPosition);              // which cube
//   const Vec3 local = localInSector(worldPosition, sector);         // f32, from its lower corner
//   const DVec3 back = worldFromSector(sector, local);
//
// What sectors are for: an identifier that is exact and hashable for streaming, replication
// zones, files on disk and spatial maps, where an f64 position is neither. They do not replace
// the floating origin of lwc/WorldCoords.h (rendering and simulation stay "f64 world, f32 near an
// origin"); a sector origin is simply an origin that never moves.
//
// One definition for every Cyngine library: a sector is [origin, origin + size) on each axis (the
// lower faces belong to it), sectorOf is floor(position / size), and the coordinates are i64 so
// that no world overflows them. In the sector that contains the point, `local` is in [0, size): an
// index of cell taken from it never overflows. With a power-of-two size (the default), every
// conversion below is exact in f64.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Vec3.h"
#include "cyskalyr/lwc/WorldCoords.h"

#include "cysokl/diag/Assert.h"
#include "cysokl/hash/Hasher.h"
#include "cysokl/types/TypeId.h"

#include <compare>
#include <limits>
#include <type_traits>

namespace cyskalyr {

/// The integer coordinates of a sector. Ordered x first, then y, then z.
struct SectorCoord {
    i64 x = 0;
    i64 y = 0;
    i64 z = 0;

    [[nodiscard]] constexpr u64 hash() const noexcept { return cysokl::hashOfAll(x, y, z); }

    friend constexpr auto operator<=>(const SectorCoord&, const SectorCoord&) noexcept = default;
};

static_assert(sizeof(SectorCoord) == 24 && std::is_trivially_copyable_v<SectorCoord>);

[[nodiscard]] constexpr SectorCoord operator+(const SectorCoord& a, const SectorCoord& b) noexcept {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}
[[nodiscard]] constexpr SectorCoord operator-(const SectorCoord& a, const SectorCoord& b) noexcept {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

/// Edge of a sector by default: the cell of the floating origin, 2^16 cm = 655.36 m.
inline constexpr f64 kDefaultSectorSize = kDefaultOriginCell;

/// The sector that contains `world`: floor(world / sectorSize) on each axis (saturated at the ends
/// of the i64 range, 0 for NaN).
[[nodiscard]] constexpr SectorCoord sectorOf(const DVec3& world, f64 sectorSize = kDefaultSectorSize) noexcept {
    CY_ASSERT_MSG(sectorSize > 0.0, "sectorOf: the sector size must be positive");
    return {floorToI64(world.x / sectorSize), floorToI64(world.y / sectorSize), floorToI64(world.z / sectorSize)};
}
/// The lower corner of the sector, in world coordinates.
[[nodiscard]] constexpr DVec3 sectorOrigin(const SectorCoord& sector, f64 sectorSize = kDefaultSectorSize) noexcept {
    return {static_cast<f64>(sector.x) * sectorSize, static_cast<f64>(sector.y) * sectorSize,
            static_cast<f64>(sector.z) * sectorSize};
}
namespace detail {

/// `local` brought back into [0, size) when it is the coordinate of a point of the sector `index`
/// that rounding put on the upper face, or under the lower one.
[[nodiscard]] constexpr f32 keepInSector(f32 local, f64 world, i64 index, f64 sectorSize) noexcept {
    const bool above = static_cast<f64>(local) >= sectorSize;
    if (!(above || 0.0f > local) || floorToI64(world / sectorSize) != index) {
        return local;
    }
    if (!above) {
        return 0.0f;
    }
    const f32 size = narrowDown(sectorSize);
    return static_cast<f64>(size) >= sectorSize ? nextDown(size) : size;
}

} // namespace detail

/// `world` relative to the lower corner of `sector`, rounded once to f32 (toCameraRelative with the
/// sector origin). Any sector may be given, not only the one that contains the point. In the one
/// that sectorOf gives, the result is in [0, sectorSize): a point less than an f32 rounding under
/// the upper face gets the largest f32 below the size.
[[nodiscard]] constexpr Vec3 localInSector(const DVec3& world, const SectorCoord& sector,
                                           f64 sectorSize = kDefaultSectorSize) noexcept {
    const Vec3 local = toCameraRelative(world, sectorOrigin(sector, sectorSize));
    return {detail::keepInSector(local.x, world.x, sector.x, sectorSize),
            detail::keepInSector(local.y, world.y, sector.y, sectorSize),
            detail::keepInSector(local.z, world.z, sector.z, sectorSize)};
}
/// The world position of a point given relative to the lower corner of `sector`.
[[nodiscard]] constexpr DVec3 worldFromSector(const SectorCoord& sector, const Vec3& local,
                                              f64 sectorSize = kDefaultSectorSize) noexcept {
    return toWorld(local, sectorOrigin(sector, sectorSize));
}
/// What to add to a position local to `from` to make it local to `to`: the difference of the two
/// origins, in f32 (exact for neighbouring sectors of a power-of-two size).
[[nodiscard]] constexpr Vec3 sectorShift(const SectorCoord& from, const SectorCoord& to,
                                         f64 sectorSize = kDefaultSectorSize) noexcept {
    return originShift(sectorOrigin(from, sectorSize), sectorOrigin(to, sectorSize));
}

} // namespace cyskalyr

CY_STABLE_TYPE_NAME(cyskalyr::SectorCoord, "CySkalyr.SectorCoord");
