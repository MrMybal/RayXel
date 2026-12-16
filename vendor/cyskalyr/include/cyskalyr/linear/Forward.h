// CySkalyr - linear/Forward.h
// Forward declarations and aliases of the linear-algebra types.
//
//   f32 (local space, camera space, rendering)     f64 (world space, LWC)        i32
//   Vec2  Vec3  Vec4                                DVec2  DVec3  DVec4           IVec2  IVec3  IVec4
//   Quat                                            DQuat
//   Mat3  Mat4  Mat3x4                              DMat3  DMat4  DMat3x4
//   Transform                                       DTransform
//   Aabb  Sphere  Plane  Ray  Segment               DAabb  DSphere  DPlane  DRay  DSegment
//   Triangle  Capsule  Obb  Frustum                 DTriangle  DCapsule  DObb  DFrustum
//
// The types are class templates instantiated for f32, f64 and (vectors only) i32.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"

#include <concepts>

namespace cyskalyr {

/// Component types of the vector templates.
template <typename T>
concept VecComponent = Real<T> || std::same_as<T, i32>;

template <VecComponent T> struct TVec2;
template <VecComponent T> struct TVec3;
template <VecComponent T> struct TVec4;

using Vec2 = TVec2<f32>;
using Vec3 = TVec3<f32>;
using Vec4 = TVec4<f32>;

using DVec2 = TVec2<f64>;
using DVec3 = TVec3<f64>;
using DVec4 = TVec4<f64>;

using IVec2 = TVec2<i32>;
using IVec3 = TVec3<i32>;
using IVec4 = TVec4<i32>;

struct Vec3A; // linear/Vec3A.h: three f32 in one 16-byte register, the working type of hot loops

template <Real T> struct TQuat;
template <Real T> struct TMat3;
template <Real T> struct TMat4;
template <Real T> struct TMat3x4;
template <Real T> struct TTransform;
template <Real T> struct TRigidTransform;

using Quat = TQuat<f32>;
using DQuat = TQuat<f64>;

using Mat3 = TMat3<f32>;
using Mat4 = TMat4<f32>;
using Mat3x4 = TMat3x4<f32>;
using DMat3 = TMat3<f64>;
using DMat4 = TMat4<f64>;
using DMat3x4 = TMat3x4<f64>;

using Transform = TTransform<f32>;
using DTransform = TTransform<f64>;
using RigidTransform = TRigidTransform<f32>;
using DRigidTransform = TRigidTransform<f64>;
struct WorldRigidTransform; // lwc/WorldRigidTransform.h: f64 position, f32 rotation

// Geometry (geom/).
template <Real T> struct TAabb;
template <Real T> struct TSphere;
template <Real T> struct TPlane;
template <Real T> struct TRay;
template <Real T> struct TSegment;
template <Real T> struct TTriangle;
template <Real T> struct TCapsule;
template <Real T> struct TObb;
template <Real T> struct TFrustum;

using Aabb = TAabb<f32>;
using Sphere = TSphere<f32>;
using Plane = TPlane<f32>;
using Ray = TRay<f32>;
using Segment = TSegment<f32>;
using Triangle = TTriangle<f32>;
using Capsule = TCapsule<f32>;
using Obb = TObb<f32>;
using Frustum = TFrustum<f32>;

using DAabb = TAabb<f64>;
using DSphere = TSphere<f64>;
using DPlane = TPlane<f64>;
using DRay = TRay<f64>;
using DSegment = TSegment<f64>;
using DTriangle = TTriangle<f64>;
using DCapsule = TCapsule<f64>;
using DObb = TObb<f64>;
using DFrustum = TFrustum<f64>;

} // namespace cyskalyr
