// CySkalyr - CySkalyr.h
// Umbrella header: includes the whole public API. Prefer the granular headers in hot include paths.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Angle.h"
#include "cyskalyr/core/Approx.h"
#include "cyskalyr/core/Config.h"
#include "cyskalyr/core/Constants.h"
#include "cyskalyr/core/Errors.h"
#include "cyskalyr/core/FastMath.h"
#include "cyskalyr/core/Math.h"
#include "cyskalyr/core/Scalar.h"
#include "cyskalyr/core/Version.h"

#include "cyskalyr/simd/Float4.h"
#include "cyskalyr/simd/Simd.h"

#include "cyskalyr/linear/Decomposition.h"
#include "cyskalyr/linear/DualQuat.h"
#include "cyskalyr/linear/Forward.h"
#include "cyskalyr/linear/Mat3.h"
#include "cyskalyr/linear/Mat3x4.h"
#include "cyskalyr/linear/Mat4.h"
#include "cyskalyr/linear/Quat.h"
#include "cyskalyr/linear/RigidTransform.h"
#include "cyskalyr/linear/Rotator.h"
#include "cyskalyr/linear/Transform.h"
#include "cyskalyr/linear/Vec2.h"
#include "cyskalyr/linear/Vec3.h"
#include "cyskalyr/linear/Vec3A.h"
#include "cyskalyr/linear/Vec3Wide.h"
#include "cyskalyr/linear/Vec4.h"

#include "cyskalyr/conventions/CoordinateSystems.h"
#include "cyskalyr/conventions/Projection.h"
#include "cyskalyr/conventions/Screen.h"

#include "cyskalyr/geom/Aabb.h"
#include "cyskalyr/geom/Frustum.h"
#include "cyskalyr/geom/Intersections.h"
#include "cyskalyr/geom/NormalCone.h"
#include "cyskalyr/geom/Obb.h"
#include "cyskalyr/geom/Plane.h"
#include "cyskalyr/geom/Ray.h"
#include "cyskalyr/geom/Sphere.h"
#include "cyskalyr/geom/Sweeps.h"
#include "cyskalyr/geom/Triangle.h"

#include "cyskalyr/lwc/Sectors.h"
#include "cyskalyr/lwc/WorldCoords.h"
#include "cyskalyr/lwc/WorldRigidTransform.h"

#include "cyskalyr/batch/ArrayMath.h"
#include "cyskalyr/batch/Dispatch.h"
#include "cyskalyr/batch/Kernels.h"

#include "cyskalyr/random/Distributions.h"
#include "cyskalyr/random/Sequences.h"

#include "cyskalyr/extra/Color.h"
#include "cyskalyr/extra/Curves.h"
#include "cyskalyr/extra/Half.h"
#include "cyskalyr/extra/Packing.h"
