// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT
//
// Ranges of the random training queries, included by src/core/random_walk.cpp (C++) and by
// shaders/kernels/random_walk_gen.slang so that both bakers learn from the same data. Plain #define lines only.
// Lengths are in centimetres; thicknesses and radii are in longest mean free paths. Changing a value changes
// what the models learn: bake them again.

#ifndef CYBSSRDF_TRAINING_RANGES_H
#define CYBSSRDF_TRAINING_RANGES_H

// Universal: share of the queries drawn around the built-in presets, and share of those that are varied
#define CYBSSRDF_TRAIN_PRESET_COUNT 5u
#define CYBSSRDF_TRAIN_PRESET_SHARE 0.78f
#define CYBSSRDF_TRAIN_VARIED_SHARE 0.5f
#define CYBSSRDF_TRAIN_VARIED_ALBEDO 0.10f     // relative, +/-
#define CYBSSRDF_TRAIN_VARIED_LOG_MFP 0.25f    // natural logarithm, +/-
#define CYBSSRDF_TRAIN_VARIED_ANISOTROPY 0.10f // +/-
#define CYBSSRDF_TRAIN_VARIED_IOR 0.05f        // +/-
#define CYBSSRDF_TRAIN_MFP_FLOOR 0.01f

// Universal: the other queries, from the whole physical domain
#define CYBSSRDF_TRAIN_ANY_ALBEDO_MIN 0.10f
#define CYBSSRDF_TRAIN_ANY_ALBEDO_MAX 0.96f
#define CYBSSRDF_TRAIN_ANY_MFP_MIN 0.10f       // logarithmic
#define CYBSSRDF_TRAIN_ANY_MFP_MAX 2.0f
#define CYBSSRDF_TRAIN_ANY_MFP_RATIO_MIN 0.15f // each channel, relative to the drawn mean free path
#define CYBSSRDF_TRAIN_ANY_ANISOTROPY_MIN -0.2f
#define CYBSSRDF_TRAIN_ANY_ANISOTROPY_MAX 0.88f
#define CYBSSRDF_TRAIN_ANY_IOR_MIN 1.20f
#define CYBSSRDF_TRAIN_ANY_IOR_MAX 1.65f

// Single preset: variation of the albedo
#define CYBSSRDF_TRAIN_PRESET_ALBEDO 0.08f     // relative, +/-

// Limits applied after any variation
#define CYBSSRDF_TRAIN_ALBEDO_MIN 0.05f
#define CYBSSRDF_TRAIN_ALBEDO_MAX 0.97f
#define CYBSSRDF_TRAIN_ANISOTROPY_MIN -0.5f
#define CYBSSRDF_TRAIN_ANISOTROPY_MAX 0.90f
#define CYBSSRDF_TRAIN_IOR_MIN 1.1f
#define CYBSSRDF_TRAIN_IOR_MAX 1.75f

// Shapes, equally likely; sizes are logarithmic
#define CYBSSRDF_TRAIN_SHAPE_COUNT 5u
#define CYBSSRDF_TRAIN_SLAB_THICKNESS_MIN 0.15f
#define CYBSSRDF_TRAIN_SLAB_THICKNESS_MAX 12.0f
#define CYBSSRDF_TRAIN_WEDGE_THICKNESS_MIN 0.15f
#define CYBSSRDF_TRAIN_WEDGE_THICKNESS_MAX 6.0f
#define CYBSSRDF_TRAIN_WEDGE_SLOPE_MIN 0.08f
#define CYBSSRDF_TRAIN_WEDGE_SLOPE_MAX 0.70f
#define CYBSSRDF_TRAIN_SPHERE_RADIUS_MIN 0.35f
#define CYBSSRDF_TRAIN_SPHERE_RADIUS_MAX 20.0f
#define CYBSSRDF_TRAIN_CYLINDER_RADIUS_MIN 0.35f
#define CYBSSRDF_TRAIN_CYLINDER_RADIUS_MAX 18.0f

// View: uniform cosine, away from grazing angles
#define CYBSSRDF_TRAIN_VIEW_COSINE_MIN 0.15f

#endif
