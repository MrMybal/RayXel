module Units;

// ===========================================================================================
// RayXel World Frame and SI Units
//
//   Lengths : 1 world unit = 1 metre (standard Cycles / Blender / Houdini / USD / glTF).
//   Photometry : SI (candela / watts / W/(sr*m^2)).
// ===========================================================================================

public static const float kUnitsPerMetre = 1.0;
public static const float kMetresPerUnit = 1.0;
public static const float kUnitsPerMillimetre = 1.0e-3;
public static const float kKilometresPerUnit = 1.0e-3;
public static const float kSquareMetresPerSquareUnit = 1.0;
public static const float kSquareUnitsPerSquareMetre = 1.0;

// Default world up axis (+Y up, right-handed; cameras and host DCCs may specify any up vector).
public static const float3 kWorldUp = float3(0.0, 1.0, 0.0);
