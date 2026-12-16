module SurfaceFrame;

import rayxel.common.Sampling;
import rayxel.common.Units;

public struct Mat4Col {
    public float4 c0;
    public float4 c1;
    public float4 c2;
    public float4 c3;
};

public float3 mulMat4Point(Mat4Col m, float3 p) {
    return m.c0.xyz * p.x + m.c1.xyz * p.y + m.c2.xyz * p.z + m.c3.xyz;
}

public float3 mulMat4Dir(Mat4Col m, float3 d) {
    return m.c0.xyz * d.x + m.c1.xyz * d.y + m.c2.xyz * d.z;
}

// n_world = transpose(inverse(M)) * n_local
public float3 transformNormalInvTranspose(Mat4Col invModel, float3 nLocal) {
    float3 n = float3(dot(invModel.c0.xyz, nLocal), dot(invModel.c1.xyz, nLocal),
                      dot(invModel.c2.xyz, nLocal));
    float len2 = dot(n, n);
    return (len2 > 1e-20) ? n * rsqrt(len2) : kWorldUp;
}

public bool computeTriangleUvDerivatives(float3 p0, float3 p1, float3 p2, float2 uv0, float2 uv1,
                                         float2 uv2, out float3 dpdu, out float3 dpdv) {
    float3 e1 = p1 - p0;
    float3 e2 = p2 - p0;
    float2 d1 = uv1 - uv0;
    float2 d2 = uv2 - uv0;
    float det = d1.x * d2.y - d2.x * d1.y;
    dpdu = float3(1.0, 0.0, 0.0);
    dpdv = float3(0.0, 1.0, 0.0);
    if (abs(det) < 1e-12) {
        return false;
    }
    float invDet = 1.0 / det;
    dpdu = (e1 * d2.y - e2 * d1.y) * invDet;
    dpdv = (e2 * d1.x - e1 * d2.x) * invDet;
    return dot(dpdu, dpdu) > 1e-20;
}

public float uvFrameHandedness(float3 N, float3 T, float3 dpdv) {
    return (dot(cross(N, T), dpdv) < 0.0) ? -1.0 : 1.0;
}

public void buildShadingFrameFromTangent(float3 N, float3 tangentHint, float handedness,
                                         out float3 T, out float3 B) {
    float3 t = tangentHint - N * dot(N, tangentHint);
    float len2 = dot(t, t);
    if (!(len2 > 1e-10)) {
        buildOrthonormalBasis(N, T, B);
        return;
    }
    T = t * rsqrt(len2);
    B = cross(N, T) * ((handedness < 0.0) ? -1.0 : 1.0);
}

public void reorthonormalizeFrame(float3 N, inout float3 T, inout float3 B) {
    float handedness = (dot(cross(N, T), B) < 0.0) ? -1.0 : 1.0;
    float3 Tn;
    float3 Bn;
    buildShadingFrameFromTangent(N, T, handedness, Tn, Bn);
    if (dot(Tn, Tn) < 0.5) {
        buildOrthonormalBasis(N, Tn, Bn);
    }
    T = Tn;
    B = Bn;
}

public void flipShadingFrame(inout float3 N, inout float3 T, inout float3 B) {
    N = -N;
    T = -T;
    B = -B;
}

public static const float kMinShadingNdotV = 0.02;

public bool ensureShadingFrameFacesView(float3 V, inout float3 N, inout float3 T, inout float3 B) {
    float nv = dot(N, V);
    if (nv >= kMinShadingNdotV) {
        return false;
    }
    float3 bent = N + V * (kMinShadingNdotV - nv);
    float len2 = dot(bent, bent);
    N = (len2 > 1e-12) ? bent * rsqrt(len2) : V;
    reorthonormalizeFrame(N, T, B);
    return true;
}

public void buildWorldShadingFrame(Mat4Col model, Mat4Col invModel, float3 nLocal, float3 tLocal,
                                   bool hasVertexTangent, float3 dpdu, float3 dpdv, bool uvValid,
                                   out float3 N, out float3 T, out float3 B) {
    N = transformNormalInvTranspose(invModel, nLocal);
    float3 dpdvW = mulMat4Dir(model, dpdv);
    float3 hint;
    if (hasVertexTangent) {
        hint = mulMat4Dir(model, tLocal);
    } else if (uvValid) {
        hint = mulMat4Dir(model, dpdu);
    } else {
        hint = float3(0.0);
    }
    float3 tOrtho = hint - N * dot(N, hint);
    float handedness = uvValid ? uvFrameHandedness(N, tOrtho, dpdvW) : 1.0;
    buildShadingFrameFromTangent(N, hint, handedness, T, B);
}
