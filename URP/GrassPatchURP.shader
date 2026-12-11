// URP / Quest port of the grass blade shader from zCubed3/GPU-Grass (MIT License, Copyright (c) 2023 zCubed3).
// See CHANGES_URP.md in the repository root.
//
// Draws the instances written by GrassPlacer.compute via Graphics.DrawMeshInstancedIndirect.
// Per-vertex lighting only (main light Lambert with a soft-light floor + SH ambient), linear fog,
// wind and obstacle bending, distance fade. Works with multiview / single-pass-instanced stereo.
Shader "Survival/Grass/PatchURP"
{
    Properties
    {
        _SoftlightMin ("Softlight Min", Float) = 0.35
        _RootShade ("Root Darkening", Range(0,1)) = 0.55
        _GrassDistortBias ("Distortion Height Bias", Float) = 2.0
        _GrassDistortStrength ("Distortion Strength", Float) = 0.6
        _WindScale ("Wind Scale", Float) = 25.0
        _WindStrength ("Wind Strength", Float) = 0.12
        _WindSpeed ("Wind Speed", Float) = 0.9
    }
    SubShader
    {
        Tags { "RenderType"="Opaque" "RenderPipeline"="UniversalPipeline" "Queue"="Geometry+200" }
        Cull Off

        Pass
        {
            Name "ForwardLit"
            Tags { "LightMode"="UniversalForward" }

            HLSLPROGRAM
            #pragma target 4.5
            #pragma vertex vert
            #pragma fragment frag
            #pragma multi_compile_fog
            #pragma multi_compile_instancing

            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Lighting.hlsl"

            // Must match GrassRenderer.GrassInstance / ShaderInclude/GrassStruct.hlsl
            struct grass_instance_t
            {
                float4x4 model;
                float4x4 modelInverse;
                float4 color;
            };

            StructuredBuffer<grass_instance_t> _GrassInstanceInfos;
            float4 _GrassInstanceCullRef;    // xyz = cull centre, w = cull distance
            float4 _GrassInstanceEncodeRef;  // encoder position
            float4 _GrassInstanceBounds;     // x = instance count
            TEXTURE2D(_GrassObstacleMap);
            SAMPLER(sampler_GrassObstacleMap);

            CBUFFER_START(UnityPerMaterial)
                float _SoftlightMin;
                float _RootShade;
                float _GrassDistortBias;
                float _GrassDistortStrength;
                float _WindScale;
                float _WindStrength;
                float _WindSpeed;
            CBUFFER_END

            struct Attributes
            {
                float4 positionOS : POSITION;
                float3 normalOS   : NORMAL;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };

            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                half3  color      : COLOR;
                half   fogFactor  : TEXCOORD0;
                UNITY_VERTEX_OUTPUT_STEREO
            };

            Varyings vert (Attributes v, uint instanceID : SV_InstanceID)
            {
                Varyings o = (Varyings)0;
                UNITY_SETUP_INSTANCE_ID(v);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);

                uint index = instanceID;
            #if defined(UNITY_STEREO_INSTANCING_ENABLED)
                index = instanceID / 2; // SPI doubles instances (one per eye). Multiview (Quest) does not.
            #endif
                if (index >= (uint)_GrassInstanceBounds.x)
                {
                    o.positionCS = float4(0, 0, 0, 0); // culled: degenerate
                    return o;
                }

                grass_instance_t grass = _GrassInstanceInfos[index];
                float3 origin = mul(grass.model, float4(0, 0, 0, 1)).xyz;

                // Fade blades out towards the cull radius (no popping).
                float cullDist = length(origin.xz - _GrassInstanceCullRef.xz);
                float distFalloff = saturate(1.0 - cullDist / _GrassInstanceCullRef.w);

                // Obstacle map (players / props bend and flatten grass).
                float2 encodeVec = origin.xz - _GrassInstanceEncodeRef.xz;
                float2 obstacleUV = ((encodeVec / _GrassInstanceCullRef.w) + 1.0) * 0.5;
                float4 obstacle = SAMPLE_TEXTURE2D_LOD(_GrassObstacleMap, sampler_GrassObstacleMap, obstacleUV, 0);
                float heightFade = saturate(obstacle.z - (origin.y + _GrassDistortBias));
                float fade = lerp(obstacle.w, 1, heightFade);
                float2 distortion = lerp(obstacle.xy, 0, heightFade);

                float rootDelta = max(v.positionOS.y, 0);
                rootDelta *= rootDelta;

                float2 wind = sin(origin.xz / _WindScale + _Time.zz * _WindSpeed);

                float3 positionWS = mul(grass.model, float4(v.positionOS.xyz * distFalloff * fade, 1)).xyz;
                positionWS.xz += wind * rootDelta * _WindStrength;
                positionWS.xz += distortion * rootDelta * _GrassDistortStrength;

                // Per-vertex lighting (cheap): soft Lambert + SH, darker at the root.
                float3 normalWS = normalize(lerp(float3(0, 1, 0), mul((float3x3)grass.model, v.normalOS), 0.5));
                Light mainLight = GetMainLight();
                half ndl = max(saturate(dot(normalWS, mainLight.direction)), _SoftlightMin);
                half3 lighting = mainLight.color * ndl + SampleSH(normalWS);
                half rootShade = lerp(_RootShade, 1.0, saturate(v.positionOS.y));

                o.color = grass.color.rgb * lighting * rootShade;
                o.positionCS = TransformWorldToHClip(positionWS);
                o.fogFactor = ComputeFogFactor(o.positionCS.z);
                return o;
            }

            half4 frag (Varyings i) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);
                return half4(MixFog(i.color, i.fogFactor), 1);
            }
            ENDHLSL
        }
    }
    FallBack Off
}
