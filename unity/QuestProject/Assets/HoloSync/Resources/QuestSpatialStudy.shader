Shader "HoloSync/Spatial pilot geometry"
{
    Properties
    {
        _ZWrite ("Depth write", Float) = 1
        _ZTest ("Depth test", Float) = 4
        _Shade ("Shape shading", Float) = 1
    }
    SubShader
    {
        Tags { "RenderPipeline"="UniversalPipeline" "Queue"="Geometry" }
        Pass
        {
            Tags { "LightMode"="SRPDefaultUnlit" }
            Cull Back
            ZWrite [_ZWrite]
            ZTest [_ZTest]
            Blend SrcAlpha OneMinusSrcAlpha, One OneMinusSrcAlpha
            HLSLPROGRAM
            #pragma target 3.0
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_instancing
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.core/ShaderLibrary/Color.hlsl"
            CBUFFER_START(UnityPerMaterial)
                float _ZWrite;
                float _ZTest;
                float _Shade;
            CBUFFER_END
            struct Vertex
            {
                float4 positionOS:POSITION;
                half3 normal:NORMAL;
                half4 color:COLOR;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };
            struct Varying
            {
                float4 positionCS:SV_POSITION;
                half4 color:COLOR;
                UNITY_VERTEX_OUTPUT_STEREO
            };
            Varying Vert(Vertex v)
            {
                Varying o;
                UNITY_SETUP_INSTANCE_ID(v);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                o.positionCS=TransformObjectToHClip(v.positionOS.xyz);
                // Fixed local light so both projection modes have identical shading.
                half d=dot(v.normal,half3(-.36h,.80h,-.48h));
                o.color=half4(v.color.rgb*lerp(1.0h,.80h+.20h*d,_Shade),v.color.a);
                #if !defined(UNITY_COLORSPACE_GAMMA)
                    o.color.rgb=SRGBToLinear(o.color.rgb);
                #endif
                return o;
            }
            half4 Frag(Varying i):SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);
                return i.color;
            }
            ENDHLSL
        }
    }
}
