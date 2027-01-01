Shader "HoloSync/Immersion Study Overlay"
{
    Properties { _Arm ("Study arm shading", Float) = 0 }
    SubShader
    {
        Tags { "RenderPipeline"="UniversalPipeline" "Queue"="Overlay" "RenderType"="Transparent" }
        Pass
        {
            Tags { "LightMode"="SRPDefaultUnlit" }
            // Identical study-only overlay policy for the panel and the workcell.
            // No physical occlusion or readback of environment depth is assumed.
            Cull Back
            ZWrite Off
            ZTest Always
            Blend SrcAlpha OneMinusSrcAlpha, One OneMinusSrcAlpha
            HLSLPROGRAM
            #pragma target 3.0
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_instancing
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"
            #include "Packages/com.unity.render-pipelines.core/ShaderLibrary/Color.hlsl"
            CBUFFER_START(UnityPerMaterial)
                float _Arm;
            CBUFFER_END
            struct Input {
                float4 positionOS:POSITION;
                float3 normalOS:NORMAL;
                half4 color:COLOR;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };
            struct Output {
                float4 positionCS:SV_POSITION;
                half4 color:COLOR;
                UNITY_VERTEX_OUTPUT_STEREO
            };
            Output Vert(Input i)
            {
                Output o;
                UNITY_SETUP_INSTANCE_ID(i);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                o.positionCS=TransformObjectToHClip(i.positionOS.xyz);
                o.color=i.color;
                if (_Arm>.5)
                {
                    // Reuse the twin geometry. Keep shell and finger colours
                    // dimmer than the four distal highlights in every view.
                    half shade=saturate(.5h+.5h*dot(normalize(i.normalOS),half3(-.41h,.74h,-.53h)));
                    half3 dark=half3(14,47,94), light=half3(51,150,249);
                    if (i.color.r>.55h) { dark=half3(62,87,109); light=half3(138,155,190); }
                    else if (i.color.r>.28h) { dark=half3(27,55,70); light=half3(52,152,164); }
                    o.color=half4(lerp(dark,light,shade)/255.0h,1);
                }
                #if !defined(UNITY_COLORSPACE_GAMMA)
                    o.color.rgb=SRGBToLinear(o.color.rgb);
                #endif
                return o;
            }
            half4 Frag(Output i):SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(i);
                return i.color;
            }
            ENDHLSL
        }
    }
}
