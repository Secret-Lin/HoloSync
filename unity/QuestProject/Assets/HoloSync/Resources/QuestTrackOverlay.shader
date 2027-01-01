Shader "HoloSync/Quest Track Overlay"
{
    Properties
    {
        [MainColor] _Color ("Annotation colour", Color) = (1, .86, .12, 1)
        [MainTexture] _MainTex ("Glyph alpha or white", 2D) = "white" {}
        _LineBorder ("Dark line edges", Float) = 0
    }
    SubShader
    {
        Tags { "RenderPipeline"="UniversalPipeline" "Queue"="Overlay" "RenderType"="Transparent" }
        Pass
        {
            Tags { "LightMode"="SRPDefaultUnlit" }
            Cull Off
            ZTest Always
            ZWrite Off
            // Keep virtual annotations opaque in the eye buffer over passthrough.
            Blend SrcAlpha OneMinusSrcAlpha, One OneMinusSrcAlpha

            HLSLPROGRAM
            #pragma target 3.0
            #pragma vertex Vert
            #pragma fragment Frag
            #pragma multi_compile_instancing
            #include "Packages/com.unity.render-pipelines.universal/ShaderLibrary/Core.hlsl"

            TEXTURE2D(_MainTex);
            SAMPLER(sampler_MainTex);
            CBUFFER_START(UnityPerMaterial)
                half4 _Color;
                float4 _MainTex_TexelSize;
                float _LineBorder;
            CBUFFER_END

            struct Attributes
            {
                float4 positionOS : POSITION;
                float2 uv : TEXCOORD0;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };
            struct Varyings
            {
                float4 positionCS : SV_POSITION;
                float2 uv : TEXCOORD0;
                UNITY_VERTEX_OUTPUT_STEREO
            };
            Varyings Vert(Attributes input)
            {
                Varyings output = (Varyings)0;
                UNITY_SETUP_INSTANCE_ID(input);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(output);
                output.positionCS = TransformObjectToHClip(input.positionOS.xyz);
                output.uv = input.uv;
                return output;
            }
            half4 Frag(Varyings input) : SV_Target
            {
                UNITY_SETUP_STEREO_EYE_INDEX_POST_VERTEX(input);
                const half3 dark = half3(.025h, .021h, .016h);
                if (_LineBorder > .5)
                {
                    half edge = min(input.uv.y, 1.0h - input.uv.y);
                    return half4(lerp(dark, _Color.rgb, smoothstep(.08h, .22h, edge)), _Color.a);
                }
                // Darken the glyph edge against light work surfaces without a backing panel.
                float2 dx = float2(_MainTex_TexelSize.x, 0);
                float2 dy = float2(0, _MainTex_TexelSize.y);
                half fill = SAMPLE_TEXTURE2D(_MainTex, sampler_MainTex, input.uv).a;
                half outline = max(max(SAMPLE_TEXTURE2D(_MainTex, sampler_MainTex, input.uv + dx).a,
                                       SAMPLE_TEXTURE2D(_MainTex, sampler_MainTex, input.uv - dx).a),
                                   max(SAMPLE_TEXTURE2D(_MainTex, sampler_MainTex, input.uv + dy).a,
                                       SAMPLE_TEXTURE2D(_MainTex, sampler_MainTex, input.uv - dy).a));
                return half4(lerp(dark, _Color.rgb, fill), max(fill, outline) * _Color.a);
            }
            ENDHLSL
        }
    }
}
