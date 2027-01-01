Shader "HoloSync/Quest Twin Overlay"
{
    SubShader
    {
        Tags { "RenderPipeline"="UniversalPipeline" "Queue"="Transparent+995" "RenderType"="Transparent" }
        Pass
        {
            Tags { "LightMode"="SRPDefaultUnlit" }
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
            struct Input {
                float4 positionOS:POSITION;
                float3 normalOS:NORMAL;
                half4 color:COLOR;
                UNITY_VERTEX_INPUT_INSTANCE_ID
            };
            struct Output {
                float4 positionCS:SV_POSITION;
                half4 color:COLOR;
                half3 normalWS:TEXCOORD0;
                half3 view:TEXCOORD1;
                UNITY_VERTEX_OUTPUT_STEREO
            };
            Output Vert(Input i)
            {
                Output o;
                UNITY_SETUP_INSTANCE_ID(i);
                UNITY_INITIALIZE_VERTEX_OUTPUT_STEREO(o);
                float3 p=TransformObjectToWorld(i.positionOS.xyz);
                o.positionCS=TransformWorldToHClip(p);
                o.color=i.color;
                o.normalWS=TransformObjectToWorldNormal(i.normalOS);
                o.view=GetWorldSpaceNormalizeViewDir(p);
                return o;
            }
            half4 Frag(Output i):SV_Target
            {
                half edge=1.0h-saturate(abs(dot(normalize(i.normalWS),normalize(i.view))));
                half a=saturate(i.color.a + .5h*edge*edge);
                return half4(i.color.rgb*(.74h+.52h*edge),a);
            }
            ENDHLSL
        }
    }
}
