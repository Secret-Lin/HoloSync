using System;
using UnityEditor;
using UnityEditor.Build;
using UnityEditor.Build.Reporting;
using UnityEngine;

namespace HoloSync.Editor
{
    /// <summary>Runtime-created UI materials need explicitly retained player shaders.</summary>
    public sealed class ColorSortBuildSetup : IPreprocessBuildWithReport
    {
        public int callbackOrder => -100;
        public void OnPreprocessBuild(BuildReport report) => EnsurePanelShaders();
        public static void EnsurePanelShaders()
        {
            var assets = AssetDatabase.LoadAllAssetsAtPath("ProjectSettings/GraphicsSettings.asset");
            if (assets.Length == 0) throw new InvalidOperationException("GraphicsSettings missing");
            var settings = new SerializedObject(assets[0]);
            var included = settings.FindProperty("m_AlwaysIncludedShaders");
            if (included == null) throw new InvalidOperationException("Always included shader list unavailable");
            bool any = false;
            foreach (string name in new[] { "Unlit/Color", "Universal Render Pipeline/Unlit" })
            {
                var shader = Shader.Find(name); if (shader == null) continue;
                any = true; bool exists = false;
                for (int i = 0; i < included.arraySize; i++)
                    if (included.GetArrayElementAtIndex(i).objectReferenceValue == shader) { exists = true; break; }
                if (!exists)
                {
                    int index = included.arraySize; included.InsertArrayElementAtIndex(index);
                    included.GetArrayElementAtIndex(index).objectReferenceValue = shader;
                }
            }
            if (!any) throw new InvalidOperationException("No unlit color panel shader available");
            settings.ApplyModifiedPropertiesWithoutUndo(); AssetDatabase.SaveAssets();
            Debug.Log("[HoloSync] Task panel shaders retained in player build");
        }
    }
}
