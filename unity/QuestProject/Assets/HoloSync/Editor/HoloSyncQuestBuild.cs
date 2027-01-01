using System;
using System.IO;
using System.Linq;
using UnityEditor;
using UnityEditor.Build;
using UnityEditor.Build.Reporting;
using UnityEngine;

/// <summary>Build the saved, enabled scenes without regenerating or saving scene assets.</summary>
public static class HoloSyncQuestBuild
{
    public static void BuildApk()
    {
        string[] args = Environment.GetCommandLineArgs();
        if (Array.IndexOf(args, "-holosyncTaskPreview") >= 0)
            HoloSync.Editor.ColorSortHardwareCheck.RenderPreviewOnly();
        int index = Array.IndexOf(args, "-holosyncApkPath");
        if (index < 0 || index + 1 >= args.Length)
            throw new BuildFailedException("Specify a new output file with -holosyncApkPath.");
        string path = Path.GetFullPath(args[index + 1]);
        if (!path.EndsWith(".apk", StringComparison.OrdinalIgnoreCase) || File.Exists(path))
            throw new BuildFailedException("The APK output must be a new .apk file: " + path);
        if (PlayerSettings.Android.targetArchitectures != AndroidArchitecture.ARM64 ||
            PlayerSettings.GetScriptingBackend(UnityEditor.Build.NamedBuildTarget.Android) != ScriptingImplementation.IL2CPP)
            throw new BuildFailedException("This build requires the existing ARM64 IL2CPP configuration.");
        string[] scenes = EditorBuildSettings.scenes.Where(scene => scene.enabled).Select(scene => scene.path).ToArray();
        if (scenes.Length == 0) throw new BuildFailedException("No enabled build scenes.");
        Directory.CreateDirectory(Path.GetDirectoryName(path));
        bool priorBundle = EditorUserBuildSettings.buildAppBundle;
        bool priorExport = EditorUserBuildSettings.exportAsGoogleAndroidProject;
        try
        {
            EditorUserBuildSettings.buildAppBundle = false;
            EditorUserBuildSettings.exportAsGoogleAndroidProject = false;
            var report = BuildPipeline.BuildPlayer(new BuildPlayerOptions {
                scenes = scenes,
                locationPathName = path,
                target = BuildTarget.Android,
                targetGroup = BuildTargetGroup.Android,
                options = BuildOptions.None
            });
            var summary = report.summary;
            Debug.Log("[HoloSync] APK build " + summary.result + "; errors=" + summary.totalErrors +
                "; warnings=" + summary.totalWarnings + "; bytes=" + summary.totalSize + "; path=" + path);
            if (summary.result != BuildResult.Succeeded || !File.Exists(path))
                throw new BuildFailedException("Quest APK build failed; inspect the Unity build log.");
        }
        finally
        {
            EditorUserBuildSettings.buildAppBundle = priorBundle;
            EditorUserBuildSettings.exportAsGoogleAndroidProject = priorExport;
        }
    }
}
