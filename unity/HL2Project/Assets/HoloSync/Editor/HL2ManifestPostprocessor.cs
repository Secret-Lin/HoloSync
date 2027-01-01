#if HOLOSYNC_HL2SS
using System.IO;
using System.Linq;
using System.Xml.Linq;
using UnityEditor;
using UnityEditor.Callbacks;

public static class HL2ManifestPostprocessor
{
    [PostProcessBuild(100)]
    public static void Patch(BuildTarget target, string output)
    {
        if (target != BuildTarget.WSAPlayer) return;
        string manifest = Directory.GetFiles(output, "Package.appxmanifest", SearchOption.AllDirectories).Single();
        var doc = XDocument.Load(manifest);
        XNamespace foundation = "http://schemas.microsoft.com/appx/manifest/foundation/windows10";
        XNamespace restricted = "http://schemas.microsoft.com/appx/manifest/foundation/windows10/restrictedcapabilities";
        doc.Root.SetAttributeValue(XNamespace.Xmlns + "rescap", restricted.NamespaceName);
        var capabilities = doc.Root.Element(foundation + "Capabilities");
        if (!capabilities.Elements().Any(e => (string)e.Attribute("Name") == "perceptionSensorsExperimental"))
            capabilities.AddFirst(new XElement(restricted + "Capability", new XAttribute("Name", "perceptionSensorsExperimental")));
        if (!capabilities.Elements().Any(e => (string)e.Attribute("Name") == "backgroundSpatialPerception"))
            capabilities.Add(new XElement(foundation + "DeviceCapability", new XAttribute("Name", "backgroundSpatialPerception")));
        if (!capabilities.Elements().Any(e => (string)e.Attribute("Name") == "privateNetworkClientServer"))
            capabilities.Add(new XElement(foundation + "Capability", new XAttribute("Name", "privateNetworkClientServer")));
        doc.Save(manifest);
    }
}
#endif
