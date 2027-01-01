using System.Collections.Generic;
using UnityEngine;

namespace HoloSync
{
    public sealed class SharedSceneView : MonoBehaviour
    {
        public SharedSceneClient client;
        public Transform sharedRoot;
        public GameObject cubePrefab, spherePrefab;
        public IReadOnlyDictionary<string, SharedObjectState> States => states;
        private readonly Dictionary<string, SharedObjectState> states = new Dictionary<string, SharedObjectState>();
        private readonly Dictionary<string, GameObject> views = new Dictionary<string, GameObject>();
        private void OnEnable() { client.SnapshotReceived += Apply; client.Disconnected += Clear; }
        private void OnDisable() { client.SnapshotReceived -= Apply; client.Disconnected -= Clear; Clear(); }
        private void Clear()
        {
            foreach (GameObject view in views.Values) if (view != null) Destroy(view);
            views.Clear(); states.Clear();
        }
        private void Apply(SceneMessage snapshot)
        {
            var present = new HashSet<string>();
            foreach (SharedObjectState state in snapshot.objects)
            {
                present.Add(state.object_id);
                states[state.object_id] = state;
                if (!views.TryGetValue(state.object_id, out GameObject view))
                {
                    view = Instantiate(state.kind == "sphere" ? spherePrefab : cubePrefab, sharedRoot);
                    view.name = "Shared-" + state.object_id;
                    views.Add(state.object_id, view);
                }
                Pose pose = state.pose.ToUnity();
                view.transform.SetLocalPositionAndRotation(pose.position, pose.rotation);
                view.transform.localScale = new Vector3(state.pose.scale[0], state.pose.scale[1], state.pose.scale[2]);
            }
            foreach (string id in new List<string>(views.Keys))
                if (!present.Contains(id)) { Destroy(views[id]); views.Remove(id); states.Remove(id); }
        }
        public string Hit(Ray ray, float maxDistance = 10)
        {
            string closest = null;
            float distance = maxDistance;
            foreach (var entry in views)
            {
                Collider collider = entry.Value.GetComponent<Collider>();
                if (collider != null && collider.Raycast(ray, out RaycastHit hit, distance))
                { closest = entry.Key; distance = hit.distance; }
            }
            return closest;
        }
        public Transform FindView(string id) => views.TryGetValue(id, out var view) ? view.transform : null;
    }
}
