using System;
using UnityEngine;

namespace HoloSync
{
    [Serializable] public sealed class WirePose
    {
        public float[] position;
        public float[] rotation;
        public float[] scale;
        public static WirePose FromUnity(Pose globalPose, Vector3 size)
        {
            Vector3 p = SpatialConversion.ProtocolPosition(globalPose.position);
            Quaternion q = SpatialConversion.ProtocolRotation(globalPose.rotation);
            return new WirePose { position = new[] { p.x, p.y, p.z },
                rotation = new[] { q.x, q.y, q.z, q.w }, scale = new[] { size.x, size.y, size.z } };
        }
        public Pose ToUnity() => new Pose(
            SpatialConversion.ProtocolPosition(new Vector3(position[0], position[1], position[2])),
            SpatialConversion.ProtocolRotation(new Quaternion(rotation[0], rotation[1], rotation[2], rotation[3])));
    }
    [Serializable] public sealed class SharedObjectState
    {
        public string object_id, kind, creator, owner;
        public long revision;
        public WirePose pose;
    }
    [Serializable] public sealed class SceneMessage
    {
        public int protocol_version;
        public string type, request_id, message, session_id, frame_id;
        public long revision;
        public SharedObjectState[] objects;
        public SharedObjectState @object;
        public ColorSortOperation result;
    }
    [Serializable] public sealed class SceneCommand
    {
        public int protocol_version = 1;
        public string type, request_id, device_id, object_id, kind = "cube";
        public long expected_revision;
        public WirePose pose;
        // Color-sort task channel shares this transport; these fields never
        // authorize spatial writes or real robot motion.
        public string color_sort_session_id, color, operation_id, decision, verdict, reason;
        public float confidence;
    }
}
