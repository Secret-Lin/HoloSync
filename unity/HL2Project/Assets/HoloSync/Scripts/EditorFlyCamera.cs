using UnityEngine;
using UnityEngine.InputSystem;

namespace HoloSync.HL2
{
    public sealed class EditorFlyCamera : MonoBehaviour
    {
        private void Update()
        {
            if (!Application.isEditor || Keyboard.current == null) return;
            var keys = Keyboard.current;
            Vector3 movement = new Vector3((keys.dKey.isPressed ? 1 : 0) - (keys.aKey.isPressed ? 1 : 0),
                (keys.eKey.isPressed ? 1 : 0) - (keys.qKey.isPressed ? 1 : 0), (keys.wKey.isPressed ? 1 : 0) - (keys.sKey.isPressed ? 1 : 0));
            transform.Translate(movement * Time.unscaledDeltaTime);
            if (Mouse.current != null && Mouse.current.rightButton.isPressed)
            {
                Vector2 delta = Mouse.current.delta.ReadValue() * .1f;
                transform.rotation = Quaternion.Euler(transform.eulerAngles.x - delta.y, transform.eulerAngles.y + delta.x, 0);
            }
        }
    }
}
