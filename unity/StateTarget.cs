using UnityEngine;

/// Attach to every object whose state you want to record (door pivot, drawer, coffin lid, flashlight).
/// It does NOT depend on the game's own door scripts: it just rotates a pivot between two poses.
/// In the Inspector: set the object to its CLOSED pose, press "Capture closed pose" (context menu),
/// then set it to its OPEN pose and press "Capture open pose".
public class StateTarget : MonoBehaviour
{
    [Tooltip("door | container | coffin_lid | flashlight")]
    public string objectClass = "door";
    [Tooltip("Must match the room names in configs/config.yaml, e.g. Room_3_Storage")]
    public string roomName = "Room_1_Start";

    [Tooltip("Transform that rotates when opened (e.g. DoorPivot_Room_1). Defaults to this object.")]
    public Transform mover;
    public Vector3 closedLocalEuler;
    public Vector3 openLocalEuler;

    [Tooltip("Optional: a Light toggled for flashlight (on = open).")]
    public Light toggleLight;

    [Tooltip("Renderers used to compute the 2D box. If empty, all child renderers are used.")]
    public Renderer[] renderers;

    public bool IsOpen { get; private set; }

    void Reset()
    {
        mover = transform;
        closedLocalEuler = transform.localEulerAngles;
        openLocalEuler = transform.localEulerAngles;
    }

    [ContextMenu("Capture closed pose")]
    void CaptureClosed() { if (mover == null) mover = transform; closedLocalEuler = mover.localEulerAngles; }

    [ContextMenu("Capture open pose")]
    void CaptureOpen() { if (mover == null) mover = transform; openLocalEuler = mover.localEulerAngles; }

    public void SetOpen(bool open)
    {
        IsOpen = open;
        if (mover == null) mover = transform;
        mover.localEulerAngles = open ? openLocalEuler : closedLocalEuler;
        if (toggleLight != null) toggleLight.enabled = open;
    }

    public string StateName()
    {
        if (objectClass == "flashlight") return IsOpen ? "on" : "off";
        return IsOpen ? "open" : "closed";
    }

    public Bounds GetBounds()
    {
        var rs = (renderers != null && renderers.Length > 0) ? renderers : GetComponentsInChildren<Renderer>();
        if (rs.Length == 0) return new Bounds(transform.position, Vector3.one * 0.5f);
        Bounds b = rs[0].bounds;
        for (int i = 1; i < rs.Length; i++) b.Encapsulate(rs[i].bounds);
        return b;
    }
}
