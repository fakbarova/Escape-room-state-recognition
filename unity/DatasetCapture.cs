using System.Collections;
using System.Collections.Generic;
using System.IO;
using UnityEngine;

/// Automatic data generator. Enter Play mode (in the Unity Editor on PC, not on the Quest).
/// For each StateTarget it randomly opens/closes the object, places a camera at a random
/// position that can actually see it, renders a frame, and writes the image + a JSON line
/// with the label and 2D bounding box. Labels come from the game itself, so no manual labelling.
///
/// Run the scene twice: lightScale = 1 with lightingLabel = "normal", then lightScale = 0.15
/// with lightingLabel = "dark". Use a SEPARATE Camera (not the VR rig camera).
public class DatasetCapture : MonoBehaviour
{
    [System.Serializable]
    class Record
    {
        public string image;
        public string object_class;
        public string state;
        public int[] bbox;
        public string room;
        public string lighting;
        public string instance;
    }

    public Camera cam;
    public string outDir = "CaptureOutput";
    public int width = 640;
    public int height = 480;
    public int framesPerTarget = 40;

    [Header("Lighting condition (set before pressing Play)")]
    public string lightingLabel = "normal";
    [Range(0.02f, 2f)] public float lightScale = 1f;

    [Header("Camera placement")]
    public Vector2 distanceRange = new Vector2(1.2f, 3.5f);
    public Vector2 heightRange = new Vector2(1.0f, 1.9f);
    public float minBoxAreaFraction = 0.02f;
    public int maxTriesPerFrame = 30;

    StateTarget[] targets;
    int counter;

    void Start()
    {
        if (cam == null) cam = Camera.main;
        targets = FindObjectsOfType<StateTarget>();
        Directory.CreateDirectory(Path.Combine(outDir, "frames"));
        ScaleLights(lightScale);
        StartCoroutine(Run());
    }

    void ScaleLights(float s)
    {
        foreach (var l in FindObjectsOfType<Light>()) l.intensity *= s;
        RenderSettings.ambientIntensity *= s;
    }

    IEnumerator Run()
    {
        string annPath = Path.Combine(outDir, "annotations.jsonl");
        foreach (var t in targets)
        {
            int saved = 0;
            while (saved < framesPerTarget)
            {
                t.SetOpen(Random.value < 0.5f);
                yield return null; // let physics/animations settle one frame
                if (TryPlaceCamera(t, out int[] box))
                {
                    string rel = "frames/" + counter.ToString("D6") + ".png";
                    SaveFrame(Path.Combine(outDir, rel));
                    var rec = new Record
                    {
                        image = rel, object_class = t.objectClass, state = t.StateName(),
                        bbox = box, room = t.roomName, lighting = lightingLabel, instance = t.name
                    };
                    File.AppendAllText(annPath, JsonUtility.ToJson(rec) + "\n");
                    counter++; saved++;
                }
                else
                {
                    // Could not find a clear view; skip this target after repeated failure.
                    saved += framesPerTarget / 10 + 1;
                }
            }
        }
        Debug.Log("DatasetCapture finished: " + counter + " frames in " + Path.GetFullPath(outDir));
    }

    bool TryPlaceCamera(StateTarget t, out int[] box)
    {
        box = null;
        Bounds b = t.GetBounds();
        for (int i = 0; i < maxTriesPerFrame; i++)
        {
            float ang = Random.Range(0f, 360f) * Mathf.Deg2Rad;
            float dist = Random.Range(distanceRange.x, distanceRange.y);
            Vector3 pos = new Vector3(b.center.x + Mathf.Cos(ang) * dist,
                                      Random.Range(heightRange.x, heightRange.y),
                                      b.center.z + Mathf.Sin(ang) * dist);
            if (Physics.CheckSphere(pos, 0.25f)) continue; // inside geometry

            cam.transform.position = pos;
            cam.transform.LookAt(b.center);

            // Line of sight: the first thing hit must belong to the target.
            Vector3 dir = b.center - pos;
            if (Physics.Raycast(pos, dir.normalized, out RaycastHit hit, dir.magnitude + 0.5f))
            {
                if (!hit.collider.transform.IsChildOf(t.transform) && !t.transform.IsChildOf(hit.collider.transform)
                    && (t.mover == null || !hit.collider.transform.IsChildOf(t.mover)))
                    continue;
            }
            if (ProjectBox(b, out box)) return true;
        }
        return false;
    }

    bool ProjectBox(Bounds b, out int[] box)
    {
        box = null;
        Vector3 c = b.center, e = b.extents;
        float minX = float.MaxValue, minY = float.MaxValue, maxX = float.MinValue, maxY = float.MinValue;
        for (int i = 0; i < 8; i++)
        {
            Vector3 corner = c + new Vector3((i & 1) == 0 ? -e.x : e.x, (i & 2) == 0 ? -e.y : e.y, (i & 4) == 0 ? -e.z : e.z);
            Vector3 sp = cam.WorldToScreenPoint(corner);
            if (sp.z <= 0.05f) return false; // behind the camera
            float x = sp.x * width / cam.pixelWidth;
            float y = height - sp.y * height / cam.pixelHeight; // image origin is top-left
            minX = Mathf.Min(minX, x); maxX = Mathf.Max(maxX, x);
            minY = Mathf.Min(minY, y); maxY = Mathf.Max(maxY, y);
        }
        float fullArea = (maxX - minX) * (maxY - minY);
        float cx1 = Mathf.Clamp(minX, 0, width), cx2 = Mathf.Clamp(maxX, 0, width);
        float cy1 = Mathf.Clamp(minY, 0, height), cy2 = Mathf.Clamp(maxY, 0, height);
        float clippedArea = (cx2 - cx1) * (cy2 - cy1);
        if (fullArea <= 0f || clippedArea / fullArea < 0.8f) return false;       // mostly off-screen
        if (clippedArea / (width * height) < minBoxAreaFraction) return false;   // too small
        box = new[] { (int)cx1, (int)cy1, (int)cx2, (int)cy2 };
        return true;
    }

    void SaveFrame(string path)
    {
        var rt = new RenderTexture(width, height, 24);
        cam.targetTexture = rt;
        cam.Render();
        RenderTexture.active = rt;
        var tex = new Texture2D(width, height, TextureFormat.RGB24, false);
        tex.ReadPixels(new Rect(0, 0, width, height), 0, 0);
        tex.Apply();
        cam.targetTexture = null;
        RenderTexture.active = null;
        File.WriteAllBytes(path, tex.EncodeToPNG());
        Destroy(rt);
        Destroy(tex);
    }
}
