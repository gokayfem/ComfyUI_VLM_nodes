# HTML templates and prose keep consecutive attributes and sentences together.
# ruff: noqa: E501
import json
import re
import shutil
from pathlib import Path

from layout import E, accent, blob, copy, detail, font, gh, home, link, out, poster
from PIL import Image, ImageDraw

# Node connections from the Grounding DINO API example.
im = Image.new("RGB", (1400, 1020), "#203638")
d = ImageDraw.Draw(im)
for x in range(0, 1400, 34):
    for y in range(0, 1020, 34):
        d.ellipse((x, y, x + 3, y + 3), fill="#43605f")
for x, y, X, Y, c in [
    (700, 290, 700, 370, accent),
    (650, 508, 470, 625, accent),
    (750, 508, 930, 625, "#ecb780"),
]:
    d.line([(x, y), (x, (y + Y) / 2), (X, (y + Y) / 2), (X, Y)], fill=c, width=6)


def node(cx, y, w, title, tag, c):
    x = cx - w / 2
    d.rounded_rectangle((x, y + 9, x + w, y + 147), 19, fill="#14282b")
    d.rounded_rectangle((x, y, x + w, y + 138), 19, fill="#314d50", outline=c, width=3)
    d.text((cx, y + 32), tag, fill=c, anchor="mm", font=font(24))
    d.text((cx, y + 88), title, fill="white", anchor="mm", font=font(38))
    d.ellipse((cx - 9, y - 9, cx + 9, y + 9), fill=c)


node(700, 152, 390, "Load Image", "01   /   INPUT", accent)
node(700, 370, 550, "Grounding DINO Tiny", "02   /   DETECTION", accent)
node(470, 625, 398, "Preview Image", "03   /   OVERLAY", accent)
node(930, 625, 398, "View Text", "04   /   JSON", "#ecb780")
art = poster("detection", im)


def title_card(key, title, kind):
    if key == "grounding_dino_image_api":
        return art
    cover = Image.new("RGB", (1200, 630), "#183134")
    pen = ImageDraw.Draw(cover)
    pen.text((58, 54), "COMFYUI VLM NODES   /   " + kind.upper(), font=font(26), fill=accent)
    line = ""
    y = 190
    face = font(54)
    for word in title.split():
        if pen.textlength(line + word, font=face) > 1060:
            pen.text((55, y), line, font=face, fill="white")
            y += 70
            line = ""
        line += word + " "
    pen.text((55, y), line, font=face, fill="white")
    pen.text((58, 540), "Gökay Aydoğan   /   @gokayfem", font=font(25), fill=accent)
    return poster(key, cover, 1200)


data = {
    "grounding_dino_image_api": (
        "Detect objects by name",
        "Find people, dogs or bicycles with Grounding DINO Tiny. Preview the boxes and read the structured detections.",
    ),
    "sam2_video_tracking_api": (
        "Track an object through video",
        "Seed SAM2.1 with a detection, propagate the mask over a short clip and inspect the track report.",
    ),
    "simple_llava": (
        "Ask LLaVA about an image",
        "Load a local LLaVA model, its matching projector and an image. Edit the text prompt before sampling.",
    ),
    "auto_prompt_generation": (
        "Generate an image prompt",
        "Build a prompt with LLaVA, keyword extraction and text suggestions.",
    ),
    "img2music_workflow_gokay": (
        "Generate audio from an image",
        "Connect LLaVA image understanding to AudioLDM2 generation and playback.",
    ),
    "text_toolkit_api": (
        "Extract and format text",
        "Extract fields from JSON, clean text and render a reusable template.",
    ),
    "vla_http_policy_safety_api": (
        "Inspect a robotics policy response",
        "Check an HTTP policy result against an embodiment profile. Use an isolated test environment without connected hardware.",
    ),
    "moondream3_preview_svg_segment_api": (
        "Segment an object as SVG",
        "Generate a native SVG path and inspect the foreground mask. Review the model license and isolated runtime requirements first.",
    ),
    "moondream31_video_detect_api": (
        "Detect objects with Moondream",
        "Load video frames for Moondream 3.1 detection. Review the model license and isolated runtime requirements first.",
    ),
    "sam3_core_adapter_blueprint_api": (
        "Read SAM3.1 tracks",
        "Convert core SAM3 tracking output into VLM tracks. Requires compatible core nodes and the licensed SAM3.1 checkpoint.",
    ),
    "video_temporal_reasoning_api": (
        "Reason over a video",
        "Inspect the selected frames and the temporal reasoning output from a video clip.",
    ),
    "vlm_performance_preflight_api": (
        "Plan a video batch",
        "Preview sampled frames, timestamps and pixel budget before connecting a vision model.",
    ),
}
files = {f.stem: f for f in Path("examples").rglob("*.json")}
used = {}
for key in dict.fromkeys(list(data) + list(files)):
    path = files[key]
    graph = json.loads(path.read_text())
    canvas = "nodes" in graph
    types = sorted(
        {n["type"] for n in graph["nodes"]} if canvas else {n["class_type"] for n in graph.values()}
    )
    title, desc = data.get(key, (key.replace("_", " ").title(), ", ".join(types)))
    for t in types:
        used.setdefault(t, []).append((key, title))
    shutil.copy(path, out / path.name)
    button = link("Download JSON", path.name, True, "download") + link("Source ↗", blob + str(path))
    instructions = (
        "Drop the downloaded JSON onto the ComfyUI canvas. These older exports may need updated loaders, local model paths and custom nodes."
        if canvas
        else "This file is for the ComfyUI API. Use the parsed graph as the value of the prompt field in a POST to /prompt. The canvas requires a frontend workflow file."
    )
    guide = path.parent / "README.md"
    body = f'''<h2>Run locally</h2><ol><li>Install the pack with ComfyUI Manager and restart ComfyUI. Review the <a href="{gh}#install">setup</a> and <a href="{blob}COMPATIBILITY.md">compatibility notes</a>.</li>
      <li>Check the node IDs below against /object_info. Supply any required checkpoints and replace example filenames with your own files in ComfyUI/input.</li><li>{instructions}</li></ol>'''
    if guide.exists():
        body += link("Workflow requirements ↗", blob + str(guide))
    body += (
        "<h2>Nodes in this graph</h2><ul>"
        + "".join("<li><code>" + E(t) + "</code></li>" for t in types)
        + "</ul>"
    )
    body += (
        '<details><summary>Inspect JSON</summary><pre style="overflow:auto;max-height:480px">'
        + E(json.dumps(graph, indent=2))
        + "</pre></details>"
    )
    detail(
        key,
        title,
        "Canvas workflow" if canvas else "API graph",
        desc,
        title_card(key, title, "Canvas workflow" if canvas else "API graph"),
        body,
        button,
        keywords=" ".join(types),
    )
readme = Path("README.md").read_text().split("## Node reference\n")[1].split("## Install\n")[0]
count = 0
for section in readme.split("### ")[1:]:
    heading = section.splitlines()[0]
    summary = (
        section.partition("\n")[2].partition("| Node")[0].replace("*", "").replace("`", "").strip()
    )
    for title, nodeid, outputs in re.findall(r"^\| (.*?) \| `([^`]+)` \| (.*?) \|$", section, re.M):
        key = "node-" + re.sub("[^A-Za-z0-9_-]+", "-", nodeid)
        desc = f"{heading} · {nodeid}"
        body = (
            "<h2>Outputs</h2><code>"
            + E(outputs.replace("`", ""))
            + "</code><h2>"
            + E(heading)
            + "</h2><p>"
            + E(summary)
            + "</p>"
        )
        if nodeid in used:
            body += (
                '<h2>Examples</h2><div class="actions">'
                + "".join(link(t, k + ".html") for k, t in used[nodeid])
                + "</div>"
            )
        detail(
            key,
            title,
            "Node reference",
            desc,
            title_card(key, title, "Node reference"),
            body,
            copy("Copy node ID", nodeid) + link("Documentation ↗", gh + "#node-reference"),
            keywords=outputs,
        )
        count += 1
assert count == int(re.search(r"All (\d+) documented", readme)[1])
home(
    f"Find {count} documented node IDs and {len(files)} downloadable workflows for image, video, text and audio. Each example lists its format and required nodes.",
    "Nodes and workflows",
    "grounding_dino_image_api",
    link("Install in ComfyUI ↗", "https://registry.comfy.org/nodes/comfyui_vlm_nodes", True)
    + link("Setup guide ↗", gh + "#install"),
    before='<p>For papers and diagrams, visit <a href="https://gokayfem.github.io/awesome-vlm-architectures/">VLM Architectures</a>.</p>',
    compact=True,
)
