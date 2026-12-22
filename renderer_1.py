import json
from pathlib import Path
from core.schemas import SceneManifest
from core.renderer import render_scenes

def build_from_manifest(manifest_path: Path, assets_dir: Path, out_mp4: Path):
    manifest = SceneManifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))

    scenes_for_renderer = []
    for scene in manifest.scenes:
        # Match scene_01.png / scene_01.mp3 naming convention
        img = assets_dir / f"scene_{scene.scene_id:02d}.png"
        aud = manifest_path.parent / f"scene_{scene.scene_id:02d}.mp3"
        scenes_for_renderer.append({"image": img, "audio": aud})

    render_scenes(
        scenes=scenes_for_renderer,
        out_mp4=out_mp4,
        srt_path=manifest_path.parent / "captions.srt",
        burn_subs=False,  # Toggle True for Shorts hardsubs
    )
