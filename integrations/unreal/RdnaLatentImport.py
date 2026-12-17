# Unreal Editor Python: import the DDS cache written by `rdtx dds-cache --flip-normal-y` and apply
# the settings from `<material>_settings.json` (sRGB, TC_Normalmap, TC_Masks, TC_Grayscale).
# Prototype: Unreal is not installed on the build machine, so this was not run in-editor.
#
# Usage (Unreal Editor with Python Editor Script Plugin enabled):
#   UnrealEditor-Cmd MyProject.uproject -run=pythonscript -script="integrations/unreal/RdnaLatentImport.py"
# or from the editor Python console:
#   import RdnaLatentImport; RdnaLatentImport.import_library(r"D:/out", "/Game/RdnaLatent")

import glob
import json
import os

import unreal


def import_library(dds_root, content_root="/Game/RdnaLatent"):
    tasks = []
    settings = {}
    for mat in sorted(os.listdir(dds_root)):
        dds_dir = os.path.join(dds_root, mat, "dds")
        if not os.path.isdir(dds_dir):
            continue
        cfg = {}
        cfg_path = os.path.join(dds_dir, f"{mat}_settings.json")
        if os.path.exists(cfg_path):
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        for dds in sorted(glob.glob(os.path.join(dds_dir, "*.dds"))):
            name = os.path.basename(dds)[:-4]
            map_name = name[len(mat) + 1 :] if name.startswith(mat + "_") else name
            task = unreal.AssetImportTask()
            task.filename = dds
            task.destination_path = f"{content_root}/{mat}"
            task.destination_name = map_name
            task.replace_existing = True
            task.automated = True
            task.save = True
            tasks.append(task)
            settings[f"{content_root}/{mat}/{map_name}"] = cfg.get("maps", {}).get(map_name, {})
    if not tasks:
        unreal.log_warning("RdnaLatentImport: no DDS files found in " + dds_root)
        return
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks(tasks)
    for path, s in settings.items():
        asset = unreal.EditorAssetLibrary.load_asset(path)
        if not asset:
            continue
        try:
            if "srgb" in s:
                asset.set_editor_property("srgb", bool(s["srgb"]))
            comp = s.get("compression")
            if comp:
                asset.set_editor_property("compression_settings", getattr(unreal.TextureCompressionSettings, comp))
            unreal.EditorAssetLibrary.save_loaded_asset(asset)
        except Exception as exc:  # property names differ between engine versions
            unreal.log_warning(f"RdnaLatentImport: could not configure {path}: {exc}")
    unreal.log(f"RdnaLatentImport: imported {len(tasks)} textures into {content_root}")


if __name__ == "__main__":
    root = os.environ.get("RDNA_LATENT_DDS_ROOT", "")
    if root:
        import_library(root)
