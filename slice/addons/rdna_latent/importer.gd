@tool
extends EditorImportPlugin

func _get_importer_name() -> String:
	return "rdna_latent.tsncx"

func _get_visible_name() -> String:
	return "RdnaLatent Bundle"

func _get_recognized_extensions() -> PackedStringArray:
	return PackedStringArray(["tsncx"])

func _get_save_extension() -> String:
	return "res"

func _get_resource_type() -> String:
	return "Resource"

func _get_priority() -> float:
	return 1.0

func _get_preset_count() -> int:
	return 1

func _get_preset_name(_preset_index: int) -> String:
	return "Default"

func _get_import_options(_path: String, _preset_index: int) -> Array[Dictionary]:
	return []

func _find_rdtx() -> String:
	var env := OS.get_environment("RDTX")
	if env != "" and FileAccess.file_exists(env):
		return env
	var project := ProjectSettings.globalize_path("res://")
	var candidate := project.path_join("../target/release/rdtx").simplify_path()
	if FileAccess.file_exists(candidate):
		return candidate
	return "rdtx"

const RdnaBundle = preload("res://addons/rdna_latent/rdna_latent_bundle.gd")

func _import(source_file: String, save_path: String, _options: Dictionary, _platform_variants: Array[String], _gen_files: Array[String]) -> Error:
	var rdtx := _find_rdtx()
	var out_dir := ProjectSettings.globalize_path("res://.godot/rdna_tmp")
	DirAccess.make_dir_recursive_absolute(out_dir)
	var name := source_file.get_file().get_basename()
	var tmp := out_dir.path_join(name + ".rlgk")
	var args := PackedStringArray(["godot-export", ProjectSettings.globalize_path(source_file), tmp])
	var output: Array = []
	var code := OS.execute(rdtx, args, output, true)
	if code != 0 or not FileAccess.file_exists(tmp):
		push_error("rdna-latent: rdtx godot-export failed for %s: %s" % [source_file, str(output)])
		return ERR_CANT_CREATE
	var bundle = RdnaBundle.new()
	bundle.data = FileAccess.get_file_as_bytes(tmp)
	var err := ResourceSaver.save(bundle, save_path + ".res")
	DirAccess.remove_absolute(tmp)
	return err
