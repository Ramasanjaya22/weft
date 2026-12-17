@tool
extends EditorPlugin

const RdnaLatentImporterScript = preload("res://addons/rdna_latent/importer.gd")
var _importer: EditorImportPlugin

func _enter_tree() -> void:
	_importer = RdnaLatentImporterScript.new()
	add_import_plugin(_importer)

func _exit_tree() -> void:
	remove_import_plugin(_importer)
