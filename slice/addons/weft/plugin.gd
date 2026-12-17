@tool
extends EditorPlugin

const WeftImporterScript = preload("res://addons/weft/importer.gd")
var _importer: EditorImportPlugin

func _enter_tree() -> void:
	_importer = WeftImporterScript.new()
	add_import_plugin(_importer)

func _exit_tree() -> void:
	remove_import_plugin(_importer)
