extends Node3D

var rd: RenderingDevice
var size: int
var tex_base: RID
var tex_normal: RID
var tex_arm: RID

var _cam: Camera3D
var _angle := 0.0
var _frames := 0
var _times: Array[float] = []
const WARMUP := 40
const MEASURE := 240
var _decode_ms := 0.0
var _decode_runs := 0.0
var _vram_extra := 0
var _channels := ""
var _compute_ms := 0.0
var _upload_ms := 0.0
var _bytes_base: PackedByteArray
var _bytes_normal: PackedByteArray
var _bytes_arm: PackedByteArray

func _ready() -> void:
	rd = RenderingServer.create_local_rendering_device()
	if rd == null:
		push_error("no RenderingDevice (run with --rendering-driver vulkan and a display)")
		get_tree().quit(1)
		return
	var t0 := Time.get_ticks_usec()
	var args := _parse_rlgk("res://material.rlgk")
	_vram_extra = (args["net"] as PackedByteArray).size() + (args["lat"] as PackedByteArray).size() + (args["info"] as PackedByteArray).size()
	_decode_ms = _decode(args)
	print("compute_ms=%.3f transfer_ms=%.3f" % [_compute_ms, _upload_ms])
	_build_scene()
	Engine.max_fps = 0

func _parse_rlgk(path: String) -> Dictionary:
	var path_to_read := path
	var bundle_path := "res://material.weft" if ResourceLoader.exists("res://material.weft") else "res://material.tsncx"
	if path == "res://material.rlgk" and ResourceLoader.exists(bundle_path):
		var res: Resource = ResourceLoader.load(bundle_path)
		if res != null and res.get("data") != null:
			path_to_read = ""
	var all: PackedByteArray
	if path_to_read == "":
		var res2: Resource = ResourceLoader.load(bundle_path)
		all = res2.get("data")
	else:
		all = FileAccess.get_file_as_bytes(path)
	var sp := StreamPeerBuffer.new()
	sp.data_array = all
	sp.big_endian = false
	sp.seek(4) # magic RLGK
	var _ver := sp.get_u32()
	size = sp.get_u32()
	var n_mips := sp.get_u32()
	var depth := sp.get_u32()
	var outputs := sp.get_u32()
	var act := sp.get_u32()
	var n_latents := sp.get_u32()
	var chan_len := sp.get_u32()
	var chan_data: PackedByteArray = sp.get_data(chan_len)[1]
	_channels = chan_data.get_string_from_utf8()
	var net := PackedFloat32Array()
	var b := []
	var w := []
	for _l in 3:
		var rows := sp.get_u32()
		var cols := sp.get_u32()
		b.append(net.size())
		for _i in rows:
			net.append(sp.get_float())
		w.append(net.size())
		for _i in cols * rows:
			net.append(sp.get_float())
	var info := PackedInt32Array()
	for _lat in n_latents:
		sp.get_u32(); sp.get_u32(); sp.get_u32()
		for _i in n_mips * 3:
			info.append(sp.get_u32())
	for _lv in n_mips:
		for _lat in n_latents:
			for _k in 3:
				info.append(sp.get_u32())
	var lat := all.slice(sp.get_position())
	return {
		"net": net.to_byte_array(), "lat": lat, "info": info.to_byte_array(),
		"n_mips": n_mips, "depth": depth, "outputs": outputs, "act": act,
		"b0": b[0], "w0": w[0], "b1": b[1], "w1": w[1], "b2": b[2], "w2": w[2],
	}

func _decode(a: Dictionary) -> float:
	var net_buf := rd.storage_buffer_create((a["net"] as PackedByteArray).size(), a["net"])
	var lat_buf := rd.storage_buffer_create((a["lat"] as PackedByteArray).size(), a["lat"])
	var info_buf := rd.storage_buffer_create((a["info"] as PackedByteArray).size(), a["info"])
	var fmt := RDTextureFormat.new()
	fmt.width = size
	fmt.height = size
	fmt.format = RenderingDevice.DATA_FORMAT_R8G8B8A8_UNORM
	fmt.texture_type = RenderingDevice.TEXTURE_TYPE_2D
	fmt.usage_bits = RenderingDevice.TEXTURE_USAGE_SAMPLING_BIT | RenderingDevice.TEXTURE_USAGE_STORAGE_BIT | RenderingDevice.TEXTURE_USAGE_CAN_COPY_FROM_BIT
	var view := RDTextureView.new()
	tex_base = rd.texture_create(fmt, view, [])
	tex_normal = rd.texture_create(fmt, view, [])
	tex_arm = rd.texture_create(fmt, view, [])

	var code := FileAccess.get_file_as_string("res://decode.glsl")
	var src := RDShaderSource.new()
	src.language = RenderingDevice.SHADER_LANGUAGE_GLSL
	src.source_compute = code
	var spirv: RDShaderSPIRV = rd.shader_compile_spirv_from_source(src)
	if spirv.compile_error_compute != "":
		push_error("decode shader: " + spirv.compile_error_compute)
		get_tree().quit(2)
		return 0.0
	var shader := rd.shader_create_from_spirv(spirv)
	var pipeline := rd.compute_pipeline_create(shader)

	var us: Array[RDUniform] = []
	var bufs := [net_buf, lat_buf, info_buf]
	for i in 3:
		var u := RDUniform.new()
		u.uniform_type = RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER
		u.binding = i
		u.add_id(bufs[i])
		us.append(u)
	var texs := [tex_base, tex_normal, tex_arm]
	for i in 3:
		var u := RDUniform.new()
		u.uniform_type = RenderingDevice.UNIFORM_TYPE_IMAGE
		u.binding = 3 + i
		u.add_id(texs[i])
		us.append(u)
	var uset := rd.uniform_set_create(us, shader, 0)

	var pc := PackedInt32Array([
		size, size, a["depth"], a["outputs"], a["act"],
		a["b0"], a["w0"], a["b1"], a["w1"], a["b2"], a["w2"], a["n_mips"],
	])
	var pc_bytes := pc.to_byte_array()
	var best := 1e9
	for _run in 3:
		var t0 := Time.get_ticks_usec()
		var cl := rd.compute_list_begin()
		rd.compute_list_bind_compute_pipeline(cl, pipeline)
		rd.compute_list_bind_uniform_set(cl, uset, 0)
		rd.compute_list_set_push_constant(cl, pc_bytes, pc_bytes.size())
		rd.compute_list_dispatch(cl, size / 8, size / 8, 1)
		rd.compute_list_end()
		rd.submit()
		rd.sync()
		var ms := (Time.get_ticks_usec() - t0) / 1000.0
		if ms < best:
			best = ms
	_compute_ms = best
	var tu := Time.get_ticks_usec()
	_bytes_base = rd.texture_get_data(tex_base, 0)
	_bytes_normal = rd.texture_get_data(tex_normal, 0)
	_bytes_arm = rd.texture_get_data(tex_arm, 0)
	_upload_ms = (Time.get_ticks_usec() - tu) / 1000.0
	rd.free_rid(uset)
	rd.free_rid(pipeline)
	rd.free_rid(shader)
	for b in bufs:
		rd.free_rid(b)
	for t in texs:
		rd.free_rid(t)
	return best

func _make_texture(bytes: PackedByteArray) -> ImageTexture:
	var img := Image.create_from_data(size, size, false, Image.FORMAT_RGBA8, bytes)
	img.generate_mipmaps()
	return ImageTexture.create_from_image(img)

func _build_scene() -> void:
	var env := Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color(0.02, 0.02, 0.025)
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.5, 0.5, 0.55)
	env.ambient_light_energy = 0.35
	var we := WorldEnvironment.new()
	we.environment = env
	add_child(we)

	var sun := DirectionalLight3D.new()
	sun.rotation_degrees = Vector3(-32, 52, 0)
	sun.light_energy = 2.2
	add_child(sun)

	var sh := Shader.new()
	sh.code = FileAccess.get_file_as_string("res://render.gdshader")
	var mat := ShaderMaterial.new()
	mat.shader = sh
	mat.set_shader_parameter("base_tex", _make_texture(_bytes_base))
	mat.set_shader_parameter("normal_tex", _make_texture(_bytes_normal))
	mat.set_shader_parameter("arm_tex", _make_texture(_bytes_arm))

	var mi := MeshInstance3D.new()
	var mesh := PlaneMesh.new()
	mesh.size = Vector2(2, 2)
	mi.mesh = mesh
	mi.rotation_degrees = Vector3(90, 0, 0)
	mi.material_override = mat
	add_child(mi)

	_cam = Camera3D.new()
	_cam.fov = 45
	_cam.position = Vector3(0, 0.15, 1.25)
	add_child(_cam)
	_cam.look_at(Vector3.ZERO)

func _process(delta: float) -> void:
	if _cam == null:
		return
	_angle += delta * 0.55
	_cam.position = Vector3(sin(_angle) * 0.32, 0.16 + 0.10 * cos(_angle * 0.7), 1.28)
	_cam.look_at(Vector3.ZERO)
	_frames += 1
	if _frames > WARMUP:
		_times.append(delta * 1000.0)
	if _times.size() >= MEASURE:
		_cam = null
		_finish()

func _percentile(sorted: Array, p: float) -> float:
	var i := int(round((sorted.size() - 1) * p))
	return sorted[clampi(i, 0, sorted.size() - 1)]

func _psnr(dec: PackedByteArray, src_path: String) -> float:
	var img := Image.load_from_file(src_path)
	img.convert(Image.FORMAT_RGB8)
	var src := img.get_data()
	var step := 8
	var mse := 0.0
	var n := 0
	for y in range(0, size, step):
		for x in range(0, size, step):
			var i := y * size + x
			for c in 3:
				var d := float(dec[i * 4 + c]) - float(src[i * 3 + c])
				mse += d * d
			n += 3
	var mean := mse / float(n)
	if mean <= 0.0:
		return 99.0
	return 10.0 * log(65025.0 / mean) / log(10.0)

func _finish() -> void:
	await RenderingServer.frame_post_draw
	DirAccess.make_dir_recursive_absolute(ProjectSettings.globalize_path("res://out"))
	var shot := get_viewport().get_texture().get_image()
	shot.save_png("res://out/frame.png")
	Image.create_from_data(size, size, false, Image.FORMAT_RGBA8, _bytes_base).save_png("res://out/base_dec.png")
	Image.create_from_data(size, size, false, Image.FORMAT_RGBA8, _bytes_normal).save_png("res://out/normal_dec.png")
	Image.create_from_data(size, size, false, Image.FORMAT_RGBA8, _bytes_arm).save_png("res://out/arm_dec.png")
	var psnr_base := _psnr(_bytes_base, "res://assets/brick_wall_001_diffuse_4k.jpg")
	var psnr_normal := _psnr(_bytes_normal, "res://assets/brick_wall_001_nor_gl_4k.jpg")
	var psnr_arm := _psnr(_bytes_arm, "res://assets/brick_wall_001_arm_4k.jpg")
	var sorted := _times.duplicate()
	sorted.sort()
	var avg := 0.0
	for t in _times:
		avg += t
	avg /= _times.size()
	var vram := 3 * size * size * 4 + _vram_extra
	var res := {
		"size": size,
		"channels": _channels,
		"compute_ms": snapped(_compute_ms, 0.001),
		"transfer_ms": snapped(_upload_ms, 0.001),
		"decode_ms": snapped(_compute_ms + _upload_ms, 0.001),
		"frame_ms_avg": snapped(avg, 0.001),
		"frame_ms_median": snapped(_percentile(sorted, 0.5), 0.001),
		"frame_ms_p95": snapped(_percentile(sorted, 0.95), 0.001),
		"frame_ms_p99": snapped(_percentile(sorted, 0.99), 0.001),
		"fps_avg": snapped(1000.0 / avg, 0.1),
		"psnr_base_db": snapped(psnr_base, 0.01),
		"psnr_normal_db": snapped(psnr_normal, 0.01),
		"psnr_arm_db": snapped(psnr_arm, 0.01),
		"psnr_sample_every": 8,
		"vram_bytes_textures": 3 * size * size * 4,
		"vram_bytes_network": _vram_extra,
		"vram_bytes_total": vram,
		"gpu": RenderingServer.get_video_adapter_name(),
	}
	var f := FileAccess.open("res://out/metrics.json", FileAccess.WRITE)
	f.store_string(JSON.stringify(res, "  "))
	f.close()
	print(JSON.stringify(res))
	get_tree().quit(0)
