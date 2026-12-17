# X post — weft v1.0.0-rc1

Video attached to the main post: `video/weft-41s.mp4` (41 s, 1920x1080, 38 MB).

## Main post

```text
4K material: 107 MB of PNG maps, or one 14.9 MB .weft file.

I wrote a neural texture codec in Rust + Vulkan: 6.36 ms to decode 4096²×16 channels on a 9060 XT. GPU output matches the CPU decoder to 0.0009. Encoder is deterministic.

MIT. 41s demo ↓
```

## Reply

```text
https://github.com/Ramasanjaya22/weft

Spec, conformance vector, Godot 4 demo. Measured on one RX 9060 XT. Unreal plugin is still a blind prototype.
```

## Alt text for the video

```text
41-second demo: 4K material 107 MB of PNG maps to one 14.9 MB .weft file, 6.36 ms GPU decode on an AMD RX 9060 XT, 5 of 6 textures beat the BC5 layout at equal bytes.
```
