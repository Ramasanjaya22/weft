//! Compress a small synthetic material on the GPU and check the bundle is a well-formed TSNC that
//! decodes. Skips (passes with a note) when no Vulkan device is available, as on CI runners.

use weft_encode::{compress, decompress, CompressOptions, Material, Preset};

#[test]
fn compressed_bundle_is_standard_tsnc_and_decodes() {
    let size = 64u32;
    let n = (size * size) as usize;
    let mut material = Material::new(size).unwrap();
    for c in 0..7u32 {
        let plane = (0..n)
            .map(|i| {
                let (x, y) = ((i % size as usize) as f32, (i / size as usize) as f32);
                0.5 + 0.4 * ((x * (c + 1) as f32 * 0.1).sin() * (y * 0.07 + c as f32).cos())
            })
            .collect();
        assert!(material.push(format!("ch{c}"), plane).unwrap());
    }
    let options = CompressOptions {
        iterations: Some(50),
        ..Default::default()
    };
    let bundle = match compress(&material, Preset::Low, &options) {
        Ok(b) => b,
        Err(e)
            if format!("{e:#}").to_lowercase().contains("vulkan")
                || format!("{e:#}").contains("compute queue") =>
        {
            weft::data::skip_test(&format!("no Vulkan device ({e:#})"));
            return;
        }
        Err(e) => panic!("{e:#}"),
    };
    let tsnc = bundle.tsnc().unwrap();
    // Decoders expect a multiple of three outputs; seven channels are padded to nine.
    assert_eq!(tsnc.output_channels(), 9);
    assert_eq!(bundle.channels.len(), 7);
    let d = decompress(&bundle.bytes, 0).unwrap();
    assert_eq!((d.width, d.height, d.channels), (size, size, 9));
    assert!(d.texels.iter().all(|v| v.is_finite()));
    // Padded outputs decode to exactly zero.
    assert!(d.texels.chunks(9).all(|t| t[7] == 0.0 && t[8] == 0.0));
}
