//! GPU wiring of the Virtual Texture page cache: `prepare_vt_tile` +
//! `PageCache` + `decode_tile`. Skips when the reference michel set or a
//! Vulkan device is missing, like the other GPU tests.

use weft::data::michel_available;
use weft::latent::LatentSet;
use weft::mlp::Mlp;
use weft_vk::{Backend, GpuDecoder, OutputDtype, PageCache, PageKey, Request, TileSpec};

#[test]
fn vt_page_cache_decodes_evicts_and_reuses_gpu_pages() {
    if !michel_available() {
        eprintln!("skipping: michel reference data missing (run tools/fetch-data.sh)");
        return;
    }
    let gpu = match GpuDecoder::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("skipping: no usable Vulkan device: {e}");
            return;
        }
    };
    let dir = weft::data::michel_dir().join("bc1_mip");
    let (latents, mlp) = LatentSet::open_with_mlp(&dir, 0).unwrap();
    let spec = TileSpec::VT_128_B4;
    let mut job = gpu
        .prepare_vt_tile(
            &latents,
            &mlp,
            0,
            latents.base_width,
            latents.base_height,
            spec,
            Backend::Auto,
            OutputDtype::Unorm8,
        )
        .unwrap();

    // Two 136x136x16 pages fit; the third distinct tile evicts the first.
    let page_bytes = spec.physical_size() as usize * spec.physical_size() as usize * 16;
    let mut cache = PageCache::new(spec, 16, 1, 2 * page_bytes as u64);
    assert_eq!(cache.slot_count(), 2);
    let keys = [PageKey::new(0, 10, 7), PageKey::new(0, 11, 7), PageKey::new(0, 10, 8)];
    let mut pages = Vec::new();
    for (i, &key) in keys.iter().enumerate() {
        let request = cache
            .request(key, || Ok(job.decode_tile(key.x, key.y, spec)?))
            .unwrap();
        match request {
            Request::Miss { slot, evicted } => {
                let expected_slot = if i < 2 { i } else { 0 }; // slot 0 is least recently used
                assert_eq!(slot, Some(expected_slot));
                assert_eq!(evicted, (i == 2).then_some(keys[0]));
            }
            other => panic!("unexpected {other:?}"),
        }
        pages.push(cache.peek(key).unwrap().to_vec());
        assert_eq!(pages[i].len(), page_bytes);
    }
    let stats = cache.stats();
    assert_eq!((stats.hits, stats.misses, stats.decodes, stats.evictions), (0, 3, 3, 1));
    assert!(!cache.contains(keys[0]));
    assert!(cache.contains(keys[1]) && cache.contains(keys[2]));

    // A hit returns the same bytes without a new decode.
    let again = cache.request(keys[1], || panic!("hit must not decode")).unwrap();
    assert_eq!(again, Request::Hit { slot: 1 });
    assert_eq!(cache.peek(keys[1]).unwrap(), &pages[1][..]);
    assert_eq!(cache.stats().hits, 1);
    assert_eq!(cache.stats().decodes, 3);

    // Re-decoding the evicted tile through the same job reproduces its bytes:
    // the tile decode is stateless across origins.
    let redecoded = job.decode_tile(keys[0].x, keys[0].y, spec).unwrap();
    assert_eq!(redecoded, pages[0], "re-decoded page changed bytes");
}
