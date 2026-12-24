//! GPU wiring of the Virtual Texture page cache: `prepare_vt_tile` +
//! `PageCache` + `decode_tile`. Skips when the reference michel set or a
//! Vulkan device is missing, like the other GPU tests.

use weft::data::michel_available;
use weft::latent::LatentSet;
use weft_vk::{Backend, GpuDecoder, OutputDtype, PageCache, PageKey, Plan, Request, TileSpec};

#[test]
fn vt_page_cache_decodes_evicts_and_reuses_gpu_pages() {
    if !michel_available() {
        weft::data::skip_test("michel reference data missing (run tools/fetch-data.sh)");
        return;
    }
    let gpu = match GpuDecoder::new() {
        Ok(g) => g,
        Err(e) => {
            weft::data::skip_test(&format!("no usable Vulkan device: {e}"));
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
    let keys = [
        PageKey::new(0, 10, 7),
        PageKey::new(0, 11, 7),
        PageKey::new(0, 10, 8),
    ];
    let mut pages = Vec::new();
    for (i, &key) in keys.iter().enumerate() {
        let request = cache
            .request(key, || job.decode_tile(key.x, key.y, spec))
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
    assert_eq!(
        (stats.hits, stats.misses, stats.decodes, stats.evictions),
        (0, 3, 3, 1)
    );
    assert!(!cache.contains(keys[0]));
    assert!(cache.contains(keys[1]) && cache.contains(keys[2]));

    // A hit returns the same bytes without a new decode.
    let again = cache
        .request(keys[1], || panic!("hit must not decode"))
        .unwrap();
    assert_eq!(again, Request::Hit { slot: 1 });
    assert_eq!(cache.peek(keys[1]).unwrap(), &pages[1][..]);
    assert_eq!(cache.stats().hits, 1);
    assert_eq!(cache.stats().decodes, 3);

    // Re-decoding the evicted tile through the same job reproduces its bytes:
    // the tile decode is stateless across origins.
    let redecoded = job.decode_tile(keys[0].x, keys[0].y, spec).unwrap();
    assert_eq!(redecoded, pages[0], "re-decoded page changed bytes");
}

/// The GPU-only path: pages decoded into a device-local atlas slot by one
/// batched submission must be byte-identical to the same tiles decoded with a
/// host readback, and the cache must install them without any host page bytes.
/// This is the per-frame path `vt_page_cache --atlas` measures.
#[test]
fn vt_page_atlas_matches_dispatch_readback_and_needs_no_host_pages() {
    if !michel_available() {
        weft::data::skip_test("michel reference data missing (run tools/fetch-data.sh)");
        return;
    }
    let gpu = match GpuDecoder::new() {
        Ok(g) => g,
        Err(e) => {
            weft::data::skip_test(&format!("no usable Vulkan device: {e}"));
            return;
        }
    };
    let dir = weft::data::michel_dir().join("bc1_mip");
    let (latents, mlp) = LatentSet::open_with_mlp(&dir, 0).unwrap();
    let spec = TileSpec::VT_128_B4;
    let page_bytes = spec.physical_size() as usize * spec.physical_size() as usize * 16;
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

    // Four slots, no host atlas: 4 * 295,936 B of device memory only.
    let mut cache = PageCache::new_gpu_atlas(spec, 16, 1, 4 * page_bytes as u64);
    let atlas = gpu
        .create_page_atlas(&job, cache.slot_count(), page_bytes as u64)
        .unwrap();
    assert_eq!(cache.atlas().len(), 0);

    let keys = [
        PageKey::new(0, 10, 7),
        PageKey::new(0, 11, 7),
        PageKey::new(0, 10, 8),
        PageKey::new(0, 12, 8),
    ];
    let mut batch = Vec::new();
    for &key in &keys {
        match cache.plan(key) {
            Plan::Miss {
                slot: Some(slot),
                evicted: None,
            } => batch.push((key.x, key.y, slot)),
            other => panic!("unexpected {other:?}"),
        }
    }
    let times = atlas.decode_batch(&mut job, spec, &batch).unwrap();
    assert!(times.gpu_ms.is_none_or(|g| g > 0.0));
    for (&key, &(_, _, slot)) in keys.iter().zip(&batch) {
        cache.commit_gpu(key, slot).unwrap();
    }
    assert_eq!(cache.resident_pages(), 4);
    assert_eq!(cache.stats().decodes, 4);

    // Each slot holds exactly what a dispatch + readback produces, and every
    // page is resident afterwards.
    for (&key, &(_, _, slot)) in keys.iter().zip(&batch) {
        let from_atlas = atlas.read_page(slot).unwrap();
        let from_host = job.decode_tile(key.x, key.y, spec).unwrap();
        assert_eq!(from_atlas.len(), page_bytes);
        assert_eq!(
            from_atlas, from_host,
            "atlas slot {slot} != dispatch readback"
        );
        assert_eq!(cache.plan(key), Plan::Hit { slot });
    }
    assert_eq!(cache.stats().hits, 4);

    // A budgeted frame that abandons its miss must leave the old page intact.
    let deferred = PageKey::new(0, 13, 8);
    let plan = cache.plan(deferred);
    assert!(matches!(
        plan,
        Plan::Miss {
            slot: Some(_),
            evicted: Some(_)
        }
    ));
    cache.abandon(deferred);
    assert!(!cache.contains(deferred));
    assert_eq!(cache.resident_pages(), 4);
    assert_eq!(cache.stats().evictions, 0);
}
