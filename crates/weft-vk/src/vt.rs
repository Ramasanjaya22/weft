//! Virtual Texture page cache: a fixed-capacity atlas of decoded
//! [`TileSpec`] pages with an LRU replacement policy.
//!
//! The cache owns the atlas bytes (host memory laid out as
//! `slot_count` pages, each `physical_size()^2 * channels * bytes_per_channel`)
//! and decides which page lives in which slot. Decoding is delegated to a
//! caller-supplied closure, normally [`crate::Job::decode_tile`], so the same
//! bookkeeping works with the GPU tile path and with a test stub.
//!
//! A page is a 128x128 logical tile plus a 4-texel border halo (`136x136` for
//! [`TileSpec::VT_128_B4`]). With `OutputDtype::Unorm8` the GPU tile decode
//! produces 16 UNORM8 channels per texel, i.e. four RGBA8 planes per page
//! (`136 * 136 * 16 = 295,936` bytes); the cache treats a page as opaque bytes.

use crate::{Result, TileSpec};

/// Identity of one Virtual Texture page.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PageKey {
    /// Mip level the page was decoded from.
    pub mip: u32,
    /// Tile column in the mip.
    pub x: u32,
    /// Tile row in the mip.
    pub y: u32,
}

impl PageKey {
    /// Convenience constructor.
    pub const fn new(mip: u32, x: u32, y: u32) -> Self {
        Self { mip, x, y }
    }
}

/// Result of one [`PageCache::request`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Request {
    /// The page was already resident in `slot`; no decode happened.
    Hit { slot: usize },
    /// The page was decoded and installed in `slot`, or `None` when the cache
    /// holds zero pages (a no-cache run).
    Miss { slot: Option<usize>, evicted: Option<PageKey> },
}

impl Request {
    /// True when a decode was needed.
    pub fn is_miss(self) -> bool {
        matches!(self, Request::Miss { .. })
    }

    /// Slot the page ended up in, if any.
    pub fn slot(self) -> Option<usize> {
        match self {
            Request::Hit { slot } => Some(slot),
            Request::Miss { slot, .. } => slot,
        }
    }
}

/// Counters kept by the cache over its whole lifetime.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PageCacheStats {
    /// Requests served from a resident slot.
    pub hits: u64,
    /// Requests that required a decode.
    pub misses: u64,
    /// Pages decoded (equals `misses` unless a decode failed).
    pub decodes: u64,
    /// Residency changes that overwrote a previously resident page.
    pub evictions: u64,
}

impl PageCacheStats {
    /// Fraction of requests served from cache, `0.0` when there were none.
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits + self.misses;
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Slot {
    key: PageKey,
    last_used: u64,
}

/// Fixed-capacity LRU page cache over decoded Virtual Texture pages.
pub struct PageCache {
    tile: TileSpec,
    channels: usize,
    bytes_per_channel: usize,
    page_bytes: usize,
    slots: Vec<Option<Slot>>,
    atlas: Vec<u8>,
    tick: u64,
    stats: PageCacheStats,
}

impl PageCache {
    /// Create a cache holding up to `capacity_bytes` worth of pages. The page
    /// size is derived from `tile`, the channel count and the bytes per channel
    /// (`16` channels and `1` byte for `OutputDtype::Unorm8`).
    ///
    /// `capacity_bytes == 0` creates a cache that never stores a page: every
    /// request decodes and discards it, which is the no-cache baseline.
    pub fn new(tile: TileSpec, channels: usize, bytes_per_channel: usize, capacity_bytes: u64) -> Self {
        let phys = tile.physical_size() as usize;
        let page_bytes = phys * phys * channels * bytes_per_channel;
        assert!(page_bytes > 0, "page size must be non-zero");
        let slot_count = (capacity_bytes / page_bytes as u64) as usize;
        Self {
            tile,
            channels,
            bytes_per_channel,
            page_bytes,
            slots: vec![None; slot_count],
            atlas: vec![0u8; slot_count * page_bytes],
            tick: 0,
            stats: PageCacheStats::default(),
        }
    }

    /// Tile geometry the pages were decoded with.
    pub fn tile(&self) -> TileSpec {
        self.tile
    }

    /// Bytes in one cached page (border included).
    pub fn page_bytes(&self) -> usize {
        self.page_bytes
    }

    /// Number of pages the cache can hold.
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Bytes of atlas allocated for the cache.
    pub fn capacity_bytes(&self) -> usize {
        self.atlas.len()
    }

    /// Pages currently resident.
    pub fn resident_pages(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    /// Bytes currently occupied by resident pages.
    pub fn resident_bytes(&self) -> usize {
        self.resident_pages() * self.page_bytes
    }

    /// Channel count the cache was created for (16 for the weft 12-channel
    /// network padded to 16 lanes).
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Bytes per channel (`1` for `OutputDtype::Unorm8`).
    pub fn bytes_per_channel(&self) -> usize {
        self.bytes_per_channel
    }

    /// Lifetime counters.
    pub fn stats(&self) -> PageCacheStats {
        self.stats
    }

    /// Key currently stored in `slot`, if any.
    pub fn key_at(&self, slot: usize) -> Option<PageKey> {
        self.slots.get(slot).copied().flatten().map(|s| s.key)
    }

    /// Whether `key` is resident. Does not touch the LRU order.
    pub fn contains(&self, key: PageKey) -> bool {
        self.slots.iter().flatten().any(|s| s.key == key)
    }

    /// Raw page bytes for a resident key, without touching the LRU order.
    pub fn peek(&self, key: PageKey) -> Option<&[u8]> {
        let slot = self.slots.iter().position(|s| s.is_some_and(|s| s.key == key))?;
        Some(&self.atlas[slot * self.page_bytes..(slot + 1) * self.page_bytes])
    }

    /// Raw bytes of the page in `slot`.
    pub fn slot_bytes(&self, slot: usize) -> Option<&[u8]> {
        (slot < self.slots.len()).then(|| &self.atlas[slot * self.page_bytes..(slot + 1) * self.page_bytes])
    }

    /// The whole atlas buffer, `slot_count * page_bytes` bytes.
    pub fn atlas(&self) -> &[u8] {
        &self.atlas
    }

    /// Look up `key`; on a miss call `decode` to produce its `page_bytes`
    /// bytes, evicting the least recently used page when the cache is full.
    ///
    /// A failed decode is not installed and does not advance the LRU order;
    /// the miss is still counted so callers see the attempt.
    pub fn request<F>(&mut self, key: PageKey, decode: F) -> Result<Request>
    where
        F: FnOnce() -> Result<Vec<u8>>,
    {
        self.tick += 1;
        if let Some(slot) = self.slots.iter().position(|s| s.is_some_and(|s| s.key == key)) {
            self.slots[slot].as_mut().expect("matched a filled slot").last_used = self.tick;
            self.stats.hits += 1;
            return Ok(Request::Hit { slot });
        }

        self.stats.misses += 1;
        let target = if self.slots.is_empty() {
            None
        } else if let Some(slot) = self.slots.iter().position(|s| s.is_none()) {
            Some(slot)
        } else {
            // Least recently used page. `tick` is unique per request, so no tie.
            let slot = self
                .slots
                .iter()
                .enumerate()
                .filter_map(|(i, s)| s.map(|s| (i, s.last_used)))
                .min_by_key(|&(_, used)| used)
                .map(|(i, _)| i)
                .expect("a full cache has resident pages");
            Some(slot)
        };

        let bytes = decode()?;
        if bytes.len() != self.page_bytes {
            return Err(crate::Error::Message(format!(
                "decoded page is {} bytes, expected {} ({}x{} x {} channels x {} bytes)",
                bytes.len(),
                self.page_bytes,
                self.tile.physical_size(),
                self.tile.physical_size(),
                self.channels,
                self.bytes_per_channel
            )));
        }
        self.stats.decodes += 1;
        let evicted = match target {
            Some(slot) => {
                let evicted = self.slots[slot].map(|s| s.key);
                if evicted.is_some() {
                    self.stats.evictions += 1;
                }
                self.atlas[slot * self.page_bytes..(slot + 1) * self.page_bytes].copy_from_slice(&bytes);
                self.slots[slot] = Some(Slot {
                    key,
                    last_used: self.tick,
                });
                evicted
            }
            None => None,
        };
        Ok(Request::Miss {
            slot: target,
            evicted,
        })
    }

    /// Forget every page without releasing the atlas allocation.
    pub fn clear(&mut self) {
        for slot in &mut self.slots {
            *slot = None;
        }
        self.tick = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAGE: usize = 136 * 136 * 16;

    fn page(marker: u8) -> Vec<u8> {
        // First byte of the page carries the marker so eviction order can be observed.
        let mut bytes = vec![0u8; PAGE];
        bytes[0] = marker;
        bytes
    }

    #[test]
    fn vt_128_b4_page_is_136_squared_times_sixteen() {
        let cache = PageCache::new(TileSpec::VT_128_B4, 16, 1, 1024 * 1024);
        assert_eq!(cache.page_bytes(), 136 * 136 * 16);
        assert_eq!(cache.slot_count(), 1024 * 1024 / (136 * 136 * 16));
        assert_eq!(cache.capacity_bytes(), cache.slot_count() * cache.page_bytes());
    }

    #[test]
    fn lru_keeps_recent_pages_and_evicts_least_recent() {
        let mut cache = PageCache::new(TileSpec::VT_128_B4, 16, 1, 3 * PAGE as u64);
        assert_eq!(cache.slot_count(), 3);
        let keys: Vec<PageKey> = (0..4).map(|x| PageKey::new(0, x, 0)).collect();
        for (i, &k) in keys.iter().take(3).enumerate() {
            let r = cache.request(k, || Ok(page(i as u8))).unwrap();
            assert!(matches!(r, Request::Miss { slot: Some(s), evicted: None } if s == i));
        }
        // Touch page 0 so page 1 becomes the least recently used.
        let r = cache.request(keys[0], || panic!("hit must not decode")).unwrap();
        assert_eq!(r, Request::Hit { slot: 0 });
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(cache.stats().misses, 3);

        // Inserting page 3 evicts page 1 (slot 1) and installs page 3 there.
        let r = cache.request(keys[3], || Ok(page(9))).unwrap();
        assert_eq!(r, Request::Miss { slot: Some(1), evicted: Some(keys[1]) });
        assert_eq!(cache.stats().evictions, 1);
        assert_eq!(cache.stats().decodes, 4);
        assert!(!cache.contains(keys[1]));
        assert_eq!(cache.peek(keys[3]).unwrap()[0], 9);
        assert_eq!(cache.resident_pages(), 3);
        assert_eq!(cache.resident_bytes(), 3 * cache.page_bytes());
        assert_eq!(cache.key_at(1), Some(keys[3]));

        // Next miss evicts page 2 (keys[2] was never re-touched after keys[0]).
        let k4 = PageKey::new(0, 4, 0);
        let r = cache.request(k4, || Ok(page(4))).unwrap();
        assert_eq!(r, Request::Miss { slot: Some(2), evicted: Some(keys[2]) });
        assert!(cache.contains(keys[0]));
        assert!(cache.contains(keys[3]));
    }

    #[test]
    fn zero_capacity_cache_decodes_every_page_and_never_resident() {
        let mut cache = PageCache::new(TileSpec::VT_128_B4, 16, 1, 0);
        assert_eq!(cache.slot_count(), 0);
        let k = PageKey::new(0, 0, 0);
        let r = cache.request(k, || Ok(page(1))).unwrap();
        assert_eq!(r, Request::Miss { slot: None, evicted: None });
        assert!(!cache.contains(k));
        assert_eq!(cache.stats().misses, 1);
        assert_eq!(cache.stats().hits, 0);
        assert_eq!(cache.atlas().len(), 0);
    }

    #[test]
    fn wrong_size_and_failed_decode_are_not_installed() {
        let mut cache = PageCache::new(TileSpec::VT_128_B4, 16, 1, 136 * 136 * 16);
        let k = PageKey::new(0, 0, 0);
        assert!(cache.request(k, || Ok(vec![0u8; 4])).is_err());
        assert!(cache.request(k, || Err(crate::Error::Message("boom".into()))).is_err());
        assert!(!cache.contains(k));
        assert_eq!(cache.stats().decodes, 0);
        // A later good decode still fits in slot 0.
        let r = cache.request(k, || Ok(page(7))).unwrap();
        assert_eq!(r, Request::Miss { slot: Some(0), evicted: None });
        assert_eq!(cache.peek(k).unwrap()[0], 7);
        assert_eq!(cache.stats().misses, 3);
    }

    #[test]
    fn clear_keeps_allocation_but_drops_residency() {
        let mut cache = PageCache::new(TileSpec::VT_128_B4, 16, 1, 136 * 136 * 16);
        let k = PageKey::new(0, 0, 0);
        cache.request(k, || Ok(page(1))).unwrap();
        let cap = cache.capacity_bytes();
        cache.clear();
        assert_eq!(cache.resident_pages(), 0);
        assert_eq!(cache.capacity_bytes(), cap);
        assert_eq!(cache.stats().decodes, 1, "clear keeps lifetime counters");
    }
}
