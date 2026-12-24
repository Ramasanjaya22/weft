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

use std::collections::HashMap;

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
    Miss {
        slot: Option<usize>,
        evicted: Option<PageKey>,
    },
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

/// What [`PageCache::plan`] decided for a key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plan {
    /// Resident: serve the request from this slot.
    Hit { slot: usize },
    /// Not resident. Fill `slot` (nothing when the cache holds zero pages),
    /// then call [`PageCache::commit_gpu`] (a GPU decode already wrote the
    /// slot) or [`PageCache::commit_bytes`], or [`PageCache::abandon`] to give
    /// the reservation back without installing anything.
    Miss {
        slot: Option<usize>,
        evicted: Option<PageKey>,
    },
    /// A previous `plan` reserved this key and nothing installed it yet.
    Pending { slot: Option<usize> },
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
    /// `key -> slot` for the resident pages: a hit is one hash lookup instead of
    /// a scan over every slot (a 128 MiB cache has 453 of them, and a 1440p
    /// frame requests ~126 pages).
    index: HashMap<PageKey, usize>,
    atlas: Vec<u8>,
    /// Keys reserved by [`PageCache::plan`] and not installed yet.
    pending: Vec<(PageKey, Option<usize>)>,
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
    pub fn new(
        tile: TileSpec,
        channels: usize,
        bytes_per_channel: usize,
        capacity_bytes: u64,
    ) -> Self {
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
            index: HashMap::with_capacity(slot_count),
            atlas: vec![0u8; slot_count * page_bytes],
            pending: Vec::new(),
            tick: 0,
            stats: PageCacheStats::default(),
        }
    }

    /// Like [`PageCache::new`], but keeps no host atlas: the cache tracks keys,
    /// slots and the LRU order only, and the page bytes live elsewhere (for
    /// example in a device-local [`crate::PageAtlas`] whose slot index matches).
    /// Saves `slot_count * page_bytes` of host RAM on a 128 MiB cache; use
    /// [`PageCache::commit_gpu`] to install a page, since there is nothing to
    /// copy bytes into.
    pub fn new_gpu_atlas(
        tile: TileSpec,
        channels: usize,
        bytes_per_channel: usize,
        capacity_bytes: u64,
    ) -> Self {
        let mut cache = Self::new(tile, channels, bytes_per_channel, capacity_bytes);
        cache.atlas = Vec::new();
        cache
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

    /// Bytes of pages the cache can hold (`slot_count * page_bytes`), whether
    /// or not a host atlas backs it.
    pub fn capacity_bytes(&self) -> usize {
        self.slots.len() * self.page_bytes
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
        self.index.contains_key(&key)
    }

    /// Raw page bytes for a resident key, without touching the LRU order.
    pub fn peek(&self, key: PageKey) -> Option<&[u8]> {
        let slot = *self.index.get(&key)?;
        self.slot_bytes(slot)
    }

    /// Raw bytes of the page in `slot`.
    pub fn slot_bytes(&self, slot: usize) -> Option<&[u8]> {
        (slot < self.slots.len() && !self.atlas.is_empty())
            .then(|| &self.atlas[slot * self.page_bytes..(slot + 1) * self.page_bytes])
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
        match self.plan(key) {
            Plan::Hit { slot } => Ok(Request::Hit { slot }),
            Plan::Pending { .. } => Err(crate::Error::Message(
                "page is already planned but not installed (finish it with commit_gpu/commit_bytes first)"
                    .to_string(),
            )),
            Plan::Miss { slot, evicted } => {
                let bytes = match decode() {
                    Ok(bytes) => bytes,
                    Err(e) => {
                        self.abandon(key);
                        return Err(e);
                    }
                };
                if let Err(e) = self.install(key, slot, Some(&bytes)) {
                    self.abandon(key);
                    return Err(e);
                }
                Ok(Request::Miss { slot, evicted })
            }
        }
    }

    /// Look `key` up and, on a miss, reserve the slot the page has to end up
    /// in. The caller fills that slot (host bytes through
    /// [`PageCache::commit_bytes`], a GPU decode straight into a matching
    /// [`crate::PageAtlas`] slot through [`PageCache::commit_gpu`]) or gives the
    /// reservation back with [`PageCache::abandon`], which is what a per-frame
    /// miss budget does when it decides to wait.
    ///
    /// Hits advance the LRU order here; misses count immediately, decodes and
    /// evictions only when the page is installed.
    pub fn plan(&mut self, key: PageKey) -> Plan {
        if let Some(&slot) = self.index.get(&key) {
            self.tick += 1;
            self.slots[slot]
                .as_mut()
                .expect("indexed slots are filled")
                .last_used = self.tick;
            self.stats.hits += 1;
            return Plan::Hit { slot };
        }
        if let Some(&(_, slot)) = self.pending.iter().find(|(k, _)| *k == key) {
            return Plan::Pending { slot };
        }
        self.tick += 1;
        self.stats.misses += 1;
        let slot = self.free_slot();
        let evicted = slot.and_then(|s| self.slots[s].map(|s| s.key));
        self.pending.push((key, slot));
        Plan::Miss { slot, evicted }
    }

    /// Install a page whose bytes a GPU decode already wrote into `slot`
    /// (typically through [`crate::PageAtlas::decode_batch`]). The cache keeps
    /// no host copy of it.
    pub fn commit_gpu(&mut self, key: PageKey, slot: usize) -> Result<()> {
        self.install(key, Some(slot), None)
    }

    /// Install a page from host bytes, evicting the least recently used page
    /// when the reserved slot is occupied.
    pub fn commit_bytes(&mut self, key: PageKey, bytes: &[u8]) -> Result<()> {
        let slot = self.reserved(key)?;
        self.install(key, slot, Some(bytes))
    }

    /// Give back the reservation [`PageCache::plan`] made for `key` without
    /// installing anything (used by a per-frame miss budget: the miss stays
    /// counted, no page is evicted).
    pub fn abandon(&mut self, key: PageKey) {
        self.pending.retain(|(k, _)| *k != key);
    }

    /// Keys planned but not installed yet.
    pub fn pending_pages(&self) -> usize {
        self.pending.len()
    }

    fn reserved(&self, key: PageKey) -> Result<Option<usize>> {
        self.pending
            .iter()
            .find(|(k, _)| *k == key)
            .map(|&(_, slot)| slot)
            .ok_or_else(|| {
                crate::Error::Message(format!(
                    "no reservation for {key:?}: call PageCache::plan first"
                ))
            })
    }

    /// A slot no other reservation holds: the first empty one, else the least
    /// recently used resident page. `None` once every slot is reserved, so a
    /// frame cannot reserve more pages than it has slots (the caller defers).
    fn free_slot(&self) -> Option<usize> {
        if self.slots.is_empty() {
            return None;
        }
        let reserved = |i: usize| self.pending.iter().any(|&(_, slot)| slot == Some(i));
        if let Some((i, _)) = self
            .slots
            .iter()
            .enumerate()
            .find(|&(i, s)| s.is_none() && !reserved(i))
        {
            return Some(i);
        }
        // Least recently used page. `tick` is unique per request, so no tie.
        self.slots
            .iter()
            .enumerate()
            .filter(|&(i, s)| s.is_some() && !reserved(i))
            .filter_map(|(i, s)| s.map(|s| (i, s.last_used)))
            .min_by_key(|&(_, used)| used)
            .map(|(i, _)| i)
    }

    fn install(&mut self, key: PageKey, slot: Option<usize>, bytes: Option<&[u8]>) -> Result<()> {
        let reserved = self.reserved(key)?;
        if slot != reserved {
            return Err(crate::Error::Message(format!(
                "slot {slot:?} does not match the reservation {reserved:?} for {key:?}"
            )));
        }
        if let Some(bytes) = bytes {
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
        }
        if bytes.is_some() && slot.is_some() && self.atlas.is_empty() {
            return Err(crate::Error::Message(
                "this cache keeps no host atlas (PageCache::new_gpu_atlas); install pages with commit_gpu"
                    .to_string(),
            ));
        }
        self.abandon(key);
        self.stats.decodes += 1;
        if let Some(slot) = slot {
            let evicted = self.slots[slot].map(|s| s.key);
            if let Some(evicted) = evicted {
                self.index.remove(&evicted);
                self.stats.evictions += 1;
            }
            if let Some(bytes) = bytes {
                self.atlas[slot * self.page_bytes..(slot + 1) * self.page_bytes]
                    .copy_from_slice(bytes);
            }
            self.slots[slot] = Some(Slot {
                key,
                last_used: self.tick,
            });
            self.index.insert(key, slot);
        }
        Ok(())
    }

    /// Forget every page without releasing the atlas allocation.
    pub fn clear(&mut self) {
        self.slots.fill(None);
        self.index.clear();
        self.pending.clear();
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
        assert_eq!(
            cache.capacity_bytes(),
            cache.slot_count() * cache.page_bytes()
        );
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
        let r = cache
            .request(keys[0], || panic!("hit must not decode"))
            .unwrap();
        assert_eq!(r, Request::Hit { slot: 0 });
        assert_eq!(cache.stats().hits, 1);
        assert_eq!(cache.stats().misses, 3);

        // Inserting page 3 evicts page 1 (slot 1) and installs page 3 there.
        let r = cache.request(keys[3], || Ok(page(9))).unwrap();
        assert_eq!(
            r,
            Request::Miss {
                slot: Some(1),
                evicted: Some(keys[1])
            }
        );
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
        assert_eq!(
            r,
            Request::Miss {
                slot: Some(2),
                evicted: Some(keys[2])
            }
        );
        assert!(cache.contains(keys[0]));
        assert!(cache.contains(keys[3]));
    }

    #[test]
    fn zero_capacity_cache_decodes_every_page_and_never_resident() {
        let mut cache = PageCache::new(TileSpec::VT_128_B4, 16, 1, 0);
        assert_eq!(cache.slot_count(), 0);
        let k = PageKey::new(0, 0, 0);
        let r = cache.request(k, || Ok(page(1))).unwrap();
        assert_eq!(
            r,
            Request::Miss {
                slot: None,
                evicted: None
            }
        );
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
        assert!(cache
            .request(k, || Err(crate::Error::Message("boom".into())))
            .is_err());
        assert!(!cache.contains(k));
        assert_eq!(cache.stats().decodes, 0);
        // A later good decode still fits in slot 0.
        let r = cache.request(k, || Ok(page(7))).unwrap();
        assert_eq!(
            r,
            Request::Miss {
                slot: Some(0),
                evicted: None
            }
        );
        assert_eq!(cache.peek(k).unwrap()[0], 7);
        assert_eq!(cache.stats().misses, 3);
    }

    #[test]
    fn gpu_atlas_cache_tracks_slots_without_host_bytes() {
        // A GPU-atlas cache keeps no page bytes; `commit_gpu` only records
        // residency, and `commit_bytes` refuses to pretend it copied anything.
        let mut cache = PageCache::new_gpu_atlas(TileSpec::VT_128_B4, 16, 1, 2 * PAGE as u64);
        assert_eq!(cache.slot_count(), 2);
        assert_eq!(cache.capacity_bytes(), 2 * PAGE);
        assert_eq!(cache.atlas().len(), 0, "no host atlas is allocated");
        let a = PageKey::new(0, 3, 4);
        assert_eq!(
            cache.plan(a),
            Plan::Miss {
                slot: Some(0),
                evicted: None
            }
        );
        assert!(
            cache.commit_bytes(a, &page(1)).is_err(),
            "host install needs a host atlas"
        );
        cache.abandon(a);
        assert_eq!(
            cache.plan(a),
            Plan::Miss {
                slot: Some(0),
                evicted: None
            }
        );
        cache.commit_gpu(a, 0).unwrap();
        assert_eq!(cache.plan(a), Plan::Hit { slot: 0 });
        assert_eq!(cache.resident_pages(), 1);
        assert_eq!(cache.resident_bytes(), PAGE);
        assert!(cache.peek(a).is_none(), "peek has nothing to return");
    }

    #[test]
    fn abandon_gives_the_slot_back_without_evicting() {
        let mut cache = PageCache::new(TileSpec::VT_128_B4, 16, 1, PAGE as u64);
        let resident = PageKey::new(0, 0, 0);
        cache.request(resident, || Ok(page(1))).unwrap();
        let deferred = PageKey::new(0, 1, 0);
        // Planning a miss against a full cache reserves the LRU slot...
        assert_eq!(
            cache.plan(deferred),
            Plan::Miss {
                slot: Some(0),
                evicted: Some(resident)
            }
        );
        // ...but a budget-deferred page must not count a decode or an eviction,
        // and the previous page stays everywhere it was.
        cache.abandon(deferred);
        assert_eq!(cache.pending_pages(), 0);
        assert_eq!(cache.stats().decodes, 1);
        assert_eq!(cache.stats().evictions, 0);
        assert!(cache.contains(resident));
        assert!(!cache.contains(deferred));
        assert_eq!(cache.stats().misses, 2, "the miss stays counted");
        assert_eq!(cache.plan(resident), Plan::Hit { slot: 0 });
    }

    #[test]
    fn planned_but_uninstalled_key_is_pending_not_a_hit() {
        let mut cache = PageCache::new(TileSpec::VT_128_B4, 16, 1, PAGE as u64);
        let k = PageKey::new(0, 2, 2);
        assert_eq!(
            cache.plan(k),
            Plan::Miss {
                slot: Some(0),
                evicted: None
            }
        );
        assert_eq!(cache.plan(k), Plan::Pending { slot: Some(0) });
        assert_eq!(
            cache.stats().misses,
            1,
            "a pending key does not count a second miss"
        );
        assert_eq!(cache.pending_pages(), 1);
        cache.commit_gpu(k, 0).unwrap();
        assert_eq!(cache.pending_pages(), 0);
        assert_eq!(cache.stats().decodes, 1);
        assert_eq!(cache.plan(k), Plan::Hit { slot: 0 });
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
