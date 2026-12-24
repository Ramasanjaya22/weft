//! Vulkan compute decoder. The decode pipelines share one descriptor layout:
//! `decode` (scalar fp16 math, f32 accumulator), `decode_coopmat` (the
//! legacy 16-pixel cooperative-matrix kernel) and `decode_coopmat32` (32x32
//! output tiles, LDS-resident weights and latents) with its 16-hidden and
//! wide variants.

use std::ffi::c_char;
use std::mem::size_of;
use std::time::{Duration, Instant};

use ash::{vk, Device, Entry, Instance};
use half::f16;
use weft::{LatentSet, Mlp};

use crate::info::{create_entry, create_instance, pick_device, query_info, GpuInfo};
use crate::{Backend, DecodePath, Error, Result};

const SCALAR_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/decode.spv"));
const COOP_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/decode_coopmat.spv"));
const COOP32_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/decode_coopmat32.spv"));
const COOP32H16_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/decode_coopmat32_h16.spv"));
const COOP32WIDE_SPV: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/decode_coopmat32_wide.spv"));
const PACK_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pack.spv"));

const CHANNELS_OUT: u32 = 16;
const SCALAR_WORKGROUP: u32 = 64;
const COOP_PIXELS_PER_GROUP: u32 = 16;
const COOP32_TILE: u32 = 32;
/// BC1 block palettes the 32x32 kernel stages: two 9x9 and two 6x6 grids.
const COOP32_PAL_BLOCKS: u32 = 2 * 81 + 2 * 36;
/// Total LDS the 32x32 kernel declares (see the shared declarations).
const COOP32_LDS_BYTES: u32 = 32_216;
/// Decoded texels the wide (bench baseline) kernel stages.
const COOP32_TEXELS: u32 = 2 * 33 * 33 + 2 * 18 * 18;
/// LDS the wide kernel declares.
const COOP32WIDE_LDS_BYTES: u32 = 58_368;

/// Output element type the cooperative-matrix kernel writes. The public
/// decode/verify/compare paths always use `F32`; `bench` can measure the
/// write cost with the narrower formats.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutputDtype {
    #[default]
    F32,
    F16,
    Unorm8,
}

impl OutputDtype {
    pub fn bytes_per_channel(self) -> u32 {
        match self {
            OutputDtype::F32 => 4,
            OutputDtype::F16 => 2,
            OutputDtype::Unorm8 => 1,
        }
    }

    pub fn code(self) -> u32 {
        match self {
            OutputDtype::F32 => 0,
            OutputDtype::F16 => 1,
            OutputDtype::Unorm8 => 2,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            OutputDtype::F32 => "f32",
            OutputDtype::F16 => "f16",
            OutputDtype::Unorm8 => "unorm8",
        }
    }
}

/// Matches the std430 push-constant block in both shaders.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Push {
    region: [u32; 2],
    full: [u32; 2],
    origin: [i32; 2],
    lod: f32,
    mip: u32,
    t_size: [u32; 4],
    t_blocks: [u32; 4],
    t_off: [[f32; 2]; 4],
    t_base: [u32; 4],
    out_dtype: u32,
    _pad: [u32; 3],
    t_win: [u32; 4],
    t_laddr: [u32; 4],
    t_ibase: [u32; 4],
}

const _: () = assert!(size_of::<Push>() == 176, "push constant size");

/// Geometry of a Virtual Texture page tile with symmetric border padding
/// (e.g. 128x128 logical tile + 4-texel border = 136x136 physical page so
/// hardware 16x anisotropic filtering never bleeds across atlas pages).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileSpec {
    /// Logical interior tile size in texels (typically 128).
    pub tile_size: u32,
    /// Symmetric border halo in texels on each side (typically 4 or 8).
    pub border: u32,
}

impl TileSpec {
    /// Standard 128x128 Virtual Texture tile with 4-texel border (136x136 physical).
    pub const VT_128_B4: Self = Self {
        tile_size: 128,
        border: 4,
    };

    /// 128x128 Virtual Texture tile with 8-texel border (144x144 physical).
    pub const VT_128_B8: Self = Self {
        tile_size: 128,
        border: 8,
    };

    /// Physical tile edge stored in the VT page cache atlas (`tile_size + 2 * border`).
    pub const fn physical_size(self) -> u32 {
        self.tile_size + 2 * self.border
    }

    /// Signed full-image origin of the physical tile's top-left corner.
    /// Edge tiles (`tile_x == 0` or `tile_y == 0`) yield negative origins that
    /// clamp-to-edge automatically inside `sample_lat` / `sample_bc1`.
    pub const fn tile_origin(self, tile_x: u32, tile_y: u32) -> [i32; 2] {
        [
            (tile_x * self.tile_size) as i32 - self.border as i32,
            (tile_y * self.tile_size) as i32 - self.border as i32,
        ]
    }
}

#[derive(Debug)]
pub struct Bench {
    pub iterations: u32,
    pub gpu_ns: Option<u64>,
    pub wall_seconds: f64,
}

/// Timings of one band, from [`crate::PackedJob::run`].
#[derive(Clone, Copy, Debug)]
pub struct StageTimes {
    /// Timestamp delta around the dispatch. `None`: no timestamp support.
    pub gpu_dispatch_ns: Option<u64>,
    /// Timestamp delta around the channel pack and the staging copy.
    pub gpu_pack_ns: Option<u64>,
    /// Command buffer begin through end.
    pub record: Duration,
    /// `vkQueueSubmit`.
    pub submit: Duration,
    /// Fence wait; includes GPU execution.
    pub wait: Duration,
    /// Copy out of the mapped staging buffer.
    pub readback: Duration,
}

/// Host-side durations of one `one_time` submission.
pub(crate) struct SubmitTimes {
    pub(crate) record: Duration,
    pub(crate) submit: Duration,
    pub(crate) wait: Duration,
}

/// Convert a timestamp pair to nanoseconds. Only the low `valid_bits` bits of
/// a timestamp are defined, and the counter may wrap between the two writes.
pub(crate) fn ticks_to_ns(start: u64, end: u64, valid_bits: u32, period_ns: f32) -> u64 {
    let mask = 1u64.checked_shl(valid_bits).map_or(u64::MAX, |bit| bit - 1);
    let ticks = end.wrapping_sub(start) & mask;
    (ticks as f64 * f64::from(period_ns)) as u64
}

/// What a buffer's memory is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Memory {
    Device,
    /// Host writes, shader reads.
    Upload,
    /// Host reads.
    Readback,
}

pub(crate) struct Buffer {
    pub(crate) handle: vk::Buffer,
    pub(crate) memory: vk::DeviceMemory,
    pub(crate) size: u64,
    host_visible: bool,
    coherent: bool,
    mem_props: vk::PhysicalDeviceMemoryProperties,
}

impl Buffer {
    pub(crate) fn create(
        device: &Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        size: u64,
        kind: Memory,
    ) -> Result<Self> {
        let host_visible = kind != Memory::Device;
        let size = size.max(8);
        let info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(
                vk::BufferUsageFlags::STORAGE_BUFFER
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let handle = unsafe { device.create_buffer(&info, None) }?;
        let req = unsafe { device.get_buffer_memory_requirements(handle) };
        use vk::MemoryPropertyFlags as Props;
        // In order of preference. Uncached memory makes the CPU read a few
        // hundred MB/s, so readback takes a cached type when there is one.
        let wanted: &[Props] = match kind {
            Memory::Device => &[Props::DEVICE_LOCAL],
            Memory::Upload => &[Props::HOST_VISIBLE | Props::HOST_COHERENT],
            Memory::Readback => &[
                Props::HOST_VISIBLE | Props::HOST_CACHED,
                Props::HOST_VISIBLE | Props::HOST_COHERENT,
            ],
        };
        let index = wanted
            .iter()
            .find_map(|&wanted| {
                (0..mem_props.memory_type_count).find(|&i| {
                    req.memory_type_bits & (1 << i) != 0
                        && mem_props.memory_types[i as usize]
                            .property_flags
                            .contains(wanted)
                })
            })
            .ok_or_else(|| {
                Error::Message(format!(
                    "no memory type for {kind:?} buffer of {size} bytes"
                ))
            })?;
        let alloc = vk::MemoryAllocateInfo::default()
            .allocation_size(req.size)
            .memory_type_index(index);
        let memory = match unsafe { device.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { device.destroy_buffer(handle, None) };
                return Err(e.into());
            }
        };
        unsafe { device.bind_buffer_memory(handle, memory, 0) }?;
        Ok(Self {
            handle,
            memory,
            size,
            host_visible,
            coherent: mem_props.memory_types[index as usize]
                .property_flags
                .contains(vk::MemoryPropertyFlags::HOST_COHERENT),
            mem_props: *mem_props,
        })
    }

    /// Map the whole buffer; the mapping lasts until `unmap_memory`.
    pub(crate) fn map(&self, device: &Device) -> Result<*const u8> {
        let ptr =
            unsafe { device.map_memory(self.memory, 0, self.size, vk::MemoryMapFlags::empty()) }?;
        Ok(ptr.cast::<u8>())
    }

    /// Make GPU writes visible to a mapping of non-coherent memory.
    pub(crate) fn invalidate(&self, device: &Device) -> Result<()> {
        if !self.coherent {
            let range = vk::MappedMemoryRange::default()
                .memory(self.memory)
                .size(vk::WHOLE_SIZE);
            unsafe { device.invalidate_mapped_memory_ranges(&[range]) }?;
        }
        Ok(())
    }

    pub(crate) fn write(&self, device: &Device, data: &[u8]) -> Result<()> {
        assert!(data.len() as u64 <= self.size);
        if !self.host_visible {
            return Err(Error::Message(
                "attempted to write a device-local buffer directly".to_string(),
            ));
        }
        let ptr =
            unsafe { device.map_memory(self.memory, 0, self.size, vk::MemoryMapFlags::empty()) }?;
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.cast::<u8>(), data.len());
            device.unmap_memory(self.memory);
        }
        Ok(())
    }

    pub(crate) fn read(
        &self,
        device: &Device,
        pool: vk::CommandPool,
        queue: vk::Queue,
        offset: u64,
        len: u64,
    ) -> Result<Vec<u8>> {
        assert!(offset + len <= self.size);
        if self.host_visible {
            let ptr = unsafe {
                device.map_memory(self.memory, 0, self.size, vk::MemoryMapFlags::empty())
            }?;
            self.invalidate(device)?;
            let mut out = vec![0u8; len as usize];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    ptr.cast::<u8>().add(offset as usize),
                    out.as_mut_ptr(),
                    len as usize,
                );
                device.unmap_memory(self.memory);
            }
            return Ok(out);
        }
        let staging = Buffer::create(device, &self.mem_props, len, Memory::Readback)?;
        let result = (|| {
            one_time(device, pool, queue, |cmd| {
                let region = vk::BufferCopy::default()
                    .src_offset(offset)
                    .dst_offset(0)
                    .size(len);
                unsafe { device.cmd_copy_buffer(cmd, self.handle, staging.handle, &[region]) };
            })?;
            staging.read(device, pool, queue, 0, len)
        })();
        unsafe {
            device.destroy_buffer(staging.handle, None);
            device.free_memory(staging.memory, None);
        }
        result
    }

    pub(crate) unsafe fn destroy(&self, device: &Device) {
        device.destroy_buffer(self.handle, None);
        device.free_memory(self.memory, None);
    }
}

struct BufferPair {
    latent: Buffer,
    weights: Buffer,
    biases: Buffer,
    output: Buffer,
}

pub struct GpuDecoder {
    _entry: Entry,
    instance: Instance,
    _physical_device: vk::PhysicalDevice,
    pub info: GpuInfo,
    pub(crate) device: Device,
    pub(crate) queue: vk::Queue,
    _queue_family: u32,
    pub(crate) mem_props: vk::PhysicalDeviceMemoryProperties,
    pub(crate) descriptor_set_layout: vk::DescriptorSetLayout,
    pub(crate) descriptor_pool: vk::DescriptorPool,
    pub(crate) pipeline_layout: vk::PipelineLayout,
    pub(crate) pipeline_pack: vk::Pipeline,
    pipeline_scalar: vk::Pipeline,
    pipeline_coop: Option<vk::Pipeline>,
    pipeline_coop32: Option<vk::Pipeline>,
    pipeline_coop32_h16: Option<vk::Pipeline>,
    pipeline_coop32_wide: Option<vk::Pipeline>,
    coop32_note: Option<String>,
    pub(crate) command_pool: vk::CommandPool,
    pub(crate) query_pool: vk::QueryPool,
    timestamp_valid_bits: u32,
    pub(crate) timestamps_ok: bool,
}

impl GpuDecoder {
    /// Create a Vulkan instance, pick a device and compile every pipeline
    /// this crate can use. This is the expensive call: it builds a device
    /// and 3-5 shader pipelines, not a lightweight handle. Create one
    /// `GpuDecoder` and keep it for the process lifetime; do not call this
    /// per frame or per decode.
    pub fn new() -> Result<Self> {
        let entry = create_entry()?;
        let instance = create_instance(&entry)?;
        let setup = (|| -> Result<Self> {
            let (pd, queue_family, _) = pick_device(&instance)?;
            let info = query_info(&entry, &instance, pd, queue_family)?;
            if !info.shader_float16 {
                return Err(Error::Message(
                    "device lacks shaderFloat16 (Vulkan 1.2 core)".to_string(),
                ));
            }
            if !info.storage_buffer_16_bit {
                return Err(Error::Message(
                    "device lacks storageBuffer16BitAccess".to_string(),
                ));
            }
            let enable_coop = info.has_coop_extension && info.selected.is_some();
            if enable_coop && info.max_push_constants < size_of::<Push>() as u32 {
                return Err(Error::Message(format!(
                    "maxPushConstantsSize {} is smaller than {}",
                    info.max_push_constants,
                    size_of::<Push>()
                )));
            }

            let mut ext_ptrs: Vec<*const c_char> = Vec::new();
            if enable_coop {
                ext_ptrs.push(ash::khr::cooperative_matrix::NAME.as_ptr());
            }

            let mut coop_feature = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
            coop_feature.cooperative_matrix = vk::TRUE;
            let mut features12 = vk::PhysicalDeviceVulkan12Features::default();
            features12.shader_float16 = vk::TRUE;
            if enable_coop {
                features12.vulkan_memory_model = vk::TRUE;
                features12.p_next = &mut coop_feature as *mut _ as *mut std::ffi::c_void;
            }
            let mut features11 = vk::PhysicalDeviceVulkan11Features::default();
            features11.storage_buffer16_bit_access = vk::TRUE;
            features11.p_next = &mut features12 as *mut _ as *mut std::ffi::c_void;
            let priorities = [1.0f32];
            let queue_info = vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family)
                .queue_priorities(&priorities);
            // Only so that `tsnc::image_bytes` may describe BC images.
            let supported = unsafe { instance.get_physical_device_features(pd) };
            let core = vk::PhysicalDeviceFeatures::default()
                .texture_compression_bc(supported.texture_compression_bc == vk::TRUE);
            let mut device_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(std::slice::from_ref(&queue_info))
                .enabled_extension_names(&ext_ptrs)
                .enabled_features(&core);
            device_info.p_next = &mut features11 as *mut _ as *mut std::ffi::c_void;
            let device = unsafe { instance.create_device(pd, &device_info, None) }?;
            let queue = unsafe { device.get_device_queue(queue_family, 0) };
            let mem_props = unsafe { instance.get_physical_device_memory_properties(pd) };
            let queue_families =
                unsafe { instance.get_physical_device_queue_family_properties(pd) };
            let timestamp_valid_bits = queue_families
                .get(queue_family as usize)
                .map_or(0, |q| q.timestamp_valid_bits);

            let bindings = [
                storage_binding(0),
                storage_binding(1),
                storage_binding(2),
                storage_binding(3),
                storage_binding(4),
            ];
            let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            let descriptor_set_layout =
                unsafe { device.create_descriptor_set_layout(&dsl_info, None) }?;

            let pool_sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(5 * 2048)];
            let pool_info = vk::DescriptorPoolCreateInfo::default()
                .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
                .max_sets(2048)
                .pool_sizes(&pool_sizes);
            let descriptor_pool = unsafe { device.create_descriptor_pool(&pool_info, None) }?;

            let push_range = vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(size_of::<Push>() as u32);
            let set_layouts = [descriptor_set_layout];
            let pl_info = vk::PipelineLayoutCreateInfo::default()
                .set_layouts(&set_layouts)
                .push_constant_ranges(std::slice::from_ref(&push_range));
            let pipeline_layout = unsafe { device.create_pipeline_layout(&pl_info, None) }?;

            let pipeline_scalar = create_pipeline(&device, pipeline_layout, SCALAR_SPV)?;
            let pipeline_pack = create_pipeline(&device, pipeline_layout, PACK_SPV)?;
            let pipeline_coop = if enable_coop {
                Some(create_pipeline(&device, pipeline_layout, COOP_SPV)?)
            } else {
                None
            };
            let (pipeline_coop32, coop32_note) = if enable_coop {
                match create_pipeline(&device, pipeline_layout, COOP32_SPV) {
                    Ok(p) => (Some(p), None),
                    Err(e) => (None, Some(format!("32x32 kernel unavailable: {e}"))),
                }
            } else {
                (None, None)
            };
            let pipeline_coop32_h16 = if enable_coop {
                create_pipeline(&device, pipeline_layout, COOP32H16_SPV).ok()
            } else {
                None
            };
            let pipeline_coop32_wide = if enable_coop {
                create_pipeline(&device, pipeline_layout, COOP32WIDE_SPV).ok()
            } else {
                None
            };

            let cp_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(queue_family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let command_pool = unsafe { device.create_command_pool(&cp_info, None) }?;
            let qp_info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(3);
            let query_pool = unsafe { device.create_query_pool(&qp_info, None) }?;

            let timestamps_ok = timestamp_valid_bits > 0 && info.timestamp_period > 0.0;
            Ok(Self {
                _entry: entry,
                instance,
                _physical_device: pd,
                info,
                device,
                queue,
                _queue_family: queue_family,
                mem_props,
                descriptor_set_layout,
                descriptor_pool,
                pipeline_layout,
                pipeline_pack,
                pipeline_scalar,
                pipeline_coop,
                pipeline_coop32,
                pipeline_coop32_h16,
                pipeline_coop32_wide,
                coop32_note,
                command_pool,
                query_pool,
                timestamp_valid_bits,
                timestamps_ok,
            })
        })();
        setup
    }

    /// Which path a request resolves to, plus the reason string `bench` prints.
    pub fn chosen(&self, backend: Backend) -> Result<(DecodePath, String)> {
        let coop32_reason = match &self.coop32_note {
            Some(note) => format!("{}; {note}", self.info.selected_reason()),
            None => self.info.selected_reason(),
        };
        match backend {
            Backend::Scalar => Ok((DecodePath::Scalar, "forced by --path scalar".to_string())),
            Backend::CoopMat => {
                if self.pipeline_coop32.is_some() || self.pipeline_coop32_h16.is_some() {
                    Ok((
                        DecodePath::CoopMat,
                        "forced by --path coopmat; 32x32 tile kernel, driver advertised the configuration"
                            .to_string(),
                    ))
                } else {
                    Err(Error::Message(format!(
                        "coopmat requested but the 32x32 kernel is unavailable: {coop32_reason}"
                    )))
                }
            }
            Backend::CoopMatWide => {
                if self.pipeline_coop32_wide.is_some() {
                    Ok((
                        DecodePath::CoopMatWide,
                        "previous f32-texel LDS budget (bench baseline)".to_string(),
                    ))
                } else {
                    Err(Error::Message(
                        "wide coopmat32 kernel unavailable".to_string(),
                    ))
                }
            }
            Backend::CoopMatLegacy => {
                if self.pipeline_coop.is_some() {
                    Ok((
                        DecodePath::CoopMatLegacy,
                        "legacy 16-pixel cooperative-matrix kernel".to_string(),
                    ))
                } else {
                    Err(Error::Message(format!(
                        "legacy coopmat requested but unavailable: {}",
                        self.info.selected_reason()
                    )))
                }
            }
            Backend::Auto => {
                if self.pipeline_coop32.is_some() {
                    Ok((DecodePath::CoopMat, coop32_reason))
                } else if self.pipeline_coop.is_some() {
                    Ok((DecodePath::CoopMatLegacy, coop32_reason))
                } else {
                    Ok((DecodePath::Scalar, self.info.selected_reason()))
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare(
        &self,
        latents: &LatentSet,
        mlp: &Mlp,
        mip: u32,
        region_w: u32,
        region_h: u32,
        origin_x: u32,
        origin_y: u32,
        full_w: u32,
        full_h: u32,
        backend: Backend,
    ) -> Result<Job<'_>> {
        self.prepare_with_output(
            latents,
            mlp,
            mip,
            region_w,
            region_h,
            origin_x,
            origin_y,
            full_w,
            full_h,
            backend,
            OutputDtype::F32,
        )
    }

    /// Prepare one reusable GPU job sized to a Virtual Texture physical tile
    /// (`spec.physical_size()^2`, e.g. 136x136 for 128x128 + 4px border).
    /// Latents and MLP weights stay resident in VRAM; call [`Job::dispatch_tile`]
    /// or [`Job::decode_tile`] for each visible page without re-uploading.
    #[allow(clippy::too_many_arguments)]
    pub fn prepare_vt_tile(
        &self,
        latents: &LatentSet,
        mlp: &Mlp,
        mip: u32,
        full_w: u32,
        full_h: u32,
        spec: TileSpec,
        backend: Backend,
        out_dtype: OutputDtype,
    ) -> Result<Job<'_>> {
        let phys = spec.physical_size();
        let mut job = self.prepare_with_output(
            latents, mlp, mip, phys, phys, 0, 0, full_w, full_h, backend, out_dtype,
        )?;
        let [ox, oy] = spec.tile_origin(0, 0);
        job.set_origin(ox, oy);
        Ok(job)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn prepare_with_output(
        &self,
        latents: &LatentSet,
        mlp: &Mlp,
        mip: u32,
        region_w: u32,
        region_h: u32,
        origin_x: u32,
        origin_y: u32,
        full_w: u32,
        full_h: u32,
        backend: Backend,
        out_dtype: OutputDtype,
    ) -> Result<Job<'_>> {
        let (mut path, mut reason) = self.chosen(backend)?;
        if !mlp.is_aligned() {
            return Err(Error::Message(
                "MLP must be aligned (call Mlp::align or use Mlp::open) before GPU upload"
                    .to_string(),
            ));
        }

        // Latent blocks: four mips concatenated as uvec2 per block.
        let loaded = [
            latents.textures[0].read_mip(mip)?,
            latents.textures[1].read_mip(mip)?,
            latents.textures[2].read_mip(mip)?,
            latents.textures[3].read_mip(mip)?,
        ];
        let mut block_bytes = Vec::new();
        let mut push = Push {
            region: [region_w, region_h],
            full: [full_w, full_h],
            origin: [origin_x as i32, origin_y as i32],
            lod: latents.lod_value(mip),
            mip,
            ..Default::default()
        };
        let mut pal_floats = 0u32;
        let mut pal_blocks = 0u32;
        let mut texels = 0u32;
        // F16 and Unorm8 paths bounds-check every pixel write in decode_coopmat32.comp,
        // so padded VT tiles (e.g. 136x136 or 144x144) run on coopmat32 directly.
        let region_ok = out_dtype != OutputDtype::F32
            || (region_w % COOP32_TILE == 0 && region_h % COOP32_TILE == 0);
        let mut coop32_geometry = true;
        for (i, m) in loaded.iter().enumerate() {
            if m.width > 0xffff || m.height > 0xffff || m.blocks_w > 0xffff || m.blocks_h > 0xffff {
                return Err(Error::Message(format!(
                    "texture {i} dimensions {}x{} / blocks {}x{} do not fit the packed push constant",
                    m.width, m.height, m.blocks_w, m.blocks_h
                )));
            }
            // The staged window covers 32 output pixels: 33 source texels in
            // the worst case, 17 when the latent is at most half the output
            // resolution. Anything where the latent is larger than the output
            // needs more than 33 and falls back to the legacy kernel.
            let half = m.width * 2 <= full_w && m.height * 2 <= full_h;
            let win = if half { 18 } else { 33 };
            if m.width > full_w || m.height > full_h {
                coop32_geometry = false;
            }
            let blocks = if half { 36 } else { 81 };
            push.t_win[i] = win;
            if path == DecodePath::CoopMatWide {
                push.t_laddr[i] = texels;
                push.t_ibase[i] = 0;
                texels = texels.saturating_add(win * win);
            } else {
                push.t_laddr[i] = pal_floats;
                push.t_ibase[i] = pal_blocks;
                pal_floats = pal_floats.saturating_add(blocks * 12);
                pal_blocks = pal_blocks.saturating_add(blocks);
            }
            push.t_base[i] = (block_bytes.len() / 8) as u32;
            push.t_size[i] = m.width | (m.height << 16);
            push.t_blocks[i] = m.blocks_w | (m.blocks_h << 16);
            push.t_off[i] = latents.textures[i].uv_offset;
            block_bytes.extend_from_slice(&m.blocks);
        }

        // Weights: three dense layers whose dimensions are multiples of 16, the
        // cooperative-matrix tile size. Two hidden widths have a kernel: 64
        // (`decode_coopmat32.comp`, the reference 13->64->64->13 network) and 16
        // (`decode_coopmat32_h16.comp`, one tile per layer, e.g. the slice's
        // 12->16->16->12 LOW network); the weight buffer layout below follows
        // the layer shapes, so only the tile counts differ.
        let f16_mlp = mlp.to_f16();
        let dims = [
            (f16_mlp.layers[0].in_dim, f16_mlp.layers[0].out_dim),
            (f16_mlp.layers[1].in_dim, f16_mlp.layers[1].out_dim),
            (f16_mlp.layers[2].in_dim, f16_mlp.layers[2].out_dim),
        ];
        let hidden = match dims {
            [(16, 64), (64, 64), (64, 16)] => 64usize,
            [(16, 16), (16, 16), (16, 16)] => 16,
            _ => {
                return Err(Error::Message(format!(
                    "GPU shaders are specialized for a 16-hidden network (12->16->16->12 padded \
                     to 16/16/16/16) or a 64-hidden one (13->64->64->13 padded to 16/64/64/16), got {dims:?}"
                )));
            }
        };
        if dims.iter().any(|(i, o)| i % 16 != 0 || o % 16 != 0) {
            return Err(Error::Message(format!(
                "layer dimensions must be multiples of 16 for the tiled weight layout, got {dims:?}"
            )));
        }

        if path == DecodePath::CoopMatWide {
            let lds_ok = self.info.max_shared_memory >= COOP32WIDE_LDS_BYTES;
            let sub_ok = self.info.subgroup_size == 64;
            if !(coop32_geometry && lds_ok && sub_ok && texels <= COOP32_TEXELS) {
                return Err(Error::Message(format!(
                    "wide coopmat32 unsupported for this request (full {full_w}x{full_h},                      latent texels {texels} of {COOP32_TEXELS}, subgroup {}, LDS {})",
                    self.info.subgroup_size, self.info.max_shared_memory
                )));
            }
        }
        if path == DecodePath::CoopMat {
            let lds_ok = self.info.max_shared_memory >= COOP32_LDS_BYTES;
            let sub_ok = self.info.subgroup_size == 64;
            if !(coop32_geometry
                && region_ok
                && lds_ok
                && sub_ok
                && pal_blocks <= COOP32_PAL_BLOCKS)
            {
                if self.pipeline_coop.is_some() {
                    path = DecodePath::CoopMatLegacy;
                    reason = format!(
                        "{reason}; 32x32 tile kernel unsupported for this request \
                         (palette blocks {pal_blocks} of {COOP32_PAL_BLOCKS}, \
                         subgroup {}, LDS {})",
                        self.info.subgroup_size, self.info.max_shared_memory
                    );
                } else {
                    return Err(Error::Message(format!(
                        "coopmat requested but this request cannot use the 32x32 kernel \
                         (full {full_w}x{full_h}, palette blocks {pal_blocks}, \
                         subgroup {}, LDS {}) and no legacy cooperative-matrix kernel is available",
                        self.info.subgroup_size, self.info.max_shared_memory
                    )));
                }
            }
        }
        if out_dtype != OutputDtype::F32
            && path != DecodePath::CoopMat
            && path != DecodePath::CoopMatWide
        {
            return Err(Error::Message(format!(
                "output dtype {} is only implemented by the 32x32 cooperative-matrix kernel",
                out_dtype.label()
            )));
        }

        let pipeline = match path {
            DecodePath::Scalar => self.pipeline_scalar,
            DecodePath::CoopMat if hidden == 16 => self.pipeline_coop32_h16.ok_or_else(|| {
                Error::Message(
                    "this 16-hidden network needs decode_coopmat32_h16.comp, which the driver \
                         did not accept"
                        .to_string(),
                )
            })?,
            DecodePath::CoopMat => self.pipeline_coop32.expect("checked"),
            DecodePath::CoopMatWide => self.pipeline_coop32_wide.expect("checked"),
            DecodePath::CoopMatLegacy => self.pipeline_coop.expect("checked"),
        };
        let total_pixels = u64::from(region_w) * u64::from(region_h);
        let output_bytes =
            total_pixels * u64::from(CHANNELS_OUT) * u64::from(out_dtype.bytes_per_channel());
        if output_bytes > u64::from(self.info.max_storage_buffer_range) {
            return Err(Error::Message(format!(
                "output needs {output_bytes} bytes, maxStorageBufferRange is {} (choose a smaller --width/--height or read bands)",
                self.info.max_storage_buffer_range
            )));
        }
        push.out_dtype = if path == DecodePath::CoopMat || path == DecodePath::CoopMatWide {
            out_dtype.code()
        } else {
            0
        };

        let weight_bytes = if path == DecodePath::CoopMat {
            tiled_weights(&f16_mlp)
        } else {
            flat_weights(&f16_mlp)
        };
        let mut bias_bytes = Vec::with_capacity(144 * 4);
        for layer in &f16_mlp.layers {
            for b in &layer.bias {
                bias_bytes.extend_from_slice(&b.to_f32().to_le_bytes());
            }
        }

        let latent = Buffer::create(
            &self.device,
            &self.mem_props,
            block_bytes.len() as u64,
            Memory::Upload,
        )?;
        latent.write(&self.device, &block_bytes)?;
        let weights = Buffer::create(
            &self.device,
            &self.mem_props,
            weight_bytes.len() as u64,
            Memory::Upload,
        )?;
        weights.write(&self.device, &weight_bytes)?;
        let biases = Buffer::create(
            &self.device,
            &self.mem_props,
            bias_bytes.len() as u64,
            Memory::Upload,
        )?;
        biases.write(&self.device, &bias_bytes)?;
        let output = Buffer::create(&self.device, &self.mem_props, output_bytes, Memory::Device)?;

        let set_layouts = [self.descriptor_set_layout];
        let alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.descriptor_pool)
            .set_layouts(&set_layouts);
        let descriptor_set = unsafe { self.device.allocate_descriptor_sets(&alloc) }?[0];
        let infos = [
            vk::DescriptorBufferInfo::default()
                .buffer(latent.handle)
                .offset(0)
                .range(vk::WHOLE_SIZE),
            vk::DescriptorBufferInfo::default()
                .buffer(weights.handle)
                .offset(0)
                .range(vk::WHOLE_SIZE),
            vk::DescriptorBufferInfo::default()
                .buffer(biases.handle)
                .offset(0)
                .range(vk::WHOLE_SIZE),
            vk::DescriptorBufferInfo::default()
                .buffer(output.handle)
                .offset(0)
                .range(vk::WHOLE_SIZE),
            vk::DescriptorBufferInfo::default()
                .buffer(output.handle)
                .offset(0)
                .range(vk::WHOLE_SIZE),
        ];
        let writes = [
            write_set(descriptor_set, 0, &infos[0]),
            write_set(descriptor_set, 1, &infos[1]),
            write_set(descriptor_set, 2, &infos[2]),
            write_set(descriptor_set, 3, &infos[3]),
            write_set(descriptor_set, 4, &infos[4]),
        ];
        unsafe { self.device.update_descriptor_sets(&writes, &[]) };

        Ok(Job {
            decoder: self,
            pipeline,
            path,
            reason,
            descriptor_set,
            buffers: BufferPair {
                latent,
                weights,
                biases,
                output,
            },
            push,
            out_dtype,
            region_w,
            region_h,
        })
    }

    pub(crate) fn record_dispatch(&self, cmd: vk::CommandBuffer, job: &Job<'_>) {
        self.record_dispatch_into(cmd, job, job.descriptor_set);
    }

    /// Same dispatch, but with `set` as the descriptor set (the atlas binds a
    /// different output region per slot that way).
    pub(crate) fn record_dispatch_into(
        &self,
        cmd: vk::CommandBuffer,
        job: &Job<'_>,
        set: vk::DescriptorSet,
    ) {
        let total = u64::from(job.region_w) * u64::from(job.region_h);
        let groups = match job.path {
            DecodePath::Scalar => total.div_ceil(u64::from(SCALAR_WORKGROUP)),
            DecodePath::CoopMatLegacy => total.div_ceil(u64::from(COOP_PIXELS_PER_GROUP)),
            DecodePath::CoopMat | DecodePath::CoopMatWide => {
                u64::from(job.region_w.div_ceil(COOP32_TILE))
                    * u64::from(job.region_h.div_ceil(COOP32_TILE))
            }
        };
        debug_assert!(groups > 0);
        unsafe {
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, job.pipeline);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[set],
                &[],
            );
            let bytes = std::slice::from_raw_parts(
                (&job.push as *const Push).cast::<u8>(),
                size_of::<Push>(),
            );
            self.device.cmd_push_constants(
                cmd,
                self.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                bytes,
            );
            self.device.cmd_dispatch(cmd, groups as u32, 1, 1);
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            );
        }
    }

    /// `dispatches` dispatches of `job` between timestamp queries 0 and 1.
    fn record_timestamped(&self, cmd: vk::CommandBuffer, job: &Job<'_>, dispatches: u32) {
        unsafe {
            self.device.cmd_reset_query_pool(cmd, self.query_pool, 0, 2);
            self.device.cmd_write_timestamp(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                self.query_pool,
                0,
            );
        }
        for _ in 0..dispatches {
            self.record_dispatch(cmd, job);
        }
        unsafe {
            self.device.cmd_write_timestamp(
                cmd,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                self.query_pool,
                1,
            );
        }
    }

    /// The first `N` queries of a completed submission.
    pub(crate) fn timestamps<const N: usize>(&self) -> Result<[u64; N]> {
        let mut values = [0u64; N];
        unsafe {
            self.device.get_query_pool_results(
                self.query_pool,
                0,
                &mut values,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )?;
        }
        Ok(values)
    }

    pub(crate) fn ticks_ns(&self, start: u64, end: u64) -> u64 {
        ticks_to_ns(
            start,
            end,
            self.timestamp_valid_bits,
            self.info.timestamp_period,
        )
    }

    /// Nanoseconds between queries 0 and 1 of a completed submission.
    fn timestamp_delta_ns(&self) -> Result<u64> {
        let [start, end] = self.timestamps()?;
        Ok(self.ticks_ns(start, end))
    }

    pub(crate) fn submit(&self, f: impl FnOnce(vk::CommandBuffer)) -> Result<SubmitTimes> {
        one_time(&self.device, self.command_pool, self.queue, f)
    }

    pub fn run_once(&self, f: impl FnOnce(vk::CommandBuffer)) -> Result<()> {
        one_time(&self.device, self.command_pool, self.queue, f).map(drop)
    }

    /// `timestampValidBits` of the compute queue family; 0 means no timestamps.
    /// GPU times also need `info.timestamp_period > 0`.
    pub fn timestamp_valid_bits(&self) -> u32 {
        self.timestamp_valid_bits
    }

    pub fn gpu_name(&self) -> &str {
        &self.info.device_name
    }
}

impl Drop for GpuDecoder {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_query_pool(self.query_pool, None);
            self.device.destroy_command_pool(self.command_pool, None);
            if let Some(p) = self.pipeline_coop32_wide.take() {
                self.device.destroy_pipeline(p, None);
            }
            if let Some(p) = self.pipeline_coop32.take() {
                self.device.destroy_pipeline(p, None);
            }
            if let Some(p) = self.pipeline_coop32_h16.take() {
                self.device.destroy_pipeline(p, None);
            }
            if let Some(p) = self.pipeline_coop.take() {
                self.device.destroy_pipeline(p, None);
            }
            self.device.destroy_pipeline(self.pipeline_scalar, None);
            self.device.destroy_pipeline(self.pipeline_pack, None);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_pool(self.descriptor_pool, None);
            self.device
                .destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

pub struct Job<'a> {
    pub(crate) decoder: &'a GpuDecoder,
    pipeline: vk::Pipeline,
    pub path: DecodePath,
    pub reason: String,
    descriptor_set: vk::DescriptorSet,
    buffers: BufferPair,
    push: Push,
    out_dtype: OutputDtype,
    pub region_w: u32,
    pub region_h: u32,
}

impl Job<'_> {
    pub fn dispatch(&self) -> Result<()> {
        self.decoder
            .run_once(|cmd| self.decoder.record_dispatch(cmd, self))
    }

    /// Move the decoded region to another row of the same image. Buffers,
    /// descriptor set and kernel choice do not depend on it, so one job can
    /// serve every band of equal height.
    pub fn set_origin_y(&mut self, origin_y: u32) {
        self.push.origin[1] = origin_y as i32;
    }

    /// Move the decoded region to any signed `(origin_x, origin_y)` in the mip.
    /// Negative coordinates are valid for Virtual Texture border halos and
    /// clamp-to-edge inside the latent sampler.
    pub fn set_origin(&mut self, origin_x: i32, origin_y: i32) {
        self.push.origin = [origin_x, origin_y];
    }

    /// Dispatch decode for Virtual Texture tile `(tile_x, tile_y)` into the
    /// job's device-local output buffer without CPU readback (ready to copy
    /// straight into a VT page cache atlas on the GPU).
    pub fn dispatch_tile(&mut self, tile_x: u32, tile_y: u32, spec: TileSpec) -> Result<()> {
        let phys = spec.physical_size();
        if self.region_w != phys || self.region_h != phys {
            return Err(Error::Message(format!(
                "job region {}x{} does not match tile physical size {phys}x{phys}",
                self.region_w, self.region_h
            )));
        }
        let [ox, oy] = spec.tile_origin(tile_x, tile_y);
        self.set_origin(ox, oy);
        self.dispatch()
    }

    /// Read back the raw packed output bytes in the job's `OutputDtype`
    /// (e.g. 16-channel `Unorm8` for direct VT atlas upload without f32 expansion).
    pub fn read_raw(&self) -> Result<Vec<u8>> {
        let values = u64::from(self.region_w) * u64::from(self.region_h) * u64::from(CHANNELS_OUT);
        let len = values * u64::from(self.out_dtype.bytes_per_channel());
        self.buffers.output.read(
            &self.decoder.device,
            self.decoder.command_pool,
            self.decoder.queue,
            0,
            len,
        )
    }

    /// Decode Virtual Texture tile `(tile_x, tile_y)` with border padding and
    /// return the raw packed bytes in the job's `OutputDtype`.
    pub fn decode_tile(&mut self, tile_x: u32, tile_y: u32, spec: TileSpec) -> Result<Vec<u8>> {
        self.dispatch_tile(tile_x, tile_y, spec)?;
        self.read_raw()
    }

    pub(crate) fn output_buffer(&self) -> vk::Buffer {
        self.buffers.output.handle
    }

    /// Output element type this job writes.
    pub fn output_dtype(&self) -> OutputDtype {
        self.out_dtype
    }

    fn require_f32(&self) -> Result<()> {
        if self.out_dtype != OutputDtype::F32 {
            return Err(Error::Message(format!(
                "output readback expects f32, job writes {} (pass OutputDtype::F32)",
                self.out_dtype.label()
            )));
        }
        Ok(())
    }

    /// Run once and read the whole output as 16 f32 channels per pixel,
    /// converting the job's output dtype (f32, f16 or unorm8) in the process.
    pub fn run(&self) -> Result<Vec<f32>> {
        self.dispatch()?;
        self.read_output()
    }

    /// Copy back the whole output and convert it to f32.
    fn read_output(&self) -> Result<Vec<f32>> {
        let values = u64::from(self.region_w) * u64::from(self.region_h) * u64::from(CHANNELS_OUT);
        let len = values * u64::from(self.out_dtype.bytes_per_channel());
        let bytes = self.buffers.output.read(
            &self.decoder.device,
            self.decoder.command_pool,
            self.decoder.queue,
            0,
            len,
        )?;
        Ok(match self.out_dtype {
            OutputDtype::F32 => bytes_to_f32(bytes),
            OutputDtype::F16 => bytes
                .chunks_exact(2)
                .map(|c| f32::from(f16::from_bits(u16::from_le_bytes([c[0], c[1]]))))
                .collect(),
            OutputDtype::Unorm8 => bytes.iter().map(|b| f32::from(*b) / 255.0).collect(),
        })
    }

    /// Read `rows` output rows starting at `y0`. Used by `compare` to keep
    /// memory bounded on the 4096^2 set.
    pub fn read_band(&self, y0: u32, rows: u32) -> Result<Vec<f32>> {
        self.require_f32()?;
        let row_bytes = u64::from(self.region_w) * u64::from(CHANNELS_OUT) * 4;
        let offset = u64::from(y0) * row_bytes;
        let len = u64::from(rows) * row_bytes;
        let bytes = self.buffers.output.read(
            &self.decoder.device,
            self.decoder.command_pool,
            self.decoder.queue,
            offset,
            len,
        )?;
        Ok(bytes_to_f32(bytes))
    }

    pub fn bench(&self, iterations: u32) -> Result<Bench> {
        // Warm up.
        for _ in 0..2 {
            self.dispatch()?;
        }
        let start = Instant::now();
        let mut gpu_ns = None;
        if self.decoder.timestamps_ok {
            let result = self
                .decoder
                .run_once(|cmd| self.decoder.record_timestamped(cmd, self, iterations));
            if let Ok(()) = result {
                gpu_ns = Some(self.decoder.timestamp_delta_ns()?);
            }
        } else {
            for _ in 0..iterations {
                self.dispatch()?;
            }
        }
        let wall_seconds = start.elapsed().as_secs_f64();
        Ok(Bench {
            iterations,
            gpu_ns,
            wall_seconds,
        })
    }
}

/// Wall-clock and GPU time of one [`PageAtlas::decode_batch`] submission.
#[derive(Clone, Copy, Debug, Default)]
pub struct BatchTimes {
    /// Recording the command buffer (CPU).
    pub record_ms: f64,
    /// `vkQueueSubmit` (CPU).
    pub submit_ms: f64,
    /// `vkWaitForFences` (blocks until the batch is done on the GPU).
    pub wait_ms: f64,
    /// record + submit + wait.
    pub wall_ms: f64,
    /// Vulkan timestamp delta over the batched dispatches.
    pub gpu_ms: Option<f64>,
}

/// Device-local atlas of decoded VT pages: `slots` pages of `page_bytes` in
/// one storage buffer. [`PageAtlas::decode_batch`] points the tile kernel's
/// output binding at a slot's region of that buffer (one descriptor set per
/// slot, offset `slot * page_bytes`), so a page is written where it lives and
/// the frame path never copies a page or reads one back to the host.
pub struct PageAtlas<'a> {
    decoder: &'a GpuDecoder,
    buffer: Buffer,
    sets: Vec<vk::DescriptorSet>,
    page_bytes: u64,
    slots: usize,
}

impl<'a> PageAtlas<'a> {
    /// Number of pages the atlas holds.
    pub fn slots(&self) -> usize {
        self.slots
    }

    /// Bytes per page.
    pub fn page_bytes(&self) -> u64 {
        self.page_bytes
    }

    /// Total resident bytes.
    pub fn total_bytes(&self) -> u64 {
        self.page_bytes * self.slots as u64
    }

    /// Decode `batch` tiles in one submission, each into `(tile_x, tile_y,
    /// slot)`. The job must have been prepared for the same physical tile size
    /// and `OutputDtype` as the atlas pages; it supplies the latents, weights,
    /// pipeline and push constants, the atlas supplies the output binding.
    pub fn decode_batch(
        &self,
        job: &mut Job<'_>,
        spec: TileSpec,
        batch: &[(u32, u32, usize)],
    ) -> Result<BatchTimes> {
        self.check_batch(job, spec, batch)?;
        if batch.is_empty() {
            return Ok(BatchTimes::default());
        }
        let mut pending = self
            .decoder
            .submit_atlas_batch(job, spec, batch, &self.sets)?;
        self.decoder
            .wait_atlas_batch(&mut pending, true)?
            .ok_or_else(|| Error::Message("a blocking wait returned no batch result".to_string()))
    }

    /// Validate that `batch` fits this atlas and that `job` matches its pages.
    fn check_batch(
        &self,
        job: &Job<'_>,
        spec: TileSpec,
        batch: &[(u32, u32, usize)],
    ) -> Result<()> {
        if !std::ptr::eq(job.decoder, self.decoder) {
            return Err(Error::Message(
                "atlas and job belong to different GpuDecoders".to_string(),
            ));
        }
        let phys = spec.physical_size();
        if job.region_w != phys || job.region_h != phys {
            return Err(Error::Message(format!(
                "job region {}x{} does not match tile physical size {phys}x{phys}",
                job.region_w, job.region_h
            )));
        }
        let page_bytes = u64::from(phys)
            * u64::from(phys)
            * u64::from(CHANNELS_OUT)
            * u64::from(job.out_dtype.bytes_per_channel());
        if page_bytes != self.page_bytes {
            return Err(Error::Message(format!(
                "job writes {page_bytes} bytes per page, the atlas holds {}",
                self.page_bytes
            )));
        }
        if let Some((_, _, slot)) = batch.iter().find(|(_, _, slot)| *slot >= self.slots) {
            return Err(Error::Message(format!(
                "page slot {slot} is outside the {}-slot atlas",
                self.slots
            )));
        }
        Ok(())
    }

    /// Submit `batch` without waiting: the frame pays record + submit only, and
    /// [`PageAtlas::wait`] collects the result (call it on the previous frame's
    /// batch). Slots in an in-flight batch must not be reused before the wait.
    pub fn submit_batch(
        &self,
        job: &mut Job<'_>,
        spec: TileSpec,
        batch: &[(u32, u32, usize)],
    ) -> Result<PendingBatch<'_>> {
        self.check_batch(job, spec, batch)?;
        self.decoder
            .submit_atlas_batch(job, spec, batch, &self.sets)
    }

    /// Wait for a submitted batch and fill in its wait/GPU times.
    pub fn wait(&self, pending: &mut PendingBatch<'_>) -> Result<BatchTimes> {
        self.decoder
            .wait_atlas_batch(pending, true)?
            .ok_or_else(|| Error::Message("a blocking wait returned no batch result".to_string()))
    }

    /// Collect a submitted batch without blocking: `None` while the GPU is
    /// still running it. The frame path polls this, so a frame never waits on
    /// the GPU; the slots stay reserved until the batch is collected.
    pub fn try_wait(&self, pending: &mut PendingBatch<'_>) -> Result<Option<BatchTimes>> {
        self.decoder.wait_atlas_batch(pending, false)
    }

    /// Read one page back to the host. Only for verification and tests: the
    /// frame path never calls it.
    pub fn read_page(&self, slot: usize) -> Result<Vec<u8>> {
        if slot >= self.slots {
            return Err(Error::Message(format!(
                "page slot {slot} is outside the {}-slot atlas",
                self.slots
            )));
        }
        self.buffer.read(
            &self.decoder.device,
            self.decoder.command_pool,
            self.decoder.queue,
            slot as u64 * self.page_bytes,
            self.page_bytes,
        )
    }
}

impl Drop for PageAtlas<'_> {
    fn drop(&mut self) {
        unsafe {
            self.decoder
                .device
                .free_descriptor_sets(self.decoder.descriptor_pool, &self.sets)
                .ok();
            self.buffer.destroy(&self.decoder.device);
        }
    }
}

impl GpuDecoder {
    /// Allocate a device-local [`PageAtlas`] of `slots` pages of `page_bytes`.
    /// `job` supplies the latents, weights and biases every slot's descriptor
    /// set shares; `page_bytes` must be a multiple of
    /// `minStorageBufferOffsetAlignment` (295,936 B is a multiple of 1024, so
    /// this holds for every conformant driver).
    pub fn create_page_atlas(
        &self,
        job: &Job<'_>,
        slots: usize,
        page_bytes: u64,
    ) -> Result<PageAtlas<'_>> {
        if !std::ptr::eq(job.decoder, self) {
            return Err(Error::Message(
                "atlas and job belong to different GpuDecoders".to_string(),
            ));
        }
        if slots == 0 || page_bytes == 0 {
            return Err(Error::Message("atlas needs at least one page".to_string()));
        }
        let align = self.info.min_storage_buffer_offset_alignment.max(1);
        if page_bytes % align != 0 {
            return Err(Error::Message(format!(
                "page of {page_bytes} bytes is not a multiple of minStorageBufferOffsetAlignment {align}"
            )));
        }
        let buffer = Buffer::create(
            &self.device,
            &self.mem_props,
            page_bytes * slots as u64,
            Memory::Device,
        )?;
        let result = (|| -> Result<Vec<vk::DescriptorSet>> {
            let set_layouts = [self.descriptor_set_layout];
            let alloc = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(self.descriptor_pool)
                .set_layouts(&set_layouts);
            let mut sets =
                unsafe { self.device.allocate_descriptor_sets(&alloc) }.map_err(|e| {
                    Error::Message(format!("allocating {slots} atlas descriptor sets: {e}"))
                })?;
            // Repeat the allocation until every slot has a set: this driver may
            // hand out fewer sets per call than requested.
            while sets.len() < slots {
                let alloc = vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(self.descriptor_pool)
                    .set_layouts(&set_layouts);
                let more = unsafe { self.device.allocate_descriptor_sets(&alloc) }?;
                if more.is_empty() {
                    break;
                }
                sets.extend(more);
            }
            // The infos have to outlive the writes (ash stores raw pointers).
            let mut infos = Vec::with_capacity(sets.len() * 5);
            for slot in 0..sets.len() {
                let offset = slot as u64 * page_bytes;
                for handle in [
                    job.buffers.latent.handle,
                    job.buffers.weights.handle,
                    job.buffers.biases.handle,
                ] {
                    infos.push(
                        vk::DescriptorBufferInfo::default()
                            .buffer(handle)
                            .offset(0)
                            .range(vk::WHOLE_SIZE),
                    );
                }
                for _ in 0..2 {
                    infos.push(
                        vk::DescriptorBufferInfo::default()
                            .buffer(buffer.handle)
                            .offset(offset)
                            .range(page_bytes),
                    );
                }
            }
            let mut writes = Vec::with_capacity(infos.len());
            for (i, info) in infos.iter().enumerate() {
                writes.push(write_set(sets[i / 5], (i % 5) as u32, info));
            }
            unsafe { self.device.update_descriptor_sets(&writes, &[]) };
            Ok(sets)
        })();
        match result {
            Ok(sets) if sets.len() == slots => Ok(PageAtlas {
                decoder: self,
                buffer,
                sets,
                page_bytes,
                slots,
            }),
            Ok(sets) => {
                unsafe {
                    self.device
                        .free_descriptor_sets(self.descriptor_pool, &sets)
                        .ok();
                    buffer.destroy(&self.device);
                }
                Err(Error::Message(format!(
                    "descriptor pool ran out after {} of {slots} atlas slots",
                    sets.len()
                )))
            }
            Err(e) => {
                unsafe { buffer.destroy(&self.device) };
                Err(e)
            }
        }
    }

    /// Record and submit every dispatch in `batch`, each with the descriptor
    /// set whose output binding is its slot, and return without waiting.
    fn submit_atlas_batch(
        &self,
        job: &mut Job<'_>,
        spec: TileSpec,
        batch: &[(u32, u32, usize)],
        sets: &[vk::DescriptorSet],
    ) -> Result<PendingBatch<'_>> {
        let alloc = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.command_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd = unsafe { self.device.allocate_command_buffers(&alloc) }?[0];
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let fence_info = vk::FenceCreateInfo::default();
        let fence = match unsafe { self.device.create_fence(&fence_info, None) } {
            Ok(f) => f,
            Err(e) => {
                unsafe { self.device.free_command_buffers(self.command_pool, &[cmd]) };
                return Err(e.into());
            }
        };
        let timed = self.timestamps_ok;
        let result = (|| -> Result<BatchTimes> {
            let start = Instant::now();
            unsafe { self.device.begin_command_buffer(cmd, &begin) }?;
            if timed {
                unsafe {
                    self.device.cmd_reset_query_pool(cmd, self.query_pool, 0, 2);
                    self.device.cmd_write_timestamp(
                        cmd,
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        self.query_pool,
                        0,
                    );
                }
            }
            for &(tile_x, tile_y, slot) in batch {
                let [ox, oy] = spec.tile_origin(tile_x, tile_y);
                job.set_origin(ox, oy);
                self.record_dispatch_into(cmd, job, sets[slot]);
            }
            if timed {
                unsafe {
                    self.device.cmd_write_timestamp(
                        cmd,
                        vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                        self.query_pool,
                        1,
                    );
                }
            }
            unsafe { self.device.end_command_buffer(cmd) }?;
            let record = start.elapsed();

            let submit_info = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
            let start = Instant::now();
            unsafe {
                self.device
                    .queue_submit(self.queue, std::slice::from_ref(&submit_info), fence)
            }?;
            let submit = start.elapsed();
            Ok(BatchTimes {
                record_ms: record.as_secs_f64() * 1e3,
                submit_ms: submit.as_secs_f64() * 1e3,
                wait_ms: 0.0,
                wall_ms: (record + submit).as_secs_f64() * 1e3,
                gpu_ms: None,
            })
        })();
        match result {
            Ok(times) => Ok(PendingBatch {
                decoder: self,
                cmd,
                fence,
                times,
                tiles: batch.len(),
                finished: false,
            }),
            Err(e) => {
                unsafe {
                    self.device.destroy_fence(fence, None);
                    self.device.free_command_buffers(self.command_pool, &[cmd]);
                }
                Err(e)
            }
        }
    }

    /// Collect `pending`: with `block` false, return `Ok(None)` when the GPU has
    /// not finished it yet instead of waiting.
    fn wait_atlas_batch(
        &self,
        pending: &mut PendingBatch<'_>,
        block: bool,
    ) -> Result<Option<BatchTimes>> {
        if pending.finished {
            return Ok(Some(pending.times));
        }
        let start = Instant::now();
        if !block {
            let status = unsafe { self.device.get_fence_status(pending.fence) }?;
            if !status {
                return Ok(None);
            }
        }
        if block {
            unsafe {
                self.device
                    .wait_for_fences(std::slice::from_ref(&pending.fence), true, u64::MAX)?
            };
        }
        let wait = start.elapsed();
        pending.finished = true;
        let mut times = pending.times;
        times.wait_ms = wait.as_secs_f64() * 1e3;
        times.wall_ms += times.wait_ms;
        if self.timestamps_ok {
            times.gpu_ms = Some(self.timestamp_delta_ns()? as f64 / 1e6);
        }
        pending.times = times;
        Ok(Some(times))
    }
}

/// A submitted [`PageAtlas::decode_batch`] that has not been waited on. The
/// slots it writes must not be reused until [`PageAtlas::wait`] returns; a
/// pipelined frame submits this frame's pages and waits on the previous
/// batch, so the fence is already signalled and the wait costs no GPU time.
pub struct PendingBatch<'a> {
    decoder: &'a GpuDecoder,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    times: BatchTimes,
    tiles: usize,
    finished: bool,
}

impl PendingBatch<'_> {
    /// Tiles in this batch.
    pub fn tiles(&self) -> usize {
        self.tiles
    }

    /// record + submit time, before waiting (the CPU cost of the frame).
    pub fn submit_times(&self) -> BatchTimes {
        self.times
    }
}

impl Drop for PendingBatch<'_> {
    fn drop(&mut self) {
        // Never leave a command buffer freed while the GPU still reads it.
        if !self.finished {
            unsafe {
                self.decoder
                    .device
                    .wait_for_fences(std::slice::from_ref(&self.fence), true, u64::MAX)
                    .ok();
            }
        }
        unsafe {
            self.decoder.device.destroy_fence(self.fence, None);
            self.decoder
                .device
                .free_command_buffers(self.decoder.command_pool, &[self.cmd]);
        }
    }
}

impl Drop for Job<'_> {
    fn drop(&mut self) {
        unsafe {
            self.decoder
                .device
                .free_descriptor_sets(self.decoder.descriptor_pool, &[self.descriptor_set])
                .ok();
            self.buffers.latent.destroy(&self.decoder.device);
            self.buffers.weights.destroy(&self.decoder.device);
            self.buffers.biases.destroy(&self.decoder.device);
            self.buffers.output.destroy(&self.decoder.device);
        }
    }
}

/// The legacy shaders want the f16 weights in their on-disk input-major order.
fn flat_weights(mlp: &weft::mlp::MlpF16) -> Vec<u8> {
    let mut out = Vec::with_capacity(6144 * 2);
    for layer in &mlp.layers {
        for w in &layer.weights {
            out.extend_from_slice(&w.to_bits().to_le_bytes());
        }
    }
    out
}

/// Repack the MLP into fp16 16x16 tiles: layer 0 as 4 KxN tiles, layer 1 as
/// 4x4, layer 2 as 4x1. This is the LDS layout `decode_coopmat32.comp` copies
/// straight through.
fn tiled_weights(mlp: &weft::mlp::MlpF16) -> Vec<u8> {
    // 288 halves per 16x16 tile (16 rows x 16 values + 2 padding halves), tiles
    // in K-then-N order exactly as the shaders index them: 64-hidden gives
    // 1x4, 4x4, 4x1 tiles (1152 + 4608 + 1152 halves), 16-hidden gives 1x1
    // three times (288 each, offset 0/288/576).
    let total: usize = mlp
        .layers
        .iter()
        .map(|l| (l.in_dim / 16) * (l.out_dim / 16) * 288)
        .sum();
    let mut out = Vec::with_capacity(total * 2);
    let mut push = |layer: &weft::mlp::LayerF16, kts: usize, nts: usize| {
        for kt in 0..kts {
            for nt in 0..nts {
                for k in 0..16 {
                    for n in 0..16 {
                        let w = layer.weight(kt * 16 + k, nt * 16 + n);
                        out.extend_from_slice(&w.to_bits().to_le_bytes());
                    }
                    // 2 halves of padding per row: coprimes with the 32 banks.
                    out.extend_from_slice(&[0u8; 4]);
                }
            }
        }
    };
    for layer in &mlp.layers {
        push(layer, layer.in_dim / 16, layer.out_dim / 16);
    }
    out
}

fn bytes_to_f32(bytes: Vec<u8>) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn storage_binding(binding: u32) -> vk::DescriptorSetLayoutBinding<'static> {
    vk::DescriptorSetLayoutBinding::default()
        .binding(binding)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
}

#[allow(mismatched_lifetime_syntaxes)]
fn write_set(
    set: vk::DescriptorSet,
    binding: u32,
    info: &vk::DescriptorBufferInfo,
) -> vk::WriteDescriptorSet {
    vk::WriteDescriptorSet::default()
        .dst_set(set)
        .dst_binding(binding)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .buffer_info(std::slice::from_ref(info))
}

pub(crate) fn create_pipeline(
    device: &Device,
    layout: vk::PipelineLayout,
    spv: &[u8],
) -> Result<vk::Pipeline> {
    assert!(spv.len() % 4 == 0, "SPIR-V size must be a multiple of 4");
    let mut code = Vec::with_capacity(spv.len() / 4);
    for chunk in spv.chunks_exact(4) {
        code.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    let module_info = vk::ShaderModuleCreateInfo::default().code(&code);
    let module = unsafe { device.create_shader_module(&module_info, None) }?;
    let name = c"main";
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(name);
    let info = vk::ComputePipelineCreateInfo::default()
        .stage(stage)
        .layout(layout);
    let result = unsafe {
        device.create_compute_pipelines(
            vk::PipelineCache::null(),
            std::slice::from_ref(&info),
            None,
        )
    };
    unsafe { device.destroy_shader_module(module, None) };
    match result {
        Ok(pipelines) => Ok(pipelines[0]),
        Err((_, e)) => Err(e.into()),
    }
}

fn one_time(
    device: &Device,
    pool: vk::CommandPool,
    queue: vk::Queue,
    f: impl FnOnce(vk::CommandBuffer),
) -> Result<SubmitTimes> {
    let alloc = vk::CommandBufferAllocateInfo::default()
        .command_pool(pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    let cmd = unsafe { device.allocate_command_buffers(&alloc) }?[0];
    let begin =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    let fence_info = vk::FenceCreateInfo::default();
    let fence = unsafe { device.create_fence(&fence_info, None) }?;
    let result = (|| -> Result<SubmitTimes> {
        let start = Instant::now();
        unsafe { device.begin_command_buffer(cmd, &begin) }?;
        f(cmd);
        unsafe { device.end_command_buffer(cmd) }?;
        let record = start.elapsed();
        let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
        let start = Instant::now();
        unsafe { device.queue_submit(queue, std::slice::from_ref(&submit), fence) }?;
        let submit = start.elapsed();
        let start = Instant::now();
        unsafe { device.wait_for_fences(std::slice::from_ref(&fence), true, u64::MAX) }?;
        Ok(SubmitTimes {
            record,
            submit,
            wait: start.elapsed(),
        })
    })();
    unsafe {
        device.destroy_fence(fence, None);
        device.free_command_buffers(pool, &[cmd]);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ticks_to_ns_masks_and_wraps() {
        assert_eq!(ticks_to_ns(100, 350, 64, 10.0), 2500);
        assert_eq!(ticks_to_ns((1 << 36) - 10, 5, 36, 10.0), 150);
        assert_eq!(ticks_to_ns((1 << 40) | 100, 350, 36, 10.0), 2500);
    }
}
