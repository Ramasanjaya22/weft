//! Vulkan compute decoder. Two pipelines share one descriptor layout:
//! `decode` (scalar fp16 math, f32 accumulator) and `decode_coopmat`
//! (`VK_KHR_cooperative_matrix`, fp16 A/B, f32 C/D).

use std::ffi::c_char;
use std::mem::size_of;
use std::time::Instant;

use ash::{vk, Device, Entry, Instance};
use ntc_core::{LatentSet, Mlp};

use crate::info::{create_entry, create_instance, pick_device, query_info, GpuInfo};
use crate::{Backend, DecodePath, Error, Result};

const SCALAR_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/decode.spv"));
const COOP_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/decode_coopmat.spv"));

const CHANNELS_OUT: u32 = 16;
const SCALAR_WORKGROUP: u32 = 64;
const COOP_PIXELS_PER_GROUP: u32 = 16;

/// Matches the std430 push-constant block in both shaders.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct Push {
    region: [u32; 2],
    full: [u32; 2],
    origin: [u32; 2],
    lod: f32,
    mip: u32,
    t_size: [u32; 4],
    t_blocks: [u32; 4],
    t_off: [[f32; 2]; 4],
    t_base: [u32; 4],
}

const _: () = assert!(size_of::<Push>() == 112, "push constant size");

#[derive(Debug)]
pub struct Bench {
    pub iterations: u32,
    pub gpu_ns: Option<u64>,
    pub wall_seconds: f64,
}

struct Buffer {
    handle: vk::Buffer,
    memory: vk::DeviceMemory,
    size: u64,
    host_visible: bool,
    mem_props: vk::PhysicalDeviceMemoryProperties,
}

impl Buffer {
    fn create(
        device: &Device,
        mem_props: &vk::PhysicalDeviceMemoryProperties,
        size: u64,
        host_visible: bool,
    ) -> Result<Self> {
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
        let wanted = if host_visible {
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT
        } else {
            vk::MemoryPropertyFlags::DEVICE_LOCAL
        };
        let mut chosen = None;
        for i in 0..mem_props.memory_type_count {
            if req.memory_type_bits & (1 << i) == 0 {
                continue;
            }
            let flags = mem_props.memory_types[i as usize].property_flags;
            if flags.contains(wanted) {
                chosen = Some(i);
                break;
            }
        }
        let index = chosen.ok_or_else(|| {
            Error::Message(format!(
                "no memory type for {} buffer of {size} bytes",
                if host_visible {
                    "host-visible"
                } else {
                    "device-local"
                }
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
            mem_props: *mem_props,
        })
    }

    fn write(&self, device: &Device, data: &[u8]) -> Result<()> {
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

    fn read(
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
        let staging = Buffer::create(device, &self.mem_props, len, true)?;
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

    unsafe fn destroy(&self, device: &Device) {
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
    device: Device,
    queue: vk::Queue,
    _queue_family: u32,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    descriptor_set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    pipeline_layout: vk::PipelineLayout,
    pipeline_scalar: vk::Pipeline,
    pipeline_coop: Option<vk::Pipeline>,
    command_pool: vk::CommandPool,
    query_pool: vk::QueryPool,
    timestamps_ok: bool,
}

impl GpuDecoder {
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
                features12.p_next = &mut coop_feature as *mut _ as *mut std::ffi::c_void;
            }
            let mut features11 = vk::PhysicalDeviceVulkan11Features::default();
            features11.storage_buffer16_bit_access = vk::TRUE;
            features11.p_next = &mut features12 as *mut _ as *mut std::ffi::c_void;
            let priorities = [1.0f32];
            let queue_info = vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family)
                .queue_priorities(&priorities);
            let mut device_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(std::slice::from_ref(&queue_info))
                .enabled_extension_names(&ext_ptrs);
            device_info.p_next = &mut features11 as *mut _ as *mut std::ffi::c_void;
            let device = unsafe { instance.create_device(pd, &device_info, None) }?;
            let queue = unsafe { device.get_device_queue(queue_family, 0) };
            let mem_props = unsafe { instance.get_physical_device_memory_properties(pd) };
            let queue_families =
                unsafe { instance.get_physical_device_queue_family_properties(pd) };
            let timestamp_valid = queue_families
                .get(queue_family as usize)
                .map(|q| q.timestamp_valid_bits > 0)
                .unwrap_or(false);

            let bindings = [
                storage_binding(0),
                storage_binding(1),
                storage_binding(2),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(3)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
            ];
            let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            let descriptor_set_layout =
                unsafe { device.create_descriptor_set_layout(&dsl_info, None) }?;

            let pool_sizes = [vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(4 * 128)];
            let pool_info = vk::DescriptorPoolCreateInfo::default()
                .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
                .max_sets(128)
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
            let pipeline_coop = if enable_coop {
                Some(create_pipeline(&device, pipeline_layout, COOP_SPV)?)
            } else {
                None
            };

            let cp_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(queue_family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let command_pool = unsafe { device.create_command_pool(&cp_info, None) }?;
            let qp_info = vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(2);
            let query_pool = unsafe { device.create_query_pool(&qp_info, None) }?;

            let timestamps_ok = timestamp_valid && info.timestamp_period > 0.0;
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
                pipeline_scalar,
                pipeline_coop,
                command_pool,
                query_pool,
                timestamps_ok,
            })
        })();
        setup
    }

    /// Which path a request resolves to, plus the reason string `bench` prints.
    pub fn chosen(&self, backend: Backend) -> Result<(DecodePath, String)> {
        match backend {
            Backend::Scalar => Ok((DecodePath::Scalar, "forced by --path scalar".to_string())),
            Backend::CoopMat => {
                if self.pipeline_coop.is_some() {
                    Ok((
                        DecodePath::CoopMat,
                        "forced by --path coopmat; driver advertised the configuration".to_string(),
                    ))
                } else {
                    Err(Error::Message(format!(
                        "coopmat requested but unavailable: {}",
                        self.info.selected_reason()
                    )))
                }
            }
            Backend::Auto => {
                if self.pipeline_coop.is_some() {
                    Ok((DecodePath::CoopMat, self.info.selected_reason()))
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
        let (path, reason) = self.chosen(backend)?;
        if !mlp.is_aligned() {
            return Err(Error::Message(
                "MLP must be aligned (call Mlp::align or use Mlp::open) before GPU upload"
                    .to_string(),
            ));
        }
        let pipeline = match path {
            DecodePath::Scalar => self.pipeline_scalar,
            DecodePath::CoopMat => self.pipeline_coop.expect("checked"),
        };
        let total_pixels = u64::from(region_w) * u64::from(region_h);
        let output_bytes = total_pixels * u64::from(CHANNELS_OUT) * 4;
        if output_bytes > u64::from(self.info.max_storage_buffer_range) {
            return Err(Error::Message(format!(
                "output needs {output_bytes} bytes, maxStorageBufferRange is {} (choose a smaller --width/--height or read bands)",
                self.info.max_storage_buffer_range
            )));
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
            origin: [origin_x, origin_y],
            lod: latents.lod_value(mip),
            mip,
            ..Default::default()
        };
        for (i, m) in loaded.iter().enumerate() {
            if m.width > 0xffff || m.height > 0xffff || m.blocks_w > 0xffff || m.blocks_h > 0xffff {
                return Err(Error::Message(format!(
                    "texture {i} dimensions {}x{} / blocks {}x{} do not fit the packed push constant",
                    m.width, m.height, m.blocks_w, m.blocks_h
                )));
            }
            push.t_base[i] = (block_bytes.len() / 8) as u32;
            push.t_size[i] = m.width | (m.height << 16);
            push.t_blocks[i] = m.blocks_w | (m.blocks_h << 16);
            push.t_off[i] = latents.textures[i].uv_offset;
            block_bytes.extend_from_slice(&m.blocks);
        }

        // Weights: w0 (16x64), w1 (64x64), w2 (64x16), all input-major.
        let f16_mlp = mlp.to_f16();
        let dims = [
            (f16_mlp.layers[0].in_dim, f16_mlp.layers[0].out_dim),
            (f16_mlp.layers[1].in_dim, f16_mlp.layers[1].out_dim),
            (f16_mlp.layers[2].in_dim, f16_mlp.layers[2].out_dim),
        ];
        if dims != [(16, 64), (64, 64), (64, 16)] {
            return Err(Error::Message(format!(
                "GPU shaders are specialized for 13->64->64->13 padded to 16/64/64/16, got {dims:?}"
            )));
        }
        let mut weight_bytes = Vec::with_capacity(6144 * 2);
        for layer in &f16_mlp.layers {
            for w in &layer.weights {
                weight_bytes.extend_from_slice(&w.to_bits().to_le_bytes());
            }
        }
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
            true,
        )?;
        latent.write(&self.device, &block_bytes)?;
        let weights = Buffer::create(
            &self.device,
            &self.mem_props,
            weight_bytes.len() as u64,
            true,
        )?;
        weights.write(&self.device, &weight_bytes)?;
        let biases = Buffer::create(&self.device, &self.mem_props, bias_bytes.len() as u64, true)?;
        biases.write(&self.device, &bias_bytes)?;
        let output = Buffer::create(&self.device, &self.mem_props, output_bytes, false)?;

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
        ];
        let writes = [
            write_set(descriptor_set, 0, &infos[0]),
            write_set(descriptor_set, 1, &infos[1]),
            write_set(descriptor_set, 2, &infos[2]),
            write_set(descriptor_set, 3, &infos[3]),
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
            region_w,
            region_h,
        })
    }

    fn record_dispatch(&self, cmd: vk::CommandBuffer, job: &Job<'_>) {
        let total = u64::from(job.region_w) * u64::from(job.region_h);
        let (groups, per_group) = match job.path {
            DecodePath::Scalar => (
                total.div_ceil(u64::from(SCALAR_WORKGROUP)),
                SCALAR_WORKGROUP,
            ),
            DecodePath::CoopMat => (
                total.div_ceil(u64::from(COOP_PIXELS_PER_GROUP)),
                COOP_PIXELS_PER_GROUP,
            ),
        };
        debug_assert!(per_group > 0);
        unsafe {
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, job.pipeline);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[job.descriptor_set],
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

    pub fn run_once(&self, f: impl FnOnce(vk::CommandBuffer)) -> Result<()> {
        one_time(&self.device, self.command_pool, self.queue, f)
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
            if let Some(p) = self.pipeline_coop.take() {
                self.device.destroy_pipeline(p, None);
            }
            self.device.destroy_pipeline(self.pipeline_scalar, None);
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
    decoder: &'a GpuDecoder,
    pipeline: vk::Pipeline,
    pub path: DecodePath,
    pub reason: String,
    descriptor_set: vk::DescriptorSet,
    buffers: BufferPair,
    push: Push,
    pub region_w: u32,
    pub region_h: u32,
}

impl Job<'_> {
    pub fn dispatch(&self) -> Result<()> {
        self.decoder
            .run_once(|cmd| self.decoder.record_dispatch(cmd, self))
    }

    /// Run once and read the whole output (16 f32 per pixel).
    pub fn run(&self) -> Result<Vec<f32>> {
        self.dispatch()?;
        let len = u64::from(self.region_w) * u64::from(self.region_h) * u64::from(CHANNELS_OUT) * 4;
        let bytes = self.buffers.output.read(
            &self.decoder.device,
            self.decoder.command_pool,
            self.decoder.queue,
            0,
            len,
        )?;
        Ok(bytes_to_f32(bytes))
    }

    /// Read `rows` output rows starting at `y0`. Used by `compare` to keep
    /// memory bounded on the 4096^2 set.
    pub fn read_band(&self, y0: u32, rows: u32) -> Result<Vec<f32>> {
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
            let result = self.decoder.run_once(|cmd| unsafe {
                let d = &self.decoder.device;
                d.cmd_reset_query_pool(cmd, self.decoder.query_pool, 0, 2);
                d.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    self.decoder.query_pool,
                    0,
                );
                for _ in 0..iterations {
                    self.decoder.record_dispatch(cmd, self);
                }
                d.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    self.decoder.query_pool,
                    1,
                );
            });
            if let Ok(()) = result {
                let mut values = [0u64; 2];
                unsafe {
                    self.decoder.device.get_query_pool_results(
                        self.decoder.query_pool,
                        0,
                        &mut values,
                        vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                    )?;
                }
                let ticks = values[1].saturating_sub(values[0]);
                gpu_ns =
                    Some((ticks as f64 * f64::from(self.decoder.info.timestamp_period)) as u64);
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

fn create_pipeline(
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
) -> Result<()> {
    let alloc = vk::CommandBufferAllocateInfo::default()
        .command_pool(pool)
        .level(vk::CommandBufferLevel::PRIMARY)
        .command_buffer_count(1);
    let cmd = unsafe { device.allocate_command_buffers(&alloc) }?[0];
    let begin =
        vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
    let fence_info = vk::FenceCreateInfo::default();
    let fence = unsafe { device.create_fence(&fence_info, None) }?;
    let result = (|| -> Result<()> {
        unsafe { device.begin_command_buffer(cmd, &begin) }?;
        f(cmd);
        unsafe { device.end_command_buffer(cmd) }?;
        let submit = vk::SubmitInfo::default().command_buffers(std::slice::from_ref(&cmd));
        unsafe {
            device.queue_submit(queue, std::slice::from_ref(&submit), fence)?;
            device.wait_for_fences(std::slice::from_ref(&fence), true, u64::MAX)?;
        }
        Ok(())
    })();
    unsafe {
        device.destroy_fence(fence, None);
        device.free_command_buffers(pool, &[cmd]);
    }
    result
}
