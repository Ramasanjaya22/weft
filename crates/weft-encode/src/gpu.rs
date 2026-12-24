//! The smallest Vulkan host that can run one of Intel's compute kernels: a device, host-visible
//! buffers, one pipeline per kernel, and a blocking dispatch. Everything it creates is destroyed
//! when `Gpu` drops.

use std::cell::RefCell;
use std::ffi::CString;

use ash::vk;

pub struct Buffer {
    pub handle: vk::Buffer,
    mapped: *mut u8,
    pub len: usize,
}

impl Buffer {
    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.mapped, self.len) }
    }
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.mapped, self.len) }
    }
}

/// What a descriptor binding holds.
pub enum Bind<'a> {
    Uniform(&'a Buffer),
    /// A uniform buffer read at a dynamic offset; the binding covers `slot` bytes.
    UniformDynamic(&'a Buffer, u64),
    Storage(&'a Buffer),
    SampledImage(vk::ImageView),
    Sampler(vk::Sampler),
}

impl Bind<'_> {
    pub fn kind(&self) -> vk::DescriptorType {
        match self {
            Bind::Uniform(_) => vk::DescriptorType::UNIFORM_BUFFER,
            Bind::UniformDynamic(..) => vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
            Bind::Storage(_) => vk::DescriptorType::STORAGE_BUFFER,
            Bind::SampledImage(_) => vk::DescriptorType::SAMPLED_IMAGE,
            Bind::Sampler(_) => vk::DescriptorType::SAMPLER,
        }
    }
}

/// A compute pipeline with its own descriptor pool, for kernels bound to several sets.
pub struct Kernel {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set_layout: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
}

impl Kernel {
    /// The single-set form used by [`Gpu::dispatch`].
    pub fn pipe(&self, set: vk::DescriptorSet) -> Pipe {
        Pipe {
            pipeline: self.pipeline,
            layout: self.layout,
            set,
        }
    }
}

/// Records into one command buffer inside [`Gpu::record`].
pub struct Recorder<'a> {
    device: &'a ash::Device,
    cmd: vk::CommandBuffer,
}

impl Recorder<'_> {
    pub unsafe fn dispatch(
        &self,
        kernel: &Kernel,
        set: vk::DescriptorSet,
        dynamic: &[u32],
        groups: (u32, u32, u32),
    ) {
        let d = self.device;
        d.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, kernel.pipeline);
        d.cmd_bind_descriptor_sets(
            self.cmd,
            vk::PipelineBindPoint::COMPUTE,
            kernel.layout,
            0,
            &[set],
            dynamic,
        );
        d.cmd_dispatch(self.cmd, groups.0, groups.1, groups.2);
    }

    pub unsafe fn reset_queries(&self, pool: vk::QueryPool, count: u32) {
        self.device.cmd_reset_query_pool(self.cmd, pool, 0, count);
    }

    /// A timestamp taken once every earlier command has finished.
    pub unsafe fn timestamp(&self, pool: vk::QueryPool, index: u32) {
        self.device.cmd_write_timestamp(
            self.cmd,
            vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            pool,
            index,
        );
    }

    /// Every compute write before this is visible to every compute read and write after it.
    pub unsafe fn barrier(&self) {
        self.device.cmd_pipeline_barrier(
            self.cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(
                    vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::HOST_READ,
                )],
            &[],
            &[],
        );
    }
}

pub struct Pipe {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set: vk::DescriptorSet,
}

#[derive(Default)]
struct Owned {
    buffers: Vec<(vk::Buffer, vk::DeviceMemory)>,
    images: Vec<(vk::ImageView, vk::Image, vk::DeviceMemory)>,
    samplers: Vec<vk::Sampler>,
    queries: Vec<vk::QueryPool>,
    pipelines: Vec<(
        vk::Pipeline,
        vk::PipelineLayout,
        vk::DescriptorSetLayout,
        vk::ShaderModule,
        vk::DescriptorPool,
    )>,
}

pub struct Gpu {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    pub name: String,
    /// Nanoseconds per timestamp tick.
    pub timestamp_ns: f64,
    /// VK_EXT_shader_atomic_float with shaderBufferFloat32AtomicAdd, enabled when present.
    pub atomic_float_add: bool,
    /// Force buffers into host memory even when mappable VRAM exists (SPV_SYSTEM_MEMORY=1).
    pub system_memory: bool,
    /// Memory property flags of every buffer allocated so far, for the report.
    pub placements: RefCell<std::collections::BTreeSet<String>>,
    owned: RefCell<Owned>,
}

impl Gpu {
    pub unsafe fn new() -> anyhow::Result<Gpu> {
        let entry = ash::Entry::load().map_err(|e| anyhow::anyhow!("loading libvulkan: {e}"))?;
        // 1.3: the backward kernel is SPIR-V 1.5 (built for vulkan1.2), which a 1.1 device must not
        // be given. RADV crashed inside vkCreateComputePipelines when it was.
        let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 3, 0));
        let instance = entry.create_instance(
            &vk::InstanceCreateInfo::default().application_info(&app),
            None,
        )?;
        let (physical, family) = instance
            .enumerate_physical_devices()?
            .into_iter()
            .find_map(|d| {
                let families = instance.get_physical_device_queue_family_properties(d);
                // Prefer a compute-only family (no GRAPHICS): on this GPU family 0 is the
                // universal queue the desktop compositor shares, and long training submits
                // on it are what makes the desktop lag during GPU runs.
                families
                    .iter()
                    .position(|f| {
                        f.queue_flags.contains(vk::QueueFlags::COMPUTE)
                            && !f.queue_flags.contains(vk::QueueFlags::GRAPHICS)
                    })
                    .or_else(|| {
                        families
                            .iter()
                            .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
                    })
                    .map(|i| (d, i as u32))
            })
            .ok_or_else(|| anyhow::anyhow!("no device with a compute queue"))?;
        let props = instance.get_physical_device_properties(physical);
        let name = props
            .device_name_as_c_str()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "device".into());
        let priorities = [1.0f32];
        let device_exts = instance.enumerate_device_extension_properties(physical)?;
        let has_global_priority = device_exts
            .iter()
            .any(|e| e.extension_name_as_c_str().ok() == Some(ash::khr::global_priority::NAME));
        let mut global_priority_info = vk::DeviceQueueGlobalPriorityCreateInfoKHR::default()
            .global_priority(vk::QueueGlobalPriorityKHR::LOW);
        let mut queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities);
        // Ask the driver to schedule this queue below the compositor's, so a long training
        // submit does not starve desktop compositing. Silently a no-op if unsupported.
        if has_global_priority {
            queue_info = queue_info.push_next(&mut global_priority_info);
        }
        let queues = [queue_info];
        let has_ext = device_exts
            .iter()
            .any(|e| e.extension_name_as_c_str().ok() == Some(ash::ext::shader_atomic_float::NAME));
        let mut queried = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default();
        if has_ext {
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut queried);
            instance.get_physical_device_features2(physical, &mut f2);
        }
        let atomic_float_add = has_ext && queried.shader_buffer_float32_atomic_add == vk::TRUE;
        // Out-of-range buffer reads return zero, as on D3D12. Intel's trainer samples latent mips
        // past the end of the shorter chains (`lodMax` is the longest chain's count); D3D12
        // defines that read as zero, Vulkan only with robustBufferAccess2.
        let has_robust2 = device_exts
            .iter()
            .any(|e| e.extension_name_as_c_str().ok() == Some(ash::ext::robustness2::NAME));
        let mut enable = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default()
            .shader_buffer_float32_atomic_add(true)
            .shader_shared_float32_atomic_add(queried.shader_shared_float32_atomic_add == vk::TRUE);
        // Vulkan 1.3 core: pick wave32 or wave64 per pipeline (VK_EXT_subgroup_size_control).
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default().subgroup_size_control(true);
        let mut exts = Vec::new();
        if atomic_float_add {
            exts.push(ash::ext::shader_atomic_float::NAME.as_ptr());
        }
        if has_robust2 {
            exts.push(ash::ext::robustness2::NAME.as_ptr());
        }
        if has_global_priority {
            exts.push(ash::khr::global_priority::NAME.as_ptr());
        }
        let mut robust2 =
            vk::PhysicalDeviceRobustness2FeaturesEXT::default().robust_buffer_access2(true);
        let features = vk::PhysicalDeviceFeatures::default().robust_buffer_access(has_robust2);
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&exts)
            .enabled_features(&features)
            .push_next(&mut v13);
        if atomic_float_add {
            info = info.push_next(&mut enable);
        }
        if has_robust2 {
            info = info.push_next(&mut robust2);
        }
        let device = instance.create_device(physical, &info, None)?;
        let queue = device.get_device_queue(family, 0);
        let cmd_pool = device.create_command_pool(
            &vk::CommandPoolCreateInfo::default()
                .queue_family_index(family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
            None,
        )?;
        let mem_props = instance.get_physical_device_memory_properties(physical);
        let timestamp_ns = f64::from(props.limits.timestamp_period);
        Ok(Gpu {
            _entry: entry,
            instance,
            device,
            queue,
            cmd_pool,
            mem_props,
            name,
            timestamp_ns,
            atomic_float_add,
            system_memory: std::env::var("SPV_SYSTEM_MEMORY").is_ok_and(|v| v == "1"),
            placements: RefCell::default(),
            owned: RefCell::default(),
        })
    }

    /// Host-visible, host-coherent, zero-filled.
    pub unsafe fn buffer(&self, len: usize, usage: vk::BufferUsageFlags) -> anyhow::Result<Buffer> {
        let d = &self.device;
        let handle = d.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(len as u64)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )?;
        let req = d.get_buffer_memory_requirements(handle);
        // Prefer VRAM the host can map (resizable BAR). System memory works for plain loads and
        // stores, but atomics on it leave the GPU's L2 (see `accumulate` in main.rs).
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let pick = |want: vk::MemoryPropertyFlags| {
            (0..self.mem_props.memory_type_count).find(|i| {
                req.memory_type_bits & (1 << i) != 0
                    && self.mem_props.memory_types[*i as usize]
                        .property_flags
                        .contains(want)
            })
        };
        let kind = if self.system_memory {
            None
        } else {
            pick(host | vk::MemoryPropertyFlags::DEVICE_LOCAL)
        }
        .or_else(|| pick(host))
        .ok_or_else(|| anyhow::anyhow!("no host-visible coherent memory"))?;
        self.placements.borrow_mut().insert(format!(
            "{:?}",
            self.mem_props.memory_types[kind as usize].property_flags
        ));
        let memory = d.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(kind),
            None,
        )?;
        d.bind_buffer_memory(handle, memory, 0)?;
        let mapped = d.map_memory(memory, 0, req.size, vk::MemoryMapFlags::empty())? as *mut u8;
        std::ptr::write_bytes(mapped, 0, len);
        self.owned.borrow_mut().buffers.push((handle, memory));
        Ok(Buffer {
            handle,
            mapped,
            len,
        })
    }

    /// Host-visible coherent buffer in system memory (not device-local): the GPU can write it
    /// and the CPU then reads it at RAM speed instead of PCIe BAR speed. For export staging.
    pub unsafe fn staging_buffer(
        &self,
        len: usize,
        usage: vk::BufferUsageFlags,
    ) -> anyhow::Result<Buffer> {
        let d = &self.device;
        let handle = d.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(len as u64)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )?;
        let req = d.get_buffer_memory_requirements(handle);
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let pick = |want: vk::MemoryPropertyFlags, avoid: vk::MemoryPropertyFlags| {
            (0..self.mem_props.memory_type_count).find(|i| {
                let f = self.mem_props.memory_types[*i as usize].property_flags;
                req.memory_type_bits & (1 << i) != 0 && f.contains(want) && !f.contains(avoid)
            })
        };
        let kind = pick(host, vk::MemoryPropertyFlags::DEVICE_LOCAL)
            .or_else(|| pick(host, vk::MemoryPropertyFlags::empty()))
            .ok_or_else(|| anyhow::anyhow!("no host-visible coherent memory"))?;
        let memory = d.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(kind),
            None,
        )?;
        d.bind_buffer_memory(handle, memory, 0)?;
        let mapped = d.map_memory(memory, 0, req.size, vk::MemoryMapFlags::empty())? as *mut u8;
        std::ptr::write_bytes(mapped, 0, len);
        self.owned.borrow_mut().buffers.push((handle, memory));
        Ok(Buffer {
            handle,
            mapped,
            len,
        })
    }

    /// One compute pipeline whose single descriptor set holds `bindings`.
    pub unsafe fn pipeline(
        &self,
        code: &[u32],
        entry: &str,
        bindings: &[(u32, Bind)],
    ) -> anyhow::Result<Pipe> {
        let kinds: Vec<_> = bindings.iter().map(|(b, r)| (*b, r.kind())).collect();
        let kernel = self.kernel(code, entry, &kinds, 1)?;
        let set = self.set(&kernel, bindings)?;
        Ok(Pipe {
            pipeline: kernel.pipeline,
            layout: kernel.layout,
            set,
        })
    }

    /// A compute pipeline and a pool for up to `max_sets` descriptor sets of its layout.
    pub unsafe fn kernel(
        &self,
        code: &[u32],
        entry: &str,
        kinds: &[(u32, vk::DescriptorType)],
        max_sets: u32,
    ) -> anyhow::Result<Kernel> {
        self.kernel_with(code, entry, kinds, max_sets, None)
    }

    /// [`Gpu::kernel`] with a required subgroup size (32 or 64) when `subgroup` is set.
    pub unsafe fn kernel_with(
        &self,
        code: &[u32],
        entry: &str,
        kinds: &[(u32, vk::DescriptorType)],
        max_sets: u32,
        subgroup: Option<u32>,
    ) -> anyhow::Result<Kernel> {
        let d = &self.device;
        let binds: Vec<_> = kinds
            .iter()
            .map(|(b, k)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(*b)
                    .descriptor_type(*k)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let set_layout = d.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&binds),
            None,
        )?;
        let layout = d.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().set_layouts(&[set_layout]),
            None,
        )?;
        let module =
            d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None)?;
        let entry_c = CString::new(entry)?;
        let mut required = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(subgroup.unwrap_or(0));
        let mut stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(&entry_c);
        if subgroup.is_some() {
            // No REQUIRE_FULL_SUBGROUPS: `backward` has a 16x16 workgroup, and the flag needs the X
            // size to be a multiple of the subgroup size.
            stage = stage.push_next(&mut required);
        }
        let pipeline = d
            .create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(layout)],
                None,
            )
            .map_err(|(_, e)| anyhow::anyhow!("creating the {entry} pipeline: {e}"))?[0];
        let mut counts: std::collections::BTreeMap<i32, u32> = Default::default();
        for (_, k) in kinds {
            *counts.entry(k.as_raw()).or_default() += max_sets;
        }
        let sizes: Vec<_> = counts
            .iter()
            .map(|(k, n)| {
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::from_raw(*k))
                    .descriptor_count(*n)
            })
            .collect();
        let pool = d.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(max_sets)
                .pool_sizes(&sizes),
            None,
        )?;
        self.owned
            .borrow_mut()
            .pipelines
            .push((pipeline, layout, set_layout, module, pool));
        Ok(Kernel {
            pipeline,
            layout,
            set_layout,
            pool,
        })
    }

    /// One descriptor set of `kernel`'s layout holding `bindings`.
    pub unsafe fn set(
        &self,
        kernel: &Kernel,
        bindings: &[(u32, Bind)],
    ) -> anyhow::Result<vk::DescriptorSet> {
        let d = &self.device;
        let set = d.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(kernel.pool)
                .set_layouts(&[kernel.set_layout]),
        )?[0];
        let buffer_infos: Vec<[vk::DescriptorBufferInfo; 1]> = bindings
            .iter()
            .map(|(_, r)| match r {
                Bind::Uniform(b) | Bind::Storage(b) => [vk::DescriptorBufferInfo::default()
                    .buffer(b.handle)
                    .offset(0)
                    .range(b.len as u64)],
                Bind::UniformDynamic(b, slot) => [vk::DescriptorBufferInfo::default()
                    .buffer(b.handle)
                    .offset(0)
                    .range(*slot)],
                _ => [vk::DescriptorBufferInfo::default()],
            })
            .collect();
        let image_infos: Vec<[vk::DescriptorImageInfo; 1]> = bindings
            .iter()
            .map(|(_, r)| match r {
                Bind::SampledImage(v) => [vk::DescriptorImageInfo::default()
                    .image_view(*v)
                    .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)],
                Bind::Sampler(s) => [vk::DescriptorImageInfo::default().sampler(*s)],
                _ => [vk::DescriptorImageInfo::default()],
            })
            .collect();
        let writes: Vec<_> = bindings
            .iter()
            .enumerate()
            .map(|(i, (b, r))| {
                let w = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(*b)
                    .descriptor_type(r.kind());
                match r {
                    Bind::Uniform(_) | Bind::Storage(_) | Bind::UniformDynamic(..) => {
                        w.buffer_info(&buffer_infos[i])
                    }
                    _ => w.image_info(&image_infos[i]),
                }
            })
            .collect();
        d.update_descriptor_sets(&writes, &[]);
        Ok(set)
    }

    pub unsafe fn timestamp_pool(&self, count: u32) -> anyhow::Result<vk::QueryPool> {
        let pool = self.device.create_query_pool(
            &vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(count),
            None,
        )?;
        self.owned.borrow_mut().queries.push(pool);
        Ok(pool)
    }

    /// Raw ticks of the first `count` queries; multiply by `timestamp_ns`.
    pub unsafe fn timestamps(&self, pool: vk::QueryPool, count: u32) -> anyhow::Result<Vec<u64>> {
        let mut out = vec![0u64; count as usize];
        self.device.get_query_pool_results(
            pool,
            0,
            &mut out,
            vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
        )?;
        Ok(out)
    }

    /// Record any number of dispatches into one command buffer, submit, wait.
    pub unsafe fn record(&self, body: impl FnOnce(&Recorder)) -> anyhow::Result<()> {
        self.submit(|cmd| {
            body(&Recorder {
                device: &self.device,
                cmd,
            })
        })
    }

    /// A 1x1 RGBA32F image holding one colour, ready to sample. A constant texture makes any
    /// filtered sample return that colour, so the test needs no model of the sampler.
    pub unsafe fn constant_image(&self, rgba: [f32; 4]) -> anyhow::Result<vk::ImageView> {
        self.image_rgba32f(&[(1, 1, rgba.to_vec())])
    }

    /// An RGBA32F image with the given mip levels (`(width, height, texels)`, mip 0 first),
    /// device-local, uploaded through a staging buffer, ready to sample.
    pub unsafe fn image_rgba32f(
        &self,
        levels: &[(u32, u32, Vec<f32>)],
    ) -> anyhow::Result<vk::ImageView> {
        let d = &self.device;
        let format = vk::Format::R32G32B32A32_SFLOAT;
        let (w0, h0) = (levels[0].0, levels[0].1);
        let image = d.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D {
                    width: w0,
                    height: h0,
                    depth: 1,
                })
                .mip_levels(levels.len() as u32)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .tiling(vk::ImageTiling::OPTIMAL)
                .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST)
                .initial_layout(vk::ImageLayout::UNDEFINED),
            None,
        )?;
        let req = d.get_image_memory_requirements(image);
        let kind = (0..self.mem_props.memory_type_count)
            .find(|i| {
                req.memory_type_bits & (1 << i) != 0
                    && self.mem_props.memory_types[*i as usize]
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .ok_or_else(|| anyhow::anyhow!("no device-local memory for an image"))?;
        let memory = d.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(kind),
            None,
        )?;
        d.bind_image_memory(image, memory, 0)?;
        let total: usize = levels.iter().map(|l| l.2.len() * 4).sum();
        let mut staging = self.buffer(total, vk::BufferUsageFlags::TRANSFER_SRC)?;
        let mut regions = Vec::new();
        let mut at = 0usize;
        for (mip, (w, h, texels)) in levels.iter().enumerate() {
            anyhow::ensure!(
                texels.len() == (*w * *h * 4) as usize,
                "mip {mip} has {} floats",
                texels.len()
            );
            for (k, v) in texels.iter().enumerate() {
                staging.bytes_mut()[at + 4 * k..at + 4 * k + 4].copy_from_slice(&v.to_le_bytes());
            }
            regions.push(
                vk::BufferImageCopy::default()
                    .buffer_offset(at as u64)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .mip_level(mip as u32)
                            .layer_count(1),
                    )
                    .image_extent(vk::Extent3D {
                        width: *w,
                        height: *h,
                        depth: 1,
                    }),
            );
            at += texels.len() * 4;
        }
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(levels.len() as u32)
            .layer_count(1);
        let barrier = |old, new, src, dst| {
            vk::ImageMemoryBarrier::default()
                .old_layout(old)
                .new_layout(new)
                .src_access_mask(src)
                .dst_access_mask(dst)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(image)
                .subresource_range(range)
        };
        self.submit(|cmd| {
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                )],
            );
            d.cmd_copy_buffer_to_image(
                cmd,
                staging.handle,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &regions,
            );
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::SHADER_READ,
                )],
            );
        })?;
        let view = d.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format)
                .subresource_range(range),
            None,
        )?;
        self.owned.borrow_mut().images.push((view, image, memory));
        Ok(view)
    }

    pub unsafe fn linear_sampler(&self) -> anyhow::Result<vk::Sampler> {
        self.sampler(vk::SamplerAddressMode::CLAMP_TO_EDGE)
    }

    /// Trilinear, every mip, the given addressing. Intel's trainer uses WRAP.
    pub unsafe fn sampler(&self, address: vk::SamplerAddressMode) -> anyhow::Result<vk::Sampler> {
        let s = self.device.create_sampler(
            &vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                .address_mode_u(address)
                .address_mode_v(address)
                .address_mode_w(address)
                .max_lod(vk::LOD_CLAMP_NONE),
            None,
        )?;
        self.owned.borrow_mut().samplers.push(s);
        Ok(s)
    }

    /// Record, submit and wait for one dispatch, with a barrier that makes every shader
    /// write visible to the host before this returns.
    pub unsafe fn dispatch(&self, pipe: &Pipe, groups: (u32, u32, u32)) -> anyhow::Result<()> {
        let d = &self.device;
        self.submit(|cmd| {
            d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipe.pipeline);
            d.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                pipe.layout,
                0,
                &[pipe.set],
                &[],
            );
            d.cmd_dispatch(cmd, groups.0, groups.1, groups.2);
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)],
                &[],
                &[],
            );
        })
    }

    /// One primary command buffer, recorded by `record`, submitted and waited for. Host writes
    /// made before the submit are visible to the device by the submit's own guarantee.
    unsafe fn submit(&self, record: impl FnOnce(vk::CommandBuffer)) -> anyhow::Result<()> {
        let d = &self.device;
        let cmd = d.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(self.cmd_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )?[0];
        d.begin_command_buffer(
            cmd,
            &vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        record(cmd);
        d.end_command_buffer(cmd)?;
        let cmds = [cmd];
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
        d.queue_submit(
            self.queue,
            &[vk::SubmitInfo::default().command_buffers(&cmds)],
            fence,
        )?;
        d.wait_for_fences(&[fence], true, 60_000_000_000)?;
        d.destroy_fence(fence, None);
        d.free_command_buffers(self.cmd_pool, &cmds);
        Ok(())
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let d = &self.device;
            let _ = d.device_wait_idle();
            let owned = self.owned.take();
            for (p, l, s, m, pool) in owned.pipelines {
                d.destroy_pipeline(p, None);
                d.destroy_pipeline_layout(l, None);
                d.destroy_descriptor_set_layout(s, None);
                d.destroy_shader_module(m, None);
                d.destroy_descriptor_pool(pool, None);
            }
            for q in owned.queries {
                d.destroy_query_pool(q, None);
            }
            for s in owned.samplers {
                d.destroy_sampler(s, None);
            }
            for (v, i, m) in owned.images {
                d.destroy_image_view(v, None);
                d.destroy_image(i, None);
                d.free_memory(m, None);
            }
            for (b, m) in owned.buffers {
                d.unmap_memory(m);
                d.destroy_buffer(b, None);
                d.free_memory(m, None);
            }
            d.destroy_command_pool(self.cmd_pool, None);
            d.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

/// Read a SPIR-V word stream from disk.
pub fn load_spirv(path: &str) -> anyhow::Result<Vec<u32>> {
    let bytes = std::fs::read(path).map_err(|e| anyhow::anyhow!("reading {path}: {e}"))?;
    if bytes.len() % 4 != 0 || bytes.len() < 20 {
        anyhow::bail!("{path} is not a SPIR-V word stream");
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect())
}

/// Byte offsets of every member of the struct named `name`, read from the module's own
/// `OpMemberDecorate ... Offset` decorations. This is the layout the GPU will use, so it is
/// what has to agree with the host struct.
pub fn member_offsets(code: &[u32], name: &str) -> Option<Vec<u32>> {
    const OP_NAME: u32 = 5;
    const OP_MEMBER_DECORATE: u32 = 72;
    const DECORATION_OFFSET: u32 = 35;
    let mut id = None;
    let mut offsets = Vec::new();
    let mut at = 5;
    while at < code.len() {
        let count = (code[at] >> 16) as usize;
        let op = code[at] & 0xffff;
        if count == 0 || at + count > code.len() {
            return None;
        }
        let words = &code[at + 1..at + count];
        if op == OP_NAME && words.len() >= 2 {
            let bytes: Vec<u8> = words[1..].iter().flat_map(|w| w.to_le_bytes()).collect();
            let s = bytes.split(|b| *b == 0).next().unwrap_or(&[]);
            if s == name.as_bytes() {
                id = Some(words[0]);
            }
        }
        if op == OP_MEMBER_DECORATE && words.len() >= 4 && words[2] == DECORATION_OFFSET {
            offsets.push((words[0], words[1], words[3]));
        }
        at += count;
    }
    let id = id?;
    let mut mine: Vec<(u32, u32)> = offsets
        .into_iter()
        .filter(|(s, _, _)| *s == id)
        .map(|(_, m, o)| (m, o))
        .collect();
    mine.sort();
    Some(mine.into_iter().map(|(_, o)| o).collect())
}

/// FNV-1a over a byte slice, so two runs can be compared rather than eyeballed.
pub fn fnv(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for b in bytes {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}
