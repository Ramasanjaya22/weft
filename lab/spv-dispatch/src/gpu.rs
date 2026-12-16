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
    Storage(&'a Buffer),
    SampledImage(vk::ImageView),
    Sampler(vk::Sampler),
}

impl Bind<'_> {
    fn kind(&self) -> vk::DescriptorType {
        match self {
            Bind::Uniform(_) => vk::DescriptorType::UNIFORM_BUFFER,
            Bind::Storage(_) => vk::DescriptorType::STORAGE_BUFFER,
            Bind::SampledImage(_) => vk::DescriptorType::SAMPLED_IMAGE,
            Bind::Sampler(_) => vk::DescriptorType::SAMPLER,
        }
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
    pipelines: Vec<(vk::Pipeline, vk::PipelineLayout, vk::DescriptorSetLayout, vk::ShaderModule, vk::DescriptorPool)>,
}

pub struct Gpu {
    _entry: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    cmd_pool: vk::CommandPool,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    pub name: String,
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
        let instance =
            entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None)?;
        let (physical, family) = instance
            .enumerate_physical_devices()?
            .into_iter()
            .find_map(|d| {
                instance
                    .get_physical_device_queue_family_properties(d)
                    .iter()
                    .position(|f| f.queue_flags.contains(vk::QueueFlags::COMPUTE))
                    .map(|i| (d, i as u32))
            })
            .ok_or_else(|| anyhow::anyhow!("no device with a compute queue"))?;
        let props = instance.get_physical_device_properties(physical);
        let name = props
            .device_name_as_c_str()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "device".into());
        let priorities = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities)];
        let has_ext = instance
            .enumerate_device_extension_properties(physical)?
            .iter()
            .any(|e| e.extension_name_as_c_str().ok() == Some(ash::ext::shader_atomic_float::NAME));
        let mut queried = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default();
        if has_ext {
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut queried);
            instance.get_physical_device_features2(physical, &mut f2);
        }
        let atomic_float_add = has_ext && queried.shader_buffer_float32_atomic_add == vk::TRUE;
        let mut enable = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT::default()
            .shader_buffer_float32_atomic_add(true);
        let exts = [ash::ext::shader_atomic_float::NAME.as_ptr()];
        let mut info = vk::DeviceCreateInfo::default().queue_create_infos(&queues);
        if atomic_float_add {
            info = info.enabled_extension_names(&exts).push_next(&mut enable);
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
        Ok(Gpu {
            _entry: entry,
            instance,
            device,
            queue,
            cmd_pool,
            mem_props,
            name,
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
                    && self.mem_props.memory_types[*i as usize].property_flags.contains(want)
            })
        };
        let kind = if self.system_memory { None } else { pick(host | vk::MemoryPropertyFlags::DEVICE_LOCAL) }
            .or_else(|| pick(host))
            .ok_or_else(|| anyhow::anyhow!("no host-visible coherent memory"))?;
        self.placements.borrow_mut().insert(format!("{:?}", self.mem_props.memory_types[kind as usize].property_flags));
        let memory = d.allocate_memory(
            &vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(kind),
            None,
        )?;
        d.bind_buffer_memory(handle, memory, 0)?;
        let mapped = d.map_memory(memory, 0, req.size, vk::MemoryMapFlags::empty())? as *mut u8;
        std::ptr::write_bytes(mapped, 0, len);
        self.owned.borrow_mut().buffers.push((handle, memory));
        Ok(Buffer { handle, mapped, len })
    }

    /// One compute pipeline whose single descriptor set holds `bindings`.
    pub unsafe fn pipeline(&self, code: &[u32], entry: &str, bindings: &[(u32, Bind)]) -> anyhow::Result<Pipe> {
        let d = &self.device;
        let binds: Vec<_> = bindings
            .iter()
            .map(|(b, r)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(*b)
                    .descriptor_type(r.kind())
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
        let module = d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(code), None)?;
        let entry_c = CString::new(entry)?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(&entry_c);
        let pipeline = d
            .create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)],
                None,
            )
            .map_err(|(_, e)| anyhow::anyhow!("creating the {entry} pipeline: {e}"))?[0];

        let mut counts: std::collections::BTreeMap<i32, u32> = Default::default();
        for (_, r) in bindings {
            *counts.entry(r.kind().as_raw()).or_default() += 1;
        }
        let sizes: Vec<_> = counts
            .iter()
            .map(|(k, n)| vk::DescriptorPoolSize::default().ty(vk::DescriptorType::from_raw(*k)).descriptor_count(*n))
            .collect();
        let pool = d.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes),
            None,
        )?;
        let set = d.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[set_layout]),
        )?[0];
        let buffer_infos: Vec<[vk::DescriptorBufferInfo; 1]> = bindings
            .iter()
            .map(|(_, r)| match r {
                Bind::Uniform(b) | Bind::Storage(b) => {
                    [vk::DescriptorBufferInfo::default().buffer(b.handle).offset(0).range(b.len as u64)]
                }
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
                let w = vk::WriteDescriptorSet::default().dst_set(set).dst_binding(*b).descriptor_type(r.kind());
                match r {
                    Bind::Uniform(_) | Bind::Storage(_) => w.buffer_info(&buffer_infos[i]),
                    _ => w.image_info(&image_infos[i]),
                }
            })
            .collect();
        d.update_descriptor_sets(&writes, &[]);
        self.owned.borrow_mut().pipelines.push((pipeline, layout, set_layout, module, pool));
        Ok(Pipe { pipeline, layout, set })
    }

    /// A 1x1 RGBA32F image holding one colour, ready to sample. A constant texture makes any
    /// filtered sample return that colour, so the test needs no model of the sampler.
    pub unsafe fn constant_image(&self, rgba: [f32; 4]) -> anyhow::Result<vk::ImageView> {
        let d = &self.device;
        let format = vk::Format::R32G32B32A32_SFLOAT;
        let image = d.create_image(
            &vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D { width: 1, height: 1, depth: 1 })
                .mip_levels(1)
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
                    && self.mem_props.memory_types[*i as usize].property_flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .ok_or_else(|| anyhow::anyhow!("no device-local memory for an image"))?;
        let memory = d.allocate_memory(
            &vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(kind),
            None,
        )?;
        d.bind_image_memory(image, memory, 0)?;
        let mut staging = self.buffer(16, vk::BufferUsageFlags::TRANSFER_SRC)?;
        for (k, v) in rgba.iter().enumerate() {
            staging.bytes_mut()[4 * k..4 * k + 4].copy_from_slice(&v.to_le_bytes());
        }
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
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
                &[barrier(vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::AccessFlags::empty(), vk::AccessFlags::TRANSFER_WRITE)],
            );
            d.cmd_copy_buffer_to_image(
                cmd,
                staging.handle,
                image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers::default().aspect_mask(vk::ImageAspectFlags::COLOR).layer_count(1))
                    .image_extent(vk::Extent3D { width: 1, height: 1, depth: 1 })],
            );
            d.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier(vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, vk::AccessFlags::TRANSFER_WRITE, vk::AccessFlags::SHADER_READ)],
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
        let s = self.device.create_sampler(
            &vk::SamplerCreateInfo::default()
                .mag_filter(vk::Filter::LINEAR)
                .min_filter(vk::Filter::LINEAR)
                .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
                .address_mode_w(vk::SamplerAddressMode::CLAMP_TO_EDGE),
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
            d.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::COMPUTE, pipe.layout, 0, &[pipe.set], &[]);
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
            &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
        )?;
        record(cmd);
        d.end_command_buffer(cmd)?;
        let cmds = [cmd];
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
        d.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence)?;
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
    Ok(bytes.chunks_exact(4).map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]])).collect())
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
    let mut mine: Vec<(u32, u32)> = offsets.into_iter().filter(|(s, _, _)| *s == id).map(|(_, m, o)| (m, o)).collect();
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
