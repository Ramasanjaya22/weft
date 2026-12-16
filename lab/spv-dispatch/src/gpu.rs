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

pub struct Pipe {
    pipeline: vk::Pipeline,
    layout: vk::PipelineLayout,
    set: vk::DescriptorSet,
}

#[derive(Default)]
struct Owned {
    buffers: Vec<(vk::Buffer, vk::DeviceMemory)>,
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
        let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 1, 0));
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

    /// One compute pipeline whose descriptor set binds `buffers` at the given bindings.
    /// Uniform buffers are recognised by `uniform_bindings`; everything else is storage.
    pub unsafe fn pipeline(
        &self,
        code: &[u32],
        entry: &str,
        buffers: &[(u32, &Buffer)],
        uniform_bindings: &[u32],
    ) -> anyhow::Result<Pipe> {
        let d = &self.device;
        let kind = |b: u32| {
            if uniform_bindings.contains(&b) {
                vk::DescriptorType::UNIFORM_BUFFER
            } else {
                vk::DescriptorType::STORAGE_BUFFER
            }
        };
        let binds: Vec<_> = buffers
            .iter()
            .map(|(b, _)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(*b)
                    .descriptor_type(kind(*b))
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

        let uniforms = buffers.iter().filter(|(b, _)| uniform_bindings.contains(b)).count() as u32;
        let storages = buffers.len() as u32 - uniforms;
        let mut sizes = Vec::new();
        if uniforms > 0 {
            sizes.push(vk::DescriptorPoolSize::default().ty(vk::DescriptorType::UNIFORM_BUFFER).descriptor_count(uniforms));
        }
        if storages > 0 {
            sizes.push(vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(storages));
        }
        let pool = d.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes),
            None,
        )?;
        let set = d.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[set_layout]),
        )?[0];
        let infos: Vec<[vk::DescriptorBufferInfo; 1]> = buffers
            .iter()
            .map(|(_, buf)| [vk::DescriptorBufferInfo::default().buffer(buf.handle).offset(0).range(buf.len as u64)])
            .collect();
        let writes: Vec<_> = buffers
            .iter()
            .zip(&infos)
            .map(|((b, _), info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(*b)
                    .descriptor_type(kind(*b))
                    .buffer_info(info)
            })
            .collect();
        d.update_descriptor_sets(&writes, &[]);
        self.owned.borrow_mut().pipelines.push((pipeline, layout, set_layout, module, pool));
        Ok(Pipe { pipeline, layout, set })
    }

    /// Record, submit and wait for one dispatch, with a barrier that makes every shader
    /// write visible to the host before this returns.
    pub unsafe fn dispatch(&self, pipe: &Pipe, groups: (u32, u32, u32)) -> anyhow::Result<()> {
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
        // Host writes made before submit are visible to the shader by the submit's implicit
        // host-write guarantee; the barrier below covers the other direction.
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
        d.end_command_buffer(cmd)?;
        let cmds = [cmd];
        let fence = d.create_fence(&vk::FenceCreateInfo::default(), None)?;
        d.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence)?;
        d.wait_for_fences(&[fence], true, 30_000_000_000)?;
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
