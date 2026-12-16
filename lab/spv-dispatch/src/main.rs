//! Dispatch Intel's `init_latent` kernel, compiled from their HLSL by dxc, on this GPU.
//!
//! Route A of the encoder decision: instead of reimplementing Intel's training math, host
//! their shader. This binary proves the first stage runs and produces exactly what the HLSL
//! says it should.
//!
//! The kernel is deterministic by construction: for every 4x4 block it writes
//! `value = 0.1 * value + 3.0` into the three endpoint-0 lanes and `- 3.0` into the three
//! endpoint-1 lanes of `latentGradientData`. Starting from a zeroed buffer, a correct run
//! leaves 3.0 in exactly half the block slots and -3.0 in the other half, and touches
//! nothing else.
//!
//! Layout, from `tsncGetLatentEndpoint0Index` in `tsnc_training.hlsl`:
//!   base = mipOffset + width * height + blockIndex * 6 + channel
//! so one mip is `width * height` selector slots followed by `blocks * 6` endpoint slots.
//!
//! Usage: spv-dispatch <init_latent.spv> [--width 64] [--height 64]

use std::ffi::CStr;

use ash::vk;

const UBO_BYTES: usize = 32;
const GRADIENT_STRIDE: usize = 16;

struct Args {
    spv: String,
    width: u32,
    height: u32,
}

fn parse_args() -> anyhow::Result<Args> {
    let mut args = std::env::args().skip(1);
    let spv = args.next().ok_or_else(|| {
        anyhow::anyhow!("usage: spv-dispatch <init_latent.spv> [--width N] [--height N]")
    })?;
    let (mut width, mut height) = (64u32, 64u32);
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--width" => width = args.next().unwrap_or_default().parse()?,
            "--height" => height = args.next().unwrap_or_default().parse()?,
            other => anyhow::bail!("unknown flag {other}"),
        }
    }
    if width % 4 != 0 || height % 4 != 0 || width == 0 || height == 0 {
        anyhow::bail!("width and height must be non-zero multiples of 4");
    }
    Ok(Args { spv, width, height })
}

struct Buffer {
    handle: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    len: usize,
}

impl Buffer {
    fn slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.mapped, self.len) }
    }
    fn write(&mut self, bytes: &[u8]) {
        assert!(bytes.len() <= self.len);
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.mapped, bytes.len()) };
    }
}

fn main() -> anyhow::Result<()> {
    let args = parse_args()?;
    let spirv = std::fs::read(&args.spv)
        .map_err(|e| anyhow::anyhow!("reading {}: {e}", args.spv))?;
    if spirv.len() % 4 != 0 {
        anyhow::bail!("{} is not a SPIR-V word stream", args.spv);
    }
    let code: Vec<u32> = spirv
        .chunks_exact(4)
        .map(|w| u32::from_le_bytes([w[0], w[1], w[2], w[3]]))
        .collect();

    let blocks_w = args.width / 4;
    let blocks_h = args.height / 4;
    let blocks = (blocks_w * blocks_h) as usize;
    let gradient_slots = (args.width * args.height) as usize + blocks * 6;

    unsafe { run(&code, &args, blocks_w, blocks_h, gradient_slots) }
}

unsafe fn run(
    code: &[u32],
    args: &Args,
    blocks_w: u32,
    blocks_h: u32,
    gradient_slots: usize,
) -> anyhow::Result<()> {
    let entry = ash::Entry::load().map_err(|e| anyhow::anyhow!("loading libvulkan: {e}"))?;
    let app = vk::ApplicationInfo::default()
        .api_version(vk::make_api_version(0, 1, 1, 0));
    let instance = entry.create_instance(
        &vk::InstanceCreateInfo::default().application_info(&app),
        None,
    )?;
    let devices = instance.enumerate_physical_devices()?;
    let (physical, family) = devices
        .iter()
        .find_map(|d| {
            let props = instance.get_physical_device_properties(*d);
            let families = instance.get_physical_device_queue_family_properties(*d);
            families.iter().enumerate().find_map(|(i, f)| {
                (f.queue_flags.contains(vk::QueueFlags::COMPUTE))
                    .then(|| (*d, i as u32, props.device_name_as_c_str().map(|n| n.to_string_lossy().into_owned())))
            })
        })
        .map(|(d, f, _)| (d, f))
        .ok_or_else(|| anyhow::anyhow!("no device with a compute queue"))?;
    let props = instance.get_physical_device_properties(physical);
    let name = props.device_name_as_c_str().unwrap_or(unsafe { CStr::from_bytes_with_nul_unchecked(b"device\0") });
    println!("device      : {}", name.to_string_lossy());

    let priorities = [1.0f32];
    let queue_info = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(family)
        .queue_priorities(&priorities)];
    let device = instance.create_device(
        physical,
        &vk::DeviceCreateInfo::default().queue_create_infos(&queue_info),
        None,
    )?;
    let queue = device.get_device_queue(family, 0);

    let mem_props = instance.get_physical_device_memory_properties(physical);
    let mut make = |len: usize, usage: vk::BufferUsageFlags| -> anyhow::Result<Buffer> {
        let handle = device.create_buffer(
            &vk::BufferCreateInfo::default().size(len as u64).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )?;
        let req = device.get_buffer_memory_requirements(handle);
        let kind = (0..mem_props.memory_type_count)
            .find(|i| {
                let bits = mem_props.memory_types[*i as usize].property_flags;
                req.memory_type_bits & (1 << i) != 0
                    && bits.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
                    && bits.contains(vk::MemoryPropertyFlags::HOST_COHERENT)
            })
            .ok_or_else(|| anyhow::anyhow!("no host-visible coherent memory for a buffer"))?;
        let memory = device.allocate_memory(
            &vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(kind),
            None,
        )?;
        device.bind_buffer_memory(handle, memory, 0)?;
        let mapped = device.map_memory(memory, 0, req.size, vk::MemoryMapFlags::empty())? as *mut u8;
        Ok(Buffer { handle, memory, mapped, len })
    };

    let blocks = (blocks_w * blocks_h) as usize;
    let mut ubo = make(UBO_BYTES, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
    let mut dims = make(8, vk::BufferUsageFlags::STORAGE_BUFFER)?;
    let mut offsets = make(4, vk::BufferUsageFlags::STORAGE_BUFFER)?;
    let mut gradient = make(
        gradient_slots * GRADIENT_STRIDE,
        vk::BufferUsageFlags::STORAGE_BUFFER,
    )?;

    // One latent texture, one mip: dimensions (width, height) and offset 0.
    let mut dim_bytes = Vec::new();
    dim_bytes.extend_from_slice(&args.width.to_le_bytes());
    dim_bytes.extend_from_slice(&args.height.to_le_bytes());
    dims.write(&dim_bytes);
    offsets.write(&0u32.to_le_bytes());
    // Everything zeroed: selectors 0, endpoint slots 0.
    unsafe { std::ptr::write_bytes(gradient.mapped, 0, gradient.len) };

    // LatentConstants: dispatchDimensions (u32x3), mipLevel (u32), then
    // TsncLatentTextureConstants { mipLevelCount, coordinateShift (float2), padding }.
    let mut ubo_bytes = Vec::new();
    ubo_bytes.extend_from_slice(&blocks_w.to_le_bytes());
    ubo_bytes.extend_from_slice(&blocks_h.to_le_bytes());
    ubo_bytes.extend_from_slice(&1u32.to_le_bytes());
    ubo_bytes.extend_from_slice(&0u32.to_le_bytes()); // mipLevel
    ubo_bytes.extend_from_slice(&1u32.to_le_bytes()); // mipLevelCount
    ubo_bytes.extend_from_slice(&0.0f32.to_le_bytes());
    ubo_bytes.extend_from_slice(&0.0f32.to_le_bytes());
    ubo_bytes.extend_from_slice(&0u32.to_le_bytes());
    ubo.write(&ubo_bytes);

    let binds = [
        (0u32, vk::DescriptorType::UNIFORM_BUFFER),
        (10, vk::DescriptorType::STORAGE_BUFFER),
        (11, vk::DescriptorType::STORAGE_BUFFER),
        (20, vk::DescriptorType::STORAGE_BUFFER),
    ];
    let layout_binds: Vec<_> = binds
        .iter()
        .map(|(b, t)| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(*b)
                .descriptor_type(*t)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        })
        .collect();
    let set_layout = device.create_descriptor_set_layout(
        &vk::DescriptorSetLayoutCreateInfo::default().bindings(&layout_binds),
        None,
    )?;
    let pipeline_layout = device.create_pipeline_layout(
        &vk::PipelineLayoutCreateInfo::default().set_layouts(&[set_layout]),
        None,
    )?;
    let module = device.create_shader_module(
        &vk::ShaderModuleCreateInfo::default().code(code),
        None,
    )?;
    let stage = vk::PipelineShaderStageCreateInfo::default()
        .stage(vk::ShaderStageFlags::COMPUTE)
        .module(module)
        .name(unsafe { CStr::from_bytes_with_nul_unchecked(b"init_latent\0") });
    let pipeline = device.create_compute_pipelines(
        vk::PipelineCache::null(),
        &[vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(pipeline_layout)],
        None,
    )
    .map_err(|(_, e)| anyhow::anyhow!("creating the compute pipeline: {e}"))?[0];

    let pool = device.create_descriptor_pool(
        &vk::DescriptorPoolCreateInfo::default()
            .max_sets(1)
            .pool_sizes(&[
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::UNIFORM_BUFFER)
                    .descriptor_count(1),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(3),
            ]),
        None,
    )?;
    let sets = device.allocate_descriptor_sets(
        &vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(&[set_layout]),
    )?;
    let set = sets[0];
    let info = |b: &Buffer, ty: vk::DescriptorType, size: usize| {
        [vk::DescriptorBufferInfo::default()
            .buffer(b.handle)
            .offset(0)
            .range(size as u64)]
    };
    let ubo_info = info(&ubo, vk::DescriptorType::UNIFORM_BUFFER, UBO_BYTES);
    let dim_info = info(&dims, vk::DescriptorType::STORAGE_BUFFER, 8);
    let off_info = info(&offsets, vk::DescriptorType::STORAGE_BUFFER, 4);
    let grad_info = info(&gradient, vk::DescriptorType::STORAGE_BUFFER, gradient.len);
    let writes = [
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
            .buffer_info(&ubo_info),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(10)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&dim_info),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(11)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&off_info),
        vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(20)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(&grad_info),
    ];
    device.update_descriptor_sets(&writes, &[]);

    let cmd_pool = device.create_command_pool(
        &vk::CommandPoolCreateInfo::default().queue_family_index(family),
        None,
    )?;
    let cmd = device.allocate_command_buffers(
        &vk::CommandBufferAllocateInfo::default()
            .command_pool(cmd_pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1),
    )?[0];
    device.begin_command_buffer(
        cmd,
        &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
    )?;
    device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
    device.cmd_bind_descriptor_sets(
        cmd,
        vk::PipelineBindPoint::COMPUTE,
        pipeline_layout,
        0,
        &[set],
        &[],
    );
    // numthreads(32, 32): one group covers 32x32 blocks, so a few blocks still cost one group.
    let groups_x = blocks_w.div_ceil(32);
    let groups_y = blocks_h.div_ceil(32);
    device.cmd_dispatch(cmd, groups_x, groups_y, 1);
    device.cmd_pipeline_barrier(
        cmd,
        vk::PipelineStageFlags::COMPUTE_SHADER,
        vk::PipelineStageFlags::HOST,
        vk::DependencyFlags::empty(),
        &[],
        &[vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(gradient.handle)
            .offset(0)
            .size(gradient.len as u64)],
        &[],
    );
    device.end_command_buffer(cmd)?;

    let cmds = [cmd];
    let submit = [vk::SubmitInfo::default().command_buffers(&cmds)];
    let fence = device.create_fence(&vk::FenceCreateInfo::default(), None)?;
    device.queue_submit(queue, &submit, fence)?;
    device.wait_for_fences(&[fence], true, 30_000_000_000)?;
    device.device_wait_idle()?;

    // Verify exactly what the HLSL says it writes.
    let raw = gradient.slice();
    let words: Vec<f32> = raw
        .chunks_exact(GRADIENT_STRIDE)
        .map(|e| f32::from_le_bytes([e[0], e[1], e[2], e[3]]))
        .collect();
    let mut plus = 0usize;
    let mut minus = 0usize;
    let mut other = 0usize;
    let mut selectors_touched = 0usize;
    let selectors = (args.width * args.height) as usize;
    for (i, v) in words.iter().enumerate() {
        if i < selectors {
            if *v != 0.0 {
                selectors_touched += 1;
            }
            continue;
        }
        if (*v - 3.0).abs() < 1e-6 {
            plus += 1;
        } else if (*v + 3.0).abs() < 1e-6 {
            minus += 1;
        } else if *v != 0.0 {
            other += 1;
        }
    }
    let expected = blocks * 3;
    println!(
        "gradient    : {} slots ({} selector, {} endpoint)",
        words.len(),
        selectors,
        words.len() - selectors
    );
    println!("dispatch    : {groups_x} x {groups_y} groups of 32x32");
    println!("endpoint0   : {plus} slots at +3.0 (expected {expected})");
    println!("endpoint1   : {minus} slots at -3.0 (expected {expected})");
    println!("unexpected  : {other} slots with another value");
    println!("selectors   : {selectors_touched} selector slots written (expected 0)");

    // Byte-level fingerprint, so two runs can be compared rather than eyeballed.
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for b in raw {
        hash ^= *b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    println!("buffer hash : {hash:016x}");

    let ok = plus == expected
        && minus == expected
        && other == 0
        && selectors_touched == 0
        && words.len() - selectors == expected * 2;
    println!("\n{}", if ok { "init_latent: OK" } else { "init_latent: MISMATCH" });

    device.destroy_fence(fence, None);
    device.destroy_command_pool(cmd_pool, None);
    for b in [&mut ubo, &mut dims, &mut offsets, &mut gradient] {
        device.unmap_memory(b.memory);
        device.destroy_buffer(b.handle, None);
        device.free_memory(b.memory, None);
    }
    device.destroy_descriptor_pool(pool, None);
    device.destroy_pipeline(pipeline, None);
    device.destroy_shader_module(module, None);
    device.destroy_pipeline_layout(pipeline_layout, None);
    device.destroy_descriptor_set_layout(set_layout, None);
    device.destroy_device(None);
    instance.destroy_instance(None);

    if ok {
        Ok(())
    } else {
        anyhow::bail!("init_latent did not write what its HLSL says")
    }
}


