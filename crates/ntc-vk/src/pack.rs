//! Packed decode: the decode dispatch, a second pass that interleaves three
//! channels in the output file's layout, and a copy into a persistently mapped
//! staging buffer, all in one submission.

use std::mem::size_of;
use std::time::Instant;

use ash::vk;

use crate::gpu::{Buffer, Job, Memory, StageTimes};
use crate::{Error, Result};

const WORKGROUP: u64 = 256;

/// Element type of the packed RGB output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackFormat {
    /// `clamp(v, 0, 1) * 255 + 0.5`, one byte per channel.
    Unorm8,
    /// Native-endian f32.
    F32,
}

impl PackFormat {
    pub fn bytes_per_pixel(self) -> usize {
        match self {
            PackFormat::Unorm8 => 3,
            PackFormat::F32 => 12,
        }
    }
}

/// Matches the push-constant block of `pack.comp`.
#[repr(C)]
#[derive(Clone, Copy)]
struct Push {
    width: u32,
    rows: u32,
    src_dtype: u32,
    dst_f32: u32,
    flip_rows: u32,
    words: u32,
    channel: [u32; 3],
}

/// A [`Job`] that reads back three interleaved channels.
pub struct PackedJob<'a> {
    job: Job<'a>,
    lut: Buffer,
    packed: Buffer,
    staging: Buffer,
    mapped: *const u8,
    set: vk::DescriptorSet,
    push: Push,
    /// Bytes [`PackedJob::run`] writes.
    len: usize,
}

impl<'a> Job<'a> {
    /// Read `channels` of the 16 decoded channels as interleaved RGB in
    /// `format`, rows bottom-up when `flip_rows`.
    pub fn packed(
        self,
        channels: [u32; 3],
        format: PackFormat,
        flip_rows: bool,
    ) -> Result<PackedJob<'a>> {
        if channels.iter().any(|&c| c >= 16) {
            return Err(Error::Message(format!(
                "channels {channels:?} exceed the 16 decoded channels"
            )));
        }
        let decoder = self.decoder;
        let device = &decoder.device;
        let len = self.region_w as usize * self.region_h as usize * format.bytes_per_pixel();
        let words = len.div_ceil(4);

        let lut_bytes: Vec<u8> = (0..=255u8)
            .flat_map(|k| (f32::from(k) / 255.0).to_le_bytes())
            .collect();
        let lut = Buffer::create(device, &decoder.mem_props, 1024, Memory::Upload)?;
        lut.write(device, &lut_bytes)?;
        let bytes = words as u64 * 4;
        let packed = Buffer::create(device, &decoder.mem_props, bytes, Memory::Device)?;
        let staging = Buffer::create(device, &decoder.mem_props, bytes, Memory::Readback)?;
        let mapped = staging.map(device)?;

        let set_layouts = [decoder.descriptor_set_layout];
        let alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(decoder.descriptor_pool)
            .set_layouts(&set_layouts);
        let set = unsafe { device.allocate_descriptor_sets(&alloc) }?[0];
        // The layout is shared with the decode kernels; pack.comp uses 0..=2.
        let infos = [self.output_buffer(), packed.handle, lut.handle].map(|buffer| {
            vk::DescriptorBufferInfo::default()
                .buffer(buffer)
                .range(vk::WHOLE_SIZE)
        });
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(binding, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(binding as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(info))
            })
            .collect();
        unsafe { device.update_descriptor_sets(&writes, &[]) };

        let push = Push {
            width: self.region_w,
            rows: self.region_h,
            src_dtype: self.output_dtype().code(),
            dst_f32: u32::from(format == PackFormat::F32),
            flip_rows: u32::from(flip_rows),
            words: u32::try_from(words)
                .map_err(|_| Error::Message(format!("packed band of {len} bytes is too large")))?,
            channel: channels,
        };
        Ok(PackedJob {
            job: self,
            lut,
            packed,
            staging,
            mapped,
            set,
            push,
            len,
        })
    }
}

impl PackedJob<'_> {
    /// Rows each [`PackedJob::run`] decodes.
    pub fn rows(&self) -> u32 {
        self.job.region_h
    }

    /// Name of the decode kernel.
    pub fn kernel(&self) -> String {
        self.job.path.to_string()
    }

    pub fn set_origin_y(&mut self, origin_y: u32) {
        self.job.set_origin_y(origin_y);
    }

    fn record(&self, cmd: vk::CommandBuffer) {
        let decoder = self.job.decoder;
        let device = &decoder.device;
        let stamp = |stage, query| {
            if decoder.timestamps_ok {
                unsafe { device.cmd_write_timestamp(cmd, stage, decoder.query_pool, query) };
            }
        };
        let barrier = |src_stage, src, dst_stage, dst| {
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(src)
                .dst_access_mask(dst);
            unsafe {
                device.cmd_pipeline_barrier(
                    cmd,
                    src_stage,
                    dst_stage,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                )
            };
        };
        if decoder.timestamps_ok {
            unsafe { device.cmd_reset_query_pool(cmd, decoder.query_pool, 0, 3) };
        }
        stamp(vk::PipelineStageFlags::TOP_OF_PIPE, 0);
        // Ends with a compute-to-compute barrier, so the pack pass sees it.
        decoder.record_dispatch(cmd, &self.job);
        stamp(vk::PipelineStageFlags::BOTTOM_OF_PIPE, 1);

        let groups = u64::from(self.push.words).div_ceil(WORKGROUP);
        let groups_x = groups.min(32_768);
        let push = unsafe {
            std::slice::from_raw_parts(
                (&self.push as *const Push).cast::<u8>(),
                size_of::<Push>(),
            )
        };
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, decoder.pipeline_pack);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                decoder.pipeline_layout,
                0,
                &[self.set],
                &[],
            );
            device.cmd_push_constants(
                cmd,
                decoder.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push,
            );
            device.cmd_dispatch(cmd, groups_x as u32, groups.div_ceil(groups_x) as u32, 1);
        }
        barrier(
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::AccessFlags::SHADER_WRITE,
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_READ,
        );
        let region = vk::BufferCopy::default().size(u64::from(self.push.words) * 4);
        unsafe {
            device.cmd_copy_buffer(cmd, self.packed.handle, self.staging.handle, &[region])
        };
        barrier(
            vk::PipelineStageFlags::TRANSFER,
            vk::AccessFlags::TRANSFER_WRITE,
            vk::PipelineStageFlags::HOST,
            vk::AccessFlags::HOST_READ,
        );
        stamp(vk::PipelineStageFlags::BOTTOM_OF_PIPE, 2);
    }

    /// Decode the current band into `out`, which must hold exactly
    /// `width * rows * bytes_per_pixel` bytes.
    pub fn run(&self, out: &mut [u8]) -> Result<StageTimes> {
        if out.len() != self.len {
            return Err(Error::Message(format!(
                "packed band is {} bytes, destination holds {}",
                self.len,
                out.len()
            )));
        }
        let decoder = self.job.decoder;
        let host = decoder.submit(|cmd| self.record(cmd))?;
        let (gpu_dispatch_ns, gpu_pack_ns) = if decoder.timestamps_ok {
            let [start, decoded, packed] = decoder.timestamps()?;
            (
                Some(decoder.ticks_ns(start, decoded)),
                Some(decoder.ticks_ns(decoded, packed)),
            )
        } else {
            (None, None)
        };
        let start = Instant::now();
        self.staging.invalidate(&decoder.device)?;
        // SAFETY: the staging buffer holds at least `len` mapped bytes and the
        // fence wait above completed the GPU writes.
        unsafe { std::ptr::copy_nonoverlapping(self.mapped, out.as_mut_ptr(), self.len) };
        Ok(StageTimes {
            gpu_dispatch_ns,
            gpu_pack_ns,
            record: host.record,
            submit: host.submit,
            wait: host.wait,
            readback: start.elapsed(),
        })
    }
}

impl Drop for PackedJob<'_> {
    fn drop(&mut self) {
        let decoder = self.job.decoder;
        unsafe {
            decoder
                .device
                .free_descriptor_sets(decoder.descriptor_pool, &[self.set])
                .ok();
            decoder.device.unmap_memory(self.staging.memory);
            self.lut.destroy(&decoder.device);
            self.packed.destroy(&decoder.device);
            self.staging.destroy(&decoder.device);
        }
    }
}
