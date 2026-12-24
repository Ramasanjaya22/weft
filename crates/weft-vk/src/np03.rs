//! NP03 normal-plane level decode on the GPU: BC4 3-bit blocks, upgraded linear4 blocks,
//! z rebuilt from x/y, normalised. The level bytes are the ones `weft normal-plane --method np03`
//! writes (mask, then 16-byte plain or 20-byte upgraded blocks in raster order).

use ash::vk;

use std::time::Instant;

use crate::gpu::{create_pipeline, Bench, Buffer, GpuDecoder, Memory};
use crate::{Error, Result};

const NP03_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/np03_decode.spv"));

/// One NP03 level uploaded and ready to dispatch repeatedly.
pub struct Np03Level<'a> {
    dec: &'a GpuDecoder,
    bufs: [Buffer; 5],
    pipeline: vk::Pipeline,
    set: vk::DescriptorSet,
    width: u32,
    height: u32,
}

impl GpuDecoder {
    /// Upload one NP03 level (`mask` then block stream, as stored) for `width` x `height` texels.
    pub fn prepare_np03_level(
        &self,
        level: &[u8],
        width: u32,
        height: u32,
    ) -> Result<Np03Level<'_>> {
        let (bw, bh) = (width.div_ceil(4) as usize, height.div_ceil(4) as usize);
        let nb = bw * bh;
        let mlen = nb.div_ceil(8);
        if level.len() < mlen {
            return Err(Error::Message("NP03 level shorter than its mask".into()));
        }
        let (mask, blocks) = level.split_at(mlen);
        let up: usize = mask.iter().map(|v| v.count_ones() as usize).sum();
        if blocks.len() != 16 * nb + 4 * up {
            return Err(Error::Message(format!(
                "NP03 level has {} block bytes, expected {}",
                blocks.len(),
                16 * nb + 4 * up
            )));
        }
        let words = nb.div_ceil(32);
        let mut mask_words = vec![0u32; words.max(1)];
        for (i, b) in mask.iter().enumerate() {
            mask_words[i / 4] |= u32::from(*b) << (8 * (i % 4));
        }
        let mut prefix = vec![0u32; words.max(1)];
        let mut run = 0u32;
        for (w, m) in mask_words.iter().enumerate() {
            prefix[w] = run;
            run += m.count_ones();
        }
        let to_bytes = |v: &[u32]| v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let mut block_bytes = blocks.to_vec();
        block_bytes.resize(block_bytes.len().div_ceil(4) * 4 + 4, 0);
        let params = to_bytes(&[width, height, bw as u32, 0]);
        let out_bytes = u64::from(width) * u64::from(height) * 12;

        let device = &self.device;
        let upload = |data: &[u8]| -> Result<Buffer> {
            let b = Buffer::create(device, &self.mem_props, data.len() as u64, Memory::Upload)?;
            b.write(device, data)?;
            Ok(b)
        };
        let bufs = [
            upload(&to_bytes(&mask_words))?,
            upload(&block_bytes)?,
            upload(&to_bytes(&prefix))?,
            // Device-local output for benchmarking; `run` copies it out through `Buffer::read`.
            Buffer::create(device, &self.mem_props, out_bytes, Memory::Device)?,
            upload(&params)?,
        ];
        let pipeline = create_pipeline(device, self.pipeline_layout, NP03_SPV)?;
        let layouts = [self.descriptor_set_layout];
        let alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.descriptor_pool)
            .set_layouts(&layouts);
        let set = unsafe { device.allocate_descriptor_sets(&alloc) }?[0];
        let infos = [0, 1, 2, 3, 4].map(|i| {
            vk::DescriptorBufferInfo::default()
                .buffer(bufs[i].handle)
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
        Ok(Np03Level {
            dec: self,
            bufs,
            pipeline,
            set,
            width,
            height,
        })
    }

    /// Decode one NP03 level to unit normals, `width * height * 3` floats (nx, ny, nz).
    pub fn decode_np03_level(&self, level: &[u8], width: u32, height: u32) -> Result<Vec<f32>> {
        self.prepare_np03_level(level, width, height)?.run()
    }
}

impl Np03Level<'_> {
    fn record(&self, cmd: vk::CommandBuffer) {
        let device = &self.dec.device;
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.dec.pipeline_layout,
                0,
                &[self.set],
                &[],
            );
            device.cmd_dispatch(cmd, self.width.div_ceil(8), self.height.div_ceil(8), 1);
        }
    }

    /// Decode once and read the unit normals back.
    pub fn run(&self) -> Result<Vec<f32>> {
        self.dec.run_once(|cmd| self.record(cmd))?;
        let n = u64::from(self.width) * u64::from(self.height) * 12;
        let bytes = self.bufs[3].read(
            &self.dec.device,
            self.dec.command_pool,
            self.dec.queue,
            0,
            n,
        )?;
        Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// `iterations` back-to-back dispatches between two GPU timestamps (after two warm-ups).
    pub fn bench(&self, iterations: u32) -> Result<Bench> {
        for _ in 0..2 {
            self.dec.run_once(|cmd| self.record(cmd))?;
        }
        let device = &self.dec.device;
        let start = Instant::now();
        let mut gpu_ns = None;
        if self.dec.timestamps_ok {
            self.dec.run_once(|cmd| unsafe {
                device.cmd_reset_query_pool(cmd, self.dec.query_pool, 0, 2);
                device.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    self.dec.query_pool,
                    0,
                );
                for _ in 0..iterations {
                    self.record(cmd);
                    let barrier = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(vk::AccessFlags::SHADER_WRITE);
                    device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[barrier],
                        &[],
                        &[],
                    );
                }
                device.cmd_write_timestamp(
                    cmd,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    self.dec.query_pool,
                    1,
                );
            })?;
            let [a, b] = self.dec.timestamps::<2>()?;
            gpu_ns = Some(self.dec.ticks_ns(a, b));
        }
        Ok(Bench {
            iterations,
            gpu_ns,
            wall_seconds: start.elapsed().as_secs_f64(),
        })
    }
}

impl Drop for Np03Level<'_> {
    fn drop(&mut self) {
        unsafe {
            let device = &self.dec.device;
            let _ = device.free_descriptor_sets(self.dec.descriptor_pool, &[self.set]);
            device.destroy_pipeline(self.pipeline, None);
            for b in &self.bufs {
                b.destroy(device);
            }
        }
    }
}
