//! NP03 normal-plane level decode on the GPU: BC4 3-bit blocks, upgraded linear4 blocks,
//! z rebuilt from x/y, normalised. The level bytes are the ones `rdtx normal-plane --method np03`
//! writes (mask, then 16-byte plain or 20-byte upgraded blocks in raster order).

use ash::vk;

use crate::gpu::{create_pipeline, Buffer, GpuDecoder, Memory};
use crate::{Error, Result};

const NP03_SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/np03_decode.spv"));

impl GpuDecoder {
    /// Decode one NP03 level to unit normals, `width * height * 3` floats (nx, ny, nz).
    /// `level` is the mask followed by the block stream, exactly as stored.
    pub fn decode_np03_level(&self, level: &[u8], width: u32, height: u32) -> Result<Vec<f32>> {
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
        // Mask as 32-bit words (little endian), padded to a whole word; prefix counts per word.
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
        let (b_mask, b_blocks, b_prefix, b_params) = (
            upload(&to_bytes(&mask_words))?,
            upload(&block_bytes)?,
            upload(&to_bytes(&prefix))?,
            upload(&params)?,
        );
        let b_out = Buffer::create(device, &self.mem_props, out_bytes, Memory::Readback)?;

        let pipeline = create_pipeline(device, self.pipeline_layout, NP03_SPV)?;
        let layouts = [self.descriptor_set_layout];
        let alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.descriptor_pool)
            .set_layouts(&layouts);
        let set = unsafe { device.allocate_descriptor_sets(&alloc) }?[0];
        let infos = [&b_mask, &b_blocks, &b_prefix, &b_out, &b_params].map(|b| {
            vk::DescriptorBufferInfo::default().buffer(b.handle).range(vk::WHOLE_SIZE)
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

        let texels = u64::from(width) * u64::from(height);
        let groups = texels.div_ceil(64) as u32;
        let result = self.submit(|cmd| unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                &[set],
                &[],
            );
            device.cmd_dispatch(cmd, groups.min(65_535), groups.div_ceil(65_535).max(1), 1);
        });
        let read = result.and_then(|_| b_out.read(device, self.command_pool, self.queue, 0, out_bytes));
        unsafe {
            let _ = device.free_descriptor_sets(self.descriptor_pool, &[set]);
            device.destroy_pipeline(pipeline, None);
            for b in [&b_mask, &b_blocks, &b_prefix, &b_params, &b_out] {
                b.destroy(device);
            }
        }
        let bytes = read?;
        Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
}
