//! Compute decode of `.tsnc` bundles with `shaders/tsnc_decode.comp`.
//!
//! The kernel is specialised on hidden depth, output count and activation from
//! the bundle. Latents, weights and the mip table live in device-local
//! buffers.

use std::mem::size_of;

use ash::vk;
use weft::tsnc::{Tsnc, TsncLatent, INPUTS, LATENTS};

use crate::gpu::{ticks_to_ns, Buffer, Memory};
use crate::{Error, GpuDecoder, Result};

const SPV_F16: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tsnc_decode.spv"));
const SPV_F32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/tsnc_decode_acc32.spv"));

const BINDINGS: u32 = 6;
/// `local_size` of the shader in x and y.
const TILE: u32 = 8;
/// Rows decoded per submission, which bounds the output buffer.
const BAND: u32 = 512;

/// Accumulator precision of the multiply-adds. Operands are fp16 in both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Accumulator {
    /// Intel's FMA path.
    F16,
    F32,
}

/// Specialisation constants, in `constant_id` order after depth, outputs and
/// activation.
#[derive(Clone, Copy)]
pub(crate) struct Variant {
    pub acc: Accumulator,
    pub blend: bool,
    pub samples: bool,
    pub unorm8: bool,
    pub network: bool,
    /// Append a unit normal fetched from the NP03 plane (needs [`TsncGpu::set_normal_plane`]).
    pub normals: bool,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Push {
    pub size: [u32; 2],
    pub level: u32,
    pub y0: u32,
}

pub struct TsncGpu<'a> {
    pub(crate) dec: &'a GpuDecoder,
    tsnc: Tsnc,
    pub(crate) latents: Buffer,
    pub(crate) net: Buffer,
    /// NP03 plane buffer (a dummy until [`TsncGpu::set_normal_plane`]) and its level count.
    plane: Buffer,
    plane_levels: Option<u32>,
    set_layout: vk::DescriptorSetLayout,
    pipeline_layout: vk::PipelineLayout,
    descriptor_pool: vk::DescriptorPool,
    /// Block offset of each latent in `latents`.
    pub(crate) latent_base: [u32; LATENTS],
}

/// A pipeline with its descriptor set, ready to record.
pub(crate) struct Kernel<'g, 'a> {
    gpu: &'g TsncGpu<'a>,
    pipeline: vk::Pipeline,
    set: vk::DescriptorSet,
}

impl<'a> TsncGpu<'a> {
    pub fn new(dec: &'a GpuDecoder, tsnc: &Tsnc) -> Result<Self> {
        if !matches!(tsnc.layers[0].width, 16 | 32 | 64)
            || tsnc.layers[0].width != tsnc.layers[1].width
            || !matches!(tsnc.output_channels(), 6 | 9 | 12)
        {
            return Err(Error::Message(format!(
                "kernel needs 12 -> D -> D -> {{6,9,12}} with D in {{16,32,64}}, got {} -> {} -> {}",
                tsnc.layers[0].width,
                tsnc.layers[1].width,
                tsnc.output_channels()
            )));
        }

        let mut blocks = Vec::new();
        let mut latent_base = [0u32; LATENTS];
        for (base, latent) in latent_base.iter_mut().zip(&tsnc.latents) {
            *base = (blocks.len() / 8) as u32;
            blocks.extend_from_slice(&latent.data);
        }
        let latents = upload(dec, &blocks)?;
        let net = upload(dec, &network_bytes(tsnc))?;
        let plane = upload(dec, &[0u8; 64])?;

        let device = &dec.device;
        let bindings: Vec<_> = (0..BINDINGS)
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        let set_layout = unsafe { device.create_descriptor_set_layout(&info, None) }?;
        let push = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(size_of::<Push>() as u32);
        let layouts = [set_layout];
        let info = vk::PipelineLayoutCreateInfo::default()
            .set_layouts(&layouts)
            .push_constant_ranges(std::slice::from_ref(&push));
        let pipeline_layout = unsafe { device.create_pipeline_layout(&info, None) }?;
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(BINDINGS * 16)];
        let info = vk::DescriptorPoolCreateInfo::default()
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
            .max_sets(16)
            .pool_sizes(&sizes);
        let descriptor_pool = unsafe { device.create_descriptor_pool(&info, None) }?;

        Ok(Self {
            dec,
            tsnc: tsnc.clone(),
            latents,
            net,
            plane,
            plane_levels: None,
            set_layout,
            pipeline_layout,
            descriptor_pool,
            latent_base,
        })
    }

    /// Decode one output mip with Intel's sampling rule; same layout as
    /// [`Tsnc::decode_mip`].
    pub fn decode_mip(&self, level: u32, acc: Accumulator) -> Result<Vec<f32>> {
        self.decode_mip_inner(level, acc, false)
    }

    /// Like [`TsncGpu::decode_mip`], with three more floats per pixel: the unit normal the
    /// NP03 plane gives for that texel (nx, ny, nz).
    pub fn decode_mip_normals(&self, level: u32, acc: Accumulator) -> Result<Vec<f32>> {
        self.decode_mip_inner(level, acc, true)
    }

    fn decode_mip_inner(&self, level: u32, acc: Accumulator, normals: bool) -> Result<Vec<f32>> {
        self.check_plane(normals)?;
        let (width, height) = self.tsnc.mip_size(level)?;
        let channels = self.tsnc.output_channels() + if normals { 3 } else { 0 };
        let table = self.table(|latent, out_level| self.tsnc.latent_mips(latent, out_level));
        let table = upload(self.dec, &table)?;
        let band = BAND.min(height);
        let band_bytes = u64::from(width) * u64::from(band) * channels as u64 * 4;
        let output = Buffer::create(
            &self.dec.device,
            &self.dec.mem_props,
            band_bytes,
            Memory::Device,
        )?;
        let kernel = self.kernel(
            Variant {
                acc,
                blend: true,
                samples: false,
                unorm8: false,
                network: true,
                normals,
            },
            &table,
            &output,
            &output,
        );

        let result = kernel.and_then(|kernel| {
            let mut out = Vec::with_capacity(width as usize * height as usize * channels);
            for y0 in (0..height).step_by(band as usize) {
                let rows = band.min(height - y0);
                let push = Push {
                    size: [width, height],
                    level,
                    y0,
                };
                self.dec.run_once(|cmd| kernel.record(cmd, push, rows))?;
                let bytes = output.read(
                    &self.dec.device,
                    self.dec.command_pool,
                    self.dec.queue,
                    0,
                    u64::from(width) * u64::from(rows) * channels as u64 * 4,
                )?;
                out.extend(
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|c| f32::from_le_bytes(*c)),
                );
            }
            Ok(out)
        });
        unsafe {
            table.destroy(&self.dec.device);
            output.destroy(&self.dec.device);
        }
        result
    }

    /// The shader's mip table: for every output mip and latent the two latent
    /// mips `rule(latent, output mip)` picks and their blend.
    pub(crate) fn table(&self, rule: impl Fn(usize, u32) -> (u32, u32, f32)) -> Vec<u8> {
        let mut words = Vec::new();
        for level in 0..self.tsnc.latents[0].n_mips {
            for (i, latent) in self.tsnc.latents.iter().enumerate() {
                let (low, high, blend) = rule(i, level);
                for mip in [low, high] {
                    let (w, h, _) = latent.mip(mip).expect("mip in range");
                    words.extend([self.latent_base[i] + block_offset(latent, mip), w, h]);
                }
                words.extend([blend.to_bits(), 0]);
            }
        }
        words.iter().flat_map(|w| w.to_le_bytes()).collect()
    }

    pub(crate) fn kernel<'g>(
        &'g self,
        variant: Variant,
        table: &Buffer,
        output: &Buffer,
        samples: &Buffer,
    ) -> Result<Kernel<'g, 'a>> {
        let device = &self.dec.device;
        let constants: [u32; 8] = [
            self.tsnc.layers[0].width,
            self.tsnc.output_channels() as u32,
            u32::from(self.tsnc.activation.code()),
            u32::from(variant.blend),
            u32::from(variant.samples),
            u32::from(variant.unorm8),
            u32::from(variant.network),
            u32::from(variant.normals),
        ];
        let entries: Vec<_> = (0..constants.len() as u32)
            .map(|id| {
                vk::SpecializationMapEntry::default()
                    .constant_id(id)
                    .offset(id * 4)
                    .size(4)
            })
            .collect();
        let data: Vec<u8> = constants.iter().flat_map(|c| c.to_le_bytes()).collect();
        let spec = vk::SpecializationInfo::default()
            .map_entries(&entries)
            .data(&data);
        let spv = match variant.acc {
            Accumulator::F16 => SPV_F16,
            Accumulator::F32 => SPV_F32,
        };
        let code = ash::util::read_spv(&mut std::io::Cursor::new(spv))
            .map_err(|e| Error::Message(format!("bad SPIR-V: {e}")))?;
        let info = vk::ShaderModuleCreateInfo::default().code(&code);
        let module = unsafe { device.create_shader_module(&info, None) }?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main")
            .specialization_info(&spec);
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(self.pipeline_layout);
        let pipeline =
            unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &[info], None) };
        unsafe { device.destroy_shader_module(module, None) };
        let pipeline = pipeline.map_err(|(_, e)| e)?[0];

        let layouts = [self.set_layout];
        let alloc = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(self.descriptor_pool)
            .set_layouts(&layouts);
        let set = unsafe { device.allocate_descriptor_sets(&alloc) }?[0];
        let buffers = [
            &self.latents,
            &self.net,
            table,
            output,
            samples,
            &self.plane,
        ];
        let infos = buffers.map(|b| {
            [vk::DescriptorBufferInfo::default()
                .buffer(b.handle)
                .range(vk::WHOLE_SIZE)]
        });
        let writes: Vec<_> = infos
            .iter()
            .enumerate()
            .map(|(i, info)| {
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(i as u32)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(info)
            })
            .collect();
        unsafe { device.update_descriptor_sets(&writes, &[]) };
        Ok(Kernel {
            gpu: self,
            pipeline,
            set,
        })
    }

    fn check_plane(&self, normals: bool) -> Result<()> {
        if normals && self.plane_levels.is_none() {
            return Err(Error::Message(
                "no NP03 plane set (set_normal_plane)".to_string(),
            ));
        }
        Ok(())
    }

    /// Upload an NP03 plane file for the fused normal fetch. Its levels must match the output mip
    /// sizes of this bundle.
    pub fn set_normal_plane(&mut self, np03: &[u8]) -> Result<()> {
        let (bytes, levels) = plane_buffer(np03)?;
        let have = self.tsnc.latents[0].n_mips;
        if levels < have {
            return Err(Error::Message(format!(
                "NP03 plane has {levels} levels, bundle needs {have}"
            )));
        }
        for level in 0..have {
            let (w, h) = self.tsnc.mip_size(level)?;
            let o = level as usize * 32;
            let (pw, ph) = (
                u32::from_le_bytes(bytes[o + 12..o + 16].try_into().unwrap()),
                u32::from_le_bytes(bytes[o + 16..o + 20].try_into().unwrap()),
            );
            if (pw, ph) != (w, h) {
                return Err(Error::Message(format!(
                    "plane level {level} is {pw}x{ph}, bundle mip is {w}x{h}"
                )));
            }
        }
        let new = upload(self.dec, &bytes)?;
        let old = std::mem::replace(&mut self.plane, new);
        unsafe { old.destroy(&self.dec.device) };
        self.plane_levels = Some(levels);
        Ok(())
    }

    pub fn tsnc(&self) -> &Tsnc {
        &self.tsnc
    }
}

impl Kernel<'_, '_> {
    /// One dispatch covering `rows` rows of `push.size[0]` pixels.
    pub(crate) fn record(&self, cmd: vk::CommandBuffer, push: Push, rows: u32) {
        let device = &self.gpu.dec.device;
        let layout = self.gpu.pipeline_layout;
        unsafe {
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                layout,
                0,
                &[self.set],
                &[],
            );
            let bytes =
                std::slice::from_raw_parts((&push as *const Push).cast::<u8>(), size_of::<Push>());
            device.cmd_push_constants(cmd, layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
            device.cmd_dispatch(cmd, push.size[0].div_ceil(TILE), rows.div_ceil(TILE), 1);
        }
    }
}

impl Drop for Kernel<'_, '_> {
    fn drop(&mut self) {
        unsafe {
            let device = &self.gpu.dec.device;
            device
                .free_descriptor_sets(self.gpu.descriptor_pool, &[self.set])
                .ok();
            device.destroy_pipeline(self.pipeline, None);
        }
    }
}

impl Drop for TsncGpu<'_> {
    fn drop(&mut self) {
        unsafe {
            let device = &self.dec.device;
            self.latents.destroy(device);
            self.net.destroy(device);
            self.plane.destroy(device);
            device.destroy_descriptor_pool(self.descriptor_pool, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_set_layout(self.set_layout, None);
        }
    }
}

/// What [`TsncGpu::run_frame`] measures.
#[derive(Clone, Copy, Debug)]
pub struct FrameOptions {
    pub acc: Accumulator,
    /// `false` fetches the latents and skips the network, as a baseline.
    pub network: bool,
    /// One packed RGBA8 per output texture instead of one f32 per output.
    pub unorm8: bool,
}

#[derive(Debug)]
pub struct FrameRun {
    /// GPU time of each measured dispatch.
    pub gpu_ns: Vec<u64>,
    /// Output words of the last dispatch, pixel by pixel.
    pub output: Vec<u32>,
}

impl TsncGpu<'_> {
    /// Decode one `(u, v, output mip, _)` sample per pixel in a single
    /// dispatch: `warmup` unmeasured dispatches, then `runs` timed ones.
    pub fn run_frame(
        &self,
        width: u32,
        height: u32,
        samples: &[[f32; 4]],
        options: FrameOptions,
        warmup: u32,
        runs: u32,
    ) -> Result<FrameRun> {
        self.run_frame_inner(width, height, samples, options, warmup, runs, false)
    }

    /// [`TsncGpu::run_frame`] with the NP03 normal fetched in the same dispatch: every pixel's
    /// output is the TSNC channels followed by the normal: (nx, ny, nz) as f32, or with `unorm8`
    /// one extra `snorm2x16` word holding (nx, ny) (z = sqrt(1 - nx^2 - ny^2)).
    pub fn run_frame_normals(
        &self,
        width: u32,
        height: u32,
        samples: &[[f32; 4]],
        options: FrameOptions,
        warmup: u32,
        runs: u32,
    ) -> Result<FrameRun> {
        self.run_frame_inner(width, height, samples, options, warmup, runs, true)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_frame_inner(
        &self,
        width: u32,
        height: u32,
        samples: &[[f32; 4]],
        options: FrameOptions,
        warmup: u32,
        runs: u32,
        normals: bool,
    ) -> Result<FrameRun> {
        self.check_plane(normals)?;
        let pixels = u64::from(width) * u64::from(height);
        if samples.len() as u64 != pixels || runs == 0 {
            return Err(Error::Message(format!(
                "{} samples for {width}x{height}, {runs} runs",
                samples.len()
            )));
        }
        if !self.dec.timestamps_ok {
            return Err(Error::Message("the queue has no timestamps".to_string()));
        }
        let levels = self.tsnc.latents[0].n_mips;
        if samples
            .iter()
            .any(|s| !(0.0..levels as f32).contains(&s[2]))
        {
            return Err(Error::Message(format!("sample mip outside 0..{levels}")));
        }
        let base = self.tsnc.output_channels() as u64;
        // f32: the channels, then (nx, ny, nz). unorm8: one word per three channels, then one
        // snorm2x16 word holding (nx, ny); the consumer rebuilds z = sqrt(1 - x^2 - y^2).
        let words = pixels
            * match (options.unorm8, normals) {
                (true, false) => base / 3,
                (true, true) => base / 3 + 1,
                (false, false) => base,
                (false, true) => base + 3,
            };

        let table = self.table(|latent, level| {
            let mip = self.tsnc.sample_mip(latent, level);
            (mip, mip, 0.0)
        });
        let table = upload(self.dec, &table)?;
        let bytes: Vec<u8> = samples
            .iter()
            .flatten()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let samples = upload(self.dec, &bytes)?;
        let device = &self.dec.device;
        let output = Buffer::create(device, &self.dec.mem_props, words * 4, Memory::Device)?;
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(runs * 2);
        let queries = unsafe { device.create_query_pool(&info, None) }?;

        let result = (|| {
            let variant = Variant {
                acc: options.acc,
                blend: false,
                samples: true,
                unorm8: options.unorm8,
                network: options.network,
                normals,
            };
            let kernel = self.kernel(variant, &table, &output, &samples)?;
            let push = Push {
                size: [width, height],
                level: 0,
                y0: 0,
            };
            let barrier = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_WRITE);
            let dispatch = |cmd| {
                kernel.record(cmd, push, height);
                unsafe {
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
            };
            self.dec.run_once(|cmd| {
                unsafe { device.cmd_reset_query_pool(cmd, queries, 0, runs * 2) };
                for _ in 0..warmup {
                    dispatch(cmd);
                }
                for run in 0..runs {
                    let stamp = |stage, query| unsafe {
                        device.cmd_write_timestamp(cmd, stage, queries, query)
                    };
                    stamp(vk::PipelineStageFlags::TOP_OF_PIPE, run * 2);
                    dispatch(cmd);
                    stamp(vk::PipelineStageFlags::BOTTOM_OF_PIPE, run * 2 + 1);
                }
            })?;
            let mut ticks = vec![0u64; runs as usize * 2];
            unsafe {
                device.get_query_pool_results(
                    queries,
                    0,
                    &mut ticks,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
                )?;
            }
            let gpu_ns = ticks
                .as_chunks::<2>()
                .0
                .iter()
                .map(|[start, end]| {
                    ticks_to_ns(
                        *start,
                        *end,
                        self.dec.timestamp_valid_bits(),
                        self.dec.info.timestamp_period,
                    )
                })
                .collect();
            let output = output
                .read(device, self.dec.command_pool, self.dec.queue, 0, words * 4)?
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect();
            Ok(FrameRun { gpu_ns, output })
        })();
        unsafe {
            device.destroy_query_pool(queries, None);
            table.destroy(device);
            samples.destroy(device);
            output.destroy(device);
        }
        result
    }

    /// Bytes allocated for `(latents, weights and biases)`.
    pub fn resident_bytes(&self) -> (u64, u64) {
        let size = |b: &Buffer| unsafe {
            self.dec
                .device
                .get_buffer_memory_requirements(b.handle)
                .size
        };
        (size(&self.latents), size(&self.net))
    }
}

/// Parse an NP03 file into the shader's plane buffer: a table of 8 words per level, then each
/// level's (mask, prefix count) word pairs and block bytes (word aligned). The pair sits together so
/// one fetch finds a block's offset.
fn plane_buffer(data: &[u8]) -> Result<(Vec<u8>, u32)> {
    let bad = |m: &str| Error::Message(format!("bad NP03 plane: {m}"));
    if data.len() < 13 || &data[0..4] != b"NP03" {
        return Err(bad("header"));
    }
    let rd = |o: usize| u32::from_le_bytes(data[o..o + 4].try_into().unwrap());
    let (mut w, mut h, levels) = (rd(4), rd(8), u32::from(data[12]));
    let mut table = vec![0u32; levels as usize * 8];
    let mut body: Vec<u32> = Vec::new();
    let mut off = 13usize;
    for l in 0..levels as usize {
        let (bw, bh) = (w.div_ceil(4) as usize, h.div_ceil(4) as usize);
        let nb = bw * bh;
        let mlen = nb.div_ceil(8);
        if data.len() < off + mlen {
            return Err(bad("truncated mask"));
        }
        let mask = &data[off..off + mlen];
        let up: usize = mask.iter().map(|v| v.count_ones() as usize).sum();
        let blen = 16 * nb + 4 * up;
        if data.len() < off + mlen + blen {
            return Err(bad("truncated blocks"));
        }
        let words = nb.div_ceil(32).max(1);
        let mut mw = vec![0u32; words];
        for (i, b) in mask.iter().enumerate() {
            mw[i / 4] |= u32::from(*b) << (8 * (i % 4));
        }
        let mut run = 0u32;
        let prefix: Vec<u32> = mw
            .iter()
            .map(|m| {
                let r = run;
                run += m.count_ones();
                r
            })
            .collect();
        let base = table.len() as u32;
        let head_off = base + body.len() as u32;
        for (m, p) in mw.iter().zip(&prefix) {
            body.extend([*m, *p]);
        }
        let blk_off = base + body.len() as u32;
        let blocks = &data[off + mlen..off + mlen + blen];
        for c in blocks.chunks(4) {
            let mut v = [0u8; 4];
            v[..c.len()].copy_from_slice(c);
            body.push(u32::from_le_bytes(v));
        }
        body.push(0); // slack so a 2-byte read at the end stays in range
        table[l * 8..l * 8 + 8].copy_from_slice(&[head_off, 0, blk_off, w, h, bw as u32, 0, 0]);
        off += mlen + blen;
        w = w.div_ceil(2);
        h = h.div_ceil(2);
    }
    if off != data.len() {
        return Err(bad("trailing bytes"));
    }
    let bytes = table
        .iter()
        .chain(&body)
        .flat_map(|v| v.to_le_bytes())
        .collect();
    Ok((bytes, levels))
}

/// Blocks before mip `level` in a latent.
fn block_offset(latent: &TsncLatent, level: u32) -> u32 {
    (0..level)
        .map(|m| (latent.mip(m).expect("mip in range").2.len() / 8) as u32)
        .sum()
}

/// Biases and weights as the shader reads them: f16vec4s, one column of
/// `ceil(rows / 4)` of them per input.
pub(crate) fn network_bytes(tsnc: &Tsnc) -> Vec<u8> {
    let mut out = Vec::new();
    for (l, layer) in tsnc.layers.iter().enumerate() {
        debug_assert!(l != 0 || layer.height as usize == INPUTS);
        let rows = (layer.width as usize).div_ceil(4) * 4;
        let mut push = |value: Option<half::f16>| {
            out.extend_from_slice(&value.unwrap_or(half::f16::ZERO).to_bits().to_le_bytes());
        };
        for r in 0..rows {
            push((r < layer.width as usize).then(|| layer.bias[r]));
        }
        for c in 0..layer.height as usize {
            for r in 0..rows {
                push((r < layer.width as usize).then(|| layer.weight(r, c)));
            }
        }
    }
    out
}

/// Copy `bytes` into a new device-local storage buffer.
pub(crate) fn upload(dec: &GpuDecoder, bytes: &[u8]) -> Result<Buffer> {
    let device = &dec.device;
    let staging = Buffer::create(device, &dec.mem_props, bytes.len() as u64, Memory::Upload)?;
    let result = staging.write(device, bytes).and_then(|()| {
        let buffer = Buffer::create(device, &dec.mem_props, bytes.len() as u64, Memory::Device)?;
        dec.run_once(|cmd| {
            let region = vk::BufferCopy::default().size(bytes.len() as u64);
            unsafe { device.cmd_copy_buffer(cmd, staging.handle, buffer.handle, &[region]) };
        })?;
        Ok(buffer)
    });
    unsafe { staging.destroy(device) };
    result
}

/// Texture formats a conventional material would use for the same outputs.
#[derive(Clone, Copy, Debug)]
pub enum TextureFormat {
    Bc1,
    Bc7,
    Rgba8,
}

/// Device bytes the driver asks for a square, optimally tiled 2D image with a
/// full mip chain. No memory is allocated.
pub fn image_bytes(
    dec: &GpuDecoder,
    format: TextureFormat,
    width: u32,
    height: u32,
    mips: u32,
) -> Result<u64> {
    let format = match format {
        TextureFormat::Bc1 => vk::Format::BC1_RGB_UNORM_BLOCK,
        TextureFormat::Bc7 => vk::Format::BC7_UNORM_BLOCK,
        TextureFormat::Rgba8 => vk::Format::R8G8B8A8_UNORM,
    };
    let info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(format)
        .extent(vk::Extent3D {
            width,
            height,
            depth: 1,
        })
        .mip_levels(mips)
        .array_layers(1)
        .samples(vk::SampleCountFlags::TYPE_1)
        .tiling(vk::ImageTiling::OPTIMAL)
        .usage(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST);
    let image = unsafe { dec.device.create_image(&info, None) }?;
    let size = unsafe { dec.device.get_image_memory_requirements(image).size };
    unsafe { dec.device.destroy_image(image, None) };
    Ok(size)
}

#[cfg(test)]
mod plane_tests {
    use super::plane_buffer;

    /// NP03 header for `w` x `h` with `levels` levels.
    fn header(w: u32, h: u32, levels: u8) -> Vec<u8> {
        let mut d = b"NP03".to_vec();
        d.extend(w.to_le_bytes());
        d.extend(h.to_le_bytes());
        d.push(levels);
        d
    }

    #[test]
    fn plane_buffer_table_and_offsets() {
        // 8x8 -> 4x4: level 0 has 4 blocks, one upgraded (mask bit 2); level 1 has 1 plain block.
        let mut d = header(8, 8, 2);
        d.push(0b0000_0100);
        d.extend(vec![0xAA; 16 * 4 + 4]);
        d.push(0);
        d.extend(vec![0xBB; 16]);
        let (bytes, levels) = plane_buffer(&d).unwrap();
        assert_eq!(levels, 2);
        assert_eq!(bytes.len() % 4, 0);
        let word = |i: usize| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        // table: level 0 at words 0..8, level 1 at 8..16
        assert_eq!(
            (word(3), word(4), word(5)),
            (8, 8, 2),
            "level 0 w, h, blocks wide"
        );
        assert_eq!(
            (word(11), word(12), word(13)),
            (4, 4, 1),
            "level 1 w, h, blocks wide"
        );
        let (head0, blk0) = (word(0) as usize, word(2) as usize);
        assert_eq!(word(head0), 0b0100, "mask word");
        assert_eq!(word(head0 + 1), 0, "prefix before first word");
        assert_eq!(word(blk0), 0xAAAA_AAAA, "first block word");
        // level 1 mask starts after level 0's data
        assert!(word(8) as usize > blk0);
    }

    #[test]
    fn plane_buffer_rejects_bad_input() {
        assert!(plane_buffer(b"NP02xxxxxxxxxxxxx").is_err());
        let mut d = header(4, 4, 1);
        d.push(0);
        d.extend(vec![0u8; 15]); // one byte short of a block
        assert!(plane_buffer(&d).is_err());
        let mut d = header(4, 4, 1);
        d.push(0);
        d.extend(vec![0u8; 17]); // trailing byte
        assert!(plane_buffer(&d).is_err());
    }
}
