# spv-dispatch: run Intel's kernel on this GPU

Proves route A: Intel's training shader, compiled from their HLSL by dxc, can be hosted by our
own Vulkan code instead of being reimplemented. Stage 1 is `init_latent`, because it is
deterministic and its expected output is written in the HLSL itself.

## What the kernel does (from `tsnc_optimizer.hlsl`)

For every 4x4 block of the latent texture:

```hlsl
latentGradientData[endpoint0 + 0..2].value = 0.1 * value + 3.0;
latentGradientData[endpoint1 + 0..2].value = 0.1 * value - 3.0;
```

with indices from `tsncGetLatentEndpoint0Index`:

```
base = mipOffset + width * height + blockIndex * 6 + channel
```

So one mip is `width * height` selector slots followed by `blocks * 6` endpoint slots, and a
zeroed buffer must come back with 3 slots at +3.0 and 3 at -3.0 per block, selectors untouched.

## Build and run

```sh
# 1. SPIR-V. The register-class shifts are required: without them dxc puts the cbuffer, the
#    two read-only structured buffers and the RW one on colliding bindings, which Vulkan cannot
#    express. run.sh emits exactly this file.
lab/dxc-oracle/run.sh /tmp/oracle            # writes /tmp/oracle/dxc_init_latent_dispatch.spv

# 2. Host. Standalone crate, deliberately outside the rdna-latent workspace.
cd lab/spv-dispatch && cargo build --release

# 3. Dispatch (needs a Vulkan 1.1 device; gated by the machine's resource cap).
run-capped.sh --gpu ./target/release/spv-dispatch /tmp/oracle/dxc_init_latent_dispatch.spv
```

## Measured (RX 9060 XT, RADV GFX1200, 2026-12-16)

```
device      : AMD Radeon RX 9060 XT (RADV GFX1200)
gradient    : 5632 slots (4096 selector, 1536 endpoint)
dispatch    : 1 x 1 groups of 32x32
endpoint0   : 768 slots at +3.0 (expected 768)
endpoint1   : 768 slots at -3.0 (expected 768)
unexpected  : 0 slots with another value
selectors   : 0 selector slots written (expected 0)
buffer hash : 137c3b3b19ef2325

init_latent: OK
```

Two runs produced the same FNV-1a hash over the whole buffer, so the stage is byte-deterministic,
not just statistically close.

## What this settles and what it does not

Settles: the kernel binary is valid on RADV, our descriptor setup matches its binding layout, the
index math agrees with the HLSL, and the result is reproducible.

Not settled: `adam` needs the training loop's weight and moment buffers plus a much larger
constant block, and `backward` carries the wave shim, which has never been timed. Both are the
next measurements, in that order.

## Binding map

| binding | resource | type |
|---|---|---|
| 0 | `LatentConstants`: `u32x3 dispatchDimensions`, `u32 mipLevel`, `{u32 mipLevelCount, float2 coordinateShift, u32 padding}` = 32 B | uniform |
| 10 | `latentMipDimensions` (`u32x2` per mip) | storage, read-only |
| 11 | `latentMipOffsets` (`u32` per mip) | storage, read-only |
| 20 | `latentGradientData` (`{float value, u32 gradient, float, float}` = 16 B stride) | storage, read-write |

`numthreads(32, 32, 1)`, one group per 32x32 blocks; a 64x64 latent is one group.
