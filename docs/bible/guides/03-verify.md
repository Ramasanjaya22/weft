# Verify against the reference

`rdtx verify` compares CPU f32, CPU f16 emulation, GPU scalar and GPU coopmat on real tiles.
It is the accuracy gate: all GPU/CPU comparisons must stay under 1e-3 in the material domain.

## 1. Run the default check

```sh
RDNA_LATENT_DATA=/path/to/data target/release/rdtx verify --tile 128
```

It checks the requested tile at (2048,2048) mip 0, a 64x64 tile at (2032,2032) that
straddles 32x32 workgroup borders, and a 64x64 tile at mip 2. Expected pass line:

```text
PASS: all GPU/CPU comparisons under 1e-3 in the material domain
```

Measured max errors: [N-verify-coop](../reference/numbers.md#n-verify-coop) (coopmat vs CPU f32),
[N-verify-scalar](../reference/numbers.md#n-verify-scalar) (scalar vs CPU f32),
[N-verify-f16a](../reference/numbers.md#n-verify-f16a) (f16 accumulation, over the bar and
reported for information), [N-verify-straddle](../reference/numbers.md#n-verify-straddle),
[N-verify-mip2](../reference/numbers.md#n-verify-mip2).

## 2. Choose a tile, mip or path

```sh
target/release/rdtx verify --x 1024 --y 1024 --tile 64 --mip 0
target/release/rdtx verify --path scalar --tile 128
target/release/rdtx verify --path coopmat --tile 128
```

## 3. Run validation

```sh
VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation \
  target/release/rdtx verify --tile 64
```

Known issue: each run prints 3 validation errors of type
`VUID-VkShaderModuleCreateInfo-pCode-08740` (`VulkanMemoryModel` capability declared without
the Vulkan 1.2 feature). See [known-issues.md](../known-issues.md) and
[N-validation](../reference/numbers.md#n-validation).
