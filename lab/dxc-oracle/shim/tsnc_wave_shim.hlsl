// SPIR-V shim for Intel's gradient store. dxc lowers three wave intrinsics of
// `tsncStoreGradient` to things AMD cannot run:
//   WaveMatch                 -> OpGroupNonUniformPartitionNV (SPV_NV_shader_subgroup_partitioned,
//                                NVIDIA only; RADV crashes in vkCreateComputePipelines on it)
//   WaveMultiPrefixCountBits  -> no SPIR-V lowering at all
//   WaveMultiPrefixSum        -> no SPIR-V lowering at all
// Each is replaced by a loop over the wave that only looks at active lanes (a ballot), so the
// result matches the intrinsic's definition even under divergence. Exact, and O(lanes) per
// store on purpose: this reproduces Intel's algorithm, it does not try to be fast.

static bool tsncLaneActiveShim(TsncUInt32x4 active, TsncUInt32 lane)
{
    return ((active[lane >> 5u] >> (lane & 31u)) & 1u) != 0u;
}

// Number of active lanes whose index equals this lane's (WaveMatch + countbits).
static TsncUInt32 tsncGroupCountShim(TsncUInt32 index)
{
    TsncUInt32x4 active = WaveActiveBallot(true);
    TsncUInt32   lanes  = WaveGetLaneCount();
    TsncUInt32   count  = 0u;
    for (TsncUInt32 l = 0u; l < lanes; ++l)
    {
        TsncUInt32 other = WaveReadLaneAt(index, l);
        if (tsncLaneActiveShim(active, l) && other == index) count += 1u;
    }
    return count;
}

// Active lanes below this one with the same index (WaveMultiPrefixCountBits).
static TsncUInt32 tsncGroupRankShim(TsncUInt32 index)
{
    TsncUInt32x4 active = WaveActiveBallot(true);
    TsncUInt32   lane   = WaveGetLaneIndex();
    TsncUInt32   lanes  = WaveGetLaneCount();
    TsncUInt32   rank   = 0u;
    for (TsncUInt32 l = 0u; l < lanes; ++l)
    {
        TsncUInt32 other = WaveReadLaneAt(index, l);
        if (l < lane && tsncLaneActiveShim(active, l) && other == index) rank += 1u;
    }
    return rank;
}

// Sum of `value` over active lanes below this one with the same index (WaveMultiPrefixSum,
// exclusive; the caller adds its own value).
static TsncReal tsncGroupPrefixSumShim(TsncUInt32 index, TsncReal value)
{
    TsncUInt32x4 active = WaveActiveBallot(true);
    TsncUInt32   lane   = WaveGetLaneIndex();
    TsncUInt32   lanes  = WaveGetLaneCount();
    TsncReal     sum    = (TsncReal)0;
    for (TsncUInt32 l = 0u; l < lanes; ++l)
    {
        TsncUInt32 other      = WaveReadLaneAt(index, l);
        TsncReal   otherValue = WaveReadLaneAt(value, l);
        if (l < lane && tsncLaneActiveShim(active, l) && other == index) sum += otherValue;
    }
    return sum;
}
