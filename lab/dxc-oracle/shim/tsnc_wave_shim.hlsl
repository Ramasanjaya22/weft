// SPIR-V shim: dxc has no WaveMultiPrefixCountBits for Vulkan. The gradient store only
// needs the rank of this lane inside its matching group, so count the lower lanes that
// carry the same index. Exact, and slow on purpose: laneCount iterations of a broadcast.
static TsncUInt32 tsncGroupRankShim(TsncUInt32 index)
{
    TsncUInt32 lane     = WaveGetLaneIndex();
    TsncUInt32 lanes    = WaveGetLaneCount();
    TsncUInt32 rank     = 0;
    for (TsncUInt32 l = 0; l < lanes; ++l)
    {
        if (l < lane && WaveReadLaneAt(index, l) == index) rank += 1;
    }
    return rank;
}

// Same for the group sum: add this lane's value to every lower lane that carries the
// same index, then add our own value once (the caller adds it again).
static TsncReal tsncGroupPrefixSumShim(TsncUInt32 index, TsncReal value)
{
    TsncUInt32 lane  = WaveGetLaneIndex();
    TsncUInt32 lanes = WaveGetLaneCount();
    TsncReal   sum   = (TsncReal)0;
    for (TsncUInt32 l = 0; l < lanes; ++l)
    {
        if (l < lane && WaveReadLaneAt(index, l) == index) sum += WaveReadLaneAt(value, l);
    }
    return sum;
}
