// Prototype P/Invoke wrapper for libweft_ffi (uncompiled; Unity is not installed here).
using System;
using System.Runtime.InteropServices;
using UnityEngine;

public static class Weft
{
    [DllImport("weft_ffi", CallingConvention = CallingConvention.Cdecl)]
    private static extern IntPtr weft_version();

    [DllImport("weft_ffi", CallingConvention = CallingConvention.Cdecl)]
    private static extern int weft_channels(string path, IntPtr outBuf, int cap);

    [DllImport("weft_ffi", CallingConvention = CallingConvention.Cdecl)]
    private static extern long weft_decode_mip(string path, uint mip, float[] outData, UIntPtr cap,
                                               out uint width, out uint height, out uint channels);

    public static string Version() => Marshal.PtrToStringAnsi(weft_version());

    /// Decodes mip 0 of a .tsncx into one RGBA8 Texture2D per group of three channels.
    public static Texture2D[] LoadMips(string path)
    {
        long n = weft_decode_mip(path, 0, null, UIntPtr.Zero, out uint w, out uint h, out uint ch);
        if (n <= 0) throw new Exception("weft_decode_mip failed for " + path);
        var data = new float[n];
        weft_decode_mip(path, 0, data, (UIntPtr)data.Length, out w, out h, out ch);
        int groups = (int)((ch + 2) / 3);
        var result = new Texture2D[groups];
        for (int g = 0; g < groups; g++)
        {
            var tex = new Texture2D((int)w, (int)h, TextureFormat.RGBA32, true, false);
            var px = new Color32[w * h];
            for (int i = 0; i < w * h; i++)
            {
                int c = g * 3;
                byte r = c < ch ? ToByte(data[i * ch + c]) : (byte)0;
                byte gg = c + 1 < ch ? ToByte(data[i * ch + c + 1]) : (byte)0;
                byte b = c + 2 < ch ? ToByte(data[i * ch + c + 2]) : (byte)0;
                px[i] = new Color32(r, gg, b, 255);
            }
            tex.SetPixels32(px);
            tex.Apply(true, false);
            result[g] = tex;
        }
        return result;
    }

    private static byte ToByte(float v) => (byte)Mathf.Clamp(Mathf.RoundToInt(v * 255f), 0, 255);
}
