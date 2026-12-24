//! Minimal stable C ABI for the CPU reference decoder.
//!
//! Header: `include/weft.h`. Only two calls for now: read the output channel
//! names of a `.tsncx`/`.tsnc`, and decode one mip to interleaved f32 texels.

use std::ffi::{c_char, c_int, CStr};
use std::slice;

use weft::tsnc::Tsnc;
use weft::tsnx::Weft;

static VERSION: &[u8] = b"1.0.0-rc1\0";

fn parse_path(path: *const c_char) -> Result<Tsnc, ()> {
    if path.is_null() {
        return Err(());
    }
    let path = unsafe { CStr::from_ptr(path) }.to_str().map_err(|_| ())?;
    let bytes = std::fs::read(path).map_err(|_| ())?;
    let tsnc = if Weft::is_weft(&bytes) {
        Weft::parse(&bytes).map_err(|_| ())?.tsnc
    } else {
        bytes
    };
    Tsnc::parse(&tsnc).map_err(|_| ())
}

/// Library ABI version as a NUL-terminated string.
#[no_mangle]
pub extern "C" fn weft_version() -> *const c_char {
    VERSION.as_ptr().cast()
}

/// Channel names of a `.tsncx` or `.tsnc`, comma separated, UTF-8, no NUL terminator.
/// Returns the length when `out` is null, else the bytes written, or -1 on error / -2 if
/// `cap` is too small.
///
/// # Safety
/// `path` must be a valid C string. `out` must be writable for `cap` bytes when non-null.
#[no_mangle]
pub unsafe extern "C" fn weft_channels(path: *const c_char, out: *mut c_char, cap: c_int) -> c_int {
    if path.is_null() {
        return -1;
    }
    let Ok(path) = CStr::from_ptr(path).to_str() else {
        return -1;
    };
    let Ok(bytes) = std::fs::read(path) else {
        return -1;
    };
    let names = if Weft::is_weft(&bytes) {
        match Weft::parse(&bytes) {
            Ok(x) => x.channels.unwrap_or_default().join(","),
            Err(_) => return -1,
        }
    } else {
        let sidecar = std::path::Path::new(path).with_extension("channels");
        std::fs::read_to_string(sidecar)
            .unwrap_or_default()
            .trim()
            .to_string()
    };
    let bytes = names.as_bytes();
    if out.is_null() {
        return bytes.len() as c_int;
    }
    if (cap as usize) < bytes.len() {
        return -2;
    }
    std::ptr::copy_nonoverlapping(bytes.as_ptr(), out.cast::<u8>(), bytes.len());
    bytes.len() as c_int
}

/// Decode mip `mip` of a `.tsncx` or `.tsnc` to interleaved f32 texels.
/// Writes width, height and channel count to the out pointers when non-null.
/// Returns the number of floats `width * height * channels`; when `cap` is smaller than that,
/// writes nothing and returns the same count; -1 on error (bad path, parse error, bad mip).
///
/// # Safety
/// `out` must be writable for `cap` floats; the size pointers must be writable or null.
#[no_mangle]
pub unsafe extern "C" fn weft_decode_mip(
    path: *const c_char,
    mip: u32,
    out: *mut f32,
    cap: usize,
    width: *mut u32,
    height: *mut u32,
    channels: *mut u32,
) -> i64 {
    let Ok(tsnc) = parse_path(path) else {
        return -1;
    };
    let Ok((w, h, data)) = tsnc.decode_mip(mip) else {
        return -1;
    };
    let ch = tsnc.output_channels() as u32;
    if !width.is_null() {
        *width = w;
    }
    if !height.is_null() {
        *height = h;
    }
    if !channels.is_null() {
        *channels = ch;
    }
    let n = data.len() as i64;
    if out.is_null() || cap < data.len() {
        return n;
    }
    std::ptr::copy_nonoverlapping(data.as_ptr(), out, data.len());
    n
}

/// Read one plane of a mip as u8 (0..255) interleaved RGBA? Not implemented; decode_mip gives f32.
/// Length in bytes of a UTF-8 string written by `weft_channels` for a path (convenience).
///
/// # Safety
/// `path` must be a valid C string.
#[no_mangle]
pub unsafe extern "C" fn weft_channel_count(path: *const c_char) -> c_int {
    let n = weft_channels(path, std::ptr::null_mut(), 0);
    if n < 0 {
        return n;
    }
    let mut buf = vec![0u8; n as usize];
    let w = weft_channels(path, buf.as_mut_ptr().cast(), n);
    if w < 0 {
        return w;
    }
    let s = String::from_utf8_lossy(slice::from_raw_parts(buf.as_ptr().cast::<u8>(), buf.len()));
    if s.is_empty() {
        0
    } else {
        s.split(',').count() as c_int
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_and_errors() {
        let v = unsafe { CStr::from_ptr(weft_version()) }.to_str().unwrap();
        assert_eq!(v, "1.0.0-rc1");
        assert_eq!(
            unsafe { weft_channels(std::ptr::null(), std::ptr::null_mut(), 0) },
            -1
        );
        let bad = c"/definitely/not/here.tsncx";
        assert_eq!(
            unsafe { weft_channels(bad.as_ptr(), std::ptr::null_mut(), 0) },
            -1
        );
    }
}
