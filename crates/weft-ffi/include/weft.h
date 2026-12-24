/* weft C ABI. weft_version() returns the library version. */
#ifndef WEFT_H
#define WEFT_H
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

/* NUL-terminated library ABI version. */
const char *weft_version(void);

/* Channel names of a .weft, .tsncx or .tsnc (comma separated UTF-8, no NUL).
 * out == NULL: returns required length.
 * Returns bytes written, -1 on error, -2 when cap is too small. */
int weft_channels(const char *path, char *out, int cap);

/* Number of named channels, or -1 on error. weft_decode_mip can return more: the network output
 * is padded to a multiple of three. */
int weft_channel_count(const char *path);

/* Decode mip to interleaved f32 (width * height * channels floats).
 * Writes width/height/channels when non-null. Returns float count (even when cap is too
 * small, in which case nothing is written), or -1 on error. */
int64_t weft_decode_mip(const char *path, uint32_t mip, float *out, size_t cap,
                        uint32_t *width, uint32_t *height, uint32_t *channels);

#ifdef __cplusplus
}
#endif
#endif
