/* rdna-latent C ABI, version 0.2.1 */
#ifndef RDNA_LATENT_H
#define RDNA_LATENT_H
#include <stdint.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif

/* NUL-terminated library ABI version. */
const char *rdna_version(void);

/* Channel names of a .tsncx or .tsnc (comma separated UTF-8, no NUL).
 * out == NULL: returns required length.
 * Returns bytes written, -1 on error, -2 when cap is too small. */
int rdna_channels(const char *path, char *out, int cap);

/* Number of output channels, or -1 on error. */
int rdna_channel_count(const char *path);

/* Decode mip to interleaved f32 (width * height * channels floats).
 * Writes width/height/channels when non-null. Returns float count (even when cap is too
 * small, in which case nothing is written), or -1 on error. */
int64_t rdna_decode_mip(const char *path, uint32_t mip, float *out, size_t cap,
                        uint32_t *width, uint32_t *height, uint32_t *channels);

#ifdef __cplusplus
}
#endif
#endif
