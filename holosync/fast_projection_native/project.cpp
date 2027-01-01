// SDK texture coordinates are already calibrated. Preserve the existing Z-buffer
// semantics, including invalid samples, float32 rounding and the 3 mm tolerance.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

extern "C" __declspec(dllexport) void project_rgb_v1(
    const uint8_t* rgb, const float* uv, const float* xyz, const double* row,
    double tz, double tolerance, int width, int height, int count,
    double* nearest, double* z, int32_t* pixel, uint8_t* out, uint8_t* valid) {
    std::fill_n(nearest, width * height, std::numeric_limits<double>::infinity());
    const double a = row[0], b = row[1], c = row[2];
    for (std::size_t i = 0; i < static_cast<std::size_t>(count); ++i) {
        const float u = uv[2*i], v = uv[2*i+1];
        const float depth = xyz[3*i+2];
        if (!(depth > .01f && u > 0.f && u < 1.f && v > 0.f && v < 1.f)) {
            pixel[i] = -1;
            continue;
        }
        const double color_z = a*xyz[3*i] + b*xyz[3*i+1] + c*depth + tz;
        if (!(color_z > .01 && std::isfinite(color_z))) {
            pixel[i] = -1;
            continue;
        }
        const int x = std::min(width - 1, static_cast<int>(u*width + .5f));
        const int y = std::min(height - 1, static_cast<int>(v*height + .5f));
        const int p = y * width + x;
        pixel[i] = p;
        z[i] = color_z;
        nearest[p] = std::min(nearest[p], color_z);
    }
    for (std::size_t i = 0; i < static_cast<std::size_t>(count); ++i) {
        const int p = pixel[i];
        const bool good = p >= 0 && z[i] <= nearest[p] + tolerance;
        valid[i] = good ? 1 : 0;
        if (good) {
            const auto src = rgb + 3 * static_cast<std::size_t>(p);
            out[3*i] = src[0];
            out[3*i+1] = src[1];
            out[3*i+2] = src[2];
        } else {
            out[3*i] = out[3*i+1] = out[3*i+2] = 0;
        }
    }
}
