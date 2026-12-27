// Multi-threaded C++20 Offline HDRI Prefilter & Grading Tool (Zero External Dependencies)
// Reads Radiance RGBE (.hdr) 4K equirectangular panoramas, applies exact per-track
// exposure/tint/saturation/horizon-clamp grading, detects peak sun azimuth/elevation,
// computes L2 Spherical Harmonics (9x float3) diffuse irradiance, importance-samples
// a 7-mip GGX prefiltered specular equirectangular FP16 map (512x256 -> 8x4), and
// outputs a compact resident .hibl binary pack for native_renderer.cpp.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kTwoPi = 6.28318530717958647692f;
constexpr float kInvPi = 0.31830988618379067154f;

struct Vec3 {
    float x = 0.0f, y = 0.0f, z = 0.0f;
};

inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(Vec3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
inline Vec3 operator*(Vec3 a, Vec3 b) { return {a.x * b.x, a.y * b.y, a.z * b.z}; }
inline float dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3 cross(Vec3 a, Vec3 b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline Vec3 normalize(Vec3 v) {
    const float l = std::sqrt(std::max(dot(v, v), 1e-12f));
    return {v.x / l, v.y / l, v.z / l};
}
inline float clampf(float v, float lo, float hi) { return std::max(lo, std::min(hi, v)); }
inline float smoothstep(float e0, float e1, float x) {
    const float t = clampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}

// IEEE-754 float32 -> float16 converter
uint16_t f32_to_f16(float f) {
    if (!std::isfinite(f)) return 0;
    f = clampf(f, 0.0f, 65000.0f);
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return uint16_t(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) return uint16_t(sign | 0x7BFFu);
    return uint16_t(sign | (uint32_t(exp) << 10) | ((mant + 0x1000u) >> 13));
}

// Built-in Radiance RGBE (.hdr) loader supporting standard new-style RLE & flat scanlines
bool load_rgbe_hdr(const std::string &path, int &w, int &h, std::vector<Vec3> &rgb) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::string line;
    bool found_magic = false;
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("#?", 0) == 0) found_magic = true;
        if (line.empty()) break;
    }
    if (!found_magic) return false;
    if (!std::getline(f, line)) return false;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (std::sscanf(line.c_str(), "-Y %d +X %d", &h, &w) != 2) {
        if (std::sscanf(line.c_str(), "+Y %d +X %d", &h, &w) != 2) return false;
    }
    if (w <= 0 || h <= 0 || w > 16384 || h > 8192) return false;

    rgb.assign(size_t(w) * size_t(h), Vec3{});
    std::vector<uint8_t> scan(size_t(w) * 4);
    for (int y = 0; y < h; ++y) {
        uint8_t hdr4[4];
        if (!f.read(reinterpret_cast<char *>(hdr4), 4)) return false;
        const bool new_rle = (hdr4[0] == 2 && hdr4[1] == 2 && ((hdr4[2] & 0x80) == 0) &&
                              (((int(hdr4[2]) << 8) | int(hdr4[3])) == w));
        if (new_rle) {
            for (int ch = 0; ch < 4; ++ch) {
                int x = 0;
                while (x < w) {
                    uint8_t code = 0;
                    if (!f.read(reinterpret_cast<char *>(&code), 1)) return false;
                    if (code > 128) {
                        const int run = int(code) - 128;
                        uint8_t val = 0;
                        if (!f.read(reinterpret_cast<char *>(&val), 1)) return false;
                        if (x + run > w) return false;
                        for (int k = 0; k < run; ++k) scan[size_t(x + k) * 4 + ch] = val;
                        x += run;
                    } else {
                        const int run = int(code);
                        if (run == 0 || x + run > w) return false;
                        for (int k = 0; k < run; ++k) {
                            uint8_t val = 0;
                            if (!f.read(reinterpret_cast<char *>(&val), 1)) return false;
                            scan[size_t(x + k) * 4 + ch] = val;
                        }
                        x += run;
                    }
                }
            }
        } else {
            scan[0] = hdr4[0]; scan[1] = hdr4[1]; scan[2] = hdr4[2]; scan[3] = hdr4[3];
            if (w > 1 && !f.read(reinterpret_cast<char *>(scan.data() + 4), size_t(w - 1) * 4)) return false;
        }
        for (int x = 0; x < w; ++x) {
            const uint8_t r = scan[size_t(x) * 4 + 0];
            const uint8_t g = scan[size_t(x) * 4 + 1];
            const uint8_t b = scan[size_t(x) * 4 + 2];
            const uint8_t e = scan[size_t(x) * 4 + 3];
            Vec3 c{};
            if (e > 0) {
                const float sc = std::ldexp(1.0f, int(e) - (128 + 8));
                c = {float(r) * sc, float(g) * sc, float(b) * sc};
            }
            rgb[size_t(y) * size_t(w) + size_t(x)] = c;
        }
    }
    return true;
}

inline Vec3 sample_equirect(const std::vector<Vec3> &img, int w, int h, Vec3 d) {
    const float u = std::atan2(d.x, d.z) / kTwoPi + 0.5f;
    const float v = std::acos(clampf(d.y, -1.0f, 1.0f)) * kInvPi;
    float fx = u * float(w) - 0.5f;
    float fy = v * float(h) - 0.5f;
    int x0 = int(std::floor(fx));
    int y0 = int(std::floor(fy));
    const float tx = fx - float(x0);
    const float ty = fy - float(y0);
    x0 = ((x0 % w) + w) % w;
    const int x1 = (x0 + 1) % w;
    y0 = std::max(0, std::min(h - 1, y0));
    const int y1 = std::max(0, std::min(h - 1, y0 + 1));
    const Vec3 c00 = img[size_t(y0) * w + x0];
    const Vec3 c10 = img[size_t(y0) * w + x1];
    const Vec3 c01 = img[size_t(y1) * w + x0];
    const Vec3 c11 = img[size_t(y1) * w + x1];
    const Vec3 c0 = c00 * (1.0f - tx) + c10 * tx;
    const Vec3 c1 = c01 * (1.0f - tx) + c11 * tx;
    return c0 * (1.0f - ty) + c1 * ty;
}

inline Vec3 uv_to_dir(float u, float v) {
    const float phi = (u - 0.5f) * kTwoPi;
    const float theta = v * kPi;
    const float st = std::sin(theta);
    return {st * std::sin(phi), std::cos(theta), st * std::cos(phi)};
}

// Hammersley sequence on [0,1)^2
inline float radical_inverse_vdc(uint32_t bits) {
    bits = (bits << 16u) | (bits >> 16u);
    bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
    bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
    bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
    bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
    return float(bits) * 2.3283064365386963e-10f;
}

inline Vec3 importance_sample_ggx(float u1, float u2, Vec3 N, float roughness) {
    const float a = std::max(roughness * roughness, 0.002f);
    const float phi = kTwoPi * u1;
    const float cos_theta = std::sqrt((1.0f - u2) / (1.0f + (a * a - 1.0f) * u2));
    const float sin_theta = std::sqrt(std::max(0.0f, 1.0f - cos_theta * cos_theta));
    const Vec3 H{std::cos(phi) * sin_theta, std::sin(phi) * sin_theta, cos_theta};
    const Vec3 up = (std::fabs(N.y) < 0.999f) ? Vec3{0.0f, 1.0f, 0.0f} : Vec3{1.0f, 0.0f, 0.0f};
    const Vec3 tangent = normalize(cross(up, N));
    const Vec3 bitangent = cross(N, tangent);
    return normalize(tangent * H.x + bitangent * H.y + N * H.z);
}

struct HiblHeader {
    char magic[4] = {'H', 'I', 'B', 'L'};
    uint32_t version = 1;
    float sun_azimuth = 0.0f;
    float sun_elevation = 0.6f;
    uint32_t flags = 0; // bit 0 = is_night, bit 1 = procedural_starfield_dome
    float horizon_tint[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float sh9[9][4] = {};
    uint32_t sky_w = 0;
    uint32_t sky_h = 0;
    uint32_t spec_w = 0;
    uint32_t spec_h = 0;
    uint32_t spec_mips = 0;
    uint32_t reserved = 0;
};

}  // namespace

int main(int argc, char **argv) {
    std::string in_path, out_path;
    float exposure = 1.0f;
    Vec3 tint{1.0f, 1.0f, 1.0f};
    float sat = 1.0f;
    float max_luma = 28.0f;
    float clamp_horizon = 0.0f; // >0 clamps & darkens warm horizon band (moonless_golf!)
    bool is_night = false;
    bool proc_night = false;
    Vec3 hor_rgb{0.04f, 0.08f, 0.11f};
    float star_int = 0.0f;
    int sky_w = 2048, sky_h = 1024;
    int spec_w = 512, spec_h = 256, spec_mips = 7;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--in" && i + 1 < argc) in_path = argv[++i];
        else if (a == "--out" && i + 1 < argc) out_path = argv[++i];
        else if (a == "--exposure" && i + 1 < argc) exposure = std::strtof(argv[++i], nullptr);
        else if (a == "--tint" && i + 3 < argc) {
            tint.x = std::strtof(argv[++i], nullptr);
            tint.y = std::strtof(argv[++i], nullptr);
            tint.z = std::strtof(argv[++i], nullptr);
        }
        else if (a == "--sat" && i + 1 < argc) sat = std::strtof(argv[++i], nullptr);
        else if (a == "--max-luma" && i + 1 < argc) max_luma = std::strtof(argv[++i], nullptr);
        else if (a == "--clamp-horizon" && i + 1 < argc) clamp_horizon = std::strtof(argv[++i], nullptr);
        else if (a == "--night") is_night = true;
        else if (a == "--proc-night" && i + 4 < argc) {
            proc_night = true;
            is_night = true;
            hor_rgb.x = std::strtof(argv[++i], nullptr);
            hor_rgb.y = std::strtof(argv[++i], nullptr);
            hor_rgb.z = std::strtof(argv[++i], nullptr);
            star_int  = std::strtof(argv[++i], nullptr);
        }
        else if (a == "--sky-size" && i + 2 < argc) {
            sky_w = std::atoi(argv[++i]);
            sky_h = std::atoi(argv[++i]);
        }
    }
    if (in_path.empty() || out_path.empty()) {
        std::fprintf(stderr, "Usage: hdri_prefilter --in <file.hdr> --out <file.hibl> [options]\n");
        return 2;
    }

    int src_w = 0, src_h = 0;
    std::vector<Vec3> src;
    if (!load_rgbe_hdr(in_path, src_w, src_h, src)) {
        std::fprintf(stderr, "[hdri_prefilter] Failed to load %s\n", in_path.c_str());
        return 3;
    }

    // 1. Detect raw peak sun-disc direction (upper hemisphere y > 0.04) BEFORE clamping!
    double best_luma = -1.0;
    float sun_az = 0.0f, sun_el = 0.6f;
    for (int y = 0; y < src_h / 2; ++y) {
        const float v = (float(y) + 0.5f) / float(src_h);
        const float theta = v * kPi;
        const float cy = std::cos(theta);
        if (cy < 0.04f) continue;
        for (int x = 0; x < src_w; ++x) {
            const Vec3 c = src[size_t(y) * src_w + x];
            const double lum = 0.2126 * c.x + 0.7152 * c.y + 0.0722 * c.z;
            if (lum > best_luma) {
                best_luma = lum;
                const float u = (float(x) + 0.5f) / float(src_w);
                sun_az = (u - 0.5f) * kTwoPi;
                sun_el = std::asin(clampf(cy, 0.0f, 1.0f));
            }
        }
    }

    // 2. Apply exact per-track exposure, saturation, tint, horizon clamp, and physical luma ceiling!
    for (int y = 0; y < src_h; ++y) {
        const float v = (float(y) + 0.5f) / float(src_h);
        const float dy = std::cos(v * kPi); // +1 zenith .. 0 horizon .. -1 nadir
        float hor_atten = 1.0f;
        if (clamp_horizon > 0.0f) {
            // Suppress warm horizon light-pollution band & lower-hemisphere tree clutter on moonless_golf!
            const float eq_band = 1.0f - smoothstep(0.05f, 0.30f, std::fabs(dy));
            const float below_h = smoothstep(0.06f, -0.10f, dy);
            hor_atten = (1.0f - eq_band * clamp_horizon) * (1.0f - below_h * 0.65f);
        }
        for (int x = 0; x < src_w; ++x) {
            Vec3 c = src[size_t(y) * src_w + x] * (exposure * hor_atten);
            const float lum = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
            if (sat != 1.0f) {
                c = {lum + (c.x - lum) * sat, lum + (c.y - lum) * sat, lum + (c.z - lum) * sat};
            }
            c = {std::max(0.0f, c.x * tint.x), std::max(0.0f, c.y * tint.y), std::max(0.0f, c.z * tint.z)};
            if (clamp_horizon > 0.0f) {
                // Inject clean subtle dark teal/indigo horizon fill so night chrome/paint reflects cool arena mood
                const float hor_glow = std::exp(-std::fabs(dy) * 7.5f) * smoothstep(-0.25f, 0.02f, dy);
                c = c + hor_rgb * hor_glow;
            }
            const float clum = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
            if (clum > max_luma) {
                const float sc = max_luma / clum;
                c = c * sc;
            }
            src[size_t(y) * src_w + x] = c;
        }
    }

    // 3. Build a clean 256x128 downsampled copy for ultra-fast SH & GGX integration (zero aliasing!)
    const int iw = 256, ih = 128;
    std::vector<Vec3> ibl_src(size_t(iw) * ih);
    for (int y = 0; y < ih; ++y) {
        const int sy0 = (y * src_h) / ih;
        const int sy1 = std::max(sy0 + 1, ((y + 1) * src_h) / ih);
        for (int x = 0; x < iw; ++x) {
            const int sx0 = (x * src_w) / iw;
            const int sx1 = std::max(sx0 + 1, ((x + 1) * src_w) / iw);
            Vec3 acc{};
            int cnt = 0;
            for (int yy = sy0; yy < sy1; ++yy)
                for (int xx = sx0; xx < sx1; ++xx) { acc = acc + src[size_t(yy) * src_w + xx]; ++cnt; }
            ibl_src[size_t(y) * iw + x] = acc * (1.0f / float(std::max(1, cnt)));
        }
    }

    // 4. Compute L2 Spherical Harmonics (9 coefficients) pre-convolved with Lambertian cosine lobe / pi!
    // (Divided by pi so HLSL computes diffuse_irrad * diffuse_col / pi -> just diffuse_irrad * diffuse_col!)
    double sh[9][3] = {};
    const double dphi = kTwoPi / double(iw);
    const double dtheta = kPi / double(ih);
    // Clamped diffuse radiance ceiling (prevents intense tiny sun disc from dominating diffuse SH;
    // direct sun is already evaluated analytically via CSM in Pass 2B!)
    const float sh_cap = is_night ? 1.2f : 4.5f;
    for (int y = 0; y < ih; ++y) {
        const float v = (float(y) + 0.5f) / float(ih);
        const float theta = v * kPi;
        const double st = std::sin(double(theta));
        const double dw = st * dphi * dtheta;
        for (int x = 0; x < iw; ++x) {
            const float u = (float(x) + 0.5f) / float(iw);
            const Vec3 d = uv_to_dir(u, v);
            Vec3 c = ibl_src[size_t(y) * iw + x];
            const float l = 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
            if (l > sh_cap) c = c * (sh_cap / l);
            const double Y[9] = {
                0.2820947918,
                0.4886025119 * d.y,
                0.4886025119 * d.z,
                0.4886025119 * d.x,
                1.0925484306 * d.x * d.y,
                1.0925484306 * d.y * d.z,
                0.3153915653 * (3.0 * d.z * d.z - 1.0),
                1.0925484306 * d.x * d.z,
                0.5462742153 * (d.x * d.x - d.y * d.y)
            };
            // Normalized Lambertian convolution factors A_l / pi: l=0 -> 1.0, l=1 -> 2/3, l=2 -> 1/4
            for (int k = 0; k < 9; ++k) {
                const double w_l = (k == 0) ? 1.0 : (k <= 3 ? (2.0 / 3.0) : 0.25);
                const double w_k = Y[k] * dw * w_l;
                sh[k][0] += c.x * w_k;
                sh[k][1] += c.y * w_k;
                sh[k][2] += c.z * w_k;
            }
        }
    }

    // 5. Build Visible Sky Dome FP16 Texture (sky_w x sky_h; tiny 16x8 placeholder if procedural night!)
    if (proc_night) { sky_w = 16; sky_h = 8; }
    std::vector<uint16_t> sky_fp16(size_t(sky_w) * sky_h * 4);
    for (int y = 0; y < sky_h; ++y) {
        const int sy0 = (y * src_h) / sky_h;
        const int sy1 = std::max(sy0 + 1, ((y + 1) * src_h) / sky_h);
        for (int x = 0; x < sky_w; ++x) {
            const int sx0 = (x * src_w) / sky_w;
            const int sx1 = std::max(sx0 + 1, ((x + 1) * src_w) / sky_w);
            Vec3 acc{};
            int cnt = 0;
            for (int yy = sy0; yy < sy1; ++yy)
                for (int xx = sx0; xx < sx1; ++xx) { acc = acc + src[size_t(yy) * src_w + xx]; ++cnt; }
            const Vec3 c = acc * (1.0f / float(std::max(1, cnt)));
            const size_t o = (size_t(y) * sky_w + x) * 4;
            sky_fp16[o + 0] = f32_to_f16(c.x);
            sky_fp16[o + 1] = f32_to_f16(c.y);
            sky_fp16[o + 2] = f32_to_f16(c.z);
            sky_fp16[o + 3] = f32_to_f16(1.0f);
        }
    }

    // 6. Multi-threaded GGX Importance-Sampled Prefiltered Specular Equirectangular Mip Chain (7 mips)
    std::vector<std::vector<uint16_t>> spec_mips_data(static_cast<size_t>(spec_mips));
    const unsigned n_threads = std::max(1u, std::thread::hardware_concurrency());
    for (int m = 0; m < spec_mips; ++m) {
        const int mw = std::max(1, spec_w >> m);
        const int mh = std::max(1, spec_h >> m);
        const float rough = float(m) / float(std::max(1, spec_mips - 1));
        const int n_samples = (m == 0) ? 1 : (m <= 2 ? 128 : 192);
        spec_mips_data[size_t(m)].resize(size_t(mw) * mh * 4);
        auto &dst = spec_mips_data[size_t(m)];

        auto worker = [&](int y_begin, int y_end) {
            for (int y = y_begin; y < y_end; ++y) {
                const float v = (float(y) + 0.5f) / float(mh);
                for (int x = 0; x < mw; ++x) {
                    const float u = (float(x) + 0.5f) / float(mw);
                    const Vec3 N = uv_to_dir(u, v);
                    Vec3 col{};
                    if (m == 0) {
                        col = sample_equirect(src, src_w, src_h, N);
                    } else {
                        Vec3 acc{};
                        float wsum = 0.0f;
                        for (int s = 0; s < n_samples; ++s) {
                            const float u1 = float(s) / float(n_samples);
                            const float u2 = radical_inverse_vdc(uint32_t(s));
                            const Vec3 H = importance_sample_ggx(u1, u2, N, rough);
                            const Vec3 L = normalize(H * (2.0f * dot(N, H)) - N);
                            const float ndl = std::max(dot(N, L), 0.0f);
                            if (ndl > 0.0f) {
                                acc = acc + sample_equirect(ibl_src, iw, ih, L) * ndl;
                                wsum += ndl;
                            }
                        }
                        col = (wsum > 1e-5f) ? (acc * (1.0f / wsum)) : sample_equirect(ibl_src, iw, ih, N);
                    }
                    const size_t o = (size_t(y) * mw + x) * 4;
                    dst[o + 0] = f32_to_f16(col.x);
                    dst[o + 1] = f32_to_f16(col.y);
                    dst[o + 2] = f32_to_f16(col.z);
                    dst[o + 3] = f32_to_f16(1.0f);
                }
            }
        };

        std::vector<std::thread> pool;
        const int chunk = std::max(1, (mh + int(n_threads) - 1) / int(n_threads));
        for (unsigned t = 0; t < n_threads; ++t) {
            const int yb = int(t) * chunk;
            const int ye = std::min(mh, yb + chunk);
            if (yb < ye) pool.emplace_back(worker, yb, ye);
        }
        for (auto &th : pool) th.join();
    }

    HiblHeader hdr{};
    hdr.sun_azimuth = sun_az;
    hdr.sun_elevation = sun_el;
    hdr.flags = (is_night ? 1u : 0u) | (proc_night ? 2u : 0u);
    hdr.horizon_tint[0] = hor_rgb.x;
    hdr.horizon_tint[1] = hor_rgb.y;
    hdr.horizon_tint[2] = hor_rgb.z;
    hdr.horizon_tint[3] = star_int;
    for (int k = 0; k < 9; ++k) {
        hdr.sh9[k][0] = float(sh[k][0]);
        hdr.sh9[k][1] = float(sh[k][1]);
        hdr.sh9[k][2] = float(sh[k][2]);
        hdr.sh9[k][3] = 0.0f;
    }
    hdr.sky_w = uint32_t(sky_w);
    hdr.sky_h = uint32_t(sky_h);
    hdr.spec_w = uint32_t(spec_w);
    hdr.spec_h = uint32_t(spec_h);
    hdr.spec_mips = uint32_t(spec_mips);

    std::ofstream out(out_path, std::ios::binary);
    if (!out) return 4;
    out.write(reinterpret_cast<const char *>(&hdr), sizeof hdr);
    out.write(reinterpret_cast<const char *>(sky_fp16.data()), std::streamsize(sky_fp16.size() * 2));
    for (const auto &mvec : spec_mips_data) {
        out.write(reinterpret_cast<const char *>(mvec.data()), std::streamsize(mvec.size() * 2));
    }
    out.close();

    std::printf("[hdri_prefilter] %s -> %s | sun=(az=%.1f deg, el=%.1f deg) sh0=(%.3f,%.3f,%.3f) sky=%dx%d spec=%dx%d(%dmips)\n",
                in_path.c_str(), out_path.c_str(),
                sun_az * 180.0f / kPi, sun_el * 180.0f / kPi,
                hdr.sh9[0][0], hdr.sh9[0][1], hdr.sh9[0][2],
                sky_w, sky_h, spec_w, spec_h, spec_mips);
    return 0;
}
