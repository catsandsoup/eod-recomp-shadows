// Native Plume Decoupled Global Illumination (Sky/Dirt IBL + Roof Sky-Visibility + Bent-Normal GTAO + SSGI)
// + Real-Time Shadow Engine (Day CSM PCSS + Night 4-Tower Motivated Stadium Pools + Dynamic Local Lights).
// Strictly Layers 1, 3, 4, 5, 6 — 100% Native Plume Classic textures, skies, flames, water, glass & HUD intact.

struct Constants {
    float4 ray_x, ray_y, ray_z;
    float4 near_box, far_box;
    float4 depth_fade;  // x=inv_near_span, y=inv_far_span, z=far_fade_start, w=far_fade_end
    float4 surface;     // x=inv_w, y=inv_h, z=mode (0:final, 1:mask, 2:GI_only_no_sun, 4:normals), w=shadow_str
    float4 transition;  // x=near_blend_start, y=near_blend_end, z=view_near_plane, w=map_size_or_mscale
};
[[vk::push_constant]] ConstantBuffer<Constants> sun;

struct NightTowerData {
    float4 axis_x; // xyz = tower light X axis in world space, w = center_x relative to camera
    float4 axis_y; // xyz = tower light Y axis in world space, w = center_y relative to camera
    float4 axis_z; // xyz = tower light Z axis in world space, w = min_z relative to camera
    float4 params; // x = box_width (2*radius), y = inv_span, z = weight, w = tile_index (0..3)
    float4 pos_r;  // xyz = tower world pos (+Y UP), w = effective throw radius (height-calibrated)
    float4 col_i;  // rgb = tower linear color, w = tower direct intensity
};

struct DynLightData {
    float4 pos_r;  // xyz = world pos (+Y UP), w = radius (6..14m)
    float4 col_i;  // rgb = linear color, w = intensity
};

struct GiShadowUBO {
    float4 world_ray_x;
    float4 world_ray_y;
    float4 world_ray_z;
    float4 cam_pos_day;   // xyz = camera world pos (+Y UP), w = daylight (1.0 day, 0.0 night)
    float4 sun_dir_int;   // xyz = toward-sun unit vector (+Y UP), w = direct sun intensity
    float4 sun_col_exp;   // rgb = linear sun color, w = exposure
    float4 sky_top_amb;   // rgb = linear sky zenith color, w = indirect scale
    float4 sky_hor_fog;   // rgb = linear sky horizon color, w = night tower count (0..4)
    float4 ground_meta;   // rgb = linear ground bounce color, w = tile_size (1024)
    float4 extra;         // x = mask_scale (1 or 2), y = dusk_t (0..1), z = overcast_t (0..1), w = dyn_light_count (0..8)
    float4 sky_vis_box;   // x = cx, y = cz, z = top_y, w = inv_span_y
    float4 sky_vis_meta;  // x = inv_2radius, y = active (0 or 1), z = sky_vis_res (512), w = ssgi_strength
    NightTowerData towers[4];
    DynLightData dyn_lights[8];
};

// Pass 2A Receiver bindings (set 0)
[[vk::binding(0, 0)]] Texture2D<float>  scene_depth;
[[vk::binding(1, 0)]] Texture2D<float>  near_depth;
[[vk::binding(2, 0)]] Texture2D<float>  far_depth;
[[vk::binding(3, 0)]] ConstantBuffer<GiShadowUBO> gi;
[[vk::binding(4, 0)]] Texture2D<float4> rx_albedo;
[[vk::binding(5, 0)]] Texture2D<float4> rx_gbuf_normal;

// Pass 2B Final GI + Roof Occlusion + Bilateral Bent-Normal AO & SSGI + Decoupled Direct Resolve bindings (set 0)
[[vk::binding(0, 0)]] Texture2D<float4> shadow_mask_tex;
[[vk::binding(1, 0)]] Texture2D<float4> ao_mask_tex;
[[vk::binding(2, 0)]] Texture2D<float>  comp_scene_depth;
[[vk::binding(3, 0)]] Texture2D<float4> albedo_copy;
[[vk::binding(4, 0)]] Texture2D<float4> gbuf_normal;
[[vk::binding(5, 0)]] Texture2D<float>  gbuf_depth;
[[vk::binding(6, 0)]] ConstantBuffer<GiShadowUBO> gi_comp;
[[vk::binding(7, 0)]] Texture2D<float>  sky_vis_depth;
[[vk::binding(8, 0)]] Texture2D<float4> gi_mask_tex;

// Alpha-tested caster & G-Buffer bindings (matches scene::texture_desc set 0)
[[vk::binding(0, 0)]] Texture2D<float4> caster_tex;
[[vk::binding(1, 0)]] SamplerState      caster_smp;

static const float PI = 3.14159265359;

// ============================================================================
// PASS 1 & 1A: CSM / NIGHT-ATLAS / TOP-DOWN SKY-VISIBILITY CASTERS
// ============================================================================
struct CasterAteOut {
    float4 pos : SV_Position;
    [[vk::location(0)]] float2 uv : TEXCOORD0;
};

float4 vs_sun_caster([[vk::location(0)]] float3 position : POSITION) : SV_Position {
    const float4 p = float4(position, 1.0);
    return float4(dot(sun.ray_x, p), dot(sun.ray_y, p), dot(sun.ray_z, p), 1.0);
}

CasterAteOut vs_sun_caster_ate([[vk::location(0)]] float3 position : POSITION,
                               [[vk::location(1)]] float2 uv : TEXCOORD0) {
    CasterAteOut o;
    const float4 p = float4(position, 1.0);
    o.pos = float4(dot(sun.ray_x, p), dot(sun.ray_y, p), dot(sun.ray_z, p), 1.0);
    o.uv = uv;
    return o;
}

void ps_sun_caster_ate(CasterAteOut i) {
    const float a = caster_tex.Sample(caster_smp, i.uv).a;
    if (a < 0.28) discard;
}

// ============================================================================
// PASS 1B: FULL-COVERAGE WORLD-SPACE NORMAL G-BUFFER
// Reuses the 128-byte push constant block:
//   ray_x, ray_y, ray_z, near_box -> model -> Vulkan clip rows cx, cy, cz, cw
//   far_box, depth_fade, surface  -> model -> world rows m0, m1, m2
//   transition.x = surface_kind (0:static_track, 1:dynamic_matte, 2:dynamic_car_body)
//   transition.y = is_prelit (1.0 when reading baked v.c luminance, else 0.0)
// ============================================================================
struct GbufIn {
    [[vk::location(0)]] float3 pos : POSITION;
    [[vk::location(1)]] float2 uv  : TEXCOORD0;
    [[vk::location(2)]] int4   n   : NORMAL;
    [[vk::location(3)]] float4 c   : COLOR;
};

struct GbufOut {
    float4 pos   : SV_Position;
    [[vk::location(0)]] float2 uv    : TEXCOORD0;
    [[vk::location(1)]] float3 wpos  : TEXCOORD1;
    [[vk::location(2)]] float4 wnorm : TEXCOORD2; // xyz = world normal, w = 1 if valid
    [[vk::location(3)]] float  vlum  : TEXCOORD3; // PS2 baked vertex luminance (0.25..1.35)
};

GbufOut gbuf_vs_common(GbufIn i) {
    GbufOut o;
    const float4 p = float4(i.pos, 1.0);
    o.pos  = float4(dot(sun.ray_x, p), dot(sun.ray_y, p), dot(sun.ray_z, p), dot(sun.near_box, p));
    o.wpos = float3(dot(sun.far_box, p), dot(sun.depth_fade, p), dot(sun.surface, p));
    o.uv   = i.uv;

    const float3 nl = float3(i.n.xyz) / 127.0;
    if (dot(nl, nl) > 0.05) {
        const float3 nw = float3(dot(sun.far_box.xyz, nl),
                                 dot(sun.depth_fade.xyz, nl),
                                 dot(sun.surface.xyz, nl));
        const float len = length(nw);
        o.wnorm = float4(len > 1e-4 ? (nw / len) : float3(0.0, 1.0, 0.0), 1.0);
    } else {
        o.wnorm = float4(0.0, 1.0, 0.0, 0.0);
    }
    const float3 vc = i.c.rgb * (255.0 / 128.0);
    o.vlum = clamp(dot(vc, float3(0.2126, 0.7152, 0.0722)), 0.25, 1.35);
    return o;
}

GbufOut vs_gbuf(GbufIn i)     { return gbuf_vs_common(i); }
GbufOut vs_gbuf_ate(GbufIn i) { return gbuf_vs_common(i); }

float4 gbuf_ps_common(GbufOut i) {
    const float3 fraw = cross(ddx(i.wpos), ddy(i.wpos));
    const float flen = length(fraw);
    float3 N_face = (flen > 1e-8) ? (fraw / flen) : float3(0.0, 1.0, 0.0);

    float3 N_out = N_face;
    const float kind = sun.transition.x;
    const bool is_static_track = (kind < 0.5);
    const bool is_prelit = (sun.transition.y > 0.5);
    if (i.wnorm.w > 0.5) {
        const float3 N_v = normalize(i.wnorm.xyz);
        if (dot(N_face, N_v) < 0.0) N_face = -N_face;
        if (is_static_track || is_prelit) {
            // Smooth banked dirt turns (<45 deg) while keeping crisp box edges on hay bales, walls & barns!
            const float smooth_w = smoothstep(0.42, 0.68, dot(N_v, N_face));
            N_out = normalize(lerp(N_face, N_v, smooth_w));
        } else {
            // Deformed/wrecked car metal: keep smooth outward vertex normal while rejecting inverted flips!
            const float align = dot(N_v, N_face);
            N_out = (align > 0.15) ? N_v : normalize(lerp(N_face, N_v, 0.35));
        }
    }
    // Encode surface tag in w:
    //   0.0         = unlit / sky / water / glass / emissive / HUD (100% untouched)
    //   +0.25..+1.35 = static track or prelit prop (baked vertex luminance for anti-double-darkening)
    //   -1.0        = dynamic matte vehicle/prop (tires, interiors, bumpers)
    //   -2.0        = dynamic car body / painted metal (sky-driven specular IBL)
    float w_tag = 1.0;
    if (is_static_track || (kind < 1.5 && is_prelit)) {
        w_tag = is_prelit ? clamp(i.vlum, 0.25, 1.35) : 1.0;
    } else {
        w_tag = (kind > 1.5) ? -2.0 : -1.0;
    }
    return float4(N_out, w_tag);
}

float4 ps_gbuf(GbufOut i) : SV_Target0 {
    return gbuf_ps_common(i);
}

float4 ps_gbuf_ate(GbufOut i) : SV_Target0 {
    const float a = caster_tex.Sample(caster_smp, i.uv).a;
    if (a < 0.28) discard;
    return gbuf_ps_common(i);
}

// ============================================================================
// SHARED SHADOW, CONTACT, BENT-NORMAL GTAO, SSGI & COLOR HELPERS
// ============================================================================
float4 vs_sun_receiver(uint vertex : SV_VertexID) : SV_Position {
    return float4(vertex == 1 ? 3.0 : -1.0, vertex == 2 ? 3.0 : -1.0, 0.0, 1.0);
}

static const float2 kPoisson12[12] = {
    float2(-0.326212, -0.405810), float2(-0.840144, -0.073580),
    float2(-0.695914,  0.457137), float2(-0.203345,  0.620716),
    float2( 0.962340, -0.194983), float2( 0.473434, -0.480026),
    float2( 0.519456,  0.767022), float2( 0.185461, -0.893124),
    float2( 0.507431,  0.064425), float2( 0.896420,  0.412458),
    float2(-0.321940, -0.932615), float2(-0.791559, -0.597710),
};

float ign_noise(float2 pix) {
    return frac(52.9829189 * frac(dot(pix, float2(0.06711056, 0.00583715))));
}

float2 rot2(float2 v, float2 cs) {
    return float2(v.x * cs.x - v.y * cs.y, v.x * cs.y + v.y * cs.x);
}

float3 srgb_to_linear(float3 c) {
    const float3 lo = c * (1.0 / 12.92);
    const float3 hi = pow(max((c + 0.055) / 1.055, 0.0), 2.4);
    return float3(c.r <= 0.04045 ? lo.r : hi.r,
                  c.g <= 0.04045 ? lo.g : hi.g,
                  c.b <= 0.04045 ? lo.b : hi.b);
}

float3 linear_to_srgb(float3 c) {
    c = saturate(c);
    const float3 lo = c * 12.92;
    const float3 hi = 1.055 * pow(c, 1.0 / 2.4) - 0.055;
    return float3(c.r <= 0.0031308 ? lo.r : hi.r,
                  c.g <= 0.0031308 ? lo.g : hi.g,
                  c.b <= 0.0031308 ? lo.b : hi.b);
}

// Smooth shoulder roll-off preserving daylight headroom, rich chroma & smooth specular roll-off
// without hard plastic clipping or crushed shadows (single Linear -> sRGB encode, GAP 11).
float3 soft_hdr_to_srgb(float3 lin) {
    float3 c = max(lin, 0.0);
    const float start_comp = 0.72;
    const float peak = max(c.r, max(c.g, c.b));
    if (peak > start_comp) {
        const float d = 1.0 - start_comp;
        const float new_peak = 1.0 - d * d / (peak + d - start_comp);
        c *= new_peak / max(peak, 1e-6);
    }
    return linear_to_srgb(c);
}

// Jimenez 2016 Multi-Bounce Colored Ambient Occlusion (prevents dark grey mud in crevices!)
float3 multi_bounce_ao(float vis, float3 albedo) {
    const float3 a =  2.0404 * albedo - 0.3324;
    const float3 b = -4.7951 * albedo + 0.6417;
    const float3 c =  2.7552 * albedo + 0.6903;
    return max(vis, ((vis * a + b) * vis + c) * vis);
}

float pcf_tap_bilinear_clamped(Texture2D<float> map, float2 texel_pos, float reference, int2 tmin, int2 tmax) {
    const float2 f = frac(texel_pos);
    const int2 i0 = clamp(int2(floor(texel_pos)), tmin, tmax);
    const int2 i1 = min(i0 + 1, tmax);
    const float s00 = (reference > map.Load(int3(i0.x, i0.y, 0))) ? 1.0 : 0.0;
    const float s10 = (reference > map.Load(int3(i1.x, i0.y, 0))) ? 1.0 : 0.0;
    const float s01 = (reference > map.Load(int3(i0.x, i1.y, 0))) ? 1.0 : 0.0;
    const float s11 = (reference > map.Load(int3(i1.x, i1.y, 0))) ? 1.0 : 0.0;
    return lerp(lerp(s00, s10, f.x), lerp(s01, s11, f.x), f.y);
}

bool reconstruct_world_rel(int2 px, out float3 out_rel_w, out float out_z) {
    const float d = scene_depth.Load(int3(px, 0));
    if (d <= 1.0e-5) {
        out_rel_w = float3(0.0, 0.0, 0.0);
        out_z = 1e6;
        return false;
    }
    const float z = sun.ray_x.w / max(d - sun.ray_y.w, 1e-7);
    const float3 ray = float3((float2(px) + 0.5) * sun.surface.xy * 2.0 - 1.0, 1.0);
    out_rel_w = z * float3(dot(gi.world_ray_x.xyz, ray),
                           dot(gi.world_ray_y.xyz, ray),
                           dot(gi.world_ray_z.xyz, ray));
    out_z = z;
    return true;
}

float occlusion_pcss_near(float3 p, float3 N_surf, float4 box, float inv_span, float2 rot_cs) {
    const float map_size = sun.transition.w;
    const float world_texel = box.w / map_size;
    const float ndl = saturate(-N_surf.z);
    const float slope = saturate(1.0 - ndl);
    // Tight normal bias preserves base-grounded cast shadows on short props (cones, tires, hay bales)
    const float3 p_biased = p + N_surf * (world_texel * (0.30 + 1.05 * slope) + 0.010);

    const float2 uv = (p_biased.xy - box.xy) / box.w + 0.5;
    const float d = (p_biased.z - box.z) * inv_span;
    const float pad = 8.0 / map_size;
    if (any(uv < pad) || any(uv > 1.0 - pad) || d <= 0.0 || d >= 1.0)
        return 0.0;

    const float ref_z = d - (world_texel * 0.22 + 0.007) * inv_span;
    const int map_max = int(map_size) - 1;
    const int2 tmin = int2(0, 0);
    const int2 tmax = int2(map_max, map_max);
    const float2 center = uv * map_size - 0.5;

    float blocker_sum = 0.0;
    float blocker_cnt = 0.0;
    const float search_texels = 8.5;
    [unroll]
    for (int i = 0; i < 8; ++i) {
        const float2 off = rot2(kPoisson12[i], rot_cs) * search_texels;
        const int2 tap_i = clamp(int2(round(center + off)), tmin, tmax);
        const float z_occ = near_depth.Load(int3(tap_i, 0));
        if (z_occ < ref_z) {
            blocker_sum += z_occ;
            blocker_cnt += 1.0;
        }
    }
    if (blocker_cnt < 0.5) return 0.0;

    const float avg_blocker = blocker_sum / blocker_cnt;
    const float penumbra_texels = clamp((ref_z - avg_blocker) * 62.0, 0.75, 8.0);

    float occ = 0.0;
    [unroll]
    for (int j = 0; j < 12; ++j) {
        const float2 off = rot2(kPoisson12[j], rot_cs) * penumbra_texels;
        occ += pcf_tap_bilinear_clamped(near_depth, center + off, ref_z, tmin, tmax);
    }
    occ /= 12.0;

    const float coverage = min(min(uv.x, uv.y), min(1.0 - uv.x, 1.0 - uv.y));
    return occ * smoothstep(pad, pad + 0.035, coverage);
}

float occlusion_pcf_far(float3 p, float3 N_surf, float4 box, float inv_span, float2 rot_cs) {
    const float map_size = sun.transition.w;
    const float world_texel = box.w / map_size;
    const float ndl = saturate(-N_surf.z);
    const float slope = saturate(1.0 - ndl);
    const float3 p_biased = p + N_surf * (world_texel * (0.78 + 1.75 * slope) + 0.032);

    const float2 uv = (p_biased.xy - box.xy) / box.w + 0.5;
    const float d = (p_biased.z - box.z) * inv_span;
    const float pad = 4.0 / map_size;
    if (any(uv < pad) || any(uv > 1.0 - pad) || d <= 0.0 || d >= 1.0)
        return 0.0;

    const float ref_z = d - (world_texel * 0.48 + 0.028) * inv_span;
    const int map_max = int(map_size) - 1;
    const int2 tmin = int2(0, 0);
    const int2 tmax = int2(map_max, map_max);
    const float2 center = uv * map_size - 0.5;
    const float rad_texels = 2.0;

    float occ = 0.0;
    [unroll]
    for (int i = 0; i < 9; ++i) {
        const float2 off = rot2(kPoisson12[i], rot_cs) * rad_texels;
        occ += pcf_tap_bilinear_clamped(far_depth, center + off, ref_z, tmin, tmax);
    }
    occ /= 9.0;

    const float coverage = min(min(uv.x, uv.y), min(1.0 - uv.x, 1.0 - uv.y));
    return occ * smoothstep(pad, pad + 0.035, coverage);
}

float occlusion_night_tower(float3 rel_world, float3 N_world, NightTowerData tw, float tile_size, float2 rot_cs) {
    const float box_w = tw.params.x;
    const float inv_span = tw.params.y;
    const float world_texel = box_w / tile_size;

    const float ndl = saturate(-dot(N_world, tw.axis_z.xyz));
    const float slope = saturate(1.0 - ndl);
    const float3 pw = rel_world + N_world * (world_texel * (0.60 + 1.65 * slope) + 0.024);

    const float lx = dot(pw, tw.axis_x.xyz);
    const float ly = dot(pw, tw.axis_y.xyz);
    const float lz = dot(pw, tw.axis_z.xyz);

    const float2 uv = (float2(lx, ly) - float2(tw.axis_x.w, tw.axis_y.w)) / box_w + 0.5;
    const float d = (lz - tw.axis_z.w) * inv_span;
    const float pad = 6.0 / tile_size;
    if (any(uv < pad) || any(uv > 1.0 - pad) || d <= 0.0 || d >= 1.0)
        return 0.0;

    const float ref_z = d - (world_texel * 0.40 + 0.018) * inv_span;
    const int tidx = int(round(tw.params.w));
    const int tx = (tidx & 1) * int(tile_size);
    const int ty = ((tidx >> 1) & 1) * int(tile_size);
    const int2 tmin = int2(tx + 1, ty + 1);
    const int2 tmax = int2(tx + int(tile_size) - 2, ty + int(tile_size) - 2);
    const float2 center = float2(tx, ty) + uv * tile_size - 0.5;
    const float rad_texels = 2.2;

    float occ = 0.0;
    [unroll]
    for (int i = 0; i < 9; ++i) {
        const float2 off = rot2(kPoisson12[i], rot_cs) * rad_texels;
        occ += pcf_tap_bilinear_clamped(near_depth, center + off, ref_z, tmin, tmax);
    }
    occ /= 9.0;

    const float coverage = min(min(uv.x, uv.y), min(1.0 - uv.x, 1.0 - uv.y));
    return occ * smoothstep(pad, pad + 0.06, coverage);
}

// GAP 2: Smooth 4-tap Bilinear PCF Top-Down Orthographic Sky-Visibility Roof Occlusion
float sample_roof_sky_visibility(float3 world_pos) {
    if (gi_comp.sky_vis_meta.y < 0.5) return 1.0;
    const float2 uv = (world_pos.xz - gi_comp.sky_vis_box.xy) * gi_comp.sky_vis_meta.x + 0.5;
    if (any(uv < 0.01) || any(uv > 0.99)) return 1.0;
    const float res = gi_comp.sky_vis_meta.z;
    const int max_t = int(res) - 1;
    const float2 base_t = uv * res - 0.5;
    const float inv_span = max(gi_comp.sky_vis_box.w, 1e-6);
    const float top_y = gi_comp.sky_vis_box.z;

    static const float2 kTap4[4] = {
        float2(-1.15, -1.15), float2(1.15, -1.15),
        float2(-1.15,  1.15), float2(1.15,  1.15)
    };
    float occ_sum = 0.0;
    [unroll]
    for (int i = 0; i < 4; ++i) {
        const float2 tp = base_t + kTap4[i];
        const float2 f = frac(tp);
        const int2 i0 = clamp(int2(floor(tp)), int2(0, 0), int2(max_t, max_t));
        const int2 i1 = min(i0 + 1, int2(max_t, max_t));
        const float d00 = sky_vis_depth.Load(int3(i0.x, i0.y, 0));
        const float d10 = sky_vis_depth.Load(int3(i1.x, i0.y, 0));
        const float d01 = sky_vis_depth.Load(int3(i0.x, i1.y, 0));
        const float d11 = sky_vis_depth.Load(int3(i1.x, i1.y, 0));
        float o00 = 0.0, o10 = 0.0, o01 = 0.0, o11 = 0.0;
        if (d00 < 0.9999) { const float dh = (top_y - d00 / inv_span) - world_pos.y; if (dh > 0.65 && dh < 30.0) o00 = smoothstep(0.65, 1.85, dh) * (1.0 - smoothstep(24.0, 30.0, dh)); }
        if (d10 < 0.9999) { const float dh = (top_y - d10 / inv_span) - world_pos.y; if (dh > 0.65 && dh < 30.0) o10 = smoothstep(0.65, 1.85, dh) * (1.0 - smoothstep(24.0, 30.0, dh)); }
        if (d01 < 0.9999) { const float dh = (top_y - d01 / inv_span) - world_pos.y; if (dh > 0.65 && dh < 30.0) o01 = smoothstep(0.65, 1.85, dh) * (1.0 - smoothstep(24.0, 30.0, dh)); }
        if (d11 < 0.9999) { const float dh = (top_y - d11 / inv_span) - world_pos.y; if (dh > 0.65 && dh < 30.0) o11 = smoothstep(0.65, 1.85, dh) * (1.0 - smoothstep(24.0, 30.0, dh)); }
        occ_sum += lerp(lerp(o00, o10, f.x), lerp(o01, o11, f.x), f.y);
    }
    const float edge_fade = smoothstep(0.01, 0.06, min(min(uv.x, uv.y), min(1.0 - uv.x, 1.0 - uv.y)));
    return 1.0 - (occ_sum * 0.25) * 0.84 * edge_fade;
}

float compute_contact_shadow(float2 ndc_xy, float z_center, float3 N_surf, float jitter, int2 max_px) {
    if (z_center > 40.0) return 0.0;
    if (-N_surf.z <= 0.05) return 0.0;

    const float3 r0 = sun.ray_x.xyz;
    const float3 r1 = sun.ray_y.xyz;
    const float3 r2 = sun.ray_z.xyz;
    const float3 c2 = cross(r0, r1);
    const float det = dot(r2, c2);
    if (abs(det) < 1e-8) return 0.0;
    const float3 sun_ray_step = (-1.0 / det) * c2;

    const float3 base_r = float3(ndc_xy * z_center, z_center);
    const float start_m = 0.032;
    const float max_m = 0.42;
    const float step_m = (max_m - start_m) / 6.0;
    float occ = 0.0;

    [unroll]
    for (int i = 0; i < 6; ++i) {
        const float t = start_m + (float(i) + jitter) * step_m;
        const float3 rq = base_r + sun_ray_step * t;
        if (rq.z <= sun.transition.z) continue;
        const float2 uv = (rq.xy / rq.z) * 0.5 + 0.5;
        if (uv.x < 0.005 || uv.x > 0.995 || uv.y < 0.005 || uv.y > 0.995) continue;

        const int2 spx = clamp(int2(uv / sun.surface.xy), int2(0, 0), max_px);
        const float d_s = scene_depth.Load(int3(spx, 0));
        if (d_s <= 1.0e-5) continue;
        const float z_scene = sun.ray_x.w / max(d_s - sun.ray_y.w, 1e-7);
        const float dz = rq.z - z_scene;
        const float min_dz = max(0.014, z_center * 0.0022);
        const float max_dz = 0.26;
        if (dz > min_dz && dz < max_dz) {
            occ = max(occ, 1.0 - float(i) / 7.5);
        }
    }
    const float fade = 1.0 - smoothstep(26.0, 40.0, z_center);
    return occ * fade;
}

// GAP 10: Horizon-Based GTAO + World-Space Bent Normal (Strict Anti-Haloing Thickness + Sky Rejection!)
void compute_horizon_gtao_bent(int2 px, float3 rel_w, float3 N_world, float z_center,
                               float2 rot_cs, float jitter, int2 max_px,
                               out float out_occ, out float3 out_bent) {
    out_occ = 0.0;
    out_bent = N_world;
    if (z_center > 52.0) return;

    // Tight world-space AO radius (0.78m) keeps darkening anchored in real contact crevices
    // (tire-to-dirt, under-chassis, hay-bale base) without haloing fence posts or distant silhouettes!
    const float world_rad = 0.78;
    const float max_thick = 0.65;
    const float px_rad = clamp((world_rad * 0.80 / max(z_center, 0.5)) / max(sun.surface.y, 1e-5), 3.0, 22.0);
    const float inv_rad = 1.0 / world_rad;
    float occ_sum = 0.0;
    float3 bent_acc = N_world * 0.60;

    static const float2 kDirs4[4] = {
        float2(1.0, 0.0), float2(0.0, 1.0), float2(0.70710678, 0.70710678), float2(-0.70710678, 0.70710678)
    };
    static const float kStepFrac[4] = { 0.22, 0.45, 0.72, 1.00 };
    [unroll]
    for (int d = 0; d < 4; ++d) {
        const float2 dir = rot2(kDirs4[d], rot_cs);
        float max_h_pos = 0.0;
        float max_h_neg = 0.0;
        float3 dir_pos_w = float3(0.0, 0.0, 0.0);
        float3 dir_neg_w = float3(0.0, 0.0, 0.0);
        [unroll]
        for (int s = 0; s < 4; ++s) {
            const float step_r = max(1.5, px_rad * (kStepFrac[s] * (0.82 + jitter * 0.36)));
            const int2 off = int2(round(dir * step_r));
            {
                const int2 sp = clamp(px + off, int2(0, 0), max_px);
                // Explicit sky/non-gbuf early-out so halos never bleed from sky or backdrops!
                if (abs(rx_gbuf_normal.Load(int3(sp, 0)).w) >= 0.1) {
                    float3 ps; float zs;
                    if (reconstruct_world_rel(sp, ps, zs)) {
                        const float dz_jump = abs(zs - z_center);
                        const float3 v = ps - rel_w;
                        const float len = length(v);
                        if (len > 0.015 && len < world_rad && dz_jump < max_thick) {
                            const float3 vn = v / len;
                            const float h = dot(N_world, vn) - 0.14;
                            const float atten = saturate(1.0 - len * inv_rad);
                            const float thick_w = 1.0 - smoothstep(max_thick * 0.45, max_thick, dz_jump);
                            const float occ_s = saturate(h) * atten * atten * thick_w;
                            if (occ_s > max_h_pos) {
                                max_h_pos = occ_s;
                                dir_pos_w = vn;
                            }
                        }
                    }
                }
            }
            {
                const int2 sp = clamp(px - off, int2(0, 0), max_px);
                if (abs(rx_gbuf_normal.Load(int3(sp, 0)).w) >= 0.1) {
                    float3 ps; float zs;
                    if (reconstruct_world_rel(sp, ps, zs)) {
                        const float dz_jump = abs(zs - z_center);
                        const float3 v = ps - rel_w;
                        const float len = length(v);
                        if (len > 0.015 && len < world_rad && dz_jump < max_thick) {
                            const float3 vn = v / len;
                            const float h = dot(N_world, vn) - 0.14;
                            const float atten = saturate(1.0 - len * inv_rad);
                            const float thick_w = 1.0 - smoothstep(max_thick * 0.45, max_thick, dz_jump);
                            const float occ_s = saturate(h) * atten * atten * thick_w;
                            if (occ_s > max_h_neg) {
                                max_h_neg = occ_s;
                                dir_neg_w = vn;
                            }
                        }
                    }
                }
            }
        }
        occ_sum += 0.5 * (max_h_pos + max_h_neg);
        // Tilt bent normal away from the occluded horizon toward the open side!
        const float3 push_away = -(dir_pos_w * max_h_pos + dir_neg_w * max_h_neg);
        const float3 tang = push_away - N_world * dot(push_away, N_world);
        bent_acc += tang * 0.36;
    }
    const float dist_fade = 1.0 - smoothstep(34.0, 52.0, z_center);
    out_occ = saturate((occ_sum / 4.0) * 1.55) * dist_fade;
    const float blen = length(bent_acc);
    out_bent = (blen > 1e-4) ? normalize(lerp(N_world, bent_acc / blen, dist_fade)) : N_world;
}

// GAP 3 + 3C: Single-Bounce Screen-Space Colored GI (SSGI) with Screen-Edge & Disocclusion Fade
float3 compute_ssgi_bounce(int2 px, float2 screen_uv, float3 rel_w, float3 N_world, float z_center,
                           float2 rot_cs, float jitter, int2 max_px) {
    if (gi.sky_vis_meta.w <= 0.001 || z_center > 45.0) return float3(0.0, 0.0, 0.0);

    // GAP 3C: Smooth screen-edge fade over outer 8% of viewport so turning corners never shifts color/brightness!
    const float edge_dist = min(min(screen_uv.x, 1.0 - screen_uv.x), min(screen_uv.y, 1.0 - screen_uv.y));
    const float edge_fade = smoothstep(0.01, 0.09, edge_dist);
    if (edge_fade <= 0.001) return float3(0.0, 0.0, 0.0);

    const float daylight = gi.cam_pos_day.w;
    const float3 L_sun = normalize(gi.sun_dir_int.xyz);
    static const float2 kDirs6[6] = {
        float2( 1.0,  0.0), float2(-1.0,  0.0),
        float2( 0.5,  0.8660254), float2(-0.5, -0.8660254),
        float2(-0.5,  0.8660254), float2( 0.5, -0.8660254)
    };
    static const float kRadiiM[2] = { 1.65, 4.10 };

    float3 bounce_sum = float3(0.0, 0.0, 0.0);
    float w_sum = 0.0;

    [unroll]
    for (int d = 0; d < 6; ++d) {
        const float2 dir2 = rot2(kDirs6[d], rot_cs);
        [unroll]
        for (int r = 0; r < 2; ++r) {
            const float world_r = kRadiiM[r] * (0.78 + 0.44 * jitter);
            const float px_r = clamp((world_r * 0.85 / max(z_center, 0.8)) / max(sun.surface.y, 1e-5), 6.0, 96.0);
            const int2 sp = clamp(px + int2(round(dir2 * px_r)), int2(0, 0), max_px);
            const float2 suv = (float2(sp) + 0.5) * sun.surface.xy;
            const float s_edge = smoothstep(0.005, 0.06, min(min(suv.x, 1.0 - suv.x), min(suv.y, 1.0 - suv.y)));
            if (s_edge <= 0.01) continue;

            const float4 gbn_s = rx_gbuf_normal.Load(int3(sp, 0));
            if (abs(gbn_s.w) < 0.1) continue; // Ignore sky/water/glass/HUD/flames

            float3 ps; float zs;
            if (!reconstruct_world_rel(sp, ps, zs)) continue;
            const float3 v = ps - rel_w;
            const float dist = length(v);
            if (dist < 0.30 || dist > 7.2) continue;

            const float3 vdir = v / dist;
            const float f_recv = saturate(dot(N_world, vdir));
            if (f_recv <= 0.04) continue;

            float3 N_s = normalize(gbn_s.xyz);
            const float3 V_s = normalize(-ps);
            if (dot(N_s, V_s) < 0.0) N_s = -N_s;
            const float f_emit = saturate(dot(N_s, -vdir) * 0.72 + 0.28);

            const float atten = (1.0 / (1.0 + dist * dist * 0.22)) * smoothstep(7.2, 4.2, dist);
            const float3 alb_s = srgb_to_linear(rx_albedo.Load(int3(sp, 0)).rgb);
            // Weight emitter by direct illumination so sunlit bright red walls / yellow buses bounce vividly
            // while dark shadowed walls don't glow!
            const float emit_lit = (daylight > 0.5)
                ? (0.28 + 0.72 * saturate(dot(N_s, L_sun)))
                : 0.24;
            const float w = f_recv * f_emit * atten * s_edge;
            bounce_sum += alb_s * emit_lit * w;
            w_sum += w;
        }
    }
    const float dist_fade = 1.0 - smoothstep(28.0, 45.0, z_center);
    // Normalize gently by sample count (not w_sum) so open dirt doesn't amplify one tiny bounce sample!
    const float3 raw_bounce = (bounce_sum / 3.2) * edge_fade * dist_fade * gi.sky_vis_meta.w;
    return min(raw_bounce, float3(0.32, 0.32, 0.32));
}

// ============================================================================
// PASS 2A: 3-MRT SHADOW + BENT-NORMAL GTAO + SSGI MASK GENERATION
//   Target 0 (shadow_mask, R8G8B8A8_UNORM):
//     Day:   R = csm_occ (near+far), G = far_occ (debug), B = 0, A = 1.0
//     Night: R = occ_tower0, G = occ_tower1, B = occ_tower2, A = occ_tower3
//   Target 1 (ao_mask, R16G16B16A16_FLOAT):
//     RGB = bent_normal_world (0,0,0 when invalid), A = raw_gtao_occ
//   Target 2 (gi_mask, R8G8B8A8_UNORM):
//     RGB = raw_ssgi_bounce (encoded * 2.0 for 8-bit precision), A = contact_occ
// ============================================================================
struct MaskOut {
    [[vk::location(0)]] float4 shadow_out : SV_Target0;
    [[vk::location(1)]] float4 ao_out     : SV_Target1;
    [[vk::location(2)]] float4 gi_out     : SV_Target2;
};

MaskOut ps_sun_receiver(float4 position : SV_Position) {
    MaskOut mo;
    mo.shadow_out = float4(0.0, 0.0, 0.0, 0.0);
    mo.ao_out     = float4(0.0, 0.0, 0.0, 0.0);
    mo.gi_out     = float4(0.0, 0.0, 0.0, 0.0);

    const float mscale = max(gi.extra.x, 1.0);
    const int2 max_px = int2(round(1.0 / max(sun.surface.x, 1e-6)) - 1.0,
                             round(1.0 / max(sun.surface.y, 1e-6)) - 1.0);
    const float2 scene_pos = position.xy * mscale;
    const int2 px = clamp(int2(scene_pos), int2(0, 0), max_px);
    const float depth = scene_depth.Load(int3(px, 0));
    if (depth <= 1.0e-5) return mo;

    const float z = sun.ray_x.w / max(depth - sun.ray_y.w, 1e-7);
    if (z < sun.transition.z * 0.99 || z >= sun.depth_fade.w) return mo;

    const float2 screen_uv = scene_pos * sun.surface.xy;
    const float2 ndc_xy = screen_uv * 2.0 - 1.0;
    const float3 ray = float3(ndc_xy, 1.0);
    const float3 p = z * float3(dot(sun.ray_x.xyz, ray), dot(sun.ray_y.xyz, ray), dot(sun.ray_z.xyz, ray));
    const float3 rel_world = z * float3(dot(gi.world_ray_x.xyz, ray),
                                        dot(gi.world_ray_y.xyz, ray),
                                        dot(gi.world_ray_z.xyz, ray));

    float3 N_raw = cross(ddx(p), ddy(p));
    float nlen = length(N_raw);
    float3 N_surf = (nlen > 1e-7) ? (N_raw / nlen) : float3(0.0, 0.0, -1.0);
    if (dot(N_surf, -p) < 0.0) N_surf = -N_surf;

    // Prefer true smooth G-Buffer world normal (zero ddx/ddy facet noise on cars & hills!)
    const float4 gb_n = rx_gbuf_normal.Load(int3(px, 0));
    float3 N_world;
    if (abs(gb_n.w) >= 0.1) {
        N_world = normalize(gb_n.xyz);
        if (dot(N_world, -rel_world) < 0.0) N_world = -N_world;
    } else {
        float3 Nw_raw = cross(ddx(rel_world), ddy(rel_world));
        float nwlen = length(Nw_raw);
        N_world = (nwlen > 1e-7) ? (Nw_raw / nwlen) : float3(0.0, 1.0, 0.0);
        if (dot(N_world, -rel_world) < 0.0) N_world = -N_world;
    }

    const float noise = ign_noise(position.xy);
    const float ang = noise * 6.2831853;
    const float2 rot_cs = float2(cos(ang), sin(ang));

    const int n_towers = int(round(gi.sky_hor_fog.w));
    if (n_towers >= 2) {
        const float tile_size = gi.ground_meta.w;
        const float nfade = 1.0 - smoothstep(52.0, 78.0, z);
        float4 tocc = float4(0.0, 0.0, 0.0, 0.0);
        if (n_towers > 0) tocc.r = occlusion_night_tower(rel_world, N_world, gi.towers[0], tile_size, rot_cs) * nfade;
        if (n_towers > 1) tocc.g = occlusion_night_tower(rel_world, N_world, gi.towers[1], tile_size, rot_cs) * nfade;
        if (n_towers > 2) tocc.b = occlusion_night_tower(rel_world, N_world, gi.towers[2], tile_size, rot_cs) * nfade;
        if (n_towers > 3) tocc.a = occlusion_night_tower(rel_world, N_world, gi.towers[3], tile_size, rot_cs) * nfade;
        mo.shadow_out = tocc;
    } else {
        const float blend = smoothstep(sun.transition.x, sun.transition.y, z);
        const float fade = 1.0 - smoothstep(sun.depth_fade.z, sun.depth_fade.w, z);
        float n_occ = 0.0, f_occ = 0.0;
        if (blend < 1.0)
            n_occ = (1.0 - blend) * occlusion_pcss_near(p, N_surf, sun.near_box, sun.depth_fade.x, rot_cs);
        if (blend > 0.0)
            f_occ = blend * fade * occlusion_pcf_far(p, N_surf, sun.far_box, sun.depth_fade.y, rot_cs);
        mo.shadow_out = float4(saturate(n_occ + f_occ), f_occ, 0.0, 1.0);
    }

    const float contact_occ = compute_contact_shadow(ndc_xy, z, N_surf, noise, max_px);
    float gtao_occ = 0.0;
    float3 bent_n = N_world;
    compute_horizon_gtao_bent(px, rel_world, N_world, z, rot_cs, noise, max_px, gtao_occ, bent_n);
    const float3 ssgi_rgb = compute_ssgi_bounce(px, screen_uv, rel_world, N_world, z, rot_cs, noise, max_px);

    mo.ao_out = float4(bent_n, gtao_occ);
    mo.gi_out = float4(saturate(ssgi_rgb * 2.0), contact_occ);
    return mo;
}

// ============================================================================
// PASS 2B: DECOUPLED GI (SKY/DIRT IBL + ROOF OCCLUSION + BENT-NORMAL MULTI-BOUNCE AO
//          + BILATERAL SSGI) + DIRECT LIGHTS (SUN / MOTIVATED 4-TOWER POOLS / EXHAUST & BUS LIGHTS)
// ============================================================================
float4 ps_sun_composite(float4 position : SV_Position) : SV_Target0 {
    const int2 px = int2(position.xy);
    const int2 max_scene = int2(round(1.0 / max(sun.surface.x, 1e-6)) - 1.0,
                                round(1.0 / max(sun.surface.y, 1e-6)) - 1.0);
    const int2 spx = clamp(px, int2(0, 0), max_scene);
    const float3 albedo_srgb = albedo_copy.Load(int3(spx, 0)).rgb;

    const float depth_c = comp_scene_depth.Load(int3(spx, 0));
    // Sky / Backdrop / Unlit far plane / HUD -> 100% untouched original pixels (GAP 11)!
    if (depth_c <= 1.0e-5) return float4(albedo_srgb, 1.0);

    const float z_c = sun.ray_x.w / max(depth_c - sun.ray_y.w, 1e-7);
    if (z_c < sun.transition.z * 0.99) return float4(albedo_srgb, 1.0);

    const float4 gb_n = gbuf_normal.Load(int3(spx, 0));
    const float  gb_d = gbuf_depth.Load(int3(spx, 0));
    // Un-captured Sky / Emissive / Water / Glass / Light Cones / HUD -> 100% untouched!
    if (abs(gb_n.w) < 0.1) return float4(albedo_srgb, 1.0);

    const float z_gb = (gb_d > 1e-5) ? (sun.ray_x.w / max(gb_d - sun.ray_y.w, 1e-7)) : 1e6;
    if (abs(z_gb - z_c) > max(0.65, z_c * 0.11)) return float4(albedo_srgb, 1.0);

    const float2 ndc_xy = position.xy * sun.surface.xy * 2.0 - 1.0;
    const float3 ray = float3(ndc_xy, 1.0);
    const float3 rel_world = z_c * float3(dot(gi_comp.world_ray_x.xyz, ray),
                                          dot(gi_comp.world_ray_y.xyz, ray),
                                          dot(gi_comp.world_ray_z.xyz, ray));
    const float3 world_pos = gi_comp.cam_pos_day.xyz + rel_world;
    const float3 V = normalize(-rel_world);

    float3 N = normalize(gb_n.xyz);
    if (dot(N, V) < 0.0) N = -N;

    // Debug Mode 4: World-Space Normals Audit (proves 100% coverage on cars, hay bales, tires, hills!)
    if (sun.surface.z >= 3.5 && sun.surface.z < 4.5) {
        return float4(N * 0.5 + 0.5, 1.0);
    }

    // Fetch shadow mask + run 5x5 Edge-Aware Depth+Normal Cross-Bilateral Denoise on GTAO, Bent Normal, SSGI & Contact!
    const float mscale = max(gi_comp.extra.x, 1.0);
    const int2 max_mask = int2(max(1, int(round((max_scene.x + 1) / mscale)) - 1),
                               max(1, int(round((max_scene.y + 1) / mscale)) - 1));
    const int2 mpx = clamp(int2(position.xy / mscale), int2(0, 0), max_mask);
    const float4 sm_c = shadow_mask_tex.Load(int3(mpx, 0));
    const float4 ao_c = ao_mask_tex.Load(int3(mpx, 0));
    const float4 gi_c = gi_mask_tex.Load(int3(mpx, 0));

    const bool ao_valid = (dot(ao_c.xyz, ao_c.xyz) > 0.04);
    float  gtao_occ    = ao_valid ? ao_c.w : 0.0;
    float3 N_bent      = ao_valid ? normalize(ao_c.xyz) : N;
    float  contact_occ = ao_valid ? gi_c.a : 0.0;
    float3 ssgi_lin    = ao_valid ? (gi_c.rgb * 0.5) : float3(0.0, 0.0, 0.0);

    if (ao_valid) {
        // Strict depth + normal edge-stopping prevents AO/contact halos from bleeding across
        // hay bale / fence post silhouettes onto distant hills or sky!
        const float z_sigma = min(0.32, max(0.015, z_c * 0.015));
        const float inv_z_sigma = 1.0 / z_sigma;
        static const float kGauss[5] = { 0.15, 0.60, 1.00, 0.60, 0.15 };
        float  gtao_sum = ao_c.w, gtao_w = 1.0;
        float3 bent_sum = ao_c.xyz;
        float3 ssgi_sum = gi_c.rgb * 0.5;
        float  cont_sum = gi_c.a, cont_w = 1.0;
        [unroll]
        for (int dy = -2; dy <= 2; ++dy) {
            [unroll]
            for (int dx = -2; dx <= 2; ++dx) {
                if (dx == 0 && dy == 0) continue;
                const int2 smp_m = clamp(mpx + int2(dx, dy), int2(0, 0), max_mask);
                const float4 ao_s = ao_mask_tex.Load(int3(smp_m, 0));
                if (dot(ao_s.xyz, ao_s.xyz) <= 0.04) continue;
                const int2 smp_s = clamp(int2((float2(smp_m) + 0.5) * mscale), int2(0, 0), max_scene);
                const float ds = comp_scene_depth.Load(int3(smp_s, 0));
                if (ds <= 1.0e-5) continue; // explicit sky early-out
                const float4 gbn_s = gbuf_normal.Load(int3(smp_s, 0));
                if (abs(gbn_s.w) < 0.1) continue; // explicit sky/water/glass/HUD early-out
                const float zs = sun.ray_x.w / max(ds - sun.ray_y.w, 1e-7);
                const float dz_raw = abs(zs - z_c);
                if (dz_raw > max(0.35, z_c * 0.025)) continue; // hard silhouette stop!
                const float dz = dz_raw * inv_z_sigma;
                const float ndot = saturate(dot(N, normalize(gbn_s.xyz)));
                const float nw = ndot * ndot * ndot * ndot; // pow(ndot, 4): zero bleed across 90-deg edges!
                const float w = kGauss[dx + 2] * kGauss[dy + 2] * exp(-dz * dz) * nw;
                if (w < 1e-4) continue;
                const float4 gi_s = gi_mask_tex.Load(int3(smp_m, 0));
                gtao_sum += ao_s.w * w;
                bent_sum += ao_s.xyz * w;
                ssgi_sum += (gi_s.rgb * 0.5) * w;
                gtao_w   += w;
                if (abs(dx) <= 1 && abs(dy) <= 1) {
                    cont_sum += gi_s.a * w;
                    cont_w   += w;
                }
            }
        }
        gtao_occ    = gtao_sum / gtao_w;
        const float bl = length(bent_sum);
        N_bent      = (bl > 1e-4) ? (bent_sum / bl) : N;
        ssgi_lin    = min(ssgi_sum / gtao_w, float3(0.30, 0.30, 0.30));
        contact_occ = cont_sum / cont_w;
    }

    const int n_towers = int(round(gi_comp.sky_hor_fog.w));

    // Debug Mode 1: Shadow + AO Diagnostic Mask
    if (sun.surface.z >= 0.9 && sun.surface.z < 1.5) {
        float dr = sm_c.r, dg = sm_c.g;
        if (n_towers >= 2) {
            float avg_t = (sm_c.r + sm_c.g + sm_c.b + sm_c.a) / float(n_towers);
            float max_t = max(max(sm_c.r, sm_c.g), max(sm_c.b, sm_c.a));
            dr = avg_t;
            dg = max_t;
        }
        return float4(dr, dg, saturate(max(contact_occ, gtao_occ)), 1.0);
    }

    // ------------------------------------------------------------------------
    // LAYER 1: SINGLE sRGB -> LINEAR + BAKED TRACK SHADOW UNBAKING (GAP 4 & 11)
    // ------------------------------------------------------------------------
    float3 albedo = srgb_to_linear(albedo_srgb);
    const float daylight   = gi_comp.cam_pos_day.w;
    const float dusk_t     = gi_comp.extra.y;
    const float overcast_t = gi_comp.extra.z;
    const bool is_prelit_surf = (gb_n.w > 0.0);
    const bool is_car_body    = (gb_n.w < -1.5);
    float baked_macro_ao = 1.0;
    if (is_prelit_surf) {
        const float vlum = clamp(gb_n.w, 0.28, 1.35);
        // Day tracks: lift ~78% of PS2 baked track darkness so new crisp real-time shadows NEVER double-darken.
        // Night tracks: gentler unbake preserves authored outer berm darkness so distant night hills don't lift!
        const float unbake_exp = (daylight > 0.5) ? -1.68 : -1.15;
        const float unbake_max = (daylight > 0.5) ?  3.10 :  1.95;
        const float unbake = pow(max(vlum, 0.28), unbake_exp);
        albedo = min(albedo * clamp(unbake, 0.82, unbake_max), float3(1.12, 1.12, 1.12));
        baked_macro_ao = lerp(daylight > 0.5 ? 0.82 : 0.72, 1.0, smoothstep(0.28, 0.90, vlum));
    }

    // ------------------------------------------------------------------------
    // LAYER 3: INDIRECT GI (BENT-NORMAL SKY/DIRT IBL + TOP-DOWN ROOF SKY OCCLUSION + SSGI)
    // ------------------------------------------------------------------------
    const float3 L_sun = normalize(gi_comp.sun_dir_int.xyz);
    const float sky_vis = sample_roof_sky_visibility(world_pos); // GAP 2: ~0.14 under roofs, 1.0 open sky!

    const float3 sky_zen = gi_comp.sky_top_amb.rgb * sky_vis;
    const float3 sky_hor = gi_comp.sky_hor_fog.rgb * lerp(0.52, 1.0, sky_vis);
    const float3 grd_col = gi_comp.ground_meta.rgb * lerp(0.78, 1.0, sky_vis);

    // GAP 10: Sample Sky/Horizon/Ground IBL with Bent Normal N_bent!
    const float up_w   = saturate(N_bent.y);
    const float down_w = saturate(-N_bent.y);
    const float hor_w  = saturate(1.0 - abs(N_bent.y));
    const float sun_side = saturate(dot(N_bent, L_sun) * 0.5 + 0.5);
    const float3 hor_dir = (daylight > 0.5)
        ? lerp(sky_hor * float3(0.84, 0.94, 1.15),
               sky_hor * float3(1.12, 1.03, 0.90), sun_side * (1.0 - overcast_t * 0.7))
        : sky_hor;
    const float3 sky_ibl_diff = sky_zen * up_w + hor_dir * hor_w + grd_col * down_w;

    // LAYER 4: INDIRECT SHADOWING (BILATERAL MULTI-BOUNCE GTAO — INDIRECT BUCKET ONLY!)
    const float ao_str = (daylight > 0.5) ? 0.85 : 0.90;
    const float ao_vis = saturate(1.0 - gtao_occ * ao_str) * baked_macro_ao;
    const float3 mb_ao = multi_bounce_ao(ao_vis, saturate(albedo));

    // Combine Sky/Ground IBL + Bilateral-Denoised Single-Bounce Colored SSGI (GAP 3)
    const float3 indirect_irrad = sky_ibl_diff * gi_comp.sky_top_amb.w + ssgi_lin * 0.68;
    const float3 indirect_diff  = albedo * indirect_irrad * mb_ao;

    // GAP 8D & 10: Sky-Driven Grazing Fresnel & Specular IBL (strictly gated by ao_vis * sky_vis!)
    float3 indirect_spec = float3(0.0, 0.0, 0.0);
    const float NoV = max(dot(N, V), 1e-4);
    const float3 R_bent = reflect(-V, N_bent);
    const float r_up = smoothstep(-0.08, 0.38, R_bent.y);
    const float3 env_r = lerp(grd_col * 0.55, lerp(sky_hor, sky_zen, saturate(R_bent.y)), r_up);
    if (is_car_body) {
        const float3 dndu = ddx(N), dndv = ddy(N);
        const float curv = saturate((dot(dndu, dndu) + dot(dndv, dndv)) * 2.2);
        const float fresnel = (0.035 + 0.24 * pow(1.0 - NoV, 4.0)) * (1.0 - curv * 0.65);
        const float spec_ao = saturate(ao_vis * ao_vis) * sky_vis;
        indirect_spec = env_r * fresnel * spec_ao * (daylight > 0.5 ? 0.58 : 0.42);
    } else if (daylight > 0.5) {
        // Subtle matte-dirt / painted-wood sky grazing Fresnel (prevents flat wallpaper dirt, zero wet plastic!)
        const float grz = pow(1.0 - NoV, 5.0) * 0.085 * saturate(N_bent.y * 0.7 + 0.3);
        indirect_spec = env_r * grz * ao_vis * sky_vis;
    }

    // Debug Mode 2: INDIRECT GI ONLY (SUN, FLOODLIGHTS & LOCAL DIRECT LIGHTS 100% OFF!)
    if (sun.surface.z >= 1.5 && sun.surface.z < 2.5) {
        return float4(soft_hdr_to_srgb((indirect_diff + indirect_spec) * gi_comp.sun_col_exp.w), 1.0);
    }

    // ------------------------------------------------------------------------
    // LAYERS 5 & 6: DIRECT LIGHT BUCKET MASKED STRICTLY BY REAL-TIME SHADOWS!
    // ------------------------------------------------------------------------
    float3 direct_light = float3(0.0, 0.0, 0.0);
    const float shadow_str = saturate(sun.surface.w);

    if (n_towers >= 2) {
        // GAP 7: NIGHT STADIUM MOTIVATED INVERSE-SQUARE LIGHT POOLS + 4-TOWER CROSSING SHADOWS!
        const float occ_arr[4] = { sm_c.r, sm_c.g, sm_c.b, sm_c.a };
        [unroll]
        for (int ti = 0; ti < 4; ++ti) {
            if (ti >= n_towers) break;
            const NightTowerData tw = gi_comp.towers[ti];
            const float3 to_tw = tw.pos_r.xyz - world_pos;
            const float d2 = dot(to_tw, to_tw);
            const float dist = sqrt(max(d2, 1.0));
            const float3 L_pt = to_tw / dist;

            // Shadow frustum direction matches shadow map exact direction (zero terminator mismatch!)
            const float3 L_tw = -tw.axis_z.xyz;
            const float ndl_tw = saturate(dot(N, L_tw));
            if (ndl_tw <= 0.0) continue;

            // Motivated Inverse-Square Pool Falloff + Downward Stadium Floodlight Cone Weighting!
            // Carves punchy bright stadium pools near/beneath each real FlareSource pole while letting
            // unlit infield grass & distant dark corners drop cleanly into deep midnight darks!
            const float r_norm = dist / max(tw.pos_r.w, 16.0);
            const float inv_sq = 1.0 / (1.0 + r_norm * r_norm * 2.55);
            const float cone = smoothstep(0.15, 0.48, L_pt.y);
            const float pool_atten = inv_sq * (0.06 + 0.94 * cone);

            const float vis_tw = 1.0 - saturate(max(occ_arr[ti], contact_occ * 0.60) * shadow_str);
            const float3 tw_rad = tw.col_i.rgb * tw.col_i.w * pool_atten * ndl_tw * vis_tw;
            direct_light += (albedo / PI) * tw_rad;

            // Smooth dual-lobe stadium highlight on car/bus roofs (lifts vehicles off dark dirt!)
            if (is_car_body) {
                const float3 H_tw = normalize(L_tw + V);
                const float NoH = saturate(dot(N, H_tw));
                const float3 dndu = ddx(N), dndv = ddy(N);
                const float curv = saturate((dot(dndu, dndu) + dot(dndv, dndv)) * 2.5);
                const float spec_tw = (pow(NoH, 20.0) * 0.16 + pow(NoH, 6.0) * 0.055) * (1.0 - curv * 0.55);
                direct_light += tw_rad * spec_tw;
            }
        }
    } else {
        // GAP 4 & 8: DAY / DUSK / OVERCAST REAL .GRF SUN DIRECT LIGHT MASKED BY PCSS + CONTACT SHADOWS!
        const float ndl = saturate(dot(N, L_sun));
        const float raw_occ = max(sm_c.r, contact_occ * 0.90);
        const float sun_vis = 1.0 - saturate(raw_occ * shadow_str);
        const float3 sun_rad = gi_comp.sun_col_exp.rgb * gi_comp.sun_dir_int.w;
        direct_light += (albedo / PI) * sun_rad * ndl * sun_vis;

        // Curvature-stabilized direct sun sheen on car bodies (smooth highlight roll-off, masked by sun_vis!)
        if (is_car_body && ndl > 0.0) {
            const float3 H = normalize(L_sun + V);
            const float3 dndu = ddx(N), dndv = ddy(N);
            const float curv = saturate((dot(dndu, dndu) + dot(dndv, dndv)) * 2.5);
            const float spec_p = lerp(26.0, 10.0, curv);
            const float spec_sun = pow(saturate(dot(N, H)), spec_p) * lerp(0.20, 0.06, curv) * (1.0 - overcast_t * 0.65);
            direct_light += sun_rad * ndl * sun_vis * spec_sun;
        }
    }

    // GAP 6: REAL LIVE DYNAMIC LOCAL POINT LIGHTS (EXHAUST/FIRE FLAMES + BUS/EMERGENCY FLASHING LIGHTS)
    const int n_dyn = int(round(gi_comp.extra.w));
    if (n_dyn > 0) {
        [unroll]
        for (int di = 0; di < 8; ++di) {
            if (di >= n_dyn) break;
            const DynLightData dl = gi_comp.dyn_lights[di];
            const float3 to_l = dl.pos_r.xyz - world_pos;
            const float d2 = dot(to_l, to_l);
            const float rad = max(dl.pos_r.w, 1.0);
            if (d2 >= rad * rad) continue;
            const float dist = sqrt(max(d2, 0.04));
            const float3 L_d = to_l / dist;
            // Gentle wrap so tailpipe exhaust flames illuminate both the dirt below & rear bumper edge naturally
            const float ndl_d = saturate(dot(N, L_d) * 0.85 + 0.15);
            const float win = saturate(1.0 - d2 / (rad * rad));
            const float atten = (win * win) / (1.0 + d2 * 0.35);
            const float3 rad_d = dl.col_i.rgb * dl.col_i.w * atten * ndl_d;
            direct_light += (albedo / PI) * rad_d;
            if (is_car_body) {
                const float3 H_d = normalize(L_d + V);
                direct_light += rad_d * pow(saturate(dot(N, H_d)), 16.0) * 0.12;
            }
        }
    }

    const float3 final_lin = (indirect_diff + indirect_spec + direct_light) * gi_comp.sun_col_exp.w;
    return float4(soft_hdr_to_srgb(final_lin), 1.0);
}
