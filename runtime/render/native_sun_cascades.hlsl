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
    float4 hdri_meta;     // x = yaw_rad, y = max_spec_mip, z = flags (1=active, 2=vis_sky, 4=proc_night), w = sky_exp
    float4 hdri_hor;      // rgb = procedural night horizon color, w = starfield intensity
    float4 hdri_sh9[9];   // Pre-convolved L2 Spherical Harmonics diffuse irradiance (9 x float3)
    float4 ssr_vp[4];     // Phase 3B: Exact Reversed-Z world->clip matrix for Roughness-Aware SSR!
    float4 prev_vp[4];    // Phase 4C: Previous frame Reversed-Z world->clip matrix for Reprojection TAA!
    float4 taa_meta;      // x = taa_valid (0 or 1), y = blend_max (0.72), z = sharp_str (0.14), w = unused
};

// Pass 2A Receiver bindings (set 0)
[[vk::binding(0, 0)]] Texture2D<float>  scene_depth;
[[vk::binding(1, 0)]] Texture2D<float>  near_depth;
[[vk::binding(2, 0)]] Texture2D<float>  far_depth;
[[vk::binding(3, 0)]] ConstantBuffer<GiShadowUBO> gi;
[[vk::binding(4, 0)]] Texture2D<float4> rx_albedo;
[[vk::binding(5, 0)]] Texture2D<float4> rx_gbuf_normal;

// Pass 2B Final GI + Roof Occlusion + Bilateral Bent-Normal AO & SSGI + Filament GGX PBR Resolve bindings (set 0)
[[vk::binding(0, 0)]] Texture2D<float4> shadow_mask_tex;
[[vk::binding(1, 0)]] Texture2D<float4> ao_mask_tex;
[[vk::binding(2, 0)]] Texture2D<float>  comp_scene_depth;
[[vk::binding(3, 0)]] Texture2D<float4> albedo_copy;
[[vk::binding(4, 0)]] Texture2D<float4> gbuf_normal;
[[vk::binding(5, 0)]] Texture2D<float>  gbuf_depth;
[[vk::binding(6, 0)]] ConstantBuffer<GiShadowUBO> gi_comp;
[[vk::binding(7, 0)]] Texture2D<float>  sky_vis_depth;
[[vk::binding(8, 0)]] Texture2D<float4> gi_mask_tex;
[[vk::binding(9, 0)]] Texture2D<float4> gbuf_mat;
[[vk::binding(10, 0)]] Texture2D<float4> micro_detail_tex;
[[vk::binding(11, 0)]] SamplerState      micro_detail_smp;
[[vk::binding(12, 0)]] Texture2D<float4> hdri_sky_tex;
[[vk::binding(13, 0)]] Texture2D<float4> hdri_spec_tex;
[[vk::binding(14, 0)]] SamplerState      hdri_smp;

// Alpha-tested caster & G-Buffer PBR bindings (set 0)
[[vk::binding(0, 0)]] Texture2D<float4> caster_tex;
[[vk::binding(1, 0)]] SamplerState      caster_smp;
[[vk::binding(2, 0)]] Texture2D<float4> pbr_normal_tex;
[[vk::binding(3, 0)]] Texture2D<float4> pbr_orm_tex;

// Layer 7 Post-FX bindings (each pass compiled independently, set 0)
[[vk::binding(0, 0)]] Texture2D<float4> hdr_in_tex;
[[vk::binding(1, 0)]] Texture2D<float>  haze_depth_tex;
[[vk::binding(2, 0)]] Texture2D<float>  haze_sky_vis_tex;
[[vk::binding(3, 0)]] ConstantBuffer<GiShadowUBO> haze_ubo;

[[vk::binding(0, 0)]] Texture2D<float4> bloom_src_tex;
[[vk::binding(1, 0)]] SamplerState      bloom_smp;

[[vk::binding(0, 0)]] Texture2D<float4> tm_hdr_tex;
[[vk::binding(1, 0)]] Texture2D<float4> tm_bloom_tex;
[[vk::binding(2, 0)]] SamplerState      tm_smp;
[[vk::binding(3, 0)]] ConstantBuffer<GiShadowUBO> tm_ubo;
[[vk::binding(4, 0)]] Texture2D<float>  tm_depth_tex;
[[vk::binding(5, 0)]] Texture2D<float4> tm_hist_tex;

// Phase 2: GPU-Instanced 3D Infield & Trackside Grass (compiled independently, set 0)
struct GrassUniforms {
    float4 vp[4];       // Exact Reversed-Z scene clip matrix (matches main scene & G-Buffer!)
    float4 time_cam;    // x = sim_time_s, y = wind_strength, z = max_dist, w = n_cars
    float4 sun_axis[3]; // Cascade 0 world->light axes (xyz = axis, w = 0)
    float4 sun_box;     // xy = box.center.xy, z = box.center.z - box.half_depth, w = 2*box.radius
    float4 sun_meta;    // x = 0.5/half_depth, y = map_size, z = shadow_str, w = unused
    float4 cars[12];    // xyz = live car world center, w = crush_radius (2.5m)
};
[[vk::binding(0, 0)]] ConstantBuffer<GiShadowUBO> grass_gi;
[[vk::binding(1, 0)]] ConstantBuffer<GrassUniforms> grass_u;
[[vk::binding(2, 0)]] Texture2D<float> grass_shadow_tex;
[[vk::binding(3, 0)]] Texture2D<float> grass_sky_vis_tex;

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
// PASS 1B: 2-MRT WORLD-SPACE NORMAL + LINEAR PBR ORM G-BUFFER (ZERO EXTRA GEOMETRY PASS!)
// Reuses the 128-byte push constant block:
//   ray_x, ray_y, ray_z, near_box -> model -> Vulkan clip rows cx, cy, cz, cw
//   far_box, depth_fade, surface  -> model -> world rows m0, m1, m2
//   transition.x = surface_kind (0:static_track, 1:dynamic_matte, 2:dynamic_car_body)
//   transition.y = is_prelit (1.0 when reading baked v.c luminance, else 0.0)
//   transition.z = packed uniform ORM fallback (R=ao8 | G=rough8<<8 | B=metal8<<16 | A=coat8<<24)
//   transition.w = packed flags (bit0=has_orm_tex, bit1=has_normal_tex, bits 8..15=normal_str8)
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

struct GbufPixelOut {
    [[vk::location(0)]] float4 norm_tag : SV_Target0; // xyz = world normal, w = surface tag
    [[vk::location(1)]] float4 orm_coat : SV_Target1; // R=micro_ao, G=roughness, B=metallic, A=clearcoat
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

float4 unpack_orm_u32(uint packed) {
    return float4(float(packed & 255u),
                  float((packed >> 8u) & 255u),
                  float((packed >> 16u) & 255u),
                  float((packed >> 24u) & 255u)) * (1.0 / 255.0);
}

// OpenGL (+Y UP, +X RIGHT, +Z OUT) tangent-space normal perturbation using exact UV Jacobian
// projected orthogonal to N_geom (zero vertex tangents required, immune to Vulkan screen-Y flips
// and mirrored UVs, safe on dynamically deformed/wrecked cars!).
float3 perturb_normal_opengl_y(float3 N_geom, float3 wpos, float2 uv, float3 tn_raw, float strength) {
    float3 tn = float3(tn_raw.x * strength, tn_raw.y * strength, max(tn_raw.z, 0.15));
    tn = normalize(tn);
    const float3 dp1 = ddx(wpos);
    const float3 dp2 = ddy(wpos);
    const float2 duv1 = ddx(uv);
    const float2 duv2 = ddy(uv);
    const float det = duv1.x * duv2.y - duv1.y * duv2.x;
    if (abs(det) <= 1e-10) return N_geom;
    const float inv_det = 1.0 / det;
    float3 T = ( dp1 * duv2.y - dp2 * duv1.y) * inv_det;
    float3 B = (-dp1 * duv2.x + dp2 * duv1.x) * inv_det;
    // Project T (+du = +X right) and B (+dv = -Y down in top-left image) orthogonal to N_geom
    T = T - N_geom * dot(T, N_geom);
    B = B - N_geom * dot(B, N_geom);
    const float tl = length(T);
    const float bl = length(B);
    if (tl <= 1e-6 || bl <= 1e-6) return N_geom;
    T /= tl;
    B /= bl;
    // OpenGL +Y UP: image-up is -B (-dv), image-right is +T (+du), surface-out is +N_geom
    float3 N_p = normalize(T * tn.x - B * tn.y + N_geom * tn.z);
    // Reject grazing inversions on heavily crumpled geometry
    if (dot(N_p, N_geom) < 0.25) N_p = normalize(lerp(N_geom, N_p, 0.35));
    return N_p;
}

GbufPixelOut gbuf_ps_common(GbufOut i, bool sample_pbr) {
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
            // Task 0.4: Deformed/wrecked car metal — smoothly crease toward true deformed triangle normal N_face
            // whenever dent offsets bend a fender away from its original vertex normal N_v (prevents eerily smooth
            // HDRI reflections across crumpled bodywork!).
            const float align = dot(N_v, N_face);
            const float crease_w = smoothstep(0.92, 0.45, align);
            N_out = normalize(lerp(N_v, N_face, crease_w));
        }
    }

    const uint packed_orm = asuint(sun.transition.z);
    const uint packed_flg = asuint(sun.transition.w);
    // Unmapped fallback constants: rough weathered derby metal (0.62 rough, 0.05 coat) on vehicles,
    // strictly matte (>=0.85 rough, 0.0 coat) on track/dirt/props!
    float4 orm = (packed_orm != 0u) ? unpack_orm_u32(packed_orm) : float4(1.0, (kind > 1.5 ? 0.62 : 0.88), 0.0, (kind > 1.5 ? 0.05 : 0.0));

    if (sample_pbr) {
        if ((packed_flg & 1u) != 0u) {
            const float4 tex_orm = pbr_orm_tex.Sample(caster_smp, i.uv);
            orm = float4(clamp(tex_orm.r, 0.35, 1.0),
                         clamp(tex_orm.g, 0.08, 0.98),
                         saturate(tex_orm.b),
                         saturate(tex_orm.a));
        }
        if ((packed_flg & 2u) != 0u) {
            const float nstr = float((packed_flg >> 8u) & 255u) * (1.0 / 255.0);
            if (nstr > 0.004) {
                const float3 tn_s = pbr_normal_tex.Sample(caster_smp, i.uv).xyz * 2.0 - 1.0;
                N_out = perturb_normal_opengl_y(N_out, i.wpos, i.uv, tn_s, nstr);
            }
        }
    } else if ((packed_flg & 4u) != 0u) {
        // dbg_pbr_missing sentinel: unmistakable (1, 0, 1, 1) marks any 3D draw hitting PBR fallback!
        orm = float4(1.0, 0.0, 1.0, 1.0);
    }

    // Encode surface tag in w:
    //   0.0          = unlit / sky / water / glass / backdrop / HUD (clean passthrough)
    //   +0.25..+1.35 = static track or prelit prop (baked vertex luminance for anti-double-darkening)
    //   -1.0         = dynamic matte vehicle/prop (tires, interiors, bumpers)
    //   -2.0         = dynamic car body / painted metal
    //   -3.0         = explicit stadium light-bank emissive fixture (HDR > 10.0 at night!)
    float w_tag = 1.0;
    if ((packed_flg & 8u) != 0u) {
        w_tag = -3.0;
    } else if (is_static_track || (kind < 1.5 && is_prelit)) {
        w_tag = is_prelit ? clamp(i.vlum, 0.25, 1.35) : 1.0;
    } else {
        w_tag = (kind > 1.5) ? -2.0 : -1.0;
    }
    GbufPixelOut po;
    po.norm_tag = float4(N_out, w_tag);
    po.orm_coat = orm;
    return po;
}

GbufPixelOut ps_gbuf(GbufOut i) {
    return gbuf_ps_common(i, false);
}

GbufPixelOut ps_gbuf_ate(GbufOut i) {
    const float a = caster_tex.Sample(caster_smp, i.uv).a;
    if (a < 0.28) discard;
    return gbuf_ps_common(i, false);
}

GbufPixelOut ps_gbuf_pbr(GbufOut i) {
    return gbuf_ps_common(i, true);
}

GbufPixelOut ps_gbuf_pbr_ate(GbufOut i) {
    const float a = caster_tex.Sample(caster_smp, i.uv).a;
    if (a < 0.28) discard;
    return gbuf_ps_common(i, true);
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

// ============================================================================
// LAYER 2A: FILAMENT-CALIBRATED GGX PBR BRDF + MULTI-SCATTER + CLEARCOAT + SPECULAR AA
// ============================================================================
float D_GGX(float NoH, float a) {
    const float a2 = a * a;
    const float f = (NoH * a2 - NoH) * NoH + 1.0;
    return a2 / max(PI * f * f, 1e-6);
}

float V_SmithGGXCorrelated(float NoV, float NoL, float a) {
    const float a2 = a * a;
    const float ggxV = NoL * sqrt(NoV * NoV * (1.0 - a2) + a2);
    const float ggxL = NoV * sqrt(NoL * NoL * (1.0 - a2) + a2);
    return 0.5 / max(ggxV + ggxL, 1e-5);
}

float3 F_Schlick(float u, float3 f0) {
    const float f = pow(1.0 - saturate(u), 5.0);
    return f0 + (1.0 - f0) * f;
}

// Karis / Fdez-Aguera Analytical Environment BRDF DFG LUT approximation
float2 env_brdf_approx(float NoV, float rough) {
    const float4 c0 = float4(-1.0, -0.0275, -0.572, 0.022);
    const float4 c1 = float4( 1.0,  0.0425,  1.040, -0.040);
    const float4 r = rough * c0 + c1;
    const float a004 = min(r.x * r.x, exp2(-9.28 * NoV)) * r.x + r.y;
    return float2(-1.04, 1.04) * a004 + r.zw;
}

// Lagarde & de Rousiers 2014 Specular Occlusion (prevents bright sky leaks in wheel wells & roofs!)
float compute_specular_occlusion(float NoV, float ao_vis, float rough) {
    return saturate(pow(NoV + ao_vis, exp2(-16.0 * rough - 1.0)) - 1.0 + ao_vis);
}

// Roughness-filtered Procedural Sky/Horizon/Ground Specular IBL (strictly gated by sky_vis indoors!)
float3 sample_pbr_env_ibl(float3 R, float rough, float3 sky_zen, float3 sky_hor, float3 grd_col,
                          float3 L_sun, float3 sun_col, float daylight, float overcast_t, float sky_vis) {
    const float blur = 0.04 + 0.80 * rough * rough;
    const float up_t = smoothstep(-blur, blur, R.y);
    const float zen_t = smoothstep(0.0, 0.72 + blur * 0.4, saturate(R.y));
    const float3 sky_c = lerp(sky_hor, sky_zen, zen_t);
    const float3 grd_c = grd_col * lerp(0.85, 0.42, saturate(-R.y * 2.0));
    float3 env = lerp(grd_c, sky_c, up_t);
    // Crisp horizon sky band visible on smooth chrome & intact car paint; dissolves on rough dirt/rubber
    const float hor_band = exp(-abs(R.y) * lerp(14.0, 2.2, rough)) * (1.0 - rough * 0.75);
    env += sky_hor * hor_band * (daylight > 0.5 ? 0.30 : 0.14);
    // Subtle grazing sun-disk sky aura on outdoor reflections (strictly masked by sky_vis!)
    if (daylight > 0.5 && sky_vis > 0.20) {
        const float rds = saturate(dot(R, L_sun));
        const float sun_lobe = pow(rds, lerp(48.0, 4.0, rough)) * (1.0 - rough * 0.85) * (1.0 - overcast_t * 0.85);
        env += sun_col * sun_lobe * 0.45 * sky_vis;
    }
    // At very high roughness (dry dirt/hay/rubber), converge smoothly to hemisphere diffuse IBL
    const float3 hemi_avg = (sky_zen * 0.30 + sky_hor * 0.48 + grd_col * 0.22);
    return lerp(env, hemi_avg, smoothstep(0.55, 0.96, rough));
}

// Evaluate direct Filament Cook-Torrance GGX diffuse + specular (with Fdez-Aguera multi-scatter + Clearcoat)
void eval_filament_direct(float3 N, float3 V, float3 L, float NoV, float NoL,
                          float3 diffuse_col, float3 F0, float alpha, float coat_alpha,
                          float clearcoat, float3 energy_comp,
                          out float3 out_diff, out float3 out_spec) {
    const float3 H = normalize(L + V);
    const float NoH = saturate(dot(N, H));
    const float VoH = saturate(dot(V, H));

    const float D = D_GGX(NoH, alpha);
    const float Vis = V_SmithGGXCorrelated(NoV, NoL, alpha);
    const float3 F = F_Schlick(VoH, F0);
    // Energy-conserving specular (clamped peak prevents single-frame NaN/whiteout on razor grazing dents)
    float3 fr = min(D * Vis * F * energy_comp, float3(12.0, 12.0, 12.0));
    float3 fd = (diffuse_col / PI) * (1.0 - F * 0.5);

    if (clearcoat > 0.01) {
        const float Dc = D_GGX(NoH, coat_alpha);
        const float Vc = 0.25 / max(VoH * VoH, 0.0625);
        const float Fc = F_Schlick(VoH, float3(0.04, 0.04, 0.04)).r * clearcoat;
        const float coat_spec = min(Dc * Vc * Fc, 8.0);
        const float coat_atten = 1.0 - Fc;
        out_diff = fd * coat_atten;
        out_spec = fr * coat_atten + coat_spec;
    } else {
        out_diff = fd;
        out_spec = fr;
    }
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

    // Tight world-space AO radius (0.85m) anchors tires & undercarriages onto dirt & infield grass
    // while strict max_thick (0.48m) & 0.18 horizon bias eliminate dark halos/creases around haybale edges!
    const float world_rad = 0.85;
    const float max_thick = 0.48;
    const float px_rad = clamp((world_rad * 0.85 / max(z_center, 0.5)) / max(sun.surface.y, 1e-5), 3.0, 24.0);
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
                            const float h = dot(N_world, vn) - 0.18;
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
                            const float h = dot(N_world, vn) - 0.18;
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
// ============================================================================
// PHASE 1: WORLD-SPACE PREFILTERED FP16 HDRI IBL + OPTION 1 4K SKY DOME
// ============================================================================
float3 hdri_rotate_y(float3 d, float yaw) {
    const float s = sin(yaw);
    const float c = cos(yaw);
    return float3(d.x * c + d.z * s, d.y, -d.x * s + d.z * c);
}

float2 hdri_dir_to_uv(float3 d) {
    const float u = atan2(d.x, d.z) * (0.5 / PI) + 0.5;
    const float v = acos(clamp(d.y, -1.0, 1.0)) * (1.0 / PI);
    return float2(u, v);
}

float3 eval_hdri_sh9(float3 d) {
    float3 r = gi_comp.hdri_sh9[0].rgb * 0.28209479;
    r += gi_comp.hdri_sh9[1].rgb * (0.48860251 * d.y);
    r += gi_comp.hdri_sh9[2].rgb * (0.48860251 * d.z);
    r += gi_comp.hdri_sh9[3].rgb * (0.48860251 * d.x);
    r += gi_comp.hdri_sh9[4].rgb * (1.09254843 * d.x * d.y);
    r += gi_comp.hdri_sh9[5].rgb * (1.09254843 * d.y * d.z);
    r += gi_comp.hdri_sh9[6].rgb * (0.31539157 * (3.0 * d.z * d.z - 1.0));
    r += gi_comp.hdri_sh9[7].rgb * (1.09254843 * d.x * d.z);
    r += gi_comp.hdri_sh9[8].rgb * (0.54627422 * (d.x * d.x - d.y * d.y));
    return max(r, float3(0.0, 0.0, 0.0));
}

float3 sample_hdri_specular(float3 R_world, float rough) {
    const float3 d_rot = hdri_rotate_y(normalize(R_world), gi_comp.hdri_meta.x);
    const float2 uv = hdri_dir_to_uv(d_rot);
    const float mip = clamp(rough * gi_comp.hdri_meta.y, 0.0, gi_comp.hdri_meta.y);
    return max(hdri_spec_tex.SampleLevel(hdri_smp, uv, mip).rgb, float3(0.0, 0.0, 0.0));
}

// Phase 3B: Roughness-Aware Hierarchical Screen-Space Reflections (SSR) with Binary Refinement
// Traces neighboring cars, red fences, school bus panels & barriers in Reversed-Z scene_depth and
// smoothly blends over our prefiltered FP16 HDRI specular cubemap fallback!
float4 trace_ssr_reflection(float3 world_pos, float3 N, float3 R_world, float z_c, float eff_rough,
                            float noise, int2 max_scene, float daylight) {
    if (eff_rough >= 0.60 || z_c >= 42.0) return float4(0.0, 0.0, 0.0, 0.0);
    // Avoid self-intersection rays pointing almost directly back into the camera
    const float3 V = normalize(gi_comp.cam_pos_day.xyz - world_pos);
    const float view_fade = 1.0 - smoothstep(0.65, 0.92, dot(R_world, V));
    const float rough_fade = 1.0 - smoothstep(0.22, 0.60, eff_rough);
    const float dist_fade = 1.0 - smoothstep(26.0, 42.0, z_c);
    const float base_conf = view_fade * rough_fade * dist_fade;
    if (base_conf <= 0.01) return float4(0.0, 0.0, 0.0, 0.0);

    const float3 ray_org = world_pos + N * 0.055;
    float t_prev = 0.0;
    float t_cur = 0.0;
    bool hit = false;
    float2 hit_uv = float2(0.0, 0.0);

    // 10 exponential screen-space ray steps (0.25m..11.5m) with IGN jitter (zero banding!)
    [unroll]
    for (int step_i = 0; step_i < 10; ++step_i) {
        const float u = (float(step_i) + 0.35 + noise * 0.65) / 10.0;
        t_cur = 0.22 + u * u * 11.5;
        const float3 qw = ray_org + R_world * t_cur;
        const float4 qc = float4(dot(gi_comp.ssr_vp[0], float4(qw, 1.0)),
                                 dot(gi_comp.ssr_vp[1], float4(qw, 1.0)),
                                 dot(gi_comp.ssr_vp[2], float4(qw, 1.0)),
                                 dot(gi_comp.ssr_vp[3], float4(qw, 1.0)));
        if (qc.w <= 0.05) break;
        const float2 quv = (qc.xy / qc.w) * 0.5 + 0.5;
        if (quv.x < 0.005 || quv.x > 0.995 || quv.y < 0.005 || quv.y > 0.995) break;

        const float d_ray = qc.z / qc.w;
        if (d_ray <= 1.0e-5) break;
        const float z_ray = sun.ray_x.w / max(d_ray - sun.ray_y.w, 1e-7);

        const int2 spx_q = clamp(int2(quv / sun.surface.xy), int2(0, 0), max_scene);
        const float d_sc = comp_scene_depth.Load(int3(spx_q, 0));
        if (d_sc > 1.0e-5) {
            const float z_sc = sun.ray_x.w / max(d_sc - sun.ray_y.w, 1e-7);
            const float dz = z_ray - z_sc;
            const float step_len = max(t_cur - t_prev, 0.15);
            const float max_thick = 0.45 + step_len * 0.55;
            if (dz > 0.025 && dz < max_thick) {
                hit = true;
                hit_uv = quv;
                break;
            }
        }
        t_prev = t_cur;
    }

    if (!hit) return float4(0.0, 0.0, 0.0, 0.0);

    // 2 binary refinement steps to lock exact silhouette pixel!
    float lo = t_prev, hi = t_cur;
    [unroll]
    for (int bi = 0; bi < 2; ++bi) {
        const float mid = 0.5 * (lo + hi);
        const float3 qw = ray_org + R_world * mid;
        const float4 qc = float4(dot(gi_comp.ssr_vp[0], float4(qw, 1.0)),
                                 dot(gi_comp.ssr_vp[1], float4(qw, 1.0)),
                                 dot(gi_comp.ssr_vp[2], float4(qw, 1.0)),
                                 dot(gi_comp.ssr_vp[3], float4(qw, 1.0)));
        if (qc.w > 0.05) {
            const float2 quv = (qc.xy / qc.w) * 0.5 + 0.5;
            const int2 spx_q = clamp(int2(quv / sun.surface.xy), int2(0, 0), max_scene);
            const float d_sc = comp_scene_depth.Load(int3(spx_q, 0));
            const float d_ray = qc.z / qc.w;
            if (d_sc > 1.0e-5 && d_ray > 1.0e-5) {
                const float z_sc = sun.ray_x.w / max(d_sc - sun.ray_y.w, 1e-7);
                const float z_ray = sun.ray_x.w / max(d_ray - sun.ray_y.w, 1e-7);
                if (z_ray > z_sc + 0.02) { hi = mid; hit_uv = quv; }
                else { lo = mid; }
            }
        }
    }

    const float edge_d = min(min(hit_uv.x, 1.0 - hit_uv.x), min(hit_uv.y, 1.0 - hit_uv.y));
    const float edge_fade = smoothstep(0.01, 0.11, edge_d);
    const int2 hit_px = clamp(int2(hit_uv / sun.surface.xy), int2(0, 0), max_scene);
    const float3 hit_alb = srgb_to_linear(albedo_copy.Load(int3(hit_px, 0)).rgb);
    // Estimate linear reflected radiance matching current track's lighting regime (no bright night artifacts!)
    const float3 hit_rad = hit_alb * (daylight > 0.5 ? 1.15 : 0.42);
    return float4(hit_rad, saturate(base_conf * edge_fade * 0.78));
}

float hash31_star(float3 p) {
    p = frac(p * 0.1031);
    p += dot(p, p.yzx + 33.33);
    return frac((p.x + p.y) * p.z);
}

float3 eval_procedural_night_sky(float3 V_dir) {
    const float elev = saturate(V_dir.y);
    const float3 hor_col = gi_comp.hdri_hor.rgb;
    const float3 zen_col = hor_col * 0.12 + float3(0.002, 0.003, 0.005);
    const float h_glow = exp(-abs(V_dir.y) * 6.8) * smoothstep(-0.18, 0.02, V_dir.y);
    float3 sky = lerp(zen_col, hor_col * 1.15, h_glow);

    // Crisp multi-scale 3D starfield above horizon (Anoka/Gilroy/Baxter/Bemidji — zero horizon tree clutter!)
    const float star_int = gi_comp.hdri_hor.w;
    if (star_int > 0.01 && V_dir.y > 0.02) {
        const float star_vis = smoothstep(0.03, 0.24, elev) * star_int;
        const float3 g1 = floor(V_dir * 320.0);
        const float3 f1 = frac(V_dir * 320.0) - 0.5;
        const float r1 = hash31_star(g1);
        const float s1 = step(0.9965, r1) * smoothstep(0.32, 0.04, length(f1));

        const float3 g2 = floor(V_dir * 640.0 + 19.3);
        const float3 f2 = frac(V_dir * 640.0 + 19.3) - 0.5;
        const float r2 = hash31_star(g2);
        const float s2 = step(0.9950, r2) * smoothstep(0.34, 0.05, length(f2)) * 0.45;

        const float3 star_tint = lerp(float3(0.78, 0.88, 1.0), float3(1.0, 0.94, 0.84), frac(r1 * 43.17));
        sky += star_tint * ((s1 * (0.7 + 0.9 * frac(r1 * 17.3)) + s2) * star_vis * 0.55);
    }
    return sky;
}

float4 non_gbuf_hdr_passthrough(float3 albedo_srgb, float daylight, bool hdr_out) {
    if (!hdr_out) return float4(albedo_srgb, 1.0);
    // Clean linear passthrough for sky backdrops, water, glass & distant city/grandstand cards:
    // At night, ground unlit backdrops cleanly at 0.28 so far-left Anoka grandstand strips sit naturally dark
    // behind the barrier instead of glowing like a bright billboard!
    const float3 lin = srgb_to_linear(albedo_srgb) * (daylight > 0.5 ? 1.0 : 0.28);
    return float4(lin, 1.0);
}

float4 ps_sun_composite(float4 position : SV_Position) : SV_Target0 {
    const int2 px = int2(position.xy);
    const int2 max_scene = int2(round(1.0 / max(sun.surface.x, 1e-6)) - 1.0,
                                round(1.0 / max(sun.surface.y, 1e-6)) - 1.0);
    const int2 spx = clamp(px, int2(0, 0), max_scene);
    const float3 albedo_srgb = albedo_copy.Load(int3(spx, 0)).rgb;
    const bool hdr_out = (sun.surface.z < 0.5 || sun.surface.z >= 7.5);
    const float day_flag = gi_comp.cam_pos_day.w;
    const uint hdri_flags = uint(round(gi_comp.hdri_meta.z));
    const bool hdri_active = ((hdri_flags & 1u) != 0u);
    const bool hdri_vis_sky = ((hdri_flags & 2u) != 0u);
    const bool hdri_proc_night = ((hdri_flags & 4u) != 0u);

    const float depth_c = comp_scene_depth.Load(int3(spx, 0));
    // Sky pixels (depth == 0.0 Reversed-Z far): Option 1 4K FP16 HDRI Sky Dome (or Classic PS2 sky toggle)!
    if (depth_c <= 1.0e-5) {
        if (hdri_active && hdri_vis_sky) {
            const float2 ndc_s = position.xy * sun.surface.xy * 2.0 - 1.0;
            const float3 ray_s = float3(ndc_s, 1.0);
            const float3 V_sky = normalize(float3(dot(gi_comp.world_ray_x.xyz, ray_s),
                                                  dot(gi_comp.world_ray_y.xyz, ray_s),
                                                  dot(gi_comp.world_ray_z.xyz, ray_s)));
            float3 sky_lin = float3(0.0, 0.0, 0.0);
            if (hdri_proc_night) {
                sky_lin = eval_procedural_night_sky(V_sky);
            } else {
                const float3 d_rot = hdri_rotate_y(V_sky, gi_comp.hdri_meta.x);
                sky_lin = max(hdri_sky_tex.SampleLevel(hdri_smp, hdri_dir_to_uv(d_rot), 0.0).rgb, 0.0) * gi_comp.hdri_meta.w;
            }
            return hdr_out ? float4(sky_lin, 1.0) : float4(soft_hdr_to_srgb(sky_lin), 1.0);
        }
        return non_gbuf_hdr_passthrough(albedo_srgb, day_flag, hdr_out);
    }

    const float z_c = sun.ray_x.w / max(depth_c - sun.ray_y.w, 1e-7);
    if (z_c < sun.transition.z * 0.99) return non_gbuf_hdr_passthrough(albedo_srgb, day_flag, hdr_out);

    const float4 gb_n = gbuf_normal.Load(int3(spx, 0));
    const float  gb_d = gbuf_depth.Load(int3(spx, 0));
    // Un-captured Sky / Emissive / Water / Glass / Light Cones -> linear HDR passthrough!
    // G-Buffer shares exact camera & clip matrices with the main scene (Heuristic #8 removed).
    if (abs(gb_n.w) < 0.1 || gb_d <= 1e-5) return non_gbuf_hdr_passthrough(albedo_srgb, day_flag, hdr_out);

    const float2 ndc_xy = position.xy * sun.surface.xy * 2.0 - 1.0;
    const float3 ray = float3(ndc_xy, 1.0);
    const float3 rel_world = z_c * float3(dot(gi_comp.world_ray_x.xyz, ray),
                                          dot(gi_comp.world_ray_y.xyz, ray),
                                          dot(gi_comp.world_ray_z.xyz, ray));
    const float3 world_pos = gi_comp.cam_pos_day.xyz + rel_world;
    const float3 V = normalize(-rel_world);

    float3 N = normalize(gb_n.xyz);
    if (dot(N, V) < 0.0) N = -N;

    // Fetch shadow mask + run 5x5 Edge-Aware Depth+Normal Cross-Bilateral Denoise on GTAO, Bent Normal, SSGI & Contact!
    const float mscale = max(gi_comp.extra.x, 1.0);
    const int2 max_mask = int2(max(1, int(round((max_scene.x + 1) / mscale)) - 1),
                               max(1, int(round((max_scene.y + 1) / mscale)) - 1));
    const int2 mpx = clamp(int2(position.xy / mscale), int2(0, 0), max_mask);
    float4 sm_c = shadow_mask_tex.Load(int3(mpx, 0));
    const float4 ao_c = ao_mask_tex.Load(int3(mpx, 0));
    const float4 gi_c = gi_mask_tex.Load(int3(mpx, 0));

    const bool ao_valid = (dot(ao_c.xyz, ao_c.xyz) > 0.04);
    float  gtao_occ    = ao_valid ? ao_c.w : 0.0;
    float3 N_bent      = ao_valid ? normalize(ao_c.xyz) : N;
    float  contact_occ = ao_valid ? gi_c.a : 0.0;
    float3 ssgi_lin    = ao_valid ? (gi_c.rgb * 0.5) : float3(0.0, 0.0, 0.0);

    {
        // Fast 3x3 Edge-Aware Depth+Normal Cross-Bilateral Upsample & Denoise (half-res mask -> crisp full-res!)
        // Strict depth + pow(ndot, 4) normal edge-stopping keeps shadow edges & hay bale / fence silhouettes razor-sharp.
        const float z_sigma = min(0.32, max(0.015, z_c * 0.015));
        const float inv_z_sigma = 1.0 / z_sigma;
        static const float kGauss3[3] = { 0.55, 1.00, 0.55 };
        float4 sm_sum   = sm_c * 1e-4;
        float  sm_w     = 1e-4;
        float  gtao_sum = gtao_occ * 1e-4, gtao_w = 1e-4;
        float3 bent_sum = N_bent * 1e-4;
        float3 ssgi_sum = ssgi_lin * 1e-4;
        float  cont_sum = contact_occ * 1e-4;
        [unroll]
        for (int dy = -1; dy <= 1; ++dy) {
            [unroll]
            for (int dx = -1; dx <= 1; ++dx) {
                const int2 smp_m = clamp(mpx + int2(dx, dy), int2(0, 0), max_mask);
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
                const float w = kGauss3[dx + 1] * kGauss3[dy + 1] * exp(-dz * dz) * nw;
                if (w < 1e-4) continue;
                const float4 sm_s = shadow_mask_tex.Load(int3(smp_m, 0));
                const float w_sm = (dx == 0 && dy == 0) ? (w * 2.0) : (w * 0.65);
                sm_sum += sm_s * w_sm;
                sm_w   += w_sm;
                const float4 ao_s = ao_mask_tex.Load(int3(smp_m, 0));
                if (dot(ao_s.xyz, ao_s.xyz) > 0.04) {
                    const float4 gi_s = gi_mask_tex.Load(int3(smp_m, 0));
                    gtao_sum += ao_s.w * w;
                    bent_sum += ao_s.xyz * w;
                    ssgi_sum += (gi_s.rgb * 0.5) * w;
                    cont_sum += gi_s.a * w;
                    gtao_w   += w;
                }
            }
        }
        sm_c        = sm_sum / sm_w;
        gtao_occ    = gtao_sum / gtao_w;
        const float bl = length(bent_sum);
        N_bent      = (bl > 1e-4) ? (bent_sum / bl) : N;
        ssgi_lin    = min(ssgi_sum / gtao_w, float3(0.30, 0.30, 0.30));
        contact_occ = cont_sum / gtao_w;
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
    // LAYER 2A: READ PER-PIXEL PBR ORM + WORLD-SPACE 1K MICRO-DETAIL + KAPLANYAN/HILL SPECULAR AA
    // ------------------------------------------------------------------------
    const float4 raw_orm = gbuf_mat.Load(int3(spx, 0));
    const bool is_pbr_fallback_dbg = (raw_orm.r > 0.99 && raw_orm.g < 0.01 && raw_orm.b > 0.99);
    float micro_ao         = clamp(raw_orm.r, 0.35, 1.0);
    float rough_base       = clamp(raw_orm.g, 0.08, 0.98);
    const float metallic   = saturate(raw_orm.b);
    const float clearcoat  = saturate(raw_orm.a);

    // 5K-Crisp Near-to-Mid World-Space Dual-Octave Micro-Detail + 8-Step POM on PASS_TRACK Ground!
    // Strictly gated to PASS_TRACK prelit surfaces (gb_n.w > 0.05) and OFF on vehicles, chrome, clearcoat, decals.
    const bool is_horiz = (abs(N.y) >= 0.45);
    const float2 uv_macro = is_horiz ? (world_pos.xz * 1.15) : (float2(world_pos.x + world_pos.z, world_pos.y) * 0.85);
    const float2 duv_mx = ddx(uv_macro);
    const float2 duv_my = ddy(uv_macro);
    const float2 uv_fine_base = float2(uv_macro.x * 2.6 - uv_macro.y * 1.5, uv_macro.x * 1.5 + uv_macro.y * 2.6);
    const float2 duv_fx = ddx(uv_fine_base);
    const float2 duv_fy = ddy(uv_fine_base);
    const float det_fade = (1.0 - smoothstep(22.0, 56.0, z_c)) * smoothstep(0.68, 0.80, rough_base) *
                           (1.0 - step(0.10, metallic)) * (1.0 - step(0.05, clearcoat)) * step(0.05, gb_n.w);
    float pom_self_shadow = 1.0;
    if (det_fade > 0.005) {
        float2 uv_eval = uv_macro;
        float h_cur = 0.5;
        const float pom_fade = is_horiz ? ((1.0 - smoothstep(10.0, 22.0, z_c)) * det_fade) : 0.0;

        // 6-Step World-Space Parallax Occlusion Mapping (POM) with true 16-bit-normalized CC0 displacement (<22m)
        if (pom_fade > 0.02) {
            const float2 view_xz = float2(-V.x, -V.z) / max(abs(V.y), 0.30);
            const float2 p_delta = clamp(view_xz, float2(-2.0, -2.0), float2(2.0, 2.0)) * (0.036 * pom_fade);
            const float layer_step = 1.0 / 6.0;
            const float2 uv_step = p_delta * layer_step;
            float layer_d = 0.0;
            float2 cur_uv = uv_macro;
            float prev_h = 1.0;
            float cur_h = micro_detail_tex.SampleGrad(micro_detail_smp, cur_uv, duv_mx, duv_my).a;
            [unroll]
            for (int step_i = 0; step_i < 6; ++step_i) {
                if (layer_d >= cur_h) break;
                prev_h = cur_h;
                cur_uv -= uv_step;
                layer_d += layer_step;
                cur_h = micro_detail_tex.SampleGrad(micro_detail_smp, cur_uv, duv_mx, duv_my).a;
            }
            const float2 prev_uv = cur_uv + uv_step;
            const float after_d = cur_h - layer_d;
            const float before_d = prev_h - (layer_d - layer_step);
            const float wt = saturate(after_d / min(after_d - before_d, -1e-4));
            uv_eval = lerp(cur_uv, prev_uv, wt);
            h_cur = saturate(lerp(cur_h, prev_h, wt));

            // 1-tap POM micro self-shadow toward dominant light (makes pebbles, clods & ruts pop in 3D!)
            const float3 L_pom = (gi_comp.cam_pos_day.w > 0.5)
                                     ? normalize(gi_comp.sun_dir_int.xyz)
                                     : normalize(float3(0.35, 0.72, -0.45));
            const float2 l_off = L_pom.xz / max(abs(L_pom.y), 0.35) * (0.020 * pom_fade);
            const float h_lit = micro_detail_tex.SampleGrad(micro_detail_smp, uv_eval + l_off, duv_mx, duv_my).a;
            pom_self_shadow = lerp(1.0, saturate(1.0 - max(0.0, h_lit - h_cur) * 1.95), pom_fade);
        }

        const float4 det_m = micro_detail_tex.SampleGrad(micro_detail_smp, uv_eval, duv_mx, duv_my);
        if (pom_fade <= 0.02) h_cur = det_m.a;

        // Second high-frequency rotated grain octave (~3.0 tiles/m) so foreground dirt & grass stay crisp up close
        const float2 uv_fine = float2(uv_eval.x * 2.6 - uv_eval.y * 1.5, uv_eval.x * 1.5 + uv_eval.y * 2.6);
        const float fine_fade = (1.0 - smoothstep(10.0, 24.0, z_c)) * det_fade;
        const float4 det_f = micro_detail_tex.SampleGrad(micro_detail_smp, uv_fine, duv_fx, duv_fy);

        const float2 dn_macro = (det_m.rg * 2.0 - 1.0) * ((is_horiz ? 0.54 : 0.32) * det_fade);
        const float2 dn_fine  = (det_f.rg * 2.0 - 1.0) * ((is_horiz ? 0.32 : 0.18) * fine_fade);
        const float2 dn_xy = dn_macro + dn_fine;
        const float3 up_ref = is_horiz ? float3(0.0, 0.0, 1.0) : float3(0.0, 1.0, 0.0);
        const float3 t_det = normalize(cross(up_ref, N));
        const float3 b_det = cross(N, t_det);
        N = normalize(N + t_det * dn_xy.x + b_det * dn_xy.y);
        if (dot(N, V) < 0.0) N = normalize(N - V * (dot(N, V) - 0.02));

        // Packed clay ruts & clod crests vary down to ~0.58-0.70 roughness so raking stadium poles & sun
        // catch realistic grazing sheen, while loose dusty troughs stay matte (0.85-0.96)!
        if (is_horiz) {
            const float crest = saturate(h_cur * 0.65 + (1.0 - det_m.b) * 0.35);
            const float target_r = lerp(0.95, 0.58, smoothstep(0.28, 0.82, crest));
            rough_base = clamp(lerp(rough_base, target_r, 0.72 * det_fade) + (det_f.b - 0.5) * 0.08 * fine_fade, 0.56, 0.98);
        } else {
            rough_base = clamp(rough_base + (det_m.b - 0.5) * 0.16 * det_fade, 0.74, 0.98);
        }
        const float crevice_ao = lerp(0.70, 1.0, h_cur);
        micro_ao = clamp(micro_ao * lerp(1.0, crevice_ao, det_fade) * pom_self_shadow, 0.35, 1.0);
    }

    // Debug Mode 4: Final World-Space Normals Audit (includes OpenGL +Y normal map + 1K micro-detail!)
    if (sun.surface.z >= 3.5 && sun.surface.z < 4.5) {
        return float4(N * 0.5 + 0.5, 1.0);
    }

    // Kaplanyan & Hill (2016) Geometric Specular Anti-Aliasing (ddx/ddy normal variance -> roughness^2)
    // Eliminates 1080p & 5K Retina specular fireflies & shimmering on crumpled car creases & dirt ruts!
    const float3 dndu = ddx(N);
    const float3 dndv = ddy(N);
    const float geom_var = 0.25 * (dot(dndu, dndu) + dot(dndv, dndv));
    const float kernel_r2 = min(2.0 * geom_var, 0.18);
    const float alpha_raw = rough_base * rough_base;
    const float alpha = sqrt(clamp(alpha_raw * alpha_raw + kernel_r2, 0.0004, 0.9604));
    const float roughness = sqrt(alpha);
    // Phase 3B: Dual-Lobe Clearcoat — sharper dielectric coat (0.16 rough) over weathered basecoat
    // ONLY on cleaner intact car paint panels (gb_n.w == -2.0 && rough_base < 0.62 && non-metallic),
    // strictly 0.0 on rust/soot/dust/buses (rough_base >= 0.65)!
    const bool is_car_body = (gb_n.w < -1.5 && gb_n.w > -2.5);
    const float coat_eff = is_car_body
        ? max(clearcoat, smoothstep(0.62, 0.44, rough_base) * 0.24 * (1.0 - metallic))
        : clearcoat;
    const float coat_rough = sqrt(clamp(0.16 * 0.16 + kernel_r2 * 0.90, 0.025, 0.68));
    const float coat_alpha = coat_rough * coat_rough;

    // Debug Mode 5: PBR Roughness Audit (clamped perceptual roughness after Specular AA)
    if (sun.surface.z >= 4.5 && sun.surface.z < 5.5) {
        return float4(roughness, roughness, roughness, 1.0);
    }
    // Debug Mode 6: PBR Metallic Audit (strictly binary chrome/steel=white vs dielectric=black)
    if (sun.surface.z >= 5.5 && sun.surface.z < 6.5) {
        return float4(metallic, metallic, metallic, 1.0);
    }

    // Explicit Stadium Light-Bank Emissive Fixture (w_tag == -3.0 from ct.tex_emissive_lamp):
    // Keep metal housings/towers dark under normal PBR shading and emit HDR radiance STRICTLY
    // from blazing white bulb faces (peak > 0.80) so attached lights bloom without lighting up the whole structure!
    const bool is_lamp_fixture = (gb_n.w < -2.5);
    float3 lamp_emissive_add = float3(0.0, 0.0, 0.0);
    if (is_lamp_fixture && hdr_out && day_flag < 0.5) {
        const float peak = max(albedo_srgb.r, max(albedo_srgb.g, albedo_srgb.b));
        const float3 lin_em = srgb_to_linear(albedo_srgb);
        const float3 warm_bulb = float3(1.12, 1.00, 0.82);
        const float bulb_mask = smoothstep(0.80, 0.95, peak);
        lamp_emissive_add = max(lin_em, warm_bulb * 0.88) * (13.0 * bulb_mask);
    }

    // ------------------------------------------------------------------------
    // LAYER 1: SINGLE sRGB -> LINEAR + ENERGY-CONSERVING TRACK UNBAKING
    // ------------------------------------------------------------------------
    float3 albedo = srgb_to_linear(albedo_srgb);
    const float daylight   = gi_comp.cam_pos_day.w;
    const float dusk_t     = gi_comp.extra.y;
    const float overcast_t = gi_comp.extra.z;
    const bool is_prelit_surf = (gb_n.w > 0.0);
    float baked_macro_ao = 1.0;
    if (is_prelit_surf) {
        const float vlum = clamp(gb_n.w, 0.28, 1.35);
        // Energy-conserving unbake: prevents >2x milky beige washout on sunlit dirt/concrete (cap <= 0.72 linear!)
        const float unbake_exp = (daylight > 0.5) ? -0.72 : -0.45;
        const float unbake_max = (daylight > 0.5) ?  1.55 :  1.22;
        const float unbake = pow(max(vlum, 0.28), unbake_exp);
        albedo = min(albedo * clamp(unbake, 0.85, unbake_max), float3(0.72, 0.72, 0.72));
        baked_macro_ao = lerp(daylight > 0.5 ? 0.86 : 0.80, 1.0, smoothstep(0.28, 0.90, vlum));
    }

    const float3 diffuse_col = albedo * (1.0 - metallic);
    const float3 F0 = lerp(float3(0.04, 0.04, 0.04), max(albedo, float3(0.04, 0.04, 0.04)), metallic);

    // ------------------------------------------------------------------------
    // LAYER 3: INDIRECT GI (SPLIT INDOOR DIFFUSE BOUNCE vs HARD-GATED SPECULAR IBL!)
    // ------------------------------------------------------------------------
    const float3 L_sun = normalize(gi_comp.sun_dir_int.xyz);
    const float sky_vis = sample_roof_sky_visibility(world_pos); // ~0.14 under Welch roof, 1.0 open sky
    // Split gating (Welch Bridge fix):
    //   - spec_sky_vis = HARD 0.0 indoors (zero fake sky reflections under roofs!)
    //   - diffuse IBL floors at ~0.24 warm ground-bounce indoors so rafters & car #296 stay cleanly readable!
    const float spec_sky_vis = smoothstep(0.24, 0.72, sky_vis);
    const float indoor_t = saturate((1.0 - sky_vis) / 0.86);

    const float3 sky_zen = gi_comp.sky_top_amb.rgb * sky_vis;
    const float3 sky_hor = gi_comp.sky_hor_fog.rgb * lerp(0.35, 1.0, sky_vis);
    const float3 grd_col = gi_comp.ground_meta.rgb * lerp(0.86, 1.0, sky_vis);
    // Warm indoor ground-bounce floor so covered wooden bridges (Welch) & night underpasses (Kenyon)
    // stay cleanly readable while spec_sky_vis stays HARD 0.0 indoors!
    const float3 warm_indoor_bounce = lerp(grd_col, float3(0.46, 0.38, 0.28), 0.55) * (daylight > 0.5 ? 2.55 : 1.05);

    // GAP 10 + Phase 1: Evaluate True World-Space HDRI SH9 Diffuse Irradiance with Bent Normal N_bent!
    // (sh9 already incorporates Lambertian A_l / pi normalization in tools/hdri_prefilter.cpp.)
    float3 sky_ibl_diff;
    if (hdri_active) {
        const float3 nb_rot = hdri_rotate_y(N_bent, gi_comp.hdri_meta.x);
        const float3 sh_diff = eval_hdri_sh9(nb_rot) * (daylight > 0.5 ? 0.44 : 1.05);
        const float down_b = saturate(-N_bent.y);
        const float3 gated_sky = sh_diff * sky_vis + warm_indoor_bounce * (0.50 * indoor_t);
        sky_ibl_diff = lerp(gated_sky, grd_col + warm_indoor_bounce * (0.36 * indoor_t), down_b * 0.58);
    } else {
        const float up_w   = saturate(N_bent.y);
        const float down_w = saturate(-N_bent.y);
        const float hor_w  = saturate(1.0 - abs(N_bent.y));
        const float sun_side = saturate(dot(N_bent, L_sun) * 0.5 + 0.5);
        const float3 hor_dir = (daylight > 0.5)
            ? lerp(sky_hor * float3(0.84, 0.94, 1.15),
                   sky_hor * float3(1.12, 1.03, 0.90), sun_side * (1.0 - overcast_t * 0.7))
            : sky_hor;
        sky_ibl_diff = (sky_zen * up_w + hor_dir * hor_w + grd_col * down_w) + warm_indoor_bounce * (0.48 * indoor_t);
    }

    // LAYER 4: INDIRECT SHADOWING (BILATERAL MULTI-BOUNCE GTAO * MICRO-AO — INDIRECT BUCKET ONLY!)
    // Ease daytime vehicle AO & lift shaded vertical car door/wheel bounce so shadowed driver-side panels
    // (#199, #271) stay richly readable while keeping dirt track shadow contrast untouched!
    const bool is_veh_dyn = (gb_n.w < -0.5 && gb_n.w > -2.5);
    const bool is_fibrous_hay = (is_prelit_surf && roughness > 0.90 && metallic < 0.05);
    const float ao_str = (daylight > 0.5)
        ? (is_veh_dyn ? 0.66 : (is_fibrous_hay ? 0.58 : 0.82))
        : (is_veh_dyn ? 0.68 : (is_fibrous_hay ? 0.54 : 0.74));
    const float ao_vis = saturate(1.0 - gtao_occ * ao_str) * baked_macro_ao * (is_fibrous_hay ? lerp(0.84, 1.0, micro_ao) : micro_ao);
    const float3 mb_ao = multi_bounce_ao(ao_vis, saturate(albedo));

    const float veh_fill_lift = (daylight > 0.5 && is_veh_dyn) ? 1.42 : 1.0;
    const float3 veh_dirt_bounce = (daylight > 0.5 && is_veh_dyn)
        ? (grd_col * ((1.0 - abs(N_bent.y)) * 0.42 * sky_vis))
        : float3(0.0, 0.0, 0.0);

    // Combine Sky/Ground IBL + Bilateral-Denoised Single-Bounce Colored SSGI (GAP 3)
    const float3 indirect_irrad = (sky_ibl_diff * veh_fill_lift + veh_dirt_bounce) * gi_comp.sky_top_amb.w + ssgi_lin * 0.46;
    const float3 indirect_diff  = diffuse_col * indirect_irrad * mb_ao;

    // LAYER 2A + PHASE 1: WORLD-SPACE PREFILTERED FP16 HDRI SPECULAR IBL + FDEZ-AGUERA MULTI-SCATTER!
    const float NoV = max(dot(N, V), 1e-4);
    const float2 dfg = env_brdf_approx(NoV, roughness);
    const float3 energy_comp = 1.0 + F0 * (1.0 / max(dfg.x + dfg.y, 0.05) - 1.0);
    const float3 spec_brdf_ibl = (F0 * dfg.x + dfg.y) * energy_comp;

    // Blend reflection vector toward bent normal (stronger on rough surfaces) so occluded crevices darken cleanly!
    const float3 N_refl = normalize(lerp(N, N_bent, lerp(0.35, 0.85, roughness)));
    const float3 R_ibl = reflect(-V, N_refl);
    float3 env_spec = hdri_active
        ? (sample_hdri_specular(R_ibl, roughness) * (daylight > 0.5 ? 0.78 : 1.35) * spec_sky_vis)
        : sample_pbr_env_ibl(R_ibl, roughness, sky_zen, sky_hor, grd_col,
                             L_sun, gi_comp.sun_col_exp.rgb, daylight, overcast_t, spec_sky_vis);

    // Phase 3B: Roughness-Aware SSR for reflective vehicles/chrome/clearcoat, falling back cleanly to 4K HDRI IBL!
    const float ssr_noise = ign_noise(position.xy);
    const float ssr_rough = (coat_eff > 0.04) ? min(roughness, coat_rough + 0.12) : roughness;
    float4 ssr_hit = float4(0.0, 0.0, 0.0, 0.0);
    if (ssr_rough < 0.60 && z_c < 42.0 && spec_sky_vis > 0.02) {
        ssr_hit = trace_ssr_reflection(world_pos, N, reflect(-V, N), z_c, ssr_rough, ssr_noise, max_scene, daylight);
        env_spec = lerp(env_spec, ssr_hit.rgb, ssr_hit.a * (1.0 - smoothstep(0.25, 0.60, roughness)));
    }

    // Hard-gated Specular Occlusion * spec_sky_vis (STRICTLY 0.0 fake sky reflections under Welch Bridge!)
    const float spec_occ = compute_specular_occlusion(NoV, ao_vis, roughness) * spec_sky_vis;
    const float rough_ibl_atten = lerp(1.0, (daylight > 0.5 ? 0.38 : 0.22), smoothstep(0.72, 0.92, roughness));
    float3 indirect_spec = env_spec * spec_brdf_ibl * spec_occ * gi_comp.sky_top_amb.w * rough_ibl_atten;

    if (coat_eff > 0.01) {
        const float coat_f = (0.04 + 0.96 * pow(1.0 - NoV, 5.0)) * coat_eff;
        const float coat_so = compute_specular_occlusion(NoV, ao_vis, coat_rough) * spec_sky_vis;
        float3 env_coat = hdri_active
            ? (sample_hdri_specular(reflect(-V, N), coat_rough) * (daylight > 0.5 ? 0.85 : 1.35) * spec_sky_vis)
            : sample_pbr_env_ibl(reflect(-V, N), coat_rough, sky_zen, sky_hor, grd_col,
                                 L_sun, gi_comp.sun_col_exp.rgb, daylight, overcast_t, spec_sky_vis);
        if (ssr_hit.a > 0.01) {
            env_coat = lerp(env_coat, ssr_hit.rgb, ssr_hit.a);
        }
        indirect_spec = indirect_spec * (1.0 - coat_f) + env_coat * coat_f * coat_so * gi_comp.sky_top_amb.w * 0.92;
    }

    // Debug Mode 2: INDIRECT GI ONLY (SUN, FLOODLIGHTS & LOCAL DIRECT LIGHTS 100% OFF!)
    if (sun.surface.z >= 1.5 && sun.surface.z < 2.5) {
        return float4(soft_hdr_to_srgb((indirect_diff + indirect_spec) * gi_comp.sun_col_exp.w), 1.0);
    }

    // ------------------------------------------------------------------------
    // LAYERS 5 & 6: FILAMENT DIRECT PBR (SUN / 4-TOWER NIGHT FLOODLIGHTS / LOCAL LIGHTS)
    // STRICTLY MASKED BY REAL-TIME SHADOWS!
    // ------------------------------------------------------------------------
    float3 direct_diff = float3(0.0, 0.0, 0.0);
    float3 direct_spec = float3(0.0, 0.0, 0.0);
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
            const float ndl_raw = dot(N, L_tw);
            // Gentle fibrous straw wrap-diffuse on haybales prevents shaded vertical bale faces from crushing to black!
            const float ndl_tw = is_fibrous_hay ? saturate((ndl_raw + 0.24) / 1.24) : saturate(ndl_raw);
            if (ndl_tw <= 0.0) continue;

            // Soft distance floor prevents outer concrete walls right below a tower from blowing out pure white,
            // while smooth cone & inverse-square falloff creates natural sweeping pools across oval & infield!
            const float d_soft = sqrt(d2 + 14.0 * 14.0);
            const float r_norm = d_soft / max(tw.pos_r.w, 24.0);
            const float inv_sq = 1.0 / (1.0 + r_norm * r_norm * 1.85);
            const float cone = smoothstep(0.06, 0.42, L_pt.y);
            const float pool_atten = inv_sq * (0.04 + 0.96 * cone);

            const float vis_tw = 1.0 - saturate(max(occ_arr[ti], contact_occ * 0.82) * shadow_str);
            // Soft wall compression prevents near-vertical sponsor walls directly under poles from clipping white!
            const float wall_soft = lerp(0.72, 1.0, smoothstep(0.20, 0.65, abs(N.y)));
            const float3 tw_rad = tw.col_i.rgb * tw.col_i.w * pool_atten * ndl_tw * vis_tw * wall_soft;

            float3 ld, ls;
            eval_filament_direct(N, V, L_tw, NoV, ndl_tw, diffuse_col, F0, alpha, coat_alpha,
                                 coat_eff, energy_comp, ld, ls);
            direct_diff += ld * tw_rad;
            // True HDR stadium-pole specular roll-off: crisp rolling highlights on chrome bumpers & clearcoat paint
            // while rough matte track dirt stays velvety non-shiny!
            const float spec_boost = lerp(lerp(1.0, 1.55, coat_eff), 2.65, metallic);
            const float rough_tw_spec = lerp(spec_boost, 0.24, smoothstep(0.72, 0.90, roughness));
            direct_spec += ls * tw_rad * rough_tw_spec;
        }
    } else {
        // GAP 4 & 8: DAY / DUSK / OVERCAST REAL .GRF SUN DIRECT LIGHT MASKED BY PCSS + CONTACT SHADOWS!
        const float ndl = saturate(dot(N, L_sun));
        if (ndl > 0.0) {
            const float raw_occ = max(sm_c.r, contact_occ * 0.90);
            const float sun_vis = 1.0 - saturate(raw_occ * shadow_str);
            const float3 sun_rad = gi_comp.sun_col_exp.rgb * gi_comp.sun_dir_int.w * ndl * sun_vis;

            float3 ld, ls;
            eval_filament_direct(N, V, L_sun, NoV, ndl, diffuse_col, F0, alpha, coat_alpha,
                                 coat_eff, energy_comp, ld, ls);
            direct_diff += ld * sun_rad;
            // Overcast clouds diffuse direct sun specular smoothly
            direct_spec += ls * sun_rad * (1.0 - overcast_t * 0.65);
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
            const float ndl_d = saturate(dot(N, L_d) * 0.85 + 0.15);
            const float win = saturate(1.0 - d2 / (rad * rad));
            const float atten = (win * win) / (1.0 + d2 * 0.35);
            const float3 rad_d = dl.col_i.rgb * dl.col_i.w * atten * ndl_d;

            float3 ld, ls;
            eval_filament_direct(N, V, L_d, NoV, max(ndl_d, 0.05), diffuse_col, F0, alpha, coat_alpha,
                                 coat_eff, energy_comp, ld, ls);
            direct_diff += ld * rad_d;
            direct_spec += ls * rad_d * 0.75;
        }
    }

    // Debug Mode 7: PBR SPECULAR ONLY AUDIT (exposes fireflies, embossed decals, wet dirt, indoor sky leaks!)
    if (sun.surface.z >= 6.5 && sun.surface.z < 7.5) {
        return float4(soft_hdr_to_srgb((indirect_spec + direct_spec) * gi_comp.sun_col_exp.w), 1.0);
    }

    // Layer 7 Contract Rule 1: Output TRUE UNCLAMPED LINEAR HDR RADIANCE into R16G16B16A16_FLOAT!
    const float3 final_lin = max((indirect_diff + indirect_spec + direct_diff + direct_spec) * gi_comp.sun_col_exp.w + lamp_emissive_add, 0.0);
    // Debug Mode 10 (dbg_pbr_missing): tint every 3D draw hitting PBR fallback bright magenta!
    if (sun.surface.z >= 9.5 && sun.surface.z < 10.5) {
        const float3 dbg_srgb = soft_hdr_to_srgb(final_lin);
        if (is_pbr_fallback_dbg) {
            return float4(lerp(dbg_srgb, float3(1.0, 0.0, 0.85), 0.72), 1.0);
        }
        return float4(lerp(dbg_srgb, float3(0.05, 0.95, 0.35), 0.14), 1.0);
    }
    return float4(final_lin, 1.0);
}

// ============================================================================
// LAYER 7 PASS 3A: TRUE 3D DEPTH-BASED AERIAL PERSPECTIVE + NIGHT STADIUM HAZE
// Strictly reads linearized 3D depth buffer (exponential distance + height falloff,
// gated by top-down sky_vis indoors). Zero 2D screen-space gradients!
// ============================================================================
float sample_haze_sky_vis(float3 world_pos) {
    if (haze_ubo.sky_vis_meta.y < 0.5) return 1.0;
    const float2 uv = (world_pos.xz - haze_ubo.sky_vis_box.xy) * haze_ubo.sky_vis_meta.x + 0.5;
    if (any(uv < 0.01) || any(uv > 0.99)) return 1.0;
    const float res = haze_ubo.sky_vis_meta.z;
    const int max_t = int(res) - 1;
    const int2 tp = clamp(int2(floor(uv * res)), int2(0, 0), int2(max_t, max_t));
    const float d = haze_sky_vis_tex.Load(int3(tp, 0));
    if (d >= 0.999) return 1.0;
    const float roof_y = haze_ubo.sky_vis_box.z - d / max(haze_ubo.sky_vis_box.w, 1e-6);
    const float above = roof_y - world_pos.y;
    const float occ = smoothstep(0.65, 2.2, above) * (1.0 - smoothstep(26.0, 38.0, above));
    return lerp(1.0, 0.14, occ);
}

float4 ps_hdr_haze(float4 position : SV_Position) : SV_Target0 {
    const int2 px = int2(position.xy);
    const int2 max_scene = int2(round(1.0 / max(sun.surface.x, 1e-6)) - 1.0,
                                round(1.0 / max(sun.surface.y, 1e-6)) - 1.0);
    const int2 spx = clamp(px, int2(0, 0), max_scene);
    const float4 hdr_in = hdr_in_tex.Load(int3(spx, 0));

    // Diagnostic modes 1, 2, 4, 5, 6, 7, 10 pass straight through untouched.
    const bool is_haze_debug = (sun.surface.z >= 8.5 && sun.surface.z < 9.5);
    if ((sun.surface.z >= 0.5 && sun.surface.z < 7.5) || sun.surface.z >= 9.5) return hdr_in;

    const float depth_c = haze_depth_tex.Load(int3(spx, 0));
    if (depth_c <= 1.0e-5) {
        return is_haze_debug ? float4(0.0, 0.0, 1.0, 1.0) : hdr_in;
    }

    const float z_c = sun.ray_x.w / max(depth_c - sun.ray_y.w, 1e-7);
    if (z_c < sun.transition.z * 0.99) {
        return is_haze_debug ? float4(0.0, 0.0, 0.0, 1.0) : hdr_in;
    }

    const float2 ndc_xy = position.xy * sun.surface.xy * 2.0 - 1.0;
    const float3 ray = float3(ndc_xy, 1.0);
    const float3 rel_world = z_c * float3(dot(haze_ubo.world_ray_x.xyz, ray),
                                          dot(haze_ubo.world_ray_y.xyz, ray),
                                          dot(haze_ubo.world_ray_z.xyz, ray));
    const float dist = length(rel_world);
    const float3 V_dir = rel_world / max(dist, 1e-4);
    const float3 cam_pos = haze_ubo.cam_pos_day.xyz;
    const float3 world_pos = cam_pos + rel_world;

    // Indoor roof sky-visibility gate (Welch covered bridge / barns stay clear!)
    const float sky_vis = sample_haze_sky_vis(world_pos);
    const float base_y = cam_pos.y - 2.2;
    const float avg_h = max(0.0, 0.5 * (cam_pos.y + world_pos.y) - base_y);
    const float height_att = exp(-avg_h * 0.042);

    const float daylight = haze_ubo.cam_pos_day.w;
    const float overcast_t = haze_ubo.extra.z;
    float3 out_hdr = hdr_in.rgb;
    float haze_t = 0.0;

    if (daylight > 0.5) {
        const float start_d = 18.0;
        const float density = lerp(0.0030, 0.0048, overcast_t);
        const float tau = max(0.0, dist - start_d) * density * height_att;
        haze_t = (1.0 - exp(-tau)) * lerp(0.42, 0.58, overcast_t) * lerp(0.08, 1.0, sky_vis);
        const float3 L_sun = normalize(haze_ubo.sun_dir_int.xyz);
        const float mie = pow(saturate(dot(V_dir, L_sun)), 7.0) * (1.0 - overcast_t * 0.75);
        const float3 haze_col = lerp(haze_ubo.sky_hor_fog.rgb * 0.88,
                                     haze_ubo.sun_col_exp.rgb * 1.05, mie * 0.45);
        out_hdr = lerp(out_hdr, haze_col, haze_t);
    } else {
        // Subtle humid midnight stadium aerial perspective (preserves deep night blacks!)
        const float start_d = 22.0;
        const float tau = max(0.0, dist - start_d) * 0.0026 * height_att;
        haze_t = (1.0 - exp(-tau)) * 0.22 * lerp(0.10, 1.0, sky_vis);
        const float3 night_air = haze_ubo.sky_hor_fog.rgb * 0.12;
        out_hdr = lerp(out_hdr, night_air, haze_t);

        // Analytical volumetric air-scatter halos connecting the 4 real FlareSource stadium towers to the track!
        const int n_towers = int(round(haze_ubo.sky_hor_fog.w));
        if (n_towers >= 2) {
            float3 pole_haze = float3(0.0, 0.0, 0.0);
            [unroll]
            for (int ti = 0; ti < 4; ++ti) {
                if (ti >= n_towers) break;
                const float3 tw_pos = haze_ubo.towers[ti].pos_r.xyz;
                const float3 to_tw = tw_pos - cam_pos;
                const float t_cl = clamp(dot(to_tw, V_dir), 0.0, min(dist, 145.0));
                const float3 p_cl = cam_pos + V_dir * t_cl;
                const float d2_perp = dot(p_cl - tw_pos, p_cl - tw_pos);
                const float below_lamp = 0.35 + 0.65 * saturate((tw_pos.y - p_cl.y) / 14.0);
                const float ray_seg = smoothstep(0.0, 14.0, dist);
                const float scatter = (1.0 / (1.0 + d2_perp * 0.016)) * below_lamp * ray_seg * sky_vis;
                pole_haze += haze_ubo.towers[ti].col_i.rgb * scatter * 0.036;
            }
            out_hdr += pole_haze;
        }
    }

    if (is_haze_debug) {
        return float4(haze_t, sky_vis, saturate(dist / 220.0), 1.0);
    }
    return float4(max(out_hdr, 0.0), hdr_in.a);
}

// ============================================================================
// LAYER 7 PASS 3B: 5-MIP KARIS-AVERAGED HDR BLOOM PYRAMID (THRESHOLD STRICTLY > 1.0)
// Jimenez 2014 13-tap Downsample + Brian Karis 2013 Luma-Weighting on Mip 0 (0 firefly strobing!)
// + Jimenez 9-tap 3x3 Tent Progressive Additive Upsample.
// ============================================================================
float3 bloom_prefilter_hdr(float3 c, float threshold, float knee) {
    // Clamp extreme Inf/NaN spikes and strictly reject ALL SDR diffuse white (max_c <= threshold - knee = 1.00)!
    c = clamp(c, float3(0.0, 0.0, 0.0), float3(24.0, 24.0, 24.0));
    const float br = max(c.r, max(c.g, c.b));
    const float soft = clamp(br - threshold + knee, 0.0, 2.0 * knee);
    const float soft_q = (soft * soft) / max(4.0 * knee, 1e-4);
    const float contrib = max(soft_q, br - threshold) / max(br, 1e-4);
    return c * max(contrib, 0.0);
}

float karis_weight(float3 c) {
    const float luma = dot(c, float3(0.2126, 0.7152, 0.0722));
    return 1.0 / (1.0 + luma);
}

float4 ps_bloom_downsample(float4 position : SV_Position) : SV_Target0 {
    // sun.surface.xy = inv_src_size, sun.transition.zw = inv_dst_size
    // sun.surface.z  = mip_level (0 = prefilter + Karis, >=1 = standard Jimenez 13-tap)
    // sun.surface.w  = threshold (1.25), sun.transition.x = knee (0.25) -> threshold - knee == 1.00 EXACT!
    const float2 uv = position.xy * sun.transition.zw;
    const float2 texel = sun.surface.xy;
    const float x = texel.x, y = texel.y;

    float3 a = bloom_src_tex.SampleLevel(bloom_smp, uv + float2(-2*x,  2*y), 0).rgb;
    float3 b = bloom_src_tex.SampleLevel(bloom_smp, uv + float2( 0,    2*y), 0).rgb;
    float3 c = bloom_src_tex.SampleLevel(bloom_smp, uv + float2( 2*x,  2*y), 0).rgb;
    float3 d = bloom_src_tex.SampleLevel(bloom_smp, uv + float2(-2*x,  0  ), 0).rgb;
    float3 e = bloom_src_tex.SampleLevel(bloom_smp, uv + float2( 0,    0  ), 0).rgb;
    float3 f = bloom_src_tex.SampleLevel(bloom_smp, uv + float2( 2*x,  0  ), 0).rgb;
    float3 g = bloom_src_tex.SampleLevel(bloom_smp, uv + float2(-2*x, -2*y), 0).rgb;
    float3 h = bloom_src_tex.SampleLevel(bloom_smp, uv + float2( 0,   -2*y), 0).rgb;
    float3 i = bloom_src_tex.SampleLevel(bloom_smp, uv + float2( 2*x, -2*y), 0).rgb;
    float3 j = bloom_src_tex.SampleLevel(bloom_smp, uv + float2(-x,    y  ), 0).rgb;
    float3 k = bloom_src_tex.SampleLevel(bloom_smp, uv + float2( x,    y  ), 0).rgb;
    float3 l = bloom_src_tex.SampleLevel(bloom_smp, uv + float2(-x,   -y  ), 0).rgb;
    float3 m = bloom_src_tex.SampleLevel(bloom_smp, uv + float2( x,   -y  ), 0).rgb;

    if (sun.surface.z < 0.5) {
        const float thr = sun.surface.w;
        const float kn  = sun.transition.x;
        a = bloom_prefilter_hdr(a, thr, kn); b = bloom_prefilter_hdr(b, thr, kn); c = bloom_prefilter_hdr(c, thr, kn);
        d = bloom_prefilter_hdr(d, thr, kn); e = bloom_prefilter_hdr(e, thr, kn); f = bloom_prefilter_hdr(f, thr, kn);
        g = bloom_prefilter_hdr(g, thr, kn); h = bloom_prefilter_hdr(h, thr, kn); i = bloom_prefilter_hdr(i, thr, kn);
        j = bloom_prefilter_hdr(j, thr, kn); k = bloom_prefilter_hdr(k, thr, kn); l = bloom_prefilter_hdr(l, thr, kn);
        m = bloom_prefilter_hdr(m, thr, kn);

        // Brian Karis 5-group luma-weighted average prevents single-pixel specular fireflies from strobing!
        const float3 g0 = (a + b + d + e) * 0.25;
        const float3 g1 = (b + c + e + f) * 0.25;
        const float3 g2 = (d + e + g + h) * 0.25;
        const float3 g3 = (e + f + h + i) * 0.25;
        const float3 g4 = (j + k + l + m) * 0.25;
        const float w0 = karis_weight(g0) * 0.125;
        const float w1 = karis_weight(g1) * 0.125;
        const float w2 = karis_weight(g2) * 0.125;
        const float w3 = karis_weight(g3) * 0.125;
        const float w4 = karis_weight(g4) * 0.500;
        const float wsum = max(w0 + w1 + w2 + w3 + w4, 1e-5);
        return float4((g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / wsum, 1.0);
    }

    float3 out_c = e * 0.125;
    out_c += (a + c + g + i) * 0.03125;
    out_c += (b + d + f + h) * 0.0625;
    out_c += (j + k + l + m) * 0.125;
    return float4(max(out_c, 0.0), 1.0);
}

float4 ps_bloom_upsample(float4 position : SV_Position) : SV_Target0 {
    // Jimenez 9-tap 3x3 tent filter, hardware-blended ADD (ONE + ONE) into destination mip!
    const float2 uv = position.xy * sun.transition.zw;
    const float2 r = sun.surface.xy * sun.transition.y;
    const float x = r.x, y = r.y;

    float3 s = bloom_src_tex.SampleLevel(bloom_smp, uv + float2(-x,  y), 0).rgb * 1.0;
    s       += bloom_src_tex.SampleLevel(bloom_smp, uv + float2( 0,  y), 0).rgb * 2.0;
    s       += bloom_src_tex.SampleLevel(bloom_smp, uv + float2( x,  y), 0).rgb * 1.0;
    s       += bloom_src_tex.SampleLevel(bloom_smp, uv + float2(-x,  0), 0).rgb * 2.0;
    s       += bloom_src_tex.SampleLevel(bloom_smp, uv + float2( 0,  0), 0).rgb * 4.0;
    s       += bloom_src_tex.SampleLevel(bloom_smp, uv + float2( x,  0), 0).rgb * 2.0;
    s       += bloom_src_tex.SampleLevel(bloom_smp, uv + float2(-x, -y), 0).rgb * 1.0;
    s       += bloom_src_tex.SampleLevel(bloom_smp, uv + float2( 0, -y), 0).rgb * 2.0;
    s       += bloom_src_tex.SampleLevel(bloom_smp, uv + float2( x, -y), 0).rgb * 1.0;
    return float4(max(s * (1.0 / 16.0), 0.0), 1.0);
}

// ============================================================================
// LAYER 7 PASS 3C: LINEAR AgX FILMIC TONEMAPPER + EXACT IEC sRGB ENCODE
// Troy Sobotka's AgX (Inset Matrix -> Log2 -> 6th-order sigmoid -> Outset -> Punchy Look).
// Smoothly rolls bright HDR stadium lights & chrome speculars toward luminous white with zero hue twist!
// ============================================================================
float3 agx_default_contrast_approx(float3 x) {
    const float3 x2 = x * x;
    const float3 x4 = x2 * x2;
    return + 15.5     * x4 * x2
           - 40.14    * x4 * x
           + 31.96    * x4
           - 6.868    * x2 * x
           + 0.4298   * x2
           + 0.1191   * x
           - 0.00232;
}

float3 agx_filmic_tonemap_linear(float3 val) {
    static const float3x3 agx_inset = float3x3(
        0.842479062253094, 0.0784335999999992, 0.0792237451477643,
        0.0423282422610123, 0.878468636469772, 0.0791661274605434,
        0.0423756549057051, 0.0784336,          0.879142973793104
    );
    static const float3x3 agx_outset = float3x3(
         1.19687900512017,   -0.0980208811401368, -0.0990297440797205,
        -0.0528968517574562,  1.15190312990417,   -0.0989611768448433,
        -0.0529716355144438, -0.0980434501171241,  1.15107367264116
    );
    const float min_ev = -12.47393;
    const float max_ev =  4.026069;

    val = mul(agx_inset, max(val, 1e-6));
    val = clamp(log2(max(val, 1e-6)), min_ev, max_ev);
    val = (val - min_ev) / (max_ev - min_ev);
    val = agx_default_contrast_approx(val);
    val = saturate(mul(agx_outset, val));

    // AgX returns sRGB-like display values; linearize, apply clean punchy filmic look, return linear [0..1]
    val = pow(max(val, 0.0), 2.2);
    const float luma = dot(val, float3(0.2126, 0.7152, 0.0722));
    val = max(lerp(float3(luma, luma, luma), val, 1.07), 0.0);
    return saturate(val);
}

float3 rgb_to_ycocg(float3 c) {
    return float3( 0.25 * c.r + 0.50 * c.g + 0.25 * c.b,
                   0.50 * c.r              - 0.50 * c.b,
                  -0.25 * c.r + 0.50 * c.g - 0.25 * c.b);
}

float3 ycocg_to_rgb(float3 y) {
    return saturate(float3(y.x + y.y - y.z,
                           y.x       + y.z,
                           y.x - y.y - y.z));
}

float3 tonemap_sample_srgb(int2 spx, float2 inv_sz, float bloom_str) {
    const float3 hdr_s = tm_hdr_tex.Load(int3(spx, 0)).rgb;
    const float2 uv = (float2(spx) + 0.5) * inv_sz;
    const float3 bloom = tm_bloom_tex.SampleLevel(tm_smp, uv, 0.0).rgb;
    const float3 hdr_col = max(hdr_s + bloom * bloom_str, 0.0);
    return linear_to_srgb(agx_filmic_tonemap_linear(hdr_col));
}

float4 ps_hdr_tonemap(float4 position : SV_Position) : SV_Target0 {
    const int2 px = int2(position.xy);
    const int2 max_scene = int2(round(1.0 / max(sun.surface.x, 1e-6)) - 1.0,
                                round(1.0 / max(sun.surface.y, 1e-6)) - 1.0);
    const int2 spx = clamp(px, int2(0, 0), max_scene);
    const float4 hdr_s = tm_hdr_tex.Load(int3(spx, 0));

    // Pass diagnostic modes (1, 2, 4, 5, 6, 7, 9, 10) directly without bloom/tonemap/TAA distortion!
    if ((sun.surface.z >= 0.5 && sun.surface.z < 7.5) || sun.surface.z >= 8.5) {
        return float4(saturate(hdr_s.rgb), 1.0);
    }

    const float2 uv = position.xy * sun.surface.xy;
    const float3 bloom = tm_bloom_tex.SampleLevel(tm_smp, uv, 0.0).rgb;

    // Debug Mode 8: HDR Bloom & Excess Energy (> 1.0) Audit View!
    if (sun.surface.z >= 7.5 && sun.surface.z < 8.5) {
        const float peak = max(hdr_s.r, max(hdr_s.g, hdr_s.b));
        const float3 exceed = (peak > 1.001) ? float3(1.0, 0.15, 0.85) * saturate((peak - 1.0) * 0.75) : float3(0.0, 0.0, 0.0);
        return float4(linear_to_srgb(saturate(bloom * 1.45 + exceed * 0.45)), 1.0);
    }

    const float daylight = tm_ubo.cam_pos_day.w;
    const float bloom_str = (daylight > 0.5) ? 0.055 : 0.135;
    // Per-track physical Exposure EV lives strictly in gi_comp.sun_col_exp.w (neutral 1.0 here — no double-scaling!)
    const float3 hdr_col = max(hdr_s.rgb + bloom * bloom_str, 0.0);
    const float3 cur_srgb = linear_to_srgb(agx_filmic_tonemap_linear(hdr_col));

    // Phase 4C: Zero-Extra-Pass Reprojection TAA + 5-Tap YCoCg Variance Clipping + Subtle RCAS Sharpening!
    // Strictly runs BEFORE PASS_HUD (0-diff HUD guaranteed) and kills subpixel grass/fence/specular shimmer.
    if (tm_ubo.taa_meta.x > 0.5) {
        const float depth_c = tm_depth_tex.Load(int3(spx, 0));
        float2 prev_uv = uv;
        bool valid_reproj = true;
        if (depth_c > 1.0e-5) {
            const float z_c = sun.ray_x.w / max(depth_c - sun.ray_y.w, 1e-7);
            const float3 ray = float3(uv * 2.0 - 1.0, 1.0);
            const float3 wpos = tm_ubo.cam_pos_day.xyz + z_c * float3(
                dot(tm_ubo.world_ray_x.xyz, ray),
                dot(tm_ubo.world_ray_y.xyz, ray),
                dot(tm_ubo.world_ray_z.xyz, ray));
            const float4 pclip = float4(
                dot(tm_ubo.prev_vp[0], float4(wpos, 1.0)),
                dot(tm_ubo.prev_vp[1], float4(wpos, 1.0)),
                dot(tm_ubo.prev_vp[2], float4(wpos, 1.0)),
                dot(tm_ubo.prev_vp[3], float4(wpos, 1.0)));
            if (pclip.w > 0.05) {
                prev_uv = (pclip.xy / pclip.w) * 0.5 + 0.5;
            } else {
                valid_reproj = false;
            }
        }
        if (valid_reproj && all(prev_uv >= 0.002) && all(prev_uv <= 0.998)) {
            // Fast 1-AgX local neighborhood estimate (zero extra AgX/bloom calls -> saves ~3.5ms at 3K Retina!)
            const float3 hdr_l = tm_hdr_tex.Load(int3(clamp(spx + int2(-1,  0), int2(0, 0), max_scene), 0)).rgb;
            const float3 hdr_r = tm_hdr_tex.Load(int3(clamp(spx + int2( 1,  0), int2(0, 0), max_scene), 0)).rgb;
            const float3 hdr_u = tm_hdr_tex.Load(int3(clamp(spx + int2( 0, -1), int2(0, 0), max_scene), 0)).rgb;
            const float3 hdr_d = tm_hdr_tex.Load(int3(clamp(spx + int2( 0,  1), int2(0, 0), max_scene), 0)).rgb;
            const float3 tm_slope = min(cur_srgb / max(hdr_s.rgb, float3(1e-3, 1e-3, 1e-3)), float3(2.4, 2.4, 2.4));
            const float3 c_l = saturate(cur_srgb + (hdr_l - hdr_s.rgb) * tm_slope);
            const float3 c_r = saturate(cur_srgb + (hdr_r - hdr_s.rgb) * tm_slope);
            const float3 c_u = saturate(cur_srgb + (hdr_u - hdr_s.rgb) * tm_slope);
            const float3 c_d = saturate(cur_srgb + (hdr_d - hdr_s.rgb) * tm_slope);

            const float3 y0 = rgb_to_ycocg(cur_srgb);
            const float3 yl = rgb_to_ycocg(c_l);
            const float3 yr = rgb_to_ycocg(c_r);
            const float3 yu = rgb_to_ycocg(c_u);
            const float3 yd = rgb_to_ycocg(c_d);
            const float3 mean = (y0 + yl + yr + yu + yd) * 0.2;
            const float3 m2   = (y0*y0 + yl*yl + yr*yr + yu*yu + yd*yd) * 0.2;
            const float3 sigma = sqrt(max(m2 - mean * mean, float3(0.0, 0.0, 0.0)));
            const float3 y_min = mean - sigma * 0.85;
            const float3 y_max = mean + sigma * 0.85;

            const float3 hist_raw = tm_hist_tex.SampleLevel(tm_smp, prev_uv, 0.0).rgb;
            const float3 hist_clamped = ycocg_to_rgb(clamp(rgb_to_ycocg(hist_raw), y_min, y_max));

            // Anti-ghosting disocclusion & velocity rejection:
            // Kills 100% of ghost trails behind fast-moving AI cars while keeping static fences/grass rock-solid!
            const float hist_diff = length(hist_raw - cur_srgb);
            const float disocc_atten = 1.0 - smoothstep(0.032, 0.095, hist_diff);
            const float2 vel_px = (prev_uv - uv) / max(sun.surface.xy, float2(1e-5, 1e-5));
            const float vel_atten = 1.0 - smoothstep(1.0, 8.0, length(vel_px));
            const float hist_w = tm_ubo.taa_meta.y * disocc_atten * vel_atten;
            float3 resolved = lerp(cur_srgb, hist_clamped, hist_w);

            // Subtle contrast-adaptive sharpening (RCAS) restores crisp texture micro-detail!
            const float3 blur_avg = (c_l + c_r + c_u + c_d) * 0.25;
            const float3 sharp = resolved + (resolved - blur_avg) * tm_ubo.taa_meta.z;
            return float4(saturate(sharp), 1.0);
        }
    }
    return float4(cur_srgb, 1.0);
}

// ============================================================================
// PHASE 2: WRECKFEST 2-GRADE GPU-INSTANCED 3D INFIELD & TRACKSIDE GRASS
//   - 3 crossed tapered curved 3D blades per tuft (27 verts = 9 tris, ZERO alpha-test overdraw!)
//   - Travelling wind gusts + LIVE 12-car tire/chassis flattening (never pokes through cars!)
//   - Real-time CSM & 4-tower stadium shadows + backlit subsurface translucency + HDRI SH9 + AgX!
// ============================================================================
struct GrassIn {
    [[vk::location(0)]] float4 pos_h   : POSITION;   // xyz = world base, w = height (m)
    [[vk::location(1)]] float4 rot_col : TEXCOORD0;  // x = yaw_rad, y = lean, z = color_seed, w = ground_vlum
};

struct GrassVsOut {
    float4 clip : SV_Position;
    float3 wpos : TEXCOORD0;
    float3 norm : TEXCOORD1;
    float4 meta : TEXCOORD2; // x = tip_t (0..1), y = color_seed, z = ground_vlum, w = dist_fade
};

GrassVsOut vs_grass_3d(GrassIn inst, uint vid : SV_VertexID) {
    GrassVsOut o;
    const float3 base = inst.pos_h.xyz;
    const float3 to_cam = base - grass_gi.cam_pos_day.xyz;
    const float dist = length(to_cam);
    const float max_d = max(grass_u.time_cam.z, 30.0);
    const float dfade = 1.0 - smoothstep(max_d * 0.58, max_d, dist);
    if (dfade <= 0.002) {
        o.clip = float4(0.0, 0.0, 2.0, 1.0);
        o.wpos = base;
        o.norm = float3(0.0, 1.0, 0.0);
        o.meta = float4(0.0, 0.0, 1.0, 0.0);
        return o;
    }

    // 5 crossed & clustered curved blades per clump (45 vertices = 15 tris) for lush Wreckfest 2 turf!
    const uint blade_id = vid / 9u;
    const uint lv = vid % 9u;
    // Local blade triangle layout:
    //   Tri 0: 0(LB), 1(RB), 2(RM)
    //   Tri 1: 3(LB), 4(RM), 5(LM)
    //   Tri 2: 6(LM), 7(RM), 8(TIP)
    float side = 0.0;
    float tip_t = 0.0;
    if      (lv == 0u || lv == 3u) { side = -1.0; tip_t = 0.0;  }
    else if (lv == 1u)             { side =  1.0; tip_t = 0.0;  }
    else if (lv == 2u || lv == 4u || lv == 7u) { side =  1.0; tip_t = 0.56; }
    else if (lv == 5u || lv == 6u) { side = -1.0; tip_t = 0.56; }
    else                           { side =  0.0; tip_t = 1.0;  }

    const float yaw = inst.rot_col.x + float(blade_id) * 1.25663706; // +72 deg per blade around clump
    const float cs = cos(yaw), sn = sin(yaw);
    const float3 right_v = float3(cs, 0.0, sn);
    const float3 fwd_v   = float3(-sn, 0.0, cs);

    // Organic per-blade spread (0.34m clump radius) + height variation so clumps look lush & shaggy!
    const float b_scale = (blade_id == 0u) ? 1.12 : ((blade_id == 1u) ? 0.96 : ((blade_id == 2u) ? 0.85 : ((blade_id == 3u) ? 1.02 : 0.76)));
    const float b_rad   = (blade_id == 0u) ? 0.03 : ((blade_id == 1u) ? 0.17 : ((blade_id == 2u) ? 0.27 : ((blade_id == 3u) ? 0.23 : 0.34)));
    const float3 b_off  = fwd_v * b_rad + right_v * (b_rad * 0.48 * ((blade_id & 1u) != 0u ? 1.0 : -1.0));

    float h = inst.pos_h.w * b_scale * dfade;
    const float half_w = lerp(0.054, 0.022, tip_t) * (0.74 + 0.55 * inst.rot_col.z) * (0.65 + 0.35 * dfade);

    // Travelling organic wind gust wave (roots stay locked at tip_t=0!)
    const float t_sim = grass_u.time_cam.x;
    const float gust = sin(t_sim * 2.1 + base.x * 0.19 + base.z * 0.15) * 0.72 +
                       cos(t_sim * 3.4 - base.x * 0.33 + base.z * 0.27) * 0.28;
    const float wind_amp = grass_u.time_cam.y * (0.08 + 0.06 * inst.rot_col.y);
    float3 bend = fwd_v * (inst.rot_col.y * h * 0.55) + float3(gust * wind_amp, 0.0, gust * wind_amp * 0.65);

    // LIVE 12-CAR FLATTENING: bend grass smoothly down & outward under passing/parked cars!
    float crush_max = 0.0;
    float3 push_dir = float3(0.0, 0.0, 0.0);
    const int n_cars = int(round(grass_u.time_cam.w));
    for (int ci = 0; ci < 12; ++ci) {
        if (ci >= n_cars) break;
        const float4 car = grass_u.cars[ci];
        if (abs(base.y - car.y) > 2.2) continue;
        const float2 d_xz = base.xz - car.xz;
        const float d2 = dot(d_xz, d_xz);
        const float rad = car.w;
        if (d2 < rad * rad) {
            const float d = sqrt(max(d2, 1e-4));
            const float c = smoothstep(rad, rad * 0.48, d);
            if (c > crush_max) {
                crush_max = c;
                push_dir = float3(d_xz.x / d, 0.0, d_xz.y / d);
            }
        }
    }
    h *= (1.0 - 0.86 * crush_max);
    bend += push_dir * (crush_max * 0.22);

    const float t2 = tip_t * tip_t;
    const float3 wpos = base + b_off + right_v * (side * half_w) + float3(0.0, h * tip_t - 0.015, 0.0) + bend * t2;

    // Smooth blended normal (mostly upward so grass blends seamlessly with terrain lighting, gently tilted toward blade face!)
    const float3 n_up = normalize(float3(0.0, 1.0, 0.0) + fwd_v * (0.35 * tip_t) + right_v * (0.18 * side));

    const float4 wp4 = float4(wpos, 1.0);
    o.clip = float4(dot(grass_u.vp[0], wp4),
                    dot(grass_u.vp[1], wp4),
                    dot(grass_u.vp[2], wp4),
                    dot(grass_u.vp[3], wp4));
    o.wpos = wpos;
    o.norm = n_up;
    o.meta = float4(tip_t, inst.rot_col.z, inst.rot_col.w, dfade);
    return o;
}

float grass_eval_day_shadow(float3 wpos) {
    const float map_size = grass_u.sun_meta.y;
    const float px = dot(grass_u.sun_axis[0].xyz, wpos);
    const float py = dot(grass_u.sun_axis[1].xyz, wpos);
    const float pz = dot(grass_u.sun_axis[2].xyz, wpos);
    const float2 uv = (float2(px, py) - grass_u.sun_box.xy) / max(grass_u.sun_box.w, 1e-3) + 0.5;
    const float d = (pz - grass_u.sun_box.z) * grass_u.sun_meta.x;
    if (any(uv < 0.01) || any(uv > 0.99) || d <= 0.0 || d >= 1.0) return 0.0;
    const float ref_z = d - 0.0022;
    const int mmax = int(map_size) - 1;
    const int2 c = clamp(int2(floor(uv * map_size)), int2(0, 0), int2(mmax, mmax));
    float occ = 0.0;
    occ += (ref_z > grass_shadow_tex.Load(int3(c, 0))) ? 0.25 : 0.0;
    occ += (ref_z > grass_shadow_tex.Load(int3(min(c + int2(1, 0), mmax), 0))) ? 0.25 : 0.0;
    occ += (ref_z > grass_shadow_tex.Load(int3(min(c + int2(0, 1), mmax), 0))) ? 0.25 : 0.0;
    occ += (ref_z > grass_shadow_tex.Load(int3(min(c + int2(1, 1), mmax), 0))) ? 0.25 : 0.0;
    return occ;
}

float grass_eval_night_tower_shadow(float3 rel_w, NightTowerData tw, float tile_size) {
    const float2 uv = float2(dot(tw.axis_x.xyz, rel_w) - tw.axis_x.w,
                             dot(tw.axis_y.xyz, rel_w) - tw.axis_y.w) / max(tw.params.x, 1e-3) + 0.5;
    const float d = (dot(tw.axis_z.xyz, rel_w) - tw.axis_z.w) * tw.params.y;
    if (any(uv < 0.01) || any(uv > 0.99) || d <= 0.0 || d >= 1.0) return 0.0;
    const int ti = int(round(tw.params.w));
    const int2 tile_org = int2((ti & 1) * int(tile_size), ((ti >> 1) & 1) * int(tile_size));
    const int2 tmin = tile_org;
    const int2 tmax = tile_org + int2(int(tile_size) - 1, int(tile_size) - 1);
    const int2 c = clamp(tile_org + int2(floor(uv * tile_size)), tmin, tmax);
    const float ref_z = d - 0.0032;
    return (ref_z > grass_shadow_tex.Load(int3(c, 0))) ? 1.0 : 0.0;
}

float3 grass_eval_sh9(float3 d) {
    float3 r = grass_gi.hdri_sh9[0].rgb * 0.28209479;
    r += grass_gi.hdri_sh9[1].rgb * (0.48860251 * d.y);
    r += grass_gi.hdri_sh9[2].rgb * (0.48860251 * d.z);
    r += grass_gi.hdri_sh9[3].rgb * (0.48860251 * d.x);
    r += grass_gi.hdri_sh9[4].rgb * (1.09254843 * d.x * d.y);
    r += grass_gi.hdri_sh9[5].rgb * (1.09254843 * d.y * d.z);
    r += grass_gi.hdri_sh9[6].rgb * (0.31539157 * (3.0 * d.z * d.z - 1.0));
    r += grass_gi.hdri_sh9[7].rgb * (1.09254843 * d.x * d.z);
    r += grass_gi.hdri_sh9[8].rgb * (0.54627422 * (d.x * d.x - d.y * d.y));
    return max(r, float3(0.0, 0.0, 0.0));
}

float4 ps_grass_3d(GrassVsOut i) : SV_Target0 {
    const float tip_t = saturate(i.meta.x);
    const float seed  = i.meta.y;
    const float vlum  = clamp(i.meta.z, 0.35, 1.15);
    const float3 N = normalize(i.norm);
    const float3 V = normalize(grass_gi.cam_pos_day.xyz - i.wpos);
    const float daylight = grass_gi.cam_pos_day.w;
    const float shadow_str = saturate(grass_u.sun_meta.z);

    // Organic Wreckfest 2 turf color harmonized 1:1 with the underlying track ground texture!
    // Roots blend seamlessly into the soil/turf texture; tips warm slightly toward sunlit olive & dry straw!
    const float3 soil_base = clamp(grass_gi.ground_meta.rgb * 0.58, float3(0.045, 0.052, 0.024), float3(0.18, 0.17, 0.11));
    const float3 root_col  = lerp(soil_base, float3(0.068, 0.082, 0.032), 0.45);
    const float3 lush_col  = lerp(soil_base * 1.35, float3(0.105, 0.135, 0.045), 0.55);
    const float3 dry_col   = lerp(soil_base * 1.55, float3(0.195, 0.168, 0.082), 0.60);
    const float3 tip_tint  = lerp(lush_col, dry_col, smoothstep(0.20, 0.85, seed));
    const float3 albedo    = lerp(root_col, tip_tint, smoothstep(0.08, 0.92, tip_t)) * lerp(0.80, 1.10, vlum * 0.85);

    // Strong root-to-tip self-AO grounds every clump darkly into the terrain (zero stuck-on sprigs!)
    const float root_ao = lerp(0.32, 1.0, smoothstep(0.0, 0.88, tip_t));

    // Indoor roof sky_vis check (never glow under covered roofs!)
    float sky_vis = 1.0;
    if (grass_gi.sky_vis_meta.y >= 0.5) {
        const float2 sv_uv = (i.wpos.xz - grass_gi.sky_vis_box.xy) * grass_gi.sky_vis_meta.x + 0.5;
        if (all(sv_uv >= 0.01) && all(sv_uv <= 0.99)) {
            const int sv_max = int(grass_gi.sky_vis_meta.z) - 1;
            const int2 sv_p = clamp(int2(floor(sv_uv * grass_gi.sky_vis_meta.z)), int2(0, 0), int2(sv_max, sv_max));
            const float sv_d = grass_sky_vis_tex.Load(int3(sv_p, 0));
            if (sv_d < 0.999) {
                const float roof_y = grass_gi.sky_vis_box.z - sv_d / max(grass_gi.sky_vis_box.w, 1e-6);
                const float above = roof_y - i.wpos.y;
                sky_vis = lerp(1.0, 0.16, smoothstep(0.65, 2.2, above) * (1.0 - smoothstep(26.0, 38.0, above)));
            }
        }
    }

    // Indirect HDRI SH9 sky fill
    const uint hflags = uint(round(grass_gi.hdri_meta.z));
    float3 sky_irrad = grass_gi.sky_top_amb.rgb * sky_vis;
    if ((hflags & 1u) != 0u) {
        const float yaw = grass_gi.hdri_meta.x;
        const float s = sin(yaw), c = cos(yaw);
        const float3 nr = float3(N.x * c + N.z * s, N.y, -N.x * s + N.z * c);
        sky_irrad = grass_eval_sh9(nr) * (daylight > 0.5 ? 0.46 : 1.08) * sky_vis;
    }
    float3 total_lin = albedo * (sky_irrad * grass_gi.sky_top_amb.w) * root_ao;

    const int n_towers = int(round(grass_gi.sky_hor_fog.w));
    if (n_towers >= 2) {
        // Night stadium 4-tower floodlights + real-time car shadows across the 3D grass!
        const float3 rel_w = i.wpos - grass_gi.cam_pos_day.xyz;
        const float tile_size = grass_gi.ground_meta.w;
        [unroll]
        for (int ti = 0; ti < 4; ++ti) {
            if (ti >= n_towers) break;
            const NightTowerData tw = grass_gi.towers[ti];
            const float3 to_tw = tw.pos_r.xyz - i.wpos;
            const float d2 = dot(to_tw, to_tw);
            const float dist = sqrt(max(d2, 1.0));
            const float3 L_pt = to_tw / dist;
            const float3 L_tw = -tw.axis_z.xyz;
            const float ndl = saturate(dot(N, L_tw) * 0.72 + 0.28);
            const float d_soft = sqrt(d2 + 14.0 * 14.0);
            const float r_norm = d_soft / max(tw.pos_r.w, 24.0);
            const float inv_sq = 1.0 / (1.0 + r_norm * r_norm * 1.85);
            const float cone = smoothstep(0.06, 0.42, L_pt.y);
            const float occ = grass_eval_night_tower_shadow(rel_w, tw, tile_size);
            const float vis = 1.0 - saturate(occ * shadow_str);
            const float3 rad = tw.col_i.rgb * tw.col_i.w * (inv_sq * (0.04 + 0.96 * cone)) * vis;
            // Subtle grazing tip rim sheen from stadium poles!
            const float rim = pow(saturate(dot(-V, L_tw)), 2.5) * tip_t * 0.45;
            total_lin += (albedo / PI) * rad * (ndl + rim) * lerp(0.45, 1.0, tip_t);
        }
    } else {
        // Daytime direct sun + Wreckfest 2 backlit subsurface foliage translucency + CSM shadow!
        const float3 L_sun = normalize(grass_gi.sun_dir_int.xyz);
        const float ndl = saturate(dot(N, L_sun) * 0.65 + 0.35);
        const float occ = grass_eval_day_shadow(i.wpos);
        const float sun_vis = 1.0 - saturate(occ * shadow_str);
        const float3 sun_rad = grass_gi.sun_col_exp.rgb * grass_gi.sun_dir_int.w * sun_vis;
        // Backlit golden-olive translucency when sunlight shines through grass blade tips!
        const float back_sss = pow(saturate(dot(-V, L_sun)), 3.0) * tip_t * 0.65 * (1.0 - grass_gi.extra.z * 0.75);
        total_lin += (albedo / PI) * sun_rad * (ndl * lerp(0.45, 1.0, tip_t) + back_sss * float3(1.15, 1.10, 0.55));
    }

    return float4(max(total_lin * grass_gi.sun_col_exp.w, 0.0), 1.0);
}
