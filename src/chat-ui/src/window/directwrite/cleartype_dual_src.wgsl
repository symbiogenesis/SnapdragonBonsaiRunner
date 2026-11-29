enable dual_source_blending;

struct Uniforms {
    screen_size_px: vec2<f32>,
    inv_atlas_size: vec2<f32>,
    inv_gamma: f32,
    enhanced_contrast: f32,
    clear_type_level: f32,
    is_srgb_target: u32,
    is_high_contrast: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(1) @binding(0) var atlas_tex: texture_2d<f32>;
@group(1) @binding(1) var atlas_sampler: sampler;

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
};

struct DualSrcOut {
    @location(0) @blend_src(0) src0: vec4<f32>,
    @location(0) @blend_src(1) src1: vec4<f32>,
};

fn unpack_rgba8(color_u32: u32) -> vec4<f32> {
    return vec4<f32>(
        f32(color_u32 & 255u),
        f32((color_u32 >> 8u) & 255u),
        f32((color_u32 >> 16u) & 255u),
        f32((color_u32 >> 24u) & 255u),
    ) / 255.0;
}

fn linear_from_srgb(srgb: vec3<f32>) -> vec3<f32> {
    let cutoff = srgb <= vec3<f32>(0.04045);
    let lower = srgb / vec3<f32>(12.92);
    let higher = pow((srgb + vec3<f32>(0.055)) / vec3<f32>(1.055), vec3<f32>(2.4));
    return select(higher, lower, cutoff);
}

@vertex
fn vs_main(
    @location(0) pos_px: vec2<f32>,
    @location(1) in_uv: vec2<f32>,
    @location(2) color_u32: u32,
) -> VertexOut {
    var out: VertexOut;
    let ndc = vec2<f32>(
        2.0 * pos_px.x / u.screen_size_px.x - 1.0,
        1.0 - 2.0 * pos_px.y / u.screen_size_px.y,
    );
    out.clip_pos = vec4<f32>(ndc, 0.0, 1.0);
    out.uv = in_uv * u.inv_atlas_size;
    out.color = unpack_rgba8(color_u32);
    return out;
}

@fragment
fn fs_main(in: VertexOut) -> DualSrcOut {
    let fg = in.color;
    var cov = textureSample(atlas_tex, atlas_sampler, in.uv).rgb;

    if u.is_high_contrast == 0u {
        let luma_cov = dot(cov, vec3<f32>(0.30, 0.59, 0.11));
        cov = mix(vec3<f32>(luma_cov), cov, u.clear_type_level);
        let fg_luma = dot(fg.rgb, vec3<f32>(0.30, 0.59, 0.11));
        let k = u.enhanced_contrast * mix(1.0, 0.55, fg_luma);
        cov = cov * (k + 1.0) / (k * cov + 1.0);
    }

    var out: DualSrcOut;
    if u.is_srgb_target == 0u {
        let a_dark = vec3<f32>(1.0) - pow(max(vec3<f32>(0.0), vec3<f32>(1.0) - cov), vec3<f32>(u.inv_gamma));
        let a_light = pow(max(vec3<f32>(0.0), cov), vec3<f32>(u.inv_gamma));
        let alpha = mix(a_dark, a_light, fg.rgb) * fg.a;
        let max_a = max(alpha.r, max(alpha.g, alpha.b));
        out.src0 = vec4<f32>(fg.rgb * alpha, max_a);
        out.src1 = vec4<f32>(alpha, max_a);
    } else {
        let fg_lin = linear_from_srgb(fg.rgb);
        let alpha = cov * fg.a;
        let max_a = max(alpha.r, max(alpha.g, alpha.b));
        out.src0 = vec4<f32>(fg_lin * alpha, max_a);
        out.src1 = vec4<f32>(alpha, max_a);
    }
    return out;
}
