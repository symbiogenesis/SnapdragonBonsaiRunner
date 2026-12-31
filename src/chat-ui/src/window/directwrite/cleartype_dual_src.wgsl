struct DualSrcOut {
    @location(0) @blend_src(0) src0: vec4<f32>,
    @location(0) @blend_src(1) src1: vec4<f32>,
};

@fragment
fn fs_main(in: VertexOut) -> DualSrcOut {
    let fg = in.color;
    var cov = textureSample(atlas_tex, atlas_sampler, in.uv).rgb;

    if u.is_high_contrast == 0u {
        let luma_cov = dot(cov, vec3<f32>(0.30, 0.59, 0.11));
        cov = mix(vec3<f32>(luma_cov), cov, u.clear_type_level);
        cov = enhanced_coverage(cov, fg);
    }

    var out: DualSrcOut;
    if u.is_srgb_target == 0u {
        let alpha = gamma_alpha(cov, fg);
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
