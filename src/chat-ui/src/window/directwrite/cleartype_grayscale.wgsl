@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let fg = in.color;
    var cov = textureSample(atlas_tex, atlas_sampler, in.uv).rgb;

    if u.is_high_contrast == 0u {
        cov = enhanced_coverage(cov, fg);
    }

    if u.is_srgb_target == 0u {
        let alpha_rgb = gamma_alpha(cov, fg);
        let alpha = dot(alpha_rgb, vec3<f32>(0.30, 0.59, 0.11));
        return vec4<f32>(fg.rgb * alpha, alpha);
    } else {
        let fg_lin = linear_from_srgb(fg.rgb);
        let alpha = dot(cov, vec3<f32>(0.30, 0.59, 0.11)) * fg.a;
        return vec4<f32>(fg_lin * alpha, alpha);
    }
}
