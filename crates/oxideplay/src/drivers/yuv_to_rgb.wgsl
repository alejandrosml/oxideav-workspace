// Planar YUV → RGB for every subsampling and bit depth.
//
// The three planes are separate single-channel textures at their own
// size; `textureSample` with linear filtering handles the chroma
// upsampling. The range, matrix and bit depth are folded into one 3×4
// matrix on the CPU (see `yuv_color.rs`), so the shader has no
// per-format branches.
//
// The vertex stage maps the full-screen triangle's UV coords into the
// range 0..1 over the *letterboxed content rectangle* inside the
// viewport. Regions outside the rectangle are flagged so the fragment
// stage can emit black bars (pillar or letter, depending on the
// aspect-ratio mismatch between content and surface).

struct Uniforms {
    // content_scale.xy = scale factor applied to uv to move from
    //   full-viewport space into [0,1]-over-content space.
    // content_scale.zw = offset so the scaled rectangle is centered.
    content_scale: vec4<f32>,
    // chroma_scale.xy = share of the chroma planes the picture covers:
    //   below 1 when an odd luma size rounds the chroma grid up.
    chroma_scale: vec4<f32>,
    // Rows of the (y, cb, cr, 1) → R / G / B matrix.
    to_r: vec4<f32>,
    to_g: vec4<f32>,
    to_b: vec4<f32>,
}

@group(0) @binding(0) var y_tex: texture_2d<f32>;
@group(0) @binding(1) var u_tex: texture_2d<f32>;
@group(0) @binding(2) var v_tex: texture_2d<f32>;
@group(0) @binding(3) var samp:  sampler;
@group(0) @binding(4) var<uniform> uni: Uniforms;

struct VsOut {
    @builtin(position) pos:      vec4<f32>,
    @location(0)       viewport: vec2<f32>,  // 0..1 over the window
}

// Full-screen triangle — three vertices covering the clip-space
// square. Vertex index 0 → (-1,+1), 1 → (+3,+1), 2 → (-1,-3).
// Viewport-space UVs are (0,0)..(2,2); fragments outside (0..1) get
// clipped naturally by the window.
@vertex
fn vs(@builtin(vertex_index) i: u32) -> VsOut {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    var o: VsOut;
    o.pos      = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    o.viewport = vec2<f32>(x, y);
    return o;
}

@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    let uv = content_uv(in);
    let chroma_uv = uv * uni.chroma_scale.xy;
    let chroma = vec2<f32>(
        textureSample(u_tex, samp, chroma_uv).r,
        textureSample(v_tex, samp, chroma_uv).r,
    );
    return shade(uv, textureSample(y_tex, samp, uv).r, chroma);
}

// Cb and Cr interleaved in one two-channel texture, bound as `u_tex`.
@fragment
fn fs_interleaved(in: VsOut) -> @location(0) vec4<f32> {
    let uv = content_uv(in);
    let chroma = textureSample(u_tex, samp, uv * uni.chroma_scale.xy).rg;
    return shade(uv, textureSample(y_tex, samp, uv).r, chroma);
}

// Viewport coords to content-texture coords, centered.
fn content_uv(in: VsOut) -> vec2<f32> {
    return (in.viewport - uni.content_scale.zw) * uni.content_scale.xy;
}

fn shade(uv: vec2<f32>, luma: f32, chroma: vec2<f32>) -> vec4<f32> {
    let yuv = vec4<f32>(luma, chroma, 1.0);
    // Bars: outside the letterboxed rectangle → opaque black.
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    return vec4<f32>(dot(uni.to_r, yuv), dot(uni.to_g, yuv), dot(uni.to_b, yuv), 1.0);
}
