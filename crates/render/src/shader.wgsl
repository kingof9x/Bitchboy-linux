// Draws one clip frame, letterboxed, over black.
//
// mode 0: plane 0 is RGB(A)
// mode 1: plane 0 is scaled YCoCg (HAP Q)
// mode 2: plane 0 is scaled YCoCg, plane 1 is alpha (HAP Q Alpha)
// mode 3: plane 0 is a single alpha channel (HAP Alpha-Only)
// mode 4: plane 0 is premultiplied RGBA (DXV with alpha)
// mode 5: plane 0 R is luma, plane 1 is half-size Co (R) and Cg (G) (DXV HQ)
// mode 6: as mode 5, with alpha in plane 0 G (DXV HQ with alpha)

struct Uniforms {
    // Half-size of the picture in clip space (1,1 = fill the output).
    scale: vec2<f32>,
    // Visible part of each plane (BC textures are padded to whole blocks).
    uv0: vec2<f32>,
    uv1: vec2<f32>,
    mode: u32,
    // Bit 0: layer output, keep premultiplied alpha.
    flags: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var plane0: texture_2d<f32>;
@group(0) @binding(2) var plane1: texture_2d<f32>;
@group(0) @binding(3) var samp: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VsOut {
    // Triangle strip corners: (0,0) (1,0) (0,1) (1,1), y down.
    let c = vec2<f32>(f32(i & 1u), f32(i >> 1u));
    var out: VsOut;
    out.pos = vec4<f32>((c.x * 2.0 - 1.0) * u.scale.x, (1.0 - c.y * 2.0) * u.scale.y, 0.0, 1.0);
    out.uv = c;
    return out;
}

fn ycocg_to_rgb(t: vec4<f32>) -> vec3<f32> {
    let c = t - vec4<f32>(0.50196078431373, 0.50196078431373, 0.0, 0.0);
    let scale = c.z * (255.0 / 8.0) + 1.0;
    let co = c.x / scale;
    let cg = c.y / scale;
    let y = t.w;
    return vec3<f32>(y + co - cg, y + cg, y - co - cg);
}

// Plain YCoCg with Co and Cg stored around 128/255 (DXV high quality).
fn planar_ycocg_to_rgb(y: f32, c: vec4<f32>) -> vec3<f32> {
    let co = c.r - 0.50196078431373;
    let cg = c.g - 0.50196078431373;
    return vec3<f32>(y + co - cg, y + cg, y - co - cg);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let a = textureSample(plane0, samp, in.uv * u.uv0);
    let b = textureSample(plane1, samp, in.uv * u.uv1);
    var rgb: vec3<f32>;
    var alpha = 1.0;
    switch u.mode {
        case 1u: { rgb = ycocg_to_rgb(a); }
        case 2u: { rgb = ycocg_to_rgb(a); alpha = b.r; }
        case 3u: { rgb = vec3<f32>(a.r); }
        case 4u: { rgb = a.rgb; }
        case 5u: { rgb = planar_ycocg_to_rgb(a.r, b); }
        case 6u: { rgb = planar_ycocg_to_rgb(a.r, b); alpha = a.g; }
        default: { rgb = a.rgb; alpha = a.a; }
    }
    let out = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)) * alpha;
    if (u.flags & 1u) != 0u {
        // Premultiplied: DXV with alpha is already, so its alpha comes from a.a.
        var a_out = alpha;
        if u.mode == 4u { a_out = a.a; }
        return vec4<f32>(out, a_out);
    }
    return vec4<f32>(out, 1.0);
}
