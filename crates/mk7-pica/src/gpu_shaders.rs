//! Pure-Rust SPIR-V generator (`rspirv`) for the AOT Vulkan PICA200 6-stage TEV pipeline.
//!
//! Emits:
//! - `emit_passthrough_vs_spirv()`: clip-space `(vec4 pos, vec4 color, vec2 uv)` vertex shader.
//! - `emit_tev6_fs_spirv()`: full 6-stage PICA200 TEV fragment shader with alpha test,
//!   combiner buffer updates, constant colors, and hardware-sampled `tex0`.

use rspirv::binary::Assemble;
use rspirv::dr::Builder;
use spirv::{
    BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, MemoryModel, StorageClass,
    Word,
};

fn new_builder() -> Builder {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.memory_model(spirv::AddressingModel::Logical, MemoryModel::GLSL450);
    b
}

/// Emit a pass-through Vulkan vertex shader for pre-shaded PICA200 vertices.
///
/// Inputs:
/// - `location = 0`: `vec4 pos` (clip space: `[cx * w, cy * w, cz * w, w]`)
/// - `location = 1`: `vec4 color`
/// - `location = 2`: `vec2 uv` (already V-flipped for Vulkan `OriginUpperLeft`)
pub fn emit_passthrough_vs_spirv() -> Vec<u32> {
    let mut b = new_builder();
    let void_ty = b.type_void();
    let fn_ty = b.type_function(void_ty, vec![]);
    let f32_ty = b.type_float(32);
    let vec4_ty = b.type_vector(f32_ty, 4);
    let vec2_ty = b.type_vector(f32_ty, 2);

    let ptr_in_v4 = b.type_pointer(None, StorageClass::Input, vec4_ty);
    let ptr_in_v2 = b.type_pointer(None, StorageClass::Input, vec2_ty);
    let ptr_out_v4 = b.type_pointer(None, StorageClass::Output, vec4_ty);
    let ptr_out_v2 = b.type_pointer(None, StorageClass::Output, vec2_ty);

    let in_pos = b.variable(ptr_in_v4, None, StorageClass::Input, None);
    b.decorate(in_pos, Decoration::Location, [0u32.into()]);
    let in_col = b.variable(ptr_in_v4, None, StorageClass::Input, None);
    b.decorate(in_col, Decoration::Location, [1u32.into()]);
    let in_uv = b.variable(ptr_in_v2, None, StorageClass::Input, None);
    b.decorate(in_uv, Decoration::Location, [2u32.into()]);
    let in_uv1 = b.variable(ptr_in_v2, None, StorageClass::Input, None);
    b.decorate(in_uv1, Decoration::Location, [3u32.into()]);
    let in_uv2 = b.variable(ptr_in_v2, None, StorageClass::Input, None);
    b.decorate(in_uv2, Decoration::Location, [4u32.into()]);

    let out_pos = b.variable(ptr_out_v4, None, StorageClass::Output, None);
    b.decorate(out_pos, Decoration::BuiltIn, [BuiltIn::Position.into()]);
    let out_col = b.variable(ptr_out_v4, None, StorageClass::Output, None);
    b.decorate(out_col, Decoration::Location, [0u32.into()]);
    let out_uv = b.variable(ptr_out_v2, None, StorageClass::Output, None);
    b.decorate(out_uv, Decoration::Location, [1u32.into()]);
    let out_uv1 = b.variable(ptr_out_v2, None, StorageClass::Output, None);
    b.decorate(out_uv1, Decoration::Location, [2u32.into()]);
    let out_uv2 = b.variable(ptr_out_v2, None, StorageClass::Output, None);
    b.decorate(out_uv2, Decoration::Location, [3u32.into()]);

    let func = b
        .begin_function(void_ty, None, spirv::FunctionControl::NONE, fn_ty)
        .unwrap();
    b.begin_block(None).unwrap();
    let p = b.load(vec4_ty, None, in_pos, None, vec![]).unwrap();
    let c = b.load(vec4_ty, None, in_col, None, vec![]).unwrap();
    let u = b.load(vec2_ty, None, in_uv, None, vec![]).unwrap();
    let u1 = b.load(vec2_ty, None, in_uv1, None, vec![]).unwrap();
    let u2 = b.load(vec2_ty, None, in_uv2, None, vec![]).unwrap();
    b.store(out_pos, p, None, vec![]).unwrap();
    b.store(out_col, c, None, vec![]).unwrap();
    b.store(out_uv, u, None, vec![]).unwrap();
    b.store(out_uv1, u1, None, vec![]).unwrap();
    b.store(out_uv2, u2, None, vec![]).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    b.entry_point(
        ExecutionModel::Vertex,
        func,
        "main",
        vec![in_pos, in_col, in_uv, in_uv1, in_uv2, out_pos, out_col, out_uv, out_uv1, out_uv2],
    );
    b.module().assemble()
}

/// Emit a full 6-stage PICA200 TEV fragment shader matching `raster.rs` semantics.
///
/// Descriptor set 0:
/// - `binding = 0`: `UNIFORM_BUFFER_DYNAMIC` matching `TevGpuUniforms` (240 B, padded to 256 B):
///   - `uvec4 stage_regs[6]` (`src, op, comb, scale`)
///   - `vec4  konsts[6]`
///   - `vec4  buf_init`
///   - `uvec4 misc` (`buf_reg, tex_enabled, alpha_test_enable, 0`)
///   - `vec4  misc_f` (`alpha_ref, 0, 0, 0`)
/// - `binding = 1`: `COMBINED_IMAGE_SAMPLER` (`tex0`, or 1x1 white fallback when untextured)
pub fn emit_tev6_fs_spirv() -> Vec<u32> {
    let mut b = new_builder();
    let glsl = b.ext_inst_import("GLSL.std.450");

    let void_ty = b.type_void();
    let fn_ty = b.type_function(void_ty, vec![]);
    let bool_ty = b.type_bool();
    let f32_ty = b.type_float(32);
    let u32_ty = b.type_int(32, 0);
    let vec2_ty = b.type_vector(f32_ty, 2);
    let vec3_ty = b.type_vector(f32_ty, 3);
    let vec4_ty = b.type_vector(f32_ty, 4);
    let bvec3_ty = b.type_vector(bool_ty, 3);
    let bvec4_ty = b.type_vector(bool_ty, 4);
    let uvec4_ty = b.type_vector(u32_ty, 4);

    let len_6 = b.constant_bit32(u32_ty, 6);
    let arr_u4_6 = b.type_array(uvec4_ty, len_6);
    b.decorate(arr_u4_6, Decoration::ArrayStride, [16u32.into()]);
    let arr_v4_6 = b.type_array(vec4_ty, len_6);
    b.decorate(arr_v4_6, Decoration::ArrayStride, [16u32.into()]);

    let ubo_ty = b.type_struct(vec![arr_u4_6, arr_v4_6, vec4_ty, uvec4_ty, vec4_ty]);
    b.decorate(ubo_ty, Decoration::Block, []);
    b.member_decorate(ubo_ty, 0, Decoration::Offset, [0u32.into()]);
    b.member_decorate(ubo_ty, 1, Decoration::Offset, [96u32.into()]);
    b.member_decorate(ubo_ty, 2, Decoration::Offset, [192u32.into()]);
    b.member_decorate(ubo_ty, 3, Decoration::Offset, [208u32.into()]);
    b.member_decorate(ubo_ty, 4, Decoration::Offset, [224u32.into()]);

    let ptr_ubo = b.type_pointer(None, StorageClass::Uniform, ubo_ty);
    let ptr_ubo_u4 = b.type_pointer(None, StorageClass::Uniform, uvec4_ty);
    let ptr_ubo_v4 = b.type_pointer(None, StorageClass::Uniform, vec4_ty);
    let ubo = b.variable(ptr_ubo, None, StorageClass::Uniform, None);
    b.decorate(ubo, Decoration::DescriptorSet, [0u32.into()]);
    b.decorate(ubo, Decoration::Binding, [0u32.into()]);

    let img_ty = b.type_image(
        f32_ty,
        spirv::Dim::Dim2D,
        0,
        0,
        0,
        1,
        spirv::ImageFormat::Unknown,
        None,
    );
    let samp_img_ty = b.type_sampled_image(img_ty);
    let ptr_samp = b.type_pointer(None, StorageClass::UniformConstant, samp_img_ty);
    let tex0_var = b.variable(ptr_samp, None, StorageClass::UniformConstant, None);
    b.decorate(tex0_var, Decoration::DescriptorSet, [0u32.into()]);
    b.decorate(tex0_var, Decoration::Binding, [1u32.into()]);
    let tex1_var = b.variable(ptr_samp, None, StorageClass::UniformConstant, None);
    b.decorate(tex1_var, Decoration::DescriptorSet, [1u32.into()]);
    b.decorate(tex1_var, Decoration::Binding, [0u32.into()]);
    let tex2_var = b.variable(ptr_samp, None, StorageClass::UniformConstant, None);
    b.decorate(tex2_var, Decoration::DescriptorSet, [2u32.into()]);
    b.decorate(tex2_var, Decoration::Binding, [0u32.into()]);

    let ptr_in_v4 = b.type_pointer(None, StorageClass::Input, vec4_ty);
    let ptr_in_v2 = b.type_pointer(None, StorageClass::Input, vec2_ty);
    let ptr_out_v4 = b.type_pointer(None, StorageClass::Output, vec4_ty);

    let in_col = b.variable(ptr_in_v4, None, StorageClass::Input, None);
    b.decorate(in_col, Decoration::Location, [0u32.into()]);
    let in_uv = b.variable(ptr_in_v2, None, StorageClass::Input, None);
    b.decorate(in_uv, Decoration::Location, [1u32.into()]);
    let in_uv1 = b.variable(ptr_in_v2, None, StorageClass::Input, None);
    b.decorate(in_uv1, Decoration::Location, [2u32.into()]);
    let in_uv2 = b.variable(ptr_in_v2, None, StorageClass::Input, None);
    b.decorate(in_uv2, Decoration::Location, [3u32.into()]);
    let out_frag = b.variable(ptr_out_v4, None, StorageClass::Output, None);
    b.decorate(out_frag, Decoration::Location, [0u32.into()]);

    let func = b
        .begin_function(void_ty, None, spirv::FunctionControl::NONE, fn_ty)
        .unwrap();
    b.begin_block(None).unwrap();

    // Constants
    let c0_u = b.constant_bit32(u32_ty, 0);
    let c1_u = b.constant_bit32(u32_ty, 1);
    let c2_u = b.constant_bit32(u32_ty, 2);
    let c3_u = b.constant_bit32(u32_ty, 3);
    let c4_u = b.constant_bit32(u32_ty, 4);
    let c5_u = b.constant_bit32(u32_ty, 5);
    let c6_u = b.constant_bit32(u32_ty, 6);
    let c7_u = b.constant_bit32(u32_ty, 7);
    let c8_u = b.constant_bit32(u32_ty, 8);
    let c9_u = b.constant_bit32(u32_ty, 9);
    let c12_u = b.constant_bit32(u32_ty, 12);
    let c13_u = b.constant_bit32(u32_ty, 13);
    let c14_u = b.constant_bit32(u32_ty, 14);
    let c15_u = b.constant_bit32(u32_ty, 15);
    let c16_u = b.constant_bit32(u32_ty, 16);
    let c20_u = b.constant_bit32(u32_ty, 20);
    let c24_u = b.constant_bit32(u32_ty, 24);
    let c_idx_u = [c0_u, c1_u, c2_u, c3_u, c4_u, c5_u];

    let f0 = b.constant_bit32(f32_ty, 0.0f32.to_bits());
    let f01 = b.constant_bit32(f32_ty, 0.1f32.to_bits());
    let f05 = b.constant_bit32(f32_ty, 0.5f32.to_bits());
    let f09 = b.constant_bit32(f32_ty, 0.9f32.to_bits());
    let f1 = b.constant_bit32(f32_ty, 1.0f32.to_bits());
    let f2 = b.constant_bit32(f32_ty, 2.0f32.to_bits());
    let f4 = b.constant_bit32(f32_ty, 4.0f32.to_bits());
    let v3_zero = b.constant_composite(vec3_ty, vec![f0, f0, f0]);
    let v3_half = b.constant_composite(vec3_ty, vec![f05, f05, f05]);
    let v3_one = b.constant_composite(vec3_ty, vec![f1, f1, f1]);
    let v4_one = b.constant_composite(vec4_ty, vec![f1, f1, f1, f1]);
    let v4_lprim = b.constant_composite(vec4_ty, vec![f09, f09, f09, f1]);
    let v4_lsec = b.constant_composite(vec4_ty, vec![f01, f01, f01, f1]);

    // Load inputs & sample tex0 (always safe because fallback 1x1 white is bound).
    let prim_raw = b.load(vec4_ty, None, in_col, None, vec![]).unwrap();
    let v4_zero = b.constant_composite(vec4_ty, vec![f0, f0, f0, f0]);
    let prim = b
        .ext_inst(vec4_ty, None, glsl, 43 /* FClamp */, vec![prim_raw.into(), v4_zero.into(), v4_one.into()])
        .unwrap();
    let uv = b.load(vec2_ty, None, in_uv, None, vec![]).unwrap();
    let uv1 = b.load(vec2_ty, None, in_uv1, None, vec![]).unwrap();
    let uv2 = b.load(vec2_ty, None, in_uv2, None, vec![]).unwrap();
    let p_misc = b.access_chain(ptr_ubo_u4, None, ubo, vec![c3_u]).unwrap();
    let misc = b.load(uvec4_ty, None, p_misc, None, vec![]).unwrap();
    let buf_reg = b.composite_extract(u32_ty, None, misc, vec![0]).unwrap();
    let tex_en_u = b.composite_extract(u32_ty, None, misc, vec![1]).unwrap();
    let at_pack_u = b.composite_extract(u32_ty, None, misc, vec![2]).unwrap();
    let at_en_u = b.bitwise_and(u32_ty, None, at_pack_u, c1_u).unwrap();
    let at_func_s = b.shift_right_logical(u32_ty, None, at_pack_u, c1_u).unwrap();
    let at_func_u = b.bitwise_and(u32_ty, None, at_func_s, c7_u).unwrap();
    let light_en_u = b.composite_extract(u32_ty, None, misc, vec![3]).unwrap();
    let light_en_b = b.i_not_equal(bool_ty, None, light_en_u, c0_u).unwrap();
    let light_en_b4 = b
        .composite_construct(bvec4_ty, None, vec![light_en_b, light_en_b, light_en_b, light_en_b])
        .unwrap();
    let tex0_en_m = b.bitwise_and(u32_ty, None, tex_en_u, c1_u).unwrap();
    let tex_en_b = b.i_not_equal(bool_ty, None, tex0_en_m, c0_u).unwrap();
    let tex1_en_m = b.bitwise_and(u32_ty, None, tex_en_u, c2_u).unwrap();
    let tex1_en_b = b.i_not_equal(bool_ty, None, tex1_en_m, c0_u).unwrap();
    let tex2_en_m = b.bitwise_and(u32_ty, None, tex_en_u, c4_u).unwrap();
    let tex2_en_b = b.i_not_equal(bool_ty, None, tex2_en_m, c0_u).unwrap();

    // Dynamically-uniform branches skip texture fetches entirely when tex0/tex1/tex2 are disabled.
    let t0_entry_blk = b.selected_block().map(|i| b.module_ref().functions.last().unwrap().blocks[i].label.as_ref().unwrap().result_id.unwrap()).unwrap();
    let t0_then_blk = b.id();
    let t0_merge_blk = b.id();
    b.selection_merge(t0_merge_blk, spirv::SelectionControl::NONE).unwrap();
    b.branch_conditional(tex_en_b, t0_then_blk, t0_merge_blk, vec![]).unwrap();
    b.begin_block(Some(t0_then_blk)).unwrap();
    let samp = b.load(samp_img_ty, None, tex0_var, None, vec![]).unwrap();
    let t0_raw = b
        .image_sample_implicit_lod(vec4_ty, None, samp, uv, None, vec![])
        .unwrap();
    b.branch(t0_merge_blk).unwrap();
    b.begin_block(Some(t0_merge_blk)).unwrap();
    let t0 = b.phi(vec4_ty, None, vec![(t0_raw, t0_then_blk), (v4_one, t0_entry_blk)]).unwrap();

    let t1_then_blk = b.id();
    let t1_merge_blk = b.id();
    b.selection_merge(t1_merge_blk, spirv::SelectionControl::NONE).unwrap();
    b.branch_conditional(tex1_en_b, t1_then_blk, t1_merge_blk, vec![]).unwrap();
    b.begin_block(Some(t1_then_blk)).unwrap();
    let samp1 = b.load(samp_img_ty, None, tex1_var, None, vec![]).unwrap();
    let t1_raw = b
        .image_sample_implicit_lod(vec4_ty, None, samp1, uv1, None, vec![])
        .unwrap();
    b.branch(t1_merge_blk).unwrap();
    b.begin_block(Some(t1_merge_blk)).unwrap();
    let t1 = b.phi(vec4_ty, None, vec![(t1_raw, t1_then_blk), (v4_one, t0_merge_blk)]).unwrap();

    let t2_then_blk = b.id();
    let t2_merge_blk = b.id();
    b.selection_merge(t2_merge_blk, spirv::SelectionControl::NONE).unwrap();
    b.branch_conditional(tex2_en_b, t2_then_blk, t2_merge_blk, vec![]).unwrap();
    b.begin_block(Some(t2_then_blk)).unwrap();
    let samp2 = b.load(samp_img_ty, None, tex2_var, None, vec![]).unwrap();
    let t2_raw = b
        .image_sample_implicit_lod(vec4_ty, None, samp2, uv2, None, vec![])
        .unwrap();
    b.branch(t2_merge_blk).unwrap();
    b.begin_block(Some(t2_merge_blk)).unwrap();
    let t2 = b.phi(vec4_ty, None, vec![(t2_raw, t2_then_blk), (v4_one, t1_merge_blk)]).unwrap();

    let p_buf_init = b.access_chain(ptr_ubo_v4, None, ubo, vec![c2_u]).unwrap();
    let mut prev_buf = b.load(vec4_ty, None, p_buf_init, None, vec![]).unwrap();
    let mut pending_buf = prev_buf;
    let mut cur_c = prim;

    let clamp_v3 = |b: &mut Builder, x: Word| -> Word {
        b.ext_inst(vec3_ty, None, glsl, 43 /* FClamp */, vec![x.into(), v3_zero.into(), v3_one.into()])
            .unwrap()
    };
    let clamp_f = |b: &mut Builder, x: Word| -> Word {
        b.ext_inst(f32_ty, None, glsl, 43 /* FClamp */, vec![x.into(), f0.into(), f1.into()])
            .unwrap()
    };
    let splat_b3 = |b: &mut Builder, cond: Word| -> Word {
        b.composite_construct(bvec3_ty, None, vec![cond, cond, cond]).unwrap()
    };
    let splat_b4 = |b: &mut Builder, cond: Word| -> Word {
        b.composite_construct(bvec4_ty, None, vec![cond, cond, cond, cond])
            .unwrap()
    };
    let frag_p = b.select(vec4_ty, None, light_en_b4, v4_lprim, prim).unwrap();
    let frag_s = b.select(vec4_ty, None, light_en_b4, v4_lsec, prim).unwrap();
    let pick_src = |b: &mut Builder, id: Word, prim: Word, t0: Word, t1: Word, t2: Word, prev: Word, pbuf: Word, konst: Word| -> Word {
        let is_prim = b.i_equal(bool_ty, None, id, c0_u).unwrap();
        let is_fp = b.i_equal(bool_ty, None, id, c1_u).unwrap();
        let is_fs = b.i_equal(bool_ty, None, id, c2_u).unwrap();
        let is_t0 = b.i_equal(bool_ty, None, id, c3_u).unwrap();
        let is_t1 = b.i_equal(bool_ty, None, id, c4_u).unwrap();
        let is_t2 = b.i_equal(bool_ty, None, id, c5_u).unwrap();
        let is_buf = b.i_equal(bool_ty, None, id, c13_u).unwrap();
        let is_k = b.i_equal(bool_ty, None, id, c14_u).unwrap();
        let m_prim = splat_b4(b, is_prim);
        let m_fp = splat_b4(b, is_fp);
        let m_fs = splat_b4(b, is_fs);
        let m_t0 = splat_b4(b, is_t0);
        let m_t1 = splat_b4(b, is_t1);
        let m_t2 = splat_b4(b, is_t2);
        let m_buf = splat_b4(b, is_buf);
        let m_k = splat_b4(b, is_k);
        let r = b.select(vec4_ty, None, m_k, konst, prev).unwrap();
        let r = b.select(vec4_ty, None, m_buf, pbuf, r).unwrap();
        let r = b.select(vec4_ty, None, m_t2, t2, r).unwrap();
        let r = b.select(vec4_ty, None, m_t1, t1, r).unwrap();
        let r = b.select(vec4_ty, None, m_t0, t0, r).unwrap();
        let r = b.select(vec4_ty, None, m_fs, frag_s, r).unwrap();
        let r = b.select(vec4_ty, None, m_fp, frag_p, r).unwrap();
        b.select(vec4_ty, None, m_prim, prim, r).unwrap()
    };
    let op_rgb = |b: &mut Builder, op: Word, v: Word| -> Word {
        let rgb = b.vector_shuffle(vec3_ty, None, v, v, vec![0, 1, 2]).unwrap();
        let a = b.composite_extract(f32_ty, None, v, vec![3]).unwrap();
        let r = b.composite_extract(f32_ty, None, v, vec![0]).unwrap();
        let g = b.composite_extract(f32_ty, None, v, vec![1]).unwrap();
        let bl = b.composite_extract(f32_ty, None, v, vec![2]).unwrap();
        let va = b.composite_construct(vec3_ty, None, vec![a, a, a]).unwrap();
        let vr = b.composite_construct(vec3_ty, None, vec![r, r, r]).unwrap();
        let vg = b.composite_construct(vec3_ty, None, vec![g, g, g]).unwrap();
        let vb = b.composite_construct(vec3_ty, None, vec![bl, bl, bl]).unwrap();
        let inv_rgb = b.f_sub(vec3_ty, None, v3_one, rgb).unwrap();
        let inv_a = b.f_sub(vec3_ty, None, v3_one, va).unwrap();
        let inv_r = b.f_sub(vec3_ty, None, v3_one, vr).unwrap();
        let inv_g = b.f_sub(vec3_ty, None, v3_one, vg).unwrap();
        let inv_b = b.f_sub(vec3_ty, None, v3_one, vb).unwrap();
        let mut out = rgb;
        for (cid, val) in [
            (c1_u, inv_rgb),
            (c2_u, va),
            (c3_u, inv_a),
            (c4_u, vr),
            (c5_u, inv_r),
            (c6_u, vg),
            (c7_u, inv_g),
            (c8_u, vb),
            (c9_u, inv_b),
        ] {
            let eq = b.i_equal(bool_ty, None, op, cid).unwrap();
            let m = splat_b3(b, eq);
            out = b.select(vec3_ty, None, m, val, out).unwrap();
        }
        out
    };
    let op_a = |b: &mut Builder, op: Word, v: Word| -> Word {
        let a = b.composite_extract(f32_ty, None, v, vec![3]).unwrap();
        let r = b.composite_extract(f32_ty, None, v, vec![0]).unwrap();
        let g = b.composite_extract(f32_ty, None, v, vec![1]).unwrap();
        let bl = b.composite_extract(f32_ty, None, v, vec![2]).unwrap();
        let inv_a = b.f_sub(f32_ty, None, f1, a).unwrap();
        let inv_r = b.f_sub(f32_ty, None, f1, r).unwrap();
        let inv_g = b.f_sub(f32_ty, None, f1, g).unwrap();
        let inv_b = b.f_sub(f32_ty, None, f1, bl).unwrap();
        let mut out = a;
        for (cid, val) in [
            (c1_u, inv_a),
            (c2_u, r),
            (c3_u, inv_r),
            (c4_u, g),
            (c5_u, inv_g),
            (c6_u, bl),
            (c7_u, inv_b),
        ] {
            let eq = b.i_equal(bool_ty, None, op, cid).unwrap();
            out = b.select(f32_ty, None, eq, val, out).unwrap();
        }
        out
    };
    let combine_v3 = |b: &mut Builder, func_id: Word, x: Word, y: Word, z: Word| -> Word {
        let mul = b.f_mul(vec3_ty, None, x, y).unwrap();
        let sum = b.f_add(vec3_ty, None, x, y).unwrap();
        let add = clamp_v3(b, sum);
        let sum_h = b.f_sub(vec3_ty, None, sum, v3_half).unwrap();
        let adds = clamp_v3(b, sum_h);
        let one_m_z = b.f_sub(vec3_ty, None, v3_one, z).unwrap();
        let xz = b.f_mul(vec3_ty, None, x, z).unwrap();
        let yomz = b.f_mul(vec3_ty, None, y, one_m_z).unwrap();
        let lsum = b.f_add(vec3_ty, None, xz, yomz).unwrap();
        let lerp = clamp_v3(b, lsum);
        let diff = b.f_sub(vec3_ty, None, x, y).unwrap();
        let sub = clamp_v3(b, diff);
        // PICA200 DOT3: 4.0 * dot(x - 0.5, y - 0.5), clamped to [0, 1]
        let xh = b.f_sub(vec3_ty, None, x, v3_half).unwrap();
        let yh = b.f_sub(vec3_ty, None, y, v3_half).unwrap();
        let dxy = b.dot(f32_ty, None, xh, yh).unwrap();
        let d4 = b.f_mul(f32_ty, None, f4, dxy).unwrap();
        let d4c = clamp_f(b, d4);
        let dot3 = b.composite_construct(vec3_ty, None, vec![d4c, d4c, d4c]).unwrap();
        let ma = b.f_add(vec3_ty, None, mul, z).unwrap();
        let madd = clamp_v3(b, ma);
        let am = b.f_mul(vec3_ty, None, sum, z).unwrap();
        let addm = clamp_v3(b, am);
        let mut out = x;
        for (cid, val) in [
            (c1_u, mul),
            (c2_u, add),
            (c3_u, adds),
            (c4_u, lerp),
            (c5_u, sub),
            (c6_u, dot3),
            (c7_u, dot3),
            (c8_u, madd),
            (c9_u, addm),
        ] {
            let eq = b.i_equal(bool_ty, None, func_id, cid).unwrap();
            let m = splat_b3(b, eq);
            out = b.select(vec3_ty, None, m, val, out).unwrap();
        }
        out
    };
    let combine_f = |b: &mut Builder, func_id: Word, x: Word, y: Word, z: Word| -> Word {
        let mul = b.f_mul(f32_ty, None, x, y).unwrap();
        let sum = b.f_add(f32_ty, None, x, y).unwrap();
        let add = clamp_f(b, sum);
        let sum_h = b.f_sub(f32_ty, None, sum, f05).unwrap();
        let adds = clamp_f(b, sum_h);
        let one_m_z = b.f_sub(f32_ty, None, f1, z).unwrap();
        let xz = b.f_mul(f32_ty, None, x, z).unwrap();
        let yomz = b.f_mul(f32_ty, None, y, one_m_z).unwrap();
        let lsum = b.f_add(f32_ty, None, xz, yomz).unwrap();
        let lerp = clamp_f(b, lsum);
        let diff = b.f_sub(f32_ty, None, x, y).unwrap();
        let sub = clamp_f(b, diff);
        let ma = b.f_add(f32_ty, None, mul, z).unwrap();
        let madd = clamp_f(b, ma);
        let am = b.f_mul(f32_ty, None, sum, z).unwrap();
        let addm = clamp_f(b, am);
        let mut out = x;
        for (cid, val) in [
            (c1_u, mul),
            (c2_u, add),
            (c3_u, adds),
            (c4_u, lerp),
            (c5_u, sub),
            (c8_u, madd),
            (c9_u, addm),
        ] {
            let eq = b.i_equal(bool_ty, None, func_id, cid).unwrap();
            out = b.select(f32_ty, None, eq, val, out).unwrap();
        }
        out
    };

    for si in 0..6usize {
        let p_sr = b.access_chain(ptr_ubo_u4, None, ubo, vec![c0_u, c_idx_u[si]]).unwrap();
        let sr = b.load(uvec4_ty, None, p_sr, None, vec![]).unwrap();
        let src_reg = b.composite_extract(u32_ty, None, sr, vec![0]).unwrap();
        let op_reg = b.composite_extract(u32_ty, None, sr, vec![1]).unwrap();
        let comb_reg = b.composite_extract(u32_ty, None, sr, vec![2]).unwrap();
        let scale_reg = b.composite_extract(u32_ty, None, sr, vec![3]).unwrap();

        let sr0 = b.bitwise_and(u32_ty, None, src_reg, c15_u).unwrap();
        let sa0_s = b.shift_right_logical(u32_ty, None, src_reg, c16_u).unwrap();
        let sa0 = b.bitwise_and(u32_ty, None, sa0_s, c15_u).unwrap();
        let f_rgb = b.bitwise_and(u32_ty, None, comb_reg, c15_u).unwrap();
        let f_a_s = b.shift_right_logical(u32_ty, None, comb_reg, c16_u).unwrap();
        let f_a = b.bitwise_and(u32_ty, None, f_a_s, c15_u).unwrap();

        // Dynamically-uniform early-out: skip inactive passthrough stages (stages 1..5) completely!
        let stage_branch = if si >= 1 {
            let p0 = b.i_equal(bool_ty, None, f_rgb, c0_u).unwrap();
            let p1 = b.i_equal(bool_ty, None, sr0, c15_u).unwrap();
            let p2 = b.i_equal(bool_ty, None, f_a, c0_u).unwrap();
            let p3 = b.i_equal(bool_ty, None, sa0, c15_u).unwrap();
            let p01 = b.logical_and(bool_ty, None, p0, p1).unwrap();
            let p23 = b.logical_and(bool_ty, None, p2, p3).unwrap();
            let is_pass = b.logical_and(bool_ty, None, p01, p23).unwrap();
            let not_pass = b.logical_not(bool_ty, None, is_pass).unwrap();
            // Do not skip a stage if it writes to the combiner buffer (`0x0E0`).
            let upd_any = if si < 4 {
                let bmask = b.constant_bit32(u32_ty, (1u32 << (8 + si)) | (1u32 << (12 + si)));
                let um = b.bitwise_and(u32_ty, None, buf_reg, bmask).unwrap();
                b.i_not_equal(bool_ty, None, um, c0_u).unwrap()
            } else {
                let bfalse = b.constant_false(bool_ty);
                bfalse
            };
            let need_run = b.logical_or(bool_ty, None, not_pass, upd_any).unwrap();
            let cur_lbl = b.selected_block().map(|i| b.module_ref().functions.last().unwrap().blocks[i].label.as_ref().unwrap().result_id.unwrap()).unwrap();
            let body_blk = b.id();
            let merge_blk = b.id();
            b.selection_merge(merge_blk, spirv::SelectionControl::NONE).unwrap();
            b.branch_conditional(need_run, body_blk, merge_blk, vec![]).unwrap();
            b.begin_block(Some(body_blk)).unwrap();
            Some((cur_lbl, body_blk, merge_blk))
        } else {
            None
        };

        let p_k = b.access_chain(ptr_ubo_v4, None, ubo, vec![c1_u, c_idx_u[si]]).unwrap();
        let konst = b.load(vec4_ty, None, p_k, None, vec![]).unwrap();

        let sr1_s = b.shift_right_logical(u32_ty, None, src_reg, c4_u).unwrap();
        let sr1 = b.bitwise_and(u32_ty, None, sr1_s, c15_u).unwrap();
        let sr2_s = b.shift_right_logical(u32_ty, None, src_reg, c8_u).unwrap();
        let sr2 = b.bitwise_and(u32_ty, None, sr2_s, c15_u).unwrap();
        let sa1_s = b.shift_right_logical(u32_ty, None, src_reg, c20_u).unwrap();
        let sa1 = b.bitwise_and(u32_ty, None, sa1_s, c15_u).unwrap();
        let sa2_s = b.shift_right_logical(u32_ty, None, src_reg, c24_u).unwrap();
        let sa2 = b.bitwise_and(u32_ty, None, sa2_s, c15_u).unwrap();

        let or0 = b.bitwise_and(u32_ty, None, op_reg, c15_u).unwrap();
        let or1_s = b.shift_right_logical(u32_ty, None, op_reg, c4_u).unwrap();
        let or1 = b.bitwise_and(u32_ty, None, or1_s, c15_u).unwrap();
        let or2_s = b.shift_right_logical(u32_ty, None, op_reg, c8_u).unwrap();
        let or2 = b.bitwise_and(u32_ty, None, or2_s, c15_u).unwrap();
        let oa0_s = b.shift_right_logical(u32_ty, None, op_reg, c12_u).unwrap();
        let oa0 = b.bitwise_and(u32_ty, None, oa0_s, c7_u).unwrap();
        let oa1_s = b.shift_right_logical(u32_ty, None, op_reg, c16_u).unwrap();
        let oa1 = b.bitwise_and(u32_ty, None, oa1_s, c7_u).unwrap();
        let oa2_s = b.shift_right_logical(u32_ty, None, op_reg, c20_u).unwrap();
        let oa2 = b.bitwise_and(u32_ty, None, oa2_s, c7_u).unwrap();

        let s0 = pick_src(&mut b, sr0, prim, t0, t1, t2, cur_c, prev_buf, konst);
        let s1 = pick_src(&mut b, sr1, prim, t0, t1, t2, cur_c, prev_buf, konst);
        let s2 = pick_src(&mut b, sr2, prim, t0, t1, t2, cur_c, prev_buf, konst);
        let a0 = pick_src(&mut b, sa0, prim, t0, t1, t2, cur_c, prev_buf, konst);
        let a1 = pick_src(&mut b, sa1, prim, t0, t1, t2, cur_c, prev_buf, konst);
        let a2 = pick_src(&mut b, sa2, prim, t0, t1, t2, cur_c, prev_buf, konst);

        let cr0 = op_rgb(&mut b, or0, s0);
        let cr1 = op_rgb(&mut b, or1, s1);
        let cr2 = op_rgb(&mut b, or2, s2);
        let ca0 = op_a(&mut b, oa0, a0);
        let ca1 = op_a(&mut b, oa1, a1);
        let ca2 = op_a(&mut b, oa2, a2);

        let sc_rgb_i = b.bitwise_and(u32_ty, None, scale_reg, c3_u).unwrap();
        let sc_rgb_1 = b.i_equal(bool_ty, None, sc_rgb_i, c1_u).unwrap();
        let sc_rgb_2 = b.i_equal(bool_ty, None, sc_rgb_i, c2_u).unwrap();
        let sc_rgb = b.select(f32_ty, None, sc_rgb_1, f2, f1).unwrap();
        let sc_rgb = b.select(f32_ty, None, sc_rgb_2, f4, sc_rgb).unwrap();

        let sc_a_s = b.shift_right_logical(u32_ty, None, scale_reg, c16_u).unwrap();
        let sc_a_i = b.bitwise_and(u32_ty, None, sc_a_s, c3_u).unwrap();
        let sc_a_1 = b.i_equal(bool_ty, None, sc_a_i, c1_u).unwrap();
        let sc_a_2 = b.i_equal(bool_ty, None, sc_a_i, c2_u).unwrap();
        let sc_a = b.select(f32_ty, None, sc_a_1, f2, f1).unwrap();
        let sc_a = b.select(f32_ty, None, sc_a_2, f4, sc_a).unwrap();

        let res_rgb_raw = combine_v3(&mut b, f_rgb, cr0, cr1, cr2);
        let res_rgb_sc = b.vector_times_scalar(vec3_ty, None, res_rgb_raw, sc_rgb).unwrap();
        let res_rgb = clamp_v3(&mut b, res_rgb_sc);
        let res_a_comb = combine_f(&mut b, f_a, ca0, ca1, ca2);
        // PICA200 mode 7 (`DotProduct3_RGBA`): alpha receives the RGB DOT3 scalar.
        let is_dot3_rgba = b.i_equal(bool_ty, None, f_rgb, c7_u).unwrap();
        let dot3_r = b.composite_extract(f32_ty, None, res_rgb_raw, vec![0]).unwrap();
        let res_a_raw = b.select(f32_ty, None, is_dot3_rgba, dot3_r, res_a_comb).unwrap();
        let res_a_sc = b.f_mul(f32_ty, None, res_a_raw, sc_a).unwrap();
        let res_a = clamp_f(&mut b, res_a_sc);
        let rr = b.composite_extract(f32_ty, None, res_rgb, vec![0]).unwrap();
        let rg = b.composite_extract(f32_ty, None, res_rgb, vec![1]).unwrap();
        let rb = b.composite_extract(f32_ty, None, res_rgb, vec![2]).unwrap();
        let next_c = b.composite_construct(vec4_ty, None, vec![rr, rg, rb, res_a]).unwrap();

        // PICA200 `GPUREG_TEXENV_UPDATE_BUFFER` (0x0E0): bit 8+si / 12+si saves the *output*
        // (`next_c`) of stage `si` (0..3) into the combiner buffer, becoming visible at stage `si+2`.
        let next_pending = if si < 4 {
            let bit_rgb = b.constant_bit32(u32_ty, 1u32 << (8 + si));
            let bit_a = b.constant_bit32(u32_ty, 1u32 << (12 + si));
            let m_rgb = b.bitwise_and(u32_ty, None, buf_reg, bit_rgb).unwrap();
            let m_a = b.bitwise_and(u32_ty, None, buf_reg, bit_a).unwrap();
            let upd_rgb = b.i_not_equal(bool_ty, None, m_rgb, c0_u).unwrap();
            let upd_a = b.i_not_equal(bool_ty, None, m_a, c0_u).unwrap();
            let mr = b.composite_construct(bvec4_ty, None, vec![upd_rgb, upd_rgb, upd_rgb, upd_a]).unwrap();
            b.select(vec4_ty, None, mr, next_c, pending_buf).unwrap()
        } else {
            pending_buf
        };
        let next_cur_buf = pending_buf;
        if let Some((cur_lbl, body_blk, merge_blk)) = stage_branch {
            b.branch(merge_blk).unwrap();
            b.begin_block(Some(merge_blk)).unwrap();
            cur_c = b.phi(vec4_ty, None, vec![(next_c, body_blk), (cur_c, cur_lbl)]).unwrap();
            pending_buf = b.phi(vec4_ty, None, vec![(next_pending, body_blk), (pending_buf, cur_lbl)]).unwrap();
            prev_buf = next_cur_buf;
        } else {
            cur_c = next_c;
            prev_buf = next_cur_buf;
            pending_buf = next_pending;
        }
    }

    // Full PICA200 alpha test compare function (0=NEVER, 1=ALWAYS, 2=EQ, 3=NEQ, 4=LT, 5=LE, 6=GT, 7=GE).
    let p_mf = b.access_chain(ptr_ubo_v4, None, ubo, vec![c4_u]).unwrap();
    let mf = b.load(vec4_ty, None, p_mf, None, vec![]).unwrap();
    let a_ref = b.composite_extract(f32_ty, None, mf, vec![0]).unwrap();
    let at_en = b.i_not_equal(bool_ty, None, at_en_u, c0_u).unwrap();
    let cur_a = b.composite_extract(f32_ty, None, cur_c, vec![3]).unwrap();
    let b_false = b.constant_false(bool_ty);
    let b_true = b.constant_true(bool_ty);
    let a_eq = b.f_ord_equal(bool_ty, None, cur_a, a_ref).unwrap();
    let a_ne = b.f_ord_not_equal(bool_ty, None, cur_a, a_ref).unwrap();
    let a_lt = b.f_ord_less_than(bool_ty, None, cur_a, a_ref).unwrap();
    let a_le = b.f_ord_less_than_equal(bool_ty, None, cur_a, a_ref).unwrap();
    let a_gt = b.f_ord_greater_than(bool_ty, None, cur_a, a_ref).unwrap();
    let a_ge = b.f_ord_greater_than_equal(bool_ty, None, cur_a, a_ref).unwrap();
    let mut at_pass = b_false;
    for (fid, val) in [
        (c1_u, b_true),
        (c2_u, a_eq),
        (c3_u, a_ne),
        (c4_u, a_lt),
        (c5_u, a_le),
        (c6_u, a_gt),
        (c7_u, a_ge),
    ] {
        let eq_f = b.i_equal(bool_ty, None, at_func_u, fid).unwrap();
        at_pass = b.select(bool_ty, None, eq_f, val, at_pass).unwrap();
    }
    let at_fail = b.logical_not(bool_ty, None, at_pass).unwrap();
    let do_kill = b.logical_and(bool_ty, None, at_en, at_fail).unwrap();
    let kill_blk = b.id();
    let keep_blk = b.id();
    b.selection_merge(keep_blk, spirv::SelectionControl::NONE).unwrap();
    b.branch_conditional(do_kill, kill_blk, keep_blk, vec![]).unwrap();
    b.begin_block(Some(kill_blk)).unwrap();
    b.kill().unwrap();
    b.begin_block(Some(keep_blk)).unwrap();

    b.store(out_frag, cur_c, None, vec![]).unwrap();
    b.ret().unwrap();
    b.end_function().unwrap();

    b.entry_point(
        ExecutionModel::Fragment,
        func,
        "main",
        vec![in_col, in_uv, in_uv1, in_uv2, out_frag],
    );
    b.execution_mode(func, ExecutionMode::OriginUpperLeft, vec![]);
    b.module().assemble()
}
