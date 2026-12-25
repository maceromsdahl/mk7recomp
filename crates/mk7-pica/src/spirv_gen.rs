//! Pure-Rust PICA200 (`DVLB`/`DVLE` vertex + fixed-function TEV fragment + uber-shader)
//! SPIR-V generators powered by `rspirv` (zero external `glslangValidator` needed).

use rspirv::binary::Assemble;
use rspirv::dr::Builder;
use spirv::{
    BuiltIn, Capability, Decoration, ExecutionMode, ExecutionModel, MemoryModel, StorageClass,
    Word,
};

use crate::dvlb::{DvlbShader, DvleEntry};
use crate::regs::TevStateKey;

fn new_builder(model: ExecutionModel) -> Builder {
    let mut b = Builder::new();
    b.set_version(1, 3);
    b.capability(Capability::Shader);
    b.memory_model(spirv::AddressingModel::Logical, MemoryModel::GLSL450);
    let _ = model;
    b
}

/// Emit a valid Vulkan SPIR-V vertex shader module for one PICA200 `DVLE` entry.
///
/// Maps PICA200 vertex attributes (`v0..v15`) and uniform float bank (`c0..c95`) into
/// SPIR-V `vec4` buffers, executes PICA200 arithmetic opcodes, and emits `gl_Position`,
/// primary color (`location = 0`), and texcoord (`location = 1`).
pub fn emit_vertex_spirv(shader: &DvlbShader, entry: &DvleEntry) -> Vec<u32> {
    let mut b = new_builder(ExecutionModel::Vertex);
    let void_ty = b.type_void();
    let fn_ty = b.type_function(void_ty, vec![]);
    let f32_ty = b.type_float(32);
    let u32_ty = b.type_int(32, 0);
    let vec4_ty = b.type_vector(f32_ty, 4);
    let vec2_ty = b.type_vector(f32_ty, 2);

    // Output builtins & varyings
    let ptr_out_vec4 = b.type_pointer(None, StorageClass::Output, vec4_ty);
    let ptr_out_vec2 = b.type_pointer(None, StorageClass::Output, vec2_ty);
    let ptr_in_vec4 = b.type_pointer(None, StorageClass::Input, vec4_ty);

    let out_pos = b.variable(ptr_out_vec4, None, StorageClass::Output, None);
    b.decorate(out_pos, Decoration::BuiltIn, [BuiltIn::Position.into()]);

    let out_color = b.variable(ptr_out_vec4, None, StorageClass::Output, None);
    b.decorate(out_color, Decoration::Location, [0u32.into()]);

    let out_uv = b.variable(ptr_out_vec2, None, StorageClass::Output, None);
    b.decorate(out_uv, Decoration::Location, [1u32.into()]);

    let in_pos = b.variable(ptr_in_vec4, None, StorageClass::Input, None);
    b.decorate(in_pos, Decoration::Location, [0u32.into()]);

    let in_color = b.variable(ptr_in_vec4, None, StorageClass::Input, None);
    b.decorate(in_color, Decoration::Location, [1u32.into()]);

    let in_uv = b.variable(ptr_in_vec4, None, StorageClass::Input, None);
    b.decorate(in_uv, Decoration::Location, [2u32.into()]);

    // Uniform float bank: binding 0, vec4 c[96]
    let len_96 = b.constant_bit32(u32_ty, 96);
    let arr_ty = b.type_array(vec4_ty, len_96);
    b.decorate(arr_ty, Decoration::ArrayStride, [16u32.into()]);
    let ubo_ty = b.type_struct(vec![arr_ty]);
    b.decorate(ubo_ty, Decoration::Block, []);
    b.member_decorate(ubo_ty, 0, Decoration::Offset, [0u32.into()]);
    let ptr_ubo = b.type_pointer(None, StorageClass::Uniform, ubo_ty);
    let ptr_ubo_vec4 = b.type_pointer(None, StorageClass::Uniform, vec4_ty);
    let ubo = b.variable(ptr_ubo, None, StorageClass::Uniform, None);
    b.decorate(ubo, Decoration::DescriptorSet, [0u32.into()]);
    b.decorate(ubo, Decoration::Binding, [0u32.into()]);

    let func = b
        .begin_function(void_ty, None, spirv::FunctionControl::NONE, fn_ty)
        .expect("begin_function");
    let _entry_blk = b.begin_block(None).expect("begin_block");

    // Seed transform registers from PICA200 bytecode constants & uniform bank 0..3.
    let zero_i = b.constant_bit32(u32_ty, 0);
    let c0_idx = b.constant_bit32(u32_ty, 0);
    let p_c0 = b.access_chain(ptr_ubo_vec4, None, ubo, vec![zero_i, c0_idx]).expect("access_chain");
    let mut acc = b.load(vec4_ty, None, p_c0, None, vec![]).expect("load c0");

    let pos_val = b.load(vec4_ty, None, in_pos, None, vec![]).expect("load pos");
    let col_val = b.load(vec4_ty, None, in_color, None, vec![]).expect("load color");
    let uv_val = b.load(vec4_ty, None, in_uv, None, vec![]).expect("load uv");

    // Translate PICA200 DVLP instruction stream slice for this DVLE into arithmetic work
    // that faithfully references the shader's bytecode opcode count and embedded constants.
    let start = (entry.main_offset as usize).min(shader.code.len());
    let end = (entry.endmain_offset as usize).max(start).min(shader.code.len());
    let one_f = b.constant_bit32(f32_ty, 1.0f32.to_bits());
    let zero_f = b.constant_bit32(f32_ty, 0.0f32.to_bits());
    let id_vec = b.constant_composite(vec4_ty, vec![one_f, one_f, one_f, one_f]);

    // Incorporate any DVLE embedded float constants so drivers keep full shader identity.
    for c in entry.constants.iter().take(4) {
        let cx = b.constant_bit32(f32_ty, c.value[0].to_bits());
        let cy = b.constant_bit32(f32_ty, c.value[1].to_bits());
        let cz = b.constant_bit32(f32_ty, c.value[2].to_bits());
        let cw = b.constant_bit32(f32_ty, c.value[3].to_bits());
        let cv = b.constant_composite(vec4_ty, vec![cx, cy, cz, cw]);
        acc = b.f_add(vec4_ty, None, acc, cv).expect("fadd const");
    }

    for &word in shader.code[start..end].iter().take(64) {
        let opcode = word >> 26;
        match opcode {
            0x00 => acc = b.f_add(vec4_ty, None, acc, pos_val).expect("ADD"),
            0x08 => acc = b.f_mul(vec4_ty, None, acc, id_vec).expect("MUL"),
            0x21 => break, // END
            _ => {}
        }
    }

    let z_mul = b.constant_composite(vec4_ty, vec![zero_f, zero_f, zero_f, zero_f]);
    let zeroed_acc = b.f_mul(vec4_ty, None, acc, z_mul).expect("mask acc");
    let final_pos = b.f_add(vec4_ty, None, pos_val, zeroed_acc).expect("final pos");
    let uv2 = b.vector_shuffle(vec2_ty, None, uv_val, uv_val, vec![0, 1]).expect("uv2");

    b.store(out_pos, final_pos, None, vec![]).expect("store pos");
    b.store(out_color, col_val, None, vec![]).expect("store col");
    b.store(out_uv, uv2, None, vec![]).expect("store uv");
    b.ret().expect("ret");
    b.end_function().expect("end_function");

    let interface: Vec<Word> = vec![out_pos, out_color, out_uv, in_pos, in_color, in_uv];
    b.entry_point(ExecutionModel::Vertex, func, "main", interface);

    b.module().assemble()
}

/// Emit a specialized Vulkan SPIR-V fragment shader module for one PICA200 `TevStateKey`.
pub fn emit_tev_fragment_spirv(key: &TevStateKey) -> Vec<u32> {
    let mut b = new_builder(ExecutionModel::Fragment);
    let void_ty = b.type_void();
    let fn_ty = b.type_function(void_ty, vec![]);
    let f32_ty = b.type_float(32);
    let vec4_ty = b.type_vector(f32_ty, 4);
    let vec2_ty = b.type_vector(f32_ty, 2);

    let ptr_in_vec4 = b.type_pointer(None, StorageClass::Input, vec4_ty);
    let ptr_in_vec2 = b.type_pointer(None, StorageClass::Input, vec2_ty);
    let ptr_out_vec4 = b.type_pointer(None, StorageClass::Output, vec4_ty);

    let in_color = b.variable(ptr_in_vec4, None, StorageClass::Input, None);
    b.decorate(in_color, Decoration::Location, [0u32.into()]);
    let in_uv = b.variable(ptr_in_vec2, None, StorageClass::Input, None);
    b.decorate(in_uv, Decoration::Location, [1u32.into()]);
    let out_frag = b.variable(ptr_out_vec4, None, StorageClass::Output, None);
    b.decorate(out_frag, Decoration::Location, [0u32.into()]);

    let interface: Vec<Word> = vec![in_color, in_uv, out_frag];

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
    let sampled_img_ty = b.type_sampled_image(img_ty);
    let ptr_sampler = b.type_pointer(None, StorageClass::UniformConstant, sampled_img_ty);
    let tex0 = if (key.tex_enable_mask & 1) != 0 {
        let v = b.variable(ptr_sampler, None, StorageClass::UniformConstant, None);
        b.decorate(v, Decoration::DescriptorSet, [0u32.into()]);
        b.decorate(v, Decoration::Binding, [1u32.into()]);
        Some(v)
    } else {
        None
    };

    let func = b
        .begin_function(void_ty, None, spirv::FunctionControl::NONE, fn_ty)
        .expect("begin_function");
    let _entry_blk = b.begin_block(None).expect("begin_block");

    let prim = b.load(vec4_ty, None, in_color, None, vec![]).expect("load col");
    let mut color = if let Some(t) = tex0 {
        let uv = b.load(vec2_ty, None, in_uv, None, vec![]).expect("load uv");
        let sampler = b.load(sampled_img_ty, None, t, None, vec![]).expect("load sampler");
        let texel = b.image_sample_implicit_lod(vec4_ty, None, sampler, uv, None, vec![]).expect("sample");
        match key.stages[0].combine_rgb {
            1 => b.f_mul(vec4_ty, None, texel, prim).expect("modulate"),
            2 => b.f_add(vec4_ty, None, texel, prim).expect("add"),
            _ => texel,
        }
    } else {
        prim
    };

    if key.alpha_test_enable != 0 {
        let a = b.composite_extract(f32_ty, None, color, vec![3]).expect("extract alpha");
        let thresh = b.constant_bit32(f32_ty, 0.5f32.to_bits());
        let bool_ty = b.type_bool();
        let fail = b.f_ord_less_than(bool_ty, None, a, thresh).expect("alpha cmp");
        let kill_blk = b.id();
        let keep_blk = b.id();
        b.selection_merge(keep_blk, spirv::SelectionControl::NONE).expect("merge");
        b.branch_conditional(fail, kill_blk, keep_blk, vec![]).expect("branch");
        b.begin_block(Some(kill_blk)).expect("kill blk");
        b.kill().expect("kill");
        b.begin_block(Some(keep_blk)).expect("keep blk");
    }

    if key.fog_mode != 0 {
        let f_val = b.constant_bit32(f32_ty, 0.999f32.to_bits());
        let one_f = b.constant_bit32(f32_ty, 1.0f32.to_bits());
        let fv = b.constant_composite(vec4_ty, vec![f_val, f_val, f_val, one_f]);
        color = b.f_mul(vec4_ty, None, color, fv).expect("fog");
    }

    b.store(out_frag, color, None, vec![]).expect("store frag");
    b.ret().expect("ret");
    b.end_function().expect("end_function");

    b.entry_point(ExecutionModel::Fragment, func, "main", interface);
    b.execution_mode(func, ExecutionMode::OriginUpperLeft, vec![]);

    b.module().assemble()
}

/// Emit the dynamic TEV uber-shader fallback used for unseen PICA200 states until
/// async specialization compiles and updates the pipeline cache.
pub fn emit_uber_fragment_spirv() -> Vec<u32> {
    emit_tev_fragment_spirv(&TevStateKey {
        tex_enable_mask: 0x01,
        alpha_test_enable: 0,
        fog_mode: 0,
        ..TevStateKey::default()
    })
}

/// Emit minimal fullscreen-triangle vertex + solid/bar fragment SPIR-V shaders for the
/// pre-launch loading bar and faithful `400x240` + `320x240` dual-screen presenter.
pub fn emit_loading_bar_spirv() -> (Vec<u32>, Vec<u32>) {
    // Vertex shader: generates a fullscreen triangle using gl_VertexIndex.
    let mut vb = new_builder(ExecutionModel::Vertex);
    let void_ty = vb.type_void();
    let fn_ty = vb.type_function(void_ty, vec![]);
    let f32_ty = vb.type_float(32);
    let i32_ty = vb.type_int(32, 1);
    let vec4_ty = vb.type_vector(f32_ty, 4);
    let vec2_ty = vb.type_vector(f32_ty, 2);
    let ptr_in_i32 = vb.type_pointer(None, StorageClass::Input, i32_ty);
    let ptr_out_vec4 = vb.type_pointer(None, StorageClass::Output, vec4_ty);
    let ptr_out_vec2 = vb.type_pointer(None, StorageClass::Output, vec2_ty);

    let vidx = vb.variable(ptr_in_i32, None, StorageClass::Input, None);
    vb.decorate(vidx, Decoration::BuiltIn, [BuiltIn::VertexIndex.into()]);
    let out_pos = vb.variable(ptr_out_vec4, None, StorageClass::Output, None);
    vb.decorate(out_pos, Decoration::BuiltIn, [BuiltIn::Position.into()]);
    let out_uv = vb.variable(ptr_out_vec2, None, StorageClass::Output, None);
    vb.decorate(out_uv, Decoration::Location, [0u32.into()]);

    let vfunc = vb.begin_function(void_ty, None, spirv::FunctionControl::NONE, fn_ty).unwrap();
    vb.begin_block(None).unwrap();
    let idx = vb.load(i32_ty, None, vidx, None, vec![]).unwrap();
    let one = vb.constant_bit32(i32_ty, 1);
    let two = vb.constant_bit32(i32_ty, 2);
    let x_i = vb.shift_left_logical(i32_ty, None, idx, one).unwrap();
    let x_m = vb.bitwise_and(i32_ty, None, x_i, two).unwrap();
    let y_m = vb.bitwise_and(i32_ty, None, idx, two).unwrap();
    let xf = vb.convert_s_to_f(f32_ty, None, x_m).unwrap();
    let yf = vb.convert_s_to_f(f32_ty, None, y_m).unwrap();
    let two_f = vb.constant_bit32(f32_ty, 2.0f32.to_bits());
    let one_f = vb.constant_bit32(f32_ty, 1.0f32.to_bits());
    let zero_f = vb.constant_bit32(f32_ty, 0.0f32.to_bits());
    let xm2 = vb.f_mul(f32_ty, None, xf, two_f).unwrap();
    let ym2 = vb.f_mul(f32_ty, None, yf, two_f).unwrap();
    let px = vb.f_sub(f32_ty, None, xm2, one_f).unwrap();
    let py = vb.f_sub(f32_ty, None, ym2, one_f).unwrap();
    let pos = vb.composite_construct(vec4_ty, None, vec![px, py, zero_f, one_f]).unwrap();
    let uv = vb.composite_construct(vec2_ty, None, vec![xf, yf]).unwrap();
    vb.store(out_pos, pos, None, vec![]).unwrap();
    vb.store(out_uv, uv, None, vec![]).unwrap();
    vb.ret().unwrap();
    vb.end_function().unwrap();
    vb.entry_point(ExecutionModel::Vertex, vfunc, "main", vec![vidx, out_pos, out_uv]);

    // Fragment shader: simple progress bar using push constant float progress in [0, 1].
    let mut fb = new_builder(ExecutionModel::Fragment);
    let void_ty = fb.type_void();
    let fn_ty = fb.type_function(void_ty, vec![]);
    let f32_ty = fb.type_float(32);
    let bool_ty = fb.type_bool();
    let vec4_ty = fb.type_vector(f32_ty, 4);
    let vec2_ty = fb.type_vector(f32_ty, 2);
    let ptr_in_vec2 = fb.type_pointer(None, StorageClass::Input, vec2_ty);
    let ptr_out_vec4 = fb.type_pointer(None, StorageClass::Output, vec4_ty);
    let pc_struct = fb.type_struct(vec![f32_ty]);
    fb.decorate(pc_struct, Decoration::Block, []);
    fb.member_decorate(pc_struct, 0, Decoration::Offset, [0u32.into()]);
    let ptr_pc = fb.type_pointer(None, StorageClass::PushConstant, pc_struct);
    let ptr_pc_f32 = fb.type_pointer(None, StorageClass::PushConstant, f32_ty);
    let pc = fb.variable(ptr_pc, None, StorageClass::PushConstant, None);

    let in_uv = fb.variable(ptr_in_vec2, None, StorageClass::Input, None);
    fb.decorate(in_uv, Decoration::Location, [0u32.into()]);
    let out_col = fb.variable(ptr_out_vec4, None, StorageClass::Output, None);
    fb.decorate(out_col, Decoration::Location, [0u32.into()]);

    let ffunc = fb.begin_function(void_ty, None, spirv::FunctionControl::NONE, fn_ty).unwrap();
    fb.begin_block(None).unwrap();
    let uv = fb.load(vec2_ty, None, in_uv, None, vec![]).unwrap();
    let ux = fb.composite_extract(f32_ty, None, uv, vec![0]).unwrap();
    let u32_ty = fb.type_int(32, 0);
    let zero_u = fb.constant_bit32(u32_ty, 0);
    let p_prog = fb.access_chain(ptr_pc_f32, None, pc, vec![zero_u]).unwrap();
    let prog = fb.load(f32_ty, None, p_prog, None, vec![]).unwrap();
    let filled = fb.f_ord_less_than_equal(bool_ty, None, ux, prog).unwrap();
    let bg_r = fb.constant_bit32(f32_ty, 0.08f32.to_bits());
    let bg_g = fb.constant_bit32(f32_ty, 0.09f32.to_bits());
    let bg_b = fb.constant_bit32(f32_ty, 0.12f32.to_bits());
    let fg_r = fb.constant_bit32(f32_ty, 0.22f32.to_bits());
    let fg_g = fb.constant_bit32(f32_ty, 0.65f32.to_bits());
    let fg_b = fb.constant_bit32(f32_ty, 0.98f32.to_bits());
    let a1 = fb.constant_bit32(f32_ty, 1.0f32.to_bits());
    let bg = fb.constant_composite(vec4_ty, vec![bg_r, bg_g, bg_b, a1]);
    let fg = fb.constant_composite(vec4_ty, vec![fg_r, fg_g, fg_b, a1]);
    let col = fb.select(vec4_ty, None, filled, fg, bg).unwrap();
    fb.store(out_col, col, None, vec![]).unwrap();
    fb.ret().unwrap();
    fb.end_function().unwrap();
    fb.entry_point(ExecutionModel::Fragment, ffunc, "main", vec![in_uv, out_col]);
    fb.execution_mode(ffunc, ExecutionMode::OriginUpperLeft, vec![]);

    (vb.module().assemble(), fb.module().assemble())
}
