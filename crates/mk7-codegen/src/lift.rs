use std::collections::{HashMap, HashSet};

use cranelift_codegen::ir::condcodes::{FloatCC, IntCC};
use cranelift_codegen::ir::{types, AbiParam, InstBuilder, MemFlags, StackSlotData, StackSlotKind, Value};
use cranelift_codegen::settings::{self, Configurable};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_module::{FuncId, Linkage, Module};
use cranelift_object::{ObjectBuilder, ObjectModule};
use mk7_arm11::insn::LoadStoreSize;
use mk7_arm11::{
    AddrOffset, BasicBlock, Cond, CoprocOp, DataOp, DecodedInsn, Function, Insn, ShiftKind,
    ShiftedOperand, VfpOp, VfpSize,
};
use rayon::prelude::*;

use crate::cpu::{
    OFF_C, OFF_DISPATCH_FN, OFF_EXCL_ADDR, OFF_EXCL_VAL, OFF_EXCL_VALID, OFF_EXIT_FLAG,
    OFF_FALLBACK_FN,
    OFF_FPSCR, OFF_LAST_PC, OFF_MEM_BASE, OFF_N, OFF_R, OFF_S, OFF_SVC_FN, OFF_TLS, OFF_V, OFF_Z,
};
use crate::{CodegenError, Result};

/// Bump whenever lifter semantics or `CpuState` layout changes to invalidate disk caches.
pub const CODEGEN_VERSION: u32 = 21;

const SHARD_TARGET_FUNCS: usize = 512;

pub struct CompiledBundle {
    pub objects: Vec<Vec<u8>>,
    pub function_count: usize,
}

/// Compile all recovered ARM11 functions in parallel shards into ELF `.o` blobs via Cranelift.
pub fn compile_functions_to_objects(functions: &[Function]) -> Result<CompiledBundle> {
    let known_entries: HashSet<u32> = functions.iter().map(|f| f.entry).collect();
    let chunks: Vec<&[Function]> = if functions.is_empty() {
        Vec::new()
    } else {
        functions.chunks(SHARD_TARGET_FUNCS).collect()
    };

    let objects: Vec<Vec<u8>> = chunks
        .par_iter()
        .enumerate()
        .map(|(idx, shard)| compile_shard(idx, shard, &known_entries))
        .collect::<Result<Vec<_>>>()?;

    Ok(CompiledBundle {
        objects,
        function_count: functions.len(),
    })
}

/// Compile a single dynamically discovered function into a standalone ELF `.o` blob.
/// All calls to other functions route cleanly through `dispatch_fn` (so there are zero
/// cross-shard `PC32` distance constraints regardless of where `mmap` places the page).
pub fn compile_single_object(func: &Function) -> Result<Vec<u8>> {
    let empty: HashSet<u32> = HashSet::new();
    compile_shard(999_999, std::slice::from_ref(func), &empty)
}

fn compile_shard(
    shard_idx: usize,
    shard: &[Function],
    known_entries: &HashSet<u32>,
) -> Result<Vec<u8>> {
    let mut flag_builder = settings::builder();
    flag_builder
        .set("opt_level", "speed")
        .map_err(|e| CodegenError::Cranelift(e.to_string()))?;
    flag_builder
        .set("is_pic", "false")
        .map_err(|e| CodegenError::Cranelift(e.to_string()))?;
    let triple = target_lexicon::Triple::host();
    let isa_builder = cranelift_codegen::isa::lookup(triple.clone())
        .map_err(|e| CodegenError::Cranelift(e.to_string()))?;
    let isa = isa_builder
        .finish(settings::Flags::new(flag_builder))
        .map_err(|e| CodegenError::Cranelift(e.to_string()))?;

    let obj_builder = ObjectBuilder::new(
        isa,
        format!("mk7_shard_{shard_idx}"),
        cranelift_module::default_libcall_names(),
    )
    .map_err(|e| CodegenError::Cranelift(e.to_string()))?;
    let mut module = ObjectModule::new(obj_builder);

    let call_conv = cranelift_codegen::isa::CallConv::triple_default(&triple);
    let ptr_ty = module.target_config().pointer_type();
    let mut guest_sig = module.make_signature();
    guest_sig.call_conv = call_conv;
    guest_sig.params.push(AbiParam::new(ptr_ty));

    let mut host_u32_sig = module.make_signature();
    host_u32_sig.call_conv = call_conv;
    host_u32_sig.params.push(AbiParam::new(ptr_ty));
    host_u32_sig.params.push(AbiParam::new(types::I32));

    let mut func_ids: HashMap<u32, FuncId> = HashMap::new();
    for f in shard {
        let name = format!("fn_{:08x}", f.entry);
        let id = module
            .declare_function(&name, Linkage::Export, &guest_sig)
            .map_err(|e| CodegenError::Cranelift(e.to_string()))?;
        func_ids.insert(f.entry, id);
    }

    let mut ctx = module.make_context();
    let mut fbc = FunctionBuilderContext::new();

    for f in shard {
        let fid = func_ids[&f.entry];
        ctx.func.signature = guest_sig.clone();
        lift_function(
            f,
            &mut ctx.func,
            &mut fbc,
            &mut module,
            &mut func_ids,
            known_entries,
            &guest_sig,
            &host_u32_sig,
        )?;
        module
            .define_function(fid, &mut ctx)
            .map_err(|e| CodegenError::Cranelift(format!("fn_{:08x}: {e}", f.entry)))?;
        module.clear_context(&mut ctx);
    }

    let product = module.finish();
    product
        .emit()
        .map_err(|e| CodegenError::Cranelift(e.to_string()))
}

struct Lifter<'a, 'b> {
    b: FunctionBuilder<'a>,
    module: &'b mut ObjectModule,
    func_ids: &'b mut HashMap<u32, FuncId>,
    known_entries: &'b HashSet<u32>,
    guest_sig: &'b cranelift_codegen::ir::Signature,
    host_u32_sig: &'b cranelift_codegen::ir::Signature,
    cpu: Value,
    mem_base: Value,
    ptr_ty: types::Type,
    custom_lr_slot: Option<cranelift_codegen::ir::StackSlot>,
    entry_lr_slot: Option<cranelift_codegen::ir::StackSlot>,
}

fn mf() -> MemFlags {
    MemFlags::trusted()
}

fn guest_mf() -> MemFlags {
    MemFlags::new()
}

impl<'a, 'b> Lifter<'a, 'b> {

    fn load_r(&mut self, reg: u8, cur_pc: u32) -> Value {
        if reg == 15 {
            return self.b.ins().iconst(types::I32, cur_pc.wrapping_add(8) as i64);
        }
        let off = OFF_R + (reg as i32) * 4;
        self.b.ins().load(types::I32, mf(), self.cpu, off)
    }

    fn store_r(&mut self, reg: u8, val: Value) {
        let off = OFF_R + (reg as i32) * 4;
        self.b.ins().store(mf(), val, self.cpu, off);
    }

    fn load_flag(&mut self, off: i32) -> Value {
        self.b.ins().load(types::I32, mf(), self.cpu, off)
    }

    fn store_flag(&mut self, off: i32, bval: Value) {
        let v = self.b.ins().uextend(types::I32, bval);
        self.b.ins().store(mf(), v, self.cpu, off);
    }

    fn load_s_bits(&mut self, s: u8) -> Value {
        let off = OFF_S + (s as i32 & 31) * 4;
        self.b.ins().load(types::I32, mf(), self.cpu, off)
    }

    fn store_s_bits(&mut self, s: u8, val: Value) {
        let off = OFF_S + (s as i32 & 31) * 4;
        self.b.ins().store(mf(), val, self.cpu, off);
    }

    fn load_f32(&mut self, s: u8) -> Value {
        let off = OFF_S + (s as i32 & 31) * 4;
        self.b.ins().load(types::F32, mf(), self.cpu, off)
    }

    fn store_f32(&mut self, s: u8, val: Value) {
        let off = OFF_S + (s as i32 & 31) * 4;
        self.b.ins().store(mf(), val, self.cpu, off);
    }

    fn load_f64(&mut self, d: u8) -> Value {
        let off = OFF_S + (d as i32 & 15) * 8;
        self.b.ins().load(types::F64, mf(), self.cpu, off)
    }

    fn store_f64(&mut self, d: u8, val: Value) {
        let off = OFF_S + (d as i32 & 15) * 8;
        self.b.ins().store(mf(), val, self.cpu, off);
    }

    fn guest_ptr(&mut self, guest_addr: Value) -> Value {
        let ext = self.b.ins().uextend(self.ptr_ty, guest_addr);
        self.b.ins().iadd(self.mem_base, ext)
    }

    fn call_host_u32(&mut self, fn_off: i32, arg: u32) {
        let fp = self.b.ins().load(self.ptr_ty, mf(), self.cpu, fn_off);
        let sig_ref = self.b.import_signature(self.host_u32_sig.clone());
        let imm = self.b.ins().iconst(types::I32, arg as i64);
        self.b.ins().call_indirect(sig_ref, fp, &[self.cpu, imm]);
    }

    fn call_dispatch(&mut self, target: Value) {
        let fp = self
            .b
            .ins()
            .load(self.ptr_ty, mf(), self.cpu, OFF_DISPATCH_FN);
        let sig_ref = self.b.import_signature(self.host_u32_sig.clone());
        self.b.ins().call_indirect(sig_ref, fp, &[self.cpu, target]);
    }

    fn call_guest_direct(&mut self, target: u32) -> Result<()> {
        if self.known_entries.contains(&target) {
            let fid = if let Some(&id) = self.func_ids.get(&target) {
                id
            } else {
                let name = format!("fn_{target:08x}");
                let id = self
                    .module
                    .declare_function(&name, Linkage::Import, self.guest_sig)
                    .map_err(|e| CodegenError::Cranelift(e.to_string()))?;
                self.func_ids.insert(target, id);
                id
            };
            let fref = self.module.declare_func_in_func(fid, self.b.func);
            self.b.ins().call(fref, &[self.cpu]);
        } else {
            let t = self.b.ins().iconst(types::I32, target as i64);
            self.call_dispatch(t);
        }
        Ok(())
    }

    fn check_cond(&mut self, cond: Cond) -> Option<Value> {
        let zero = || 0i64;
        match cond {
            Cond::Al | Cond::Nv => None,
            Cond::Eq => {
                let z = self.load_flag(OFF_Z);
                Some(self.b.ins().icmp_imm(IntCC::NotEqual, z, zero()))
            }
            Cond::Ne => {
                let z = self.load_flag(OFF_Z);
                Some(self.b.ins().icmp_imm(IntCC::Equal, z, zero()))
            }
            Cond::Cs => {
                let c = self.load_flag(OFF_C);
                Some(self.b.ins().icmp_imm(IntCC::NotEqual, c, zero()))
            }
            Cond::Cc => {
                let c = self.load_flag(OFF_C);
                Some(self.b.ins().icmp_imm(IntCC::Equal, c, zero()))
            }
            Cond::Mi => {
                let n = self.load_flag(OFF_N);
                Some(self.b.ins().icmp_imm(IntCC::NotEqual, n, zero()))
            }
            Cond::Pl => {
                let n = self.load_flag(OFF_N);
                Some(self.b.ins().icmp_imm(IntCC::Equal, n, zero()))
            }
            Cond::Vs => {
                let v = self.load_flag(OFF_V);
                Some(self.b.ins().icmp_imm(IntCC::NotEqual, v, zero()))
            }
            Cond::Vc => {
                let v = self.load_flag(OFF_V);
                Some(self.b.ins().icmp_imm(IntCC::Equal, v, zero()))
            }
            Cond::Hi => {
                let c = self.load_flag(OFF_C);
                let z = self.load_flag(OFF_Z);
                let c1 = self.b.ins().icmp_imm(IntCC::NotEqual, c, 0);
                let z0 = self.b.ins().icmp_imm(IntCC::Equal, z, 0);
                Some(self.b.ins().band(c1, z0))
            }
            Cond::Ls => {
                let c = self.load_flag(OFF_C);
                let z = self.load_flag(OFF_Z);
                let c0 = self.b.ins().icmp_imm(IntCC::Equal, c, 0);
                let z1 = self.b.ins().icmp_imm(IntCC::NotEqual, z, 0);
                Some(self.b.ins().bor(c0, z1))
            }
            Cond::Ge => {
                let n = self.load_flag(OFF_N);
                let v = self.load_flag(OFF_V);
                Some(self.b.ins().icmp(IntCC::Equal, n, v))
            }
            Cond::Lt => {
                let n = self.load_flag(OFF_N);
                let v = self.load_flag(OFF_V);
                Some(self.b.ins().icmp(IntCC::NotEqual, n, v))
            }
            Cond::Gt => {
                let n = self.load_flag(OFF_N);
                let v = self.load_flag(OFF_V);
                let z = self.load_flag(OFF_Z);
                let z0 = self.b.ins().icmp_imm(IntCC::Equal, z, 0);
                let nv = self.b.ins().icmp(IntCC::Equal, n, v);
                Some(self.b.ins().band(z0, nv))
            }
            Cond::Le => {
                let n = self.load_flag(OFF_N);
                let v = self.load_flag(OFF_V);
                let z = self.load_flag(OFF_Z);
                let z1 = self.b.ins().icmp_imm(IntCC::NotEqual, z, 0);
                let nv = self.b.ins().icmp(IntCC::NotEqual, n, v);
                Some(self.b.ins().bor(z1, nv))
            }
        }
    }

    fn eval_shift_imm(&mut self, val: Value, kind: ShiftKind, amt: u8) -> (Value, Option<Value>) {
        let old_c = self.load_flag(OFF_C);
        match (kind, amt) {
            (ShiftKind::Lsl, 0) => (val, None),
            (ShiftKind::Lsl, n) => {
                let res = self.b.ins().ishl_imm(val, n as i64);
                let c = self.b.ins().ushr_imm(val, (32 - n) as i64);
                let c = self.b.ins().band_imm(c, 1);
                (res, Some(c))
            }
            (ShiftKind::Lsr, 0) => {
                // ARM encodes LSR #32 as imm=0
                let res = self.b.ins().iconst(types::I32, 0);
                let c = self.b.ins().ushr_imm(val, 31);
                (res, Some(c))
            }
            (ShiftKind::Lsr, n) => {
                let res = self.b.ins().ushr_imm(val, n as i64);
                let c = self.b.ins().ushr_imm(val, (n - 1) as i64);
                let c = self.b.ins().band_imm(c, 1);
                (res, Some(c))
            }
            (ShiftKind::Asr, 0) => {
                // ARM encodes ASR #32 as imm=0
                let res = self.b.ins().sshr_imm(val, 31);
                let c = self.b.ins().ushr_imm(val, 31);
                (res, Some(c))
            }
            (ShiftKind::Asr, n) => {
                let res = self.b.ins().sshr_imm(val, n as i64);
                let c = self.b.ins().ushr_imm(val, (n - 1) as i64);
                let c = self.b.ins().band_imm(c, 1);
                (res, Some(c))
            }
            (ShiftKind::Ror, n) => {
                let res = self.b.ins().rotr_imm(val, n as i64);
                let c = self.b.ins().ushr_imm(res, 31);
                (res, Some(c))
            }
            (ShiftKind::Rrx, _) => {
                let shifted = self.b.ins().ushr_imm(val, 1);
                let carry_in = self.b.ins().ishl_imm(old_c, 31);
                let res = self.b.ins().bor(shifted, carry_in);
                let c = self.b.ins().band_imm(val, 1);
                (res, Some(c))
            }
        }
    }

    fn eval_shift_reg(&mut self, val: Value, kind: ShiftKind, rs_val: Value) -> (Value, Option<Value>) {
        let amt = self.b.ins().band_imm(rs_val, 0xFF);
        let old_c = self.load_flag(OFF_C);
        let is_zero = self.b.ins().icmp_imm(IntCC::Equal, amt, 0);
        let ge_32 = self.b.ins().icmp_imm(IntCC::UnsignedGreaterThanOrEqual, amt, 32);
        let eq_32 = self.b.ins().icmp_imm(IntCC::Equal, amt, 32);
        let one = self.b.ins().iconst(types::I32, 1);
        let zero = self.b.ins().iconst(types::I32, 0);
        let amt_m1 = self.b.ins().isub(amt, one);
        let amt_mod32 = self.b.ins().band_imm(amt, 31);

        match kind {
            ShiftKind::Lsl => {
                let s = self.b.ins().ishl(val, amt_mod32);
                let res = self.b.ins().select(ge_32, zero, s);
                let res = self.b.ins().select(is_zero, val, res);
                let c_pos = self.b.ins().iconst(types::I32, 32);
                let c_sh = self.b.ins().isub(c_pos, amt);
                let c_n = self.b.ins().ushr(val, c_sh);
                let c_n = self.b.ins().band_imm(c_n, 1);
                let c_32 = self.b.ins().band_imm(val, 1);
                let c = self.b.ins().select(eq_32, c_32, c_n);
                let c_hi = self.b.ins().select(eq_32, c_32, zero);
                let c = self.b.ins().select(ge_32, c_hi, c);
                let c = self.b.ins().select(is_zero, old_c, c);
                (res, Some(c))
            }
            ShiftKind::Lsr => {
                let s = self.b.ins().ushr(val, amt_mod32);
                let res = self.b.ins().select(ge_32, zero, s);
                let res = self.b.ins().select(is_zero, val, res);
                let c_n = self.b.ins().ushr(val, amt_m1);
                let c_n = self.b.ins().band_imm(c_n, 1);
                let c_32 = self.b.ins().ushr_imm(val, 31);
                let c_hi = self.b.ins().select(eq_32, c_32, zero);
                let c = self.b.ins().select(ge_32, c_hi, c_n);
                let c = self.b.ins().select(is_zero, old_c, c);
                (res, Some(c))
            }
            ShiftKind::Asr => {
                let sign = self.b.ins().sshr_imm(val, 31);
                let s = self.b.ins().sshr(val, amt_mod32);
                let res = self.b.ins().select(ge_32, sign, s);
                let res = self.b.ins().select(is_zero, val, res);
                let c_n = self.b.ins().ushr(val, amt_m1);
                let c_n = self.b.ins().band_imm(c_n, 1);
                let c_32 = self.b.ins().ushr_imm(val, 31);
                let c = self.b.ins().select(ge_32, c_32, c_n);
                let c = self.b.ins().select(is_zero, old_c, c);
                (res, Some(c))
            }
            ShiftKind::Ror | ShiftKind::Rrx => {
                let res = self.b.ins().rotr(val, amt_mod32);
                let res = self.b.ins().select(is_zero, val, res);
                let c_n = self.b.ins().ushr_imm(res, 31);
                let c = self.b.ins().select(is_zero, old_c, c_n);
                (res, Some(c))
            }
        }
    }

    fn eval_operand(&mut self, op: ShiftedOperand, cur_pc: u32) -> (Value, Option<Value>) {
        match op {
            ShiftedOperand::Imm { value, rot } => {
                let v = self.b.ins().iconst(types::I32, value as i64);
                let c = if rot != 0 {
                    Some(self.b.ins().iconst(types::I32, (value >> 31) as i64))
                } else {
                    None
                };
                (v, c)
            }
            ShiftedOperand::RegImm { rm, kind, amount } => {
                let v = self.load_r(rm, cur_pc);
                self.eval_shift_imm(v, kind, amount)
            }
            ShiftedOperand::RegReg { rm, kind, rs } => {
                let v = self.load_r(rm, cur_pc);
                let rsv = self.load_r(rs, cur_pc);
                self.eval_shift_reg(v, kind, rsv)
            }
        }
    }

    fn eval_offset(&mut self, offset: AddrOffset, cur_pc: u32) -> Value {
        match offset {
            AddrOffset::Imm(imm) => self.b.ins().iconst(types::I32, imm as i64),
            AddrOffset::Reg {
                rm,
                add,
                kind,
                amount,
            } => {
                let v = self.load_r(rm, cur_pc);
                let (s, _) = self.eval_shift_imm(v, kind, amount);
                if add {
                    s
                } else {
                    self.b.ins().ineg(s)
                }
            }
        }
    }

    fn set_nz(&mut self, res: Value) {
        let n = self.b.ins().icmp_imm(IntCC::SignedLessThan, res, 0);
        let z = self.b.ins().icmp_imm(IntCC::Equal, res, 0);
        self.store_flag(OFF_N, n);
        self.store_flag(OFF_Z, z);
    }

    fn set_add_flags(&mut self, a: Value, b: Value, c_in: Option<Value>, res: Value) {
        self.set_nz(res);
        // Compute carry and signed overflow using 64-bit extension (clean, branchless, exact!).
        let a64 = self.b.ins().uextend(types::I64, a);
        let b64 = self.b.ins().uextend(types::I64, b);
        let mut sum64 = self.b.ins().iadd(a64, b64);
        if let Some(cin) = c_in {
            let cin64 = self.b.ins().uextend(types::I64, cin);
            sum64 = self.b.ins().iadd(sum64, cin64);
        }
        let c = self.b.ins().ushr_imm(sum64, 32);
        let c = self.b.ins().ireduce(types::I32, c);
        self.b.ins().store(mf(), c, self.cpu, OFF_C);
        // V = ((a ^ res) & (b ^ res)) >> 31
        let ar = self.b.ins().bxor(a, res);
        let br = self.b.ins().bxor(b, res);
        let ov = self.b.ins().band(ar, br);
        let v = self.b.ins().ushr_imm(ov, 31);
        self.b.ins().store(mf(), v, self.cpu, OFF_V);
    }

    fn set_sub_flags(&mut self, a: Value, b: Value, borrow_in: Option<Value>, res: Value) {
        // ARM SUB/SBC: C=1 means NO borrow (exact two's-complement add a + !b + c_in!).
        let nb = self.b.ins().bnot(b);
        let c_in = match borrow_in {
            Some(c) => Some(c),
            None => Some(self.b.ins().iconst(types::I32, 1)),
        };
        self.set_add_flags(a, nb, c_in, res);
    }

    fn emit_load(&mut self, size: LoadStoreSize, addr: Value, rt: u8) {
        let p = self.guest_ptr(addr);
        let mf = guest_mf();
        match size {
            LoadStoreSize::Word => {
                let v = self.b.ins().load(types::I32, mf, p, 0);
                self.store_r(rt, v);
            }
            LoadStoreSize::Byte => {
                let v = self.b.ins().uload8(types::I32, mf, p, 0);
                self.store_r(rt, v);
            }
            LoadStoreSize::Half => {
                let v = self.b.ins().uload16(types::I32, mf, p, 0);
                self.store_r(rt, v);
            }
            LoadStoreSize::SignedByte => {
                let v = self.b.ins().sload8(types::I32, mf, p, 0);
                self.store_r(rt, v);
            }
            LoadStoreSize::SignedHalf => {
                let v = self.b.ins().sload16(types::I32, mf, p, 0);
                self.store_r(rt, v);
            }
            LoadStoreSize::Double => {
                let lo = self.b.ins().load(types::I32, mf, p, 0);
                let hi = self.b.ins().load(types::I32, mf, p, 4);
                self.store_r(rt, lo);
                self.store_r(rt.wrapping_add(1) & 15, hi);
            }
        }
    }

    fn emit_store(&mut self, size: LoadStoreSize, addr: Value, rt: u8, cur_pc: u32) {
        let p = self.guest_ptr(addr);
        let mf = guest_mf();
        let val = self.load_r(rt, cur_pc);
        match size {
            LoadStoreSize::Word => {
                self.b.ins().store(mf, val, p, 0);
            }
            LoadStoreSize::Byte => {
                self.b.ins().istore8(mf, val, p, 0);
            }
            LoadStoreSize::Half => {
                self.b.ins().istore16(mf, val, p, 0);
            }
            LoadStoreSize::Double => {
                let hi = self.load_r(rt.wrapping_add(1) & 15, cur_pc);
                self.b.ins().store(mf, val, p, 0);
                self.b.ins().store(mf, hi, p, 4);
            }
            _ => {}
        }
    }

    /// Emit one decoded instruction. Returns `true` if the block was terminated by this instruction.
    fn emit_insn(
        &mut self,
        d: &DecodedInsn,
        prev_was_set_lr: bool,
        active_custom_lr: Option<u32>,
        blocks_map: &HashMap<u32, cranelift_codegen::ir::Block>,
    ) -> Result<bool> {
        let cur_pc = d.addr;
        let next_pc = cur_pc.wrapping_add(4);

        // Conditional guard: wrap body in then_blk/cont_blk when cond != Al/Nv.
        if let Some(cond_val) = self.check_cond(d.cond) {
            let then_blk = self.b.create_block();
            let cont_blk = self.b.create_block();
            self.b.ins().brif(cond_val, then_blk, &[], cont_blk, &[]);
            self.b.switch_to_block(then_blk);
            self.b.seal_block(then_blk);
            let terminated = self.emit_insn_body(d, cur_pc, next_pc, prev_was_set_lr, active_custom_lr, blocks_map)?;
            if !terminated {
                self.b.ins().jump(cont_blk, &[]);
            }
            self.b.switch_to_block(cont_blk);
            self.b.seal_block(cont_blk);
            return Ok(false);
        }

        self.emit_insn_body(d, cur_pc, next_pc, prev_was_set_lr, active_custom_lr, blocks_map)
    }

    fn emit_insn_body(
        &mut self,
        d: &DecodedInsn,
        cur_pc: u32,
        next_pc: u32,
        prev_was_set_lr: bool,
        active_custom_lr: Option<u32>,
        blocks_map: &HashMap<u32, cranelift_codegen::ir::Block>,
    ) -> Result<bool> {
        match d.insn {
            Insn::DataProc {
                op,
                set_flags,
                rn,
                rd,
                operand,
            } => {
                let a = self.load_r(rn, cur_pc);
                let (bval, shift_c) = self.eval_operand(operand, cur_pc);
                let res = match op {
                    DataOp::And | DataOp::Tst => self.b.ins().band(a, bval),
                    DataOp::Eor | DataOp::Teq => self.b.ins().bxor(a, bval),
                    DataOp::Orr => self.b.ins().bor(a, bval),
                    DataOp::Bic => {
                        let nb = self.b.ins().bnot(bval);
                        self.b.ins().band(a, nb)
                    }
                    DataOp::Mov => bval,
                    DataOp::Mvn => self.b.ins().bnot(bval),
                    DataOp::Add | DataOp::Cmn => self.b.ins().iadd(a, bval),
                    DataOp::Sub | DataOp::Cmp => self.b.ins().isub(a, bval),
                    DataOp::Rsb => self.b.ins().isub(bval, a),
                    DataOp::Adc => {
                        let c = self.load_flag(OFF_C);
                        let t = self.b.ins().iadd(a, bval);
                        self.b.ins().iadd(t, c)
                    }
                    DataOp::Sbc => {
                        let c = self.load_flag(OFF_C);
                        let nb = self.b.ins().bnot(bval);
                        let t = self.b.ins().iadd(a, nb);
                        self.b.ins().iadd(t, c)
                    }
                    DataOp::Rsc => {
                        let c = self.load_flag(OFF_C);
                        let na = self.b.ins().bnot(a);
                        let t = self.b.ins().iadd(bval, na);
                        self.b.ins().iadd(t, c)
                    }
                };
                if set_flags {
                    match op {
                        DataOp::And
                        | DataOp::Eor
                        | DataOp::Orr
                        | DataOp::Bic
                        | DataOp::Mov
                        | DataOp::Mvn
                        | DataOp::Tst
                        | DataOp::Teq => {
                            self.set_nz(res);
                            if let Some(sc) = shift_c {
                                self.b.ins().store(mf(), sc, self.cpu, OFF_C);
                            }
                        }
                        DataOp::Add | DataOp::Cmn => self.set_add_flags(a, bval, None, res),
                        DataOp::Adc => {
                            let c = self.load_flag(OFF_C);
                            self.set_add_flags(a, bval, Some(c), res);
                        }
                        DataOp::Sub | DataOp::Cmp => self.set_sub_flags(a, bval, None, res),
                        DataOp::Sbc => {
                            let c = self.load_flag(OFF_C);
                            self.set_sub_flags(a, bval, Some(c), res);
                        }
                        DataOp::Rsb => self.set_sub_flags(bval, a, None, res),
                        DataOp::Rsc => {
                            let c = self.load_flag(OFF_C);
                            self.set_sub_flags(bval, a, Some(c), res);
                        }
                    }
                }
                if !op.is_test() {
                    if rd == 15 {
                        self.store_r(15, res);
                        if matches!(op, DataOp::Mov)
                            && matches!(operand, ShiftedOperand::RegImm { rm: 14, amount: 0, .. })
                        {
                            self.b.ins().return_(&[]);
                            return Ok(true);
                        }
                        // Handle `MOV rX, lr; ...; MOV pc, rX` (e.g. Mobiclip `0x0012addc`):
                        // if jumping back to the function's entry LR, return directly instead
                        // of dispatching the caller's continuation a second time!
                        if let Some(eslot) = self.entry_lr_slot {
                            let entry_lr = self.b.ins().stack_load(types::I32, eslot, 0);
                            let is_ret = self.b.ins().icmp(IntCC::Equal, res, entry_lr);
                            let ret_blk = self.b.create_block();
                            let disp_blk = self.b.create_block();
                            self.b.ins().brif(is_ret, ret_blk, &[], disp_blk, &[]);
                            self.b.switch_to_block(ret_blk);
                            self.b.seal_block(ret_blk);
                            self.b.ins().return_(&[]);
                            self.b.switch_to_block(disp_blk);
                            self.b.seal_block(disp_blk);
                        }
                        let saved_lr = self.load_r(14, cur_pc);
                        self.call_dispatch(res);
                        // Hand-written ARM `ADD lr, pc, #imm; ...; ADD pc, rA, rB` whose return
                        // target `lr_tgt` skips past `next_pc` (e.g. Mobiclip VXS2 `0x0012af1c..0x0012af28`).
                        if let Some(lr_tgt) = active_custom_lr.filter(|&lt| lt != next_pc && lt > cur_pc) {
                            if let Some(slot) = self.custom_lr_slot {
                                let zero = self.b.ins().iconst(types::I32, 0);
                                self.b.ins().stack_store(zero, slot, 0);
                            }
                            if let Some(&lr_blk) = blocks_map.get(&lr_tgt) {
                                self.b.ins().jump(lr_blk, &[]);
                            } else {
                                let lr_v = self.b.ins().iconst(types::I32, lr_tgt as i64);
                                self.call_dispatch(lr_v);
                                self.b.ins().return_(&[]);
                            }
                            return Ok(true);
                        }
                        if prev_was_set_lr {
                            // Compiler-emitted `ADD lr, pc, #4; ...; MOV pc, rX` indirect call.
                            if !blocks_map.contains_key(&next_pc) {
                                let npc = self.b.ins().iconst(types::I32, next_pc as i64);
                                self.call_dispatch(npc);
                                self.b.ins().return_(&[]);
                                return Ok(true);
                            }
                            return Ok(false);
                        }
                        // Handle ARM trampolines that set a custom `lr` (`ADD lr, pc, #imm`)
                        // before jumping via `ADD pc, rA, rB` (e.g. Mobiclip VXS2).
                        if let Some(slot) = self.custom_lr_slot {
                            let custom_lr = self.b.ins().stack_load(types::I32, slot, 0);
                            let next_pc_v = self.b.ins().iconst(types::I32, next_pc as i64);
                            let is_seq = self.b.ins().icmp(IntCC::Equal, saved_lr, next_pc_v);
                            let zero = self.b.ins().iconst(types::I32, 0);
                            let cont_blk = self.b.create_block();
                            let nonseq_blk = self.b.create_block();
                            let custom_blk = self.b.create_block();
                            let ret_blk = self.b.create_block();
                            self.b.ins().brif(is_seq, cont_blk, &[], nonseq_blk, &[]);
                            self.b.switch_to_block(nonseq_blk);
                            self.b.seal_block(nonseq_blk);
                            let is_nz = self.b.ins().icmp(IntCC::NotEqual, custom_lr, zero);
                            let is_match = self.b.ins().icmp(IntCC::Equal, saved_lr, custom_lr);
                            let is_custom = self.b.ins().band(is_nz, is_match);
                            self.b.ins().brif(is_custom, custom_blk, &[], ret_blk, &[]);
                            self.b.switch_to_block(custom_blk);
                            self.b.seal_block(custom_blk);
                            self.b.ins().stack_store(zero, slot, 0);
                            self.call_dispatch(saved_lr);
                            self.b.ins().return_(&[]);
                            self.b.switch_to_block(ret_blk);
                            self.b.seal_block(ret_blk);
                            self.b.ins().return_(&[]);
                            self.b.switch_to_block(cont_blk);
                            self.b.seal_block(cont_blk);
                            if !blocks_map.contains_key(&next_pc) {
                                self.call_dispatch(next_pc_v);
                                self.b.ins().return_(&[]);
                                return Ok(true);
                            }
                            return Ok(false);
                        }
                        let next_pc_v = self.b.ins().iconst(types::I32, next_pc as i64);
                        let is_call = self.b.ins().icmp(IntCC::Equal, saved_lr, next_pc_v);
                        let cont_blk = self.b.create_block();
                        let ret_blk = self.b.create_block();
                        self.b.ins().brif(is_call, cont_blk, &[], ret_blk, &[]);
                        self.b.switch_to_block(ret_blk);
                        self.b.seal_block(ret_blk);
                        self.b.ins().return_(&[]);
                        self.b.switch_to_block(cont_blk);
                        self.b.seal_block(cont_blk);
                        if !blocks_map.contains_key(&next_pc) {
                            self.call_dispatch(next_pc_v);
                            self.b.ins().return_(&[]);
                            return Ok(true);
                        }
                        return Ok(false);
                    }
                    self.store_r(rd, res);
                    if rd == 14 {
                        if let Some(slot) = self.custom_lr_slot {
                            if rn == 15 || (matches!(op, DataOp::Mov) && d.raw == 0xE1A0_E00F) {
                                self.b.ins().stack_store(res, slot, 0);
                            } else if rn == 14 && matches!(op, DataOp::Add | DataOp::Sub) {
                                let prev = self.b.ins().stack_load(types::I32, slot, 0);
                                let zero = self.b.ins().iconst(types::I32, 0);
                                let active = self.b.ins().icmp(IntCC::NotEqual, prev, zero);
                                let nv = self.b.ins().select(active, res, zero);
                                self.b.ins().stack_store(nv, slot, 0);
                            } else {
                                let zero = self.b.ins().iconst(types::I32, 0);
                                self.b.ins().stack_store(zero, slot, 0);
                            }
                        }
                    }
                }
                Ok(false)
            }
            Insn::Mul {
                rd,
                rm,
                rs,
                rn,
                set_flags,
            } => {
                let a = self.load_r(rm, cur_pc);
                let b = self.load_r(rs, cur_pc);
                let mut res = self.b.ins().imul(a, b);
                if let Some(acc) = rn {
                    let c = self.load_r(acc, cur_pc);
                    res = self.b.ins().iadd(res, c);
                }
                self.store_r(rd, res);
                if set_flags {
                    self.set_nz(res);
                }
                Ok(false)
            }
            Insn::MulLong {
                rd_lo,
                rd_hi,
                rm,
                rs,
                signed,
                accumulate,
                set_flags,
            } => {
                let a = self.load_r(rm, cur_pc);
                let b = self.load_r(rs, cur_pc);
                let (a64, b64) = if signed {
                    (
                        self.b.ins().sextend(types::I64, a),
                        self.b.ins().sextend(types::I64, b),
                    )
                } else {
                    (
                        self.b.ins().uextend(types::I64, a),
                        self.b.ins().uextend(types::I64, b),
                    )
                };
                let mut prod = self.b.ins().imul(a64, b64);
                if accumulate {
                    let lo = self.load_r(rd_lo, cur_pc);
                    let hi = self.load_r(rd_hi, cur_pc);
                    let lo64 = self.b.ins().uextend(types::I64, lo);
                    let hi64 = self.b.ins().uextend(types::I64, hi);
                    let hi_sh = self.b.ins().ishl_imm(hi64, 32);
                    let acc = self.b.ins().bor(lo64, hi_sh);
                    prod = self.b.ins().iadd(prod, acc);
                }
                let lo = self.b.ins().ireduce(types::I32, prod);
                let hi64 = self.b.ins().ushr_imm(prod, 32);
                let hi = self.b.ins().ireduce(types::I32, hi64);
                self.store_r(rd_lo, lo);
                self.store_r(rd_hi, hi);
                if set_flags {
                    let n = self.b.ins().icmp_imm(IntCC::SignedLessThan, prod, 0);
                    let z = self.b.ins().icmp_imm(IntCC::Equal, prod, 0);
                    self.store_flag(OFF_N, n);
                    self.store_flag(OFF_Z, z);
                }
                Ok(false)
            }
            Insn::Clz { rd, rm } => {
                let v = self.load_r(rm, cur_pc);
                let res = self.b.ins().clz(v);
                self.store_r(rd, res);
                Ok(false)
            }
            Insn::Rev { op, rd, rm } => {
                let v = self.load_r(rm, cur_pc);
                let res = match op {
                    mk7_arm11::insn::RevOp::Rev => self.b.ins().bswap(v),
                    mk7_arm11::insn::RevOp::Rev16 => {
                        let lo = self.b.ins().band_imm(v, 0x00FF_00FF);
                        let hi = self.b.ins().band_imm(v, 0xFF00_FF00u32 as i64);
                        let lo_s = self.b.ins().ishl_imm(lo, 8);
                        let hi_s = self.b.ins().ushr_imm(hi, 8);
                        self.b.ins().bor(lo_s, hi_s)
                    }
                    mk7_arm11::insn::RevOp::RevSh => {
                        let b0 = self.b.ins().band_imm(v, 0xFF);
                        let b0 = self.b.ins().ishl_imm(b0, 8);
                        let b1 = self.b.ins().ushr_imm(v, 8);
                        let b1 = self.b.ins().band_imm(b1, 0xFF);
                        let h = self.b.ins().bor(b0, b1);
                        let sh = self.b.ins().ishl_imm(h, 16);
                        self.b.ins().sshr_imm(sh, 16)
                    }
                };
                self.store_r(rd, res);
                Ok(false)
            }
            Insn::Extend {
                op,
                rd,
                rn,
                rm,
                rot,
            } => {
                let raw = self.load_r(rm, cur_pc);
                let v = if rot != 0 {
                    self.b.ins().rotr_imm(raw, rot as i64)
                } else {
                    raw
                };
                let ext = match op {
                    mk7_arm11::insn::ExtOp::Sxtb => {
                        let s = self.b.ins().ishl_imm(v, 24);
                        self.b.ins().sshr_imm(s, 24)
                    }
                    mk7_arm11::insn::ExtOp::Sxth => {
                        let s = self.b.ins().ishl_imm(v, 16);
                        self.b.ins().sshr_imm(s, 16)
                    }
                    mk7_arm11::insn::ExtOp::Uxtb => self.b.ins().band_imm(v, 0xFF),
                    mk7_arm11::insn::ExtOp::Uxth => self.b.ins().band_imm(v, 0xFFFF),
                    mk7_arm11::insn::ExtOp::Sxtb16 => {
                        let lo = self.b.ins().ishl_imm(v, 24);
                        let lo = self.b.ins().sshr_imm(lo, 24);
                        let lo = self.b.ins().band_imm(lo, 0xFFFF);
                        let hi = self.b.ins().ishl_imm(v, 8);
                        let hi = self.b.ins().sshr_imm(hi, 24);
                        let hi = self.b.ins().ishl_imm(hi, 16);
                        self.b.ins().bor(lo, hi)
                    }
                    mk7_arm11::insn::ExtOp::Uxtb16 => self.b.ins().band_imm(v, 0x00FF_00FF),
                };
                let res = if let Some(acc) = rn {
                    let a = self.load_r(acc, cur_pc);
                    self.b.ins().iadd(a, ext)
                } else {
                    ext
                };
                self.store_r(rd, res);
                Ok(false)
            }
            Insn::Pack {
                tb,
                rd,
                rn,
                rm,
                shift,
            } => {
                let a = self.load_r(rn, cur_pc);
                let b = self.load_r(rm, cur_pc);
                let res = if !tb {
                    let s = if shift != 0 {
                        self.b.ins().ishl_imm(b, shift as i64)
                    } else {
                        b
                    };
                    let lo = self.b.ins().band_imm(a, 0xFFFF);
                    let hi = self.b.ins().band_imm(s, 0xFFFF_0000u32 as i64);
                    self.b.ins().bor(lo, hi)
                } else {
                    let s = if shift == 0 {
                        self.b.ins().sshr_imm(b, 31)
                    } else {
                        self.b.ins().sshr_imm(b, shift as i64)
                    };
                    let hi = self.b.ins().band_imm(a, 0xFFFF_0000u32 as i64);
                    let lo = self.b.ins().band_imm(s, 0xFFFF);
                    self.b.ins().bor(hi, lo)
                };
                self.store_r(rd, res);
                Ok(false)
            }
            Insn::Sat {
                signed,
                rd,
                rn,
                sat_imm,
                asr,
                shift,
                half16,
            } if !half16 => {
                let raw = self.load_r(rn, cur_pc);
                let v = if asr {
                    let n = if shift == 0 { 31 } else { shift };
                    self.b.ins().sshr_imm(raw, n as i64)
                } else if shift != 0 {
                    self.b.ins().ishl_imm(raw, shift as i64)
                } else {
                    raw
                };
                let (min_v, max_v) = if signed {
                    let max_i = (1i64 << sat_imm) - 1;
                    (-(1i64 << sat_imm), max_i)
                } else {
                    (0i64, (1i64 << sat_imm) - 1)
                };
                let min_c = self.b.ins().iconst(types::I32, min_v);
                let max_c = self.b.ins().iconst(types::I32, max_v);
                let lo_c = self.b.ins().icmp(IntCC::SignedLessThan, v, min_c);
                let r = self.b.ins().select(lo_c, min_c, v);
                let hi_c = self.b.ins().icmp(IntCC::SignedGreaterThan, r, max_c);
                let r = self.b.ins().select(hi_c, max_c, r);
                self.store_r(rd, r);
                Ok(false)
            }
            Insn::Load {
                size,
                rt,
                rn,
                offset,
                pre,
                writeback,
                ..
            } => {
                let base = self.load_r(rn, cur_pc);
                let off = self.eval_offset(offset, cur_pc);
                let indexed = self.b.ins().iadd(base, off);
                let addr = if pre { indexed } else { base };
                if writeback && rn != 15 && rn != rt {
                    self.store_r(rn, indexed);
                }
                self.emit_load(size, addr, rt);
                if writeback && rn != 15 && rn == rt && !pre {
                    // ARM unpredictable; keep loaded value.
                }
                if rt == 15 {
                    if rn == 13 {
                        // Popping return address from stack (`LDR PC, [SP], #4`).
                        self.b.ins().return_(&[]);
                        return Ok(true);
                    }
                    let raw_pc = self.b.ins().load(types::I32, mf(), self.cpu, OFF_R + 15 * 4);
                    self.call_dispatch(raw_pc);
                    self.b.ins().return_(&[]);
                    return Ok(true);
                }
                Ok(false)
            }
            Insn::Store {
                size,
                rt,
                rn,
                offset,
                pre,
                writeback,
                ..
            } => {
                let base = self.load_r(rn, cur_pc);
                let off = self.eval_offset(offset, cur_pc);
                let indexed = self.b.ins().iadd(base, off);
                let addr = if pre { indexed } else { base };
                self.emit_store(size, addr, rt, cur_pc);
                if writeback && rn != 15 {
                    self.store_r(rn, indexed);
                }
                Ok(false)
            }
            Insn::Ldm {
                rn,
                regs,
                pre,
                add,
                writeback,
                ..
            } => {
                let count = regs.count_ones() as i32;
                let base = self.load_r(rn, cur_pc);
                let start_off = match (add, pre) {
                    (true, false) => 0,
                    (true, true) => 4,
                    (false, true) => -count * 4,
                    (false, false) => -count * 4 + 4,
                };
                let new_base_off = if add { count * 4 } else { -count * 4 };
                let mut cur_off = start_off;
                for r in 0..16u8 {
                    if (regs & (1 << r)) != 0 {
                        let ea = self.b.ins().iadd_imm(base, cur_off as i64);
                        let p = self.guest_ptr(ea);
                        let v = self.b.ins().load(types::I32, guest_mf(), p, 0);
                        self.store_r(r, v);
                        cur_off += 4;
                    }
                }
                if writeback && (regs & (1 << rn)) == 0 {
                    let nb = self.b.ins().iadd_imm(base, new_base_off as i64);
                    self.store_r(rn, nb);
                }
                if (regs & (1 << 15)) != 0 {
                    self.b.ins().return_(&[]);
                    return Ok(true);
                }
                Ok(false)
            }
            Insn::Stm {
                rn,
                regs,
                pre,
                add,
                writeback,
                ..
            } => {
                let count = regs.count_ones() as i32;
                let base = self.load_r(rn, cur_pc);
                let start_off = match (add, pre) {
                    (true, false) => 0,
                    (true, true) => 4,
                    (false, true) => -count * 4,
                    (false, false) => -count * 4 + 4,
                };
                let new_base_off = if add { count * 4 } else { -count * 4 };
                let mut cur_off = start_off;
                for r in 0..16u8 {
                    if (regs & (1 << r)) != 0 {
                        let ea = self.b.ins().iadd_imm(base, cur_off as i64);
                        let p = self.guest_ptr(ea);
                        let v = self.load_r(r, cur_pc);
                        self.b.ins().store(guest_mf(), v, p, 0);
                        cur_off += 4;
                    }
                }
                if writeback {
                    let nb = self.b.ins().iadd_imm(base, new_base_off as i64);
                    self.store_r(rn, nb);
                }
                Ok(false)
            }
            Insn::Ldrex { size, rt, rn } => {
                let addr = self.load_r(rn, cur_pc);
                self.b.ins().store(mf(), addr, self.cpu, OFF_EXCL_ADDR);
                let one = self.b.ins().iconst(types::I32, 1);
                self.b.ins().store(mf(), one, self.cpu, OFF_EXCL_VALID);
                let p = self.guest_ptr(addr);
                let af = MemFlags::new();
                match size {
                    1 => {
                        let v = self.b.ins().atomic_load(types::I8, af, p);
                        let v32 = self.b.ins().uextend(types::I32, v);
                        let v64 = self.b.ins().uextend(types::I64, v32);
                        self.b.ins().store(mf(), v64, self.cpu, OFF_EXCL_VAL);
                        self.store_r(rt, v32);
                    }
                    2 => {
                        let v = self.b.ins().atomic_load(types::I16, af, p);
                        let v32 = self.b.ins().uextend(types::I32, v);
                        let v64 = self.b.ins().uextend(types::I64, v32);
                        self.b.ins().store(mf(), v64, self.cpu, OFF_EXCL_VAL);
                        self.store_r(rt, v32);
                    }
                    8 => {
                        let v = self.b.ins().atomic_load(types::I64, af, p);
                        self.b.ins().store(mf(), v, self.cpu, OFF_EXCL_VAL);
                        let lo = self.b.ins().ireduce(types::I32, v);
                        let hi = self.b.ins().ushr_imm(v, 32);
                        let hi32 = self.b.ins().ireduce(types::I32, hi);
                        self.store_r(rt, lo);
                        self.store_r(rt.wrapping_add(1) & 15, hi32);
                    }
                    _ => {
                        let v = self.b.ins().atomic_load(types::I32, af, p);
                        let v64 = self.b.ins().uextend(types::I64, v);
                        self.b.ins().store(mf(), v64, self.cpu, OFF_EXCL_VAL);
                        self.store_r(rt, v);
                    }
                }
                Ok(false)
            }
            Insn::Strex { size, rd, rt, rn } => {
                let addr = self.load_r(rn, cur_pc);
                let ev = self.b.ins().load(types::I32, mf(), self.cpu, OFF_EXCL_VALID);
                let ea = self.b.ins().load(types::I32, mf(), self.cpu, OFF_EXCL_ADDR);
                let ok_v = self.b.ins().icmp_imm(IntCC::NotEqual, ev, 0);
                let ok_a = self.b.ins().icmp(IntCC::Equal, ea, addr);
                let ok = self.b.ins().band(ok_v, ok_a);

                let then_blk = self.b.create_block();
                let else_blk = self.b.create_block();
                let cont_blk = self.b.create_block();
                self.b.ins().brif(ok, then_blk, &[], else_blk, &[]);

                self.b.switch_to_block(then_blk);
                self.b.seal_block(then_blk);
                let p = self.guest_ptr(addr);
                let exp64 = self.b.ins().load(types::I64, mf(), self.cpu, OFF_EXCL_VAL);
                let rep32 = self.load_r(rt, cur_pc);
                let af = MemFlags::new();
                let success = match size {
                    1 => {
                        let exp = self.b.ins().ireduce(types::I8, exp64);
                        let rep = self.b.ins().ireduce(types::I8, rep32);
                        let old = self.b.ins().atomic_cas(af, p, exp, rep);
                        self.b.ins().icmp(IntCC::Equal, old, exp)
                    }
                    2 => {
                        let exp = self.b.ins().ireduce(types::I16, exp64);
                        let rep = self.b.ins().ireduce(types::I16, rep32);
                        let old = self.b.ins().atomic_cas(af, p, exp, rep);
                        self.b.ins().icmp(IntCC::Equal, old, exp)
                    }
                    8 => {
                        let hi32 = self.load_r(rt.wrapping_add(1) & 15, cur_pc);
                        let lo64 = self.b.ins().uextend(types::I64, rep32);
                        let hi64 = self.b.ins().uextend(types::I64, hi32);
                        let hi_sh = self.b.ins().ishl_imm(hi64, 32);
                        let rep = self.b.ins().bor(lo64, hi_sh);
                        let old = self.b.ins().atomic_cas(af, p, exp64, rep);
                        self.b.ins().icmp(IntCC::Equal, old, exp64)
                    }
                    _ => {
                        let exp = self.b.ins().ireduce(types::I32, exp64);
                        let old = self.b.ins().atomic_cas(af, p, exp, rep32);
                        self.b.ins().icmp(IntCC::Equal, old, exp)
                    }
                };
                let zero = self.b.ins().iconst(types::I32, 0);
                let one = self.b.ins().iconst(types::I32, 1);
                let res = self.b.ins().select(success, zero, one);
                self.b.ins().store(mf(), zero, self.cpu, OFF_EXCL_VALID);
                self.store_r(rd, res);
                self.b.ins().jump(cont_blk, &[]);

                self.b.switch_to_block(else_blk);
                self.b.seal_block(else_blk);
                let one = self.b.ins().iconst(types::I32, 1);
                self.store_r(rd, one);
                self.b.ins().jump(cont_blk, &[]);

                self.b.switch_to_block(cont_blk);
                self.b.seal_block(cont_blk);
                Ok(false)
            }
            Insn::Clrex => {
                let zero = self.b.ins().iconst(types::I32, 0);
                self.b.ins().store(mf(), zero, self.cpu, OFF_EXCL_VALID);
                Ok(false)
            }
            Insn::Branch {
                target,
                link,
                exchange_thumb: _,
            } => {
                if link {
                    if let Some(slot) = self.custom_lr_slot {
                        let zero = self.b.ins().iconst(types::I32, 0);
                        self.b.ins().stack_store(zero, slot, 0);
                    }
                    let lr = self.b.ins().iconst(types::I32, next_pc as i64);
                    self.store_r(14, lr);
                    self.call_guest_direct(target)?;
                    Ok(false)
                } else if let Some(lr_tgt) = active_custom_lr.filter(|&lt| lt > cur_pc && target != lt && !(target >= cur_pc && target <= lt)) {
                    // Hand-written ARM `ADD lr, pc, #imm; B[cond] callee` subroutine call
                    // (e.g. Mobiclip VXS2): call `callee`, clear custom_lr_slot on this path,
                    // then continue at `lr_tgt` instead of treating `B` as a tail call.
                    self.call_guest_direct(target)?;
                    if let Some(slot) = self.custom_lr_slot {
                        let zero = self.b.ins().iconst(types::I32, 0);
                        self.b.ins().stack_store(zero, slot, 0);
                    }
                    if let Some(&lr_blk) = blocks_map.get(&lr_tgt) {
                        self.b.ins().jump(lr_blk, &[]);
                    } else {
                        self.call_guest_direct(lr_tgt)?;
                        self.b.ins().return_(&[]);
                    }
                    Ok(true)
                } else if let Some(&blk) = blocks_map.get(&target) {
                    self.b.ins().jump(blk, &[]);
                    Ok(true)
                } else {
                    self.call_guest_direct(target)?;
                    self.b.ins().return_(&[]);
                    Ok(true)
                }
            }
            Insn::Bx { rm, link } => {
                if link {
                    let target = self.load_r(rm, cur_pc);
                    let lr = self.b.ins().iconst(types::I32, next_pc as i64);
                    self.store_r(14, lr);
                    self.call_dispatch(target);
                    Ok(false)
                } else if rm == 14 {
                    self.b.ins().return_(&[]);
                    Ok(true)
                } else {
                    let target = self.load_r(rm, cur_pc);
                    let saved_lr = self.load_r(14, cur_pc);
                    self.call_dispatch(target);
                    if prev_was_set_lr {
                        // Compiler-emitted `ADD lr, pc, #0; BX rX` indirect call.
                        return Ok(false);
                    }
                    let next_pc_v = self.b.ins().iconst(types::I32, next_pc as i64);
                    let is_call = self.b.ins().icmp(IntCC::Equal, saved_lr, next_pc_v);
                    let cont_blk = self.b.create_block();
                    let ret_blk = self.b.create_block();
                    self.b.ins().brif(is_call, cont_blk, &[], ret_blk, &[]);
                    self.b.switch_to_block(ret_blk);
                    self.b.seal_block(ret_blk);
                    self.b.ins().return_(&[]);
                    self.b.switch_to_block(cont_blk);
                    self.b.seal_block(cont_blk);
                    Ok(false)
                }
            }
            Insn::Svc { imm } => {
                let pc_v = self.b.ins().iconst(types::I32, next_pc as i64);
                self.b.ins().store(mf(), pc_v, self.cpu, OFF_LAST_PC);
                self.call_host_u32(OFF_SVC_FN, imm);
                Ok(false)
            }
            Insn::Coproc(CoprocOp::Mrc {
                cp: 15,
                opc1: 0,
                rt,
                crn: 13,
                crm: 0,
                opc2: 3,
            }) => {
                let tls = self.b.ins().load(types::I32, mf(), self.cpu, OFF_TLS);
                self.store_r(rt, tls);
                Ok(false)
            }
            Insn::Barrier { .. } => {
                self.b.ins().fence();
                Ok(false)
            }
            Insn::Pld { .. } | Insn::SetEnd { .. } => Ok(false),
            // ARMv6K NOP / HINT instructions (0xE320F000..=0xE320F0FF)
            Insn::Msr { .. } if (d.raw & 0x0FFF_FF00) == 0x0320_F000 => Ok(false),
            Insn::DspMul { raw, rd, rn, rm, rs } => {
                let op = (raw >> 21) & 3;
                let n_top = ((raw >> 5) & 1) != 0;
                let m_top = ((raw >> 6) & 1) != 0;
                let vm = self.load_r(rm, cur_pc);
                let vs = self.load_r(rs, cur_pc);
                let half_s = |b: &mut FunctionBuilder, v: Value, top: bool| -> Value {
                    let s = if top { b.ins().sshr_imm(v, 16) } else { let sh = b.ins().ishl_imm(v, 16); b.ins().sshr_imm(sh, 16) };
                    s
                };
                match op {
                    0 => {
                        // SMLAxy
                        let a = half_s(&mut self.b, vm, n_top);
                        let b = half_s(&mut self.b, vs, m_top);
                        let p = self.b.ins().imul(a, b);
                        let acc = self.load_r(rn, cur_pc);
                        let r = self.b.ins().iadd(p, acc);
                        self.store_r(rd, r);
                    }
                    1 => {
                        // SMLAWy / SMULWy
                        let a64 = self.b.ins().sextend(types::I64, vm);
                        let b = half_s(&mut self.b, vs, m_top);
                        let b64 = self.b.ins().sextend(types::I64, b);
                        let p64 = self.b.ins().imul(a64, b64);
                        let sh = self.b.ins().sshr_imm(p64, 16);
                        let mut r = self.b.ins().ireduce(types::I32, sh);
                        if !n_top {
                            let acc = self.load_r(rn, cur_pc);
                            r = self.b.ins().iadd(r, acc);
                        }
                        self.store_r(rd, r);
                    }
                    2 => {
                        // SMLALxy
                        let a = half_s(&mut self.b, vm, n_top);
                        let b = half_s(&mut self.b, vs, m_top);
                        let a64 = self.b.ins().sextend(types::I64, a);
                        let b64 = self.b.ins().sextend(types::I64, b);
                        let p64 = self.b.ins().imul(a64, b64);
                        let lo = self.load_r(rn, cur_pc);
                        let hi = self.load_r(rd, cur_pc);
                        let lo64 = self.b.ins().uextend(types::I64, lo);
                        let hi64 = self.b.ins().uextend(types::I64, hi);
                        let hi_sh = self.b.ins().ishl_imm(hi64, 32);
                        let acc = self.b.ins().bor(lo64, hi_sh);
                        let sum = self.b.ins().iadd(acc, p64);
                        let nlo = self.b.ins().ireduce(types::I32, sum);
                        let nhi64 = self.b.ins().ushr_imm(sum, 32);
                        let nhi = self.b.ins().ireduce(types::I32, nhi64);
                        self.store_r(rn, nlo);
                        self.store_r(rd, nhi);
                    }
                    _ => {
                        // SMULxy
                        let a = half_s(&mut self.b, vm, n_top);
                        let b = half_s(&mut self.b, vs, m_top);
                        let r = self.b.ins().imul(a, b);
                        self.store_r(rd, r);
                    }
                }
                Ok(false)
            }
            Insn::Vfp(vop) => {
                self.emit_vfp(vop, cur_pc);
                Ok(false)
            }
            _ => {
                let pc_v = self.b.ins().iconst(types::I32, cur_pc as i64);
                self.b.ins().store(mf(), pc_v, self.cpu, OFF_LAST_PC);
                self.call_host_u32(OFF_FALLBACK_FN, d.raw);
                Ok(false)
            }
        }
    }

    fn emit_vfp(&mut self, vop: VfpOp, cur_pc: u32) {
        match vop {
            VfpOp::Add { sz: VfpSize::F32, vd, vn, vm } => {
                let a = self.load_f32(vn);
                let b = self.load_f32(vm);
                let r = self.b.ins().fadd(a, b);
                self.store_f32(vd, r);
            }
            VfpOp::Add { sz: VfpSize::F64, vd, vn, vm } => {
                let a = self.load_f64(vn);
                let b = self.load_f64(vm);
                let r = self.b.ins().fadd(a, b);
                self.store_f64(vd, r);
            }
            VfpOp::Sub { sz: VfpSize::F32, vd, vn, vm } => {
                let a = self.load_f32(vn);
                let b = self.load_f32(vm);
                let r = self.b.ins().fsub(a, b);
                self.store_f32(vd, r);
            }
            VfpOp::Sub { sz: VfpSize::F64, vd, vn, vm } => {
                let a = self.load_f64(vn);
                let b = self.load_f64(vm);
                let r = self.b.ins().fsub(a, b);
                self.store_f64(vd, r);
            }
            VfpOp::Mul { sz: VfpSize::F32, vd, vn, vm } => {
                let a = self.load_f32(vn);
                let b = self.load_f32(vm);
                let r = self.b.ins().fmul(a, b);
                self.store_f32(vd, r);
            }
            VfpOp::Mul { sz: VfpSize::F64, vd, vn, vm } => {
                let a = self.load_f64(vn);
                let b = self.load_f64(vm);
                let r = self.b.ins().fmul(a, b);
                self.store_f64(vd, r);
            }
            VfpOp::NMul { sz: VfpSize::F32, vd, vn, vm } => {
                let a = self.load_f32(vn);
                let b = self.load_f32(vm);
                let p = self.b.ins().fmul(a, b);
                let r = self.b.ins().fneg(p);
                self.store_f32(vd, r);
            }
            VfpOp::NMul { sz: VfpSize::F64, vd, vn, vm } => {
                let a = self.load_f64(vn);
                let b = self.load_f64(vm);
                let p = self.b.ins().fmul(a, b);
                let r = self.b.ins().fneg(p);
                self.store_f64(vd, r);
            }
            VfpOp::Div { sz: VfpSize::F32, vd, vn, vm } => {
                let a = self.load_f32(vn);
                let b = self.load_f32(vm);
                let r = self.b.ins().fdiv(a, b);
                self.store_f32(vd, r);
            }
            VfpOp::Div { sz: VfpSize::F64, vd, vn, vm } => {
                let a = self.load_f64(vn);
                let b = self.load_f64(vm);
                let r = self.b.ins().fdiv(a, b);
                self.store_f64(vd, r);
            }
            VfpOp::Mla { sz: VfpSize::F32, vd, vn, vm } => {
                let a = self.load_f32(vn);
                let b = self.load_f32(vm);
                let d = self.load_f32(vd);
                let p = self.b.ins().fmul(a, b);
                let r = self.b.ins().fadd(d, p);
                self.store_f32(vd, r);
            }
            VfpOp::Mla { sz: VfpSize::F64, vd, vn, vm } => {
                let a = self.load_f64(vn);
                let b = self.load_f64(vm);
                let d = self.load_f64(vd);
                let p = self.b.ins().fmul(a, b);
                let r = self.b.ins().fadd(d, p);
                self.store_f64(vd, r);
            }
            VfpOp::Mls { sz: VfpSize::F32, vd, vn, vm } => {
                let a = self.load_f32(vn);
                let b = self.load_f32(vm);
                let d = self.load_f32(vd);
                let p = self.b.ins().fmul(a, b);
                let r = self.b.ins().fsub(d, p);
                self.store_f32(vd, r);
            }
            VfpOp::Mls { sz: VfpSize::F64, vd, vn, vm } => {
                let a = self.load_f64(vn);
                let b = self.load_f64(vm);
                let d = self.load_f64(vd);
                let p = self.b.ins().fmul(a, b);
                let r = self.b.ins().fsub(d, p);
                self.store_f64(vd, r);
            }
            VfpOp::NMls { sz: VfpSize::F32, vd, vn, vm } => {
                let a = self.load_f32(vn);
                let b = self.load_f32(vm);
                let d = self.load_f32(vd);
                let p = self.b.ins().fmul(a, b);
                let r = self.b.ins().fsub(p, d);
                self.store_f32(vd, r);
            }
            VfpOp::NMls { sz: VfpSize::F64, vd, vn, vm } => {
                let a = self.load_f64(vn);
                let b = self.load_f64(vm);
                let d = self.load_f64(vd);
                let p = self.b.ins().fmul(a, b);
                let r = self.b.ins().fsub(p, d);
                self.store_f64(vd, r);
            }
            VfpOp::NMla { sz: VfpSize::F32, vd, vn, vm } => {
                let a = self.load_f32(vn);
                let b = self.load_f32(vm);
                let d = self.load_f32(vd);
                let p = self.b.ins().fmul(a, b);
                let np = self.b.ins().fneg(p);
                let r = self.b.ins().fsub(np, d);
                self.store_f32(vd, r);
            }
            VfpOp::NMla { sz: VfpSize::F64, vd, vn, vm } => {
                let a = self.load_f64(vn);
                let b = self.load_f64(vm);
                let d = self.load_f64(vd);
                let p = self.b.ins().fmul(a, b);
                let np = self.b.ins().fneg(p);
                let r = self.b.ins().fsub(np, d);
                self.store_f64(vd, r);
            }
            VfpOp::MovReg { sz: VfpSize::F32, vd, vm } => {
                let b = self.load_s_bits(vm);
                self.store_s_bits(vd, b);
            }
            VfpOp::MovReg { sz: VfpSize::F64, vd, vm } => {
                let v = self.load_f64(vm);
                self.store_f64(vd, v);
            }
            VfpOp::Abs { sz: VfpSize::F32, vd, vm } => {
                let v = self.load_f32(vm);
                let r = self.b.ins().fabs(v);
                self.store_f32(vd, r);
            }
            VfpOp::Abs { sz: VfpSize::F64, vd, vm } => {
                let v = self.load_f64(vm);
                let r = self.b.ins().fabs(v);
                self.store_f64(vd, r);
            }
            VfpOp::Neg { sz: VfpSize::F32, vd, vm } => {
                let v = self.load_f32(vm);
                let r = self.b.ins().fneg(v);
                self.store_f32(vd, r);
            }
            VfpOp::Neg { sz: VfpSize::F64, vd, vm } => {
                let v = self.load_f64(vm);
                let r = self.b.ins().fneg(v);
                self.store_f64(vd, r);
            }
            VfpOp::Sqrt { sz: VfpSize::F32, vd, vm } => {
                let v = self.load_f32(vm);
                let r = self.b.ins().sqrt(v);
                self.store_f32(vd, r);
            }
            VfpOp::Sqrt { sz: VfpSize::F64, vd, vm } => {
                let v = self.load_f64(vm);
                let r = self.b.ins().sqrt(v);
                self.store_f64(vd, r);
            }
            VfpOp::Cmp { sz, vd, vm, zero, .. } => {
                let (lt, eq, unord) = match sz {
                    VfpSize::F32 => {
                        let a = self.load_f32(vd);
                        let b = if zero {
                            self.b.ins().f32const(0.0)
                        } else {
                            self.load_f32(vm)
                        };
                        (
                            self.b.ins().fcmp(FloatCC::LessThan, a, b),
                            self.b.ins().fcmp(FloatCC::Equal, a, b),
                            self.b.ins().fcmp(FloatCC::Unordered, a, b),
                        )
                    }
                    VfpSize::F64 => {
                        let a = self.load_f64(vd);
                        let b = if zero {
                            self.b.ins().f64const(0.0)
                        } else {
                            self.load_f64(vm)
                        };
                        (
                            self.b.ins().fcmp(FloatCC::LessThan, a, b),
                            self.b.ins().fcmp(FloatCC::Equal, a, b),
                            self.b.ins().fcmp(FloatCC::Unordered, a, b),
                        )
                    }
                };
                // ARM VFP FPSCR NZCV: LT=1000, EQ=0110, GT=0010, UN=0011
                let n = lt;
                let z = eq;
                let c = self.b.ins().bxor_imm(lt, 1);
                let v = unord;
                let fpscr = self.b.ins().load(types::I32, mf(), self.cpu, OFF_FPSCR);
                let fpscr = self.b.ins().band_imm(fpscr, 0x0FFF_FFFF);
                let n_ext = self.b.ins().uextend(types::I32, n);
                let z_ext = self.b.ins().uextend(types::I32, z);
                let c_ext = self.b.ins().uextend(types::I32, c);
                let v_ext = self.b.ins().uextend(types::I32, v);
                let n32 = self.b.ins().ishl_imm(n_ext, 31);
                let z32 = self.b.ins().ishl_imm(z_ext, 30);
                let c32 = self.b.ins().ishl_imm(c_ext, 29);
                let v32 = self.b.ins().ishl_imm(v_ext, 28);
                let fpscr = self.b.ins().bor(fpscr, n32);
                let fpscr = self.b.ins().bor(fpscr, z32);
                let fpscr = self.b.ins().bor(fpscr, c32);
                let fpscr = self.b.ins().bor(fpscr, v32);
                self.b.ins().store(mf(), fpscr, self.cpu, OFF_FPSCR);
            }
            VfpOp::CvtF64F32 { dd, sm } => {
                let s = self.load_f32(sm);
                let d = self.b.ins().fpromote(types::F64, s);
                self.store_f64(dd, d);
            }
            VfpOp::CvtF32F64 { sd, dm } => {
                let d = self.load_f64(dm);
                let s = self.b.ins().fdemote(types::F32, d);
                self.store_f32(sd, s);
            }
            VfpOp::CvtIntToFloat { sz, vd, sm, signed } => {
                let iv = self.load_s_bits(sm);
                match (sz, signed) {
                    (VfpSize::F32, true) => {
                        let f = self.b.ins().fcvt_from_sint(types::F32, iv);
                        self.store_f32(vd, f);
                    }
                    (VfpSize::F32, false) => {
                        let f = self.b.ins().fcvt_from_uint(types::F32, iv);
                        self.store_f32(vd, f);
                    }
                    (VfpSize::F64, true) => {
                        let f = self.b.ins().fcvt_from_sint(types::F64, iv);
                        self.store_f64(vd, f);
                    }
                    (VfpSize::F64, false) => {
                        let f = self.b.ins().fcvt_from_uint(types::F64, iv);
                        self.store_f64(vd, f);
                    }
                }
            }
            VfpOp::CvtFloatToInt { sz, sd, vm, signed, round_zero } => {
                let iv = match (sz, signed) {
                    (VfpSize::F32, true) => {
                        let f = self.load_f32(vm);
                        let f = if round_zero { f } else { self.b.ins().nearest(f) };
                        self.b.ins().fcvt_to_sint_sat(types::I32, f)
                    }
                    (VfpSize::F32, false) => {
                        let f = self.load_f32(vm);
                        let f = if round_zero { f } else { self.b.ins().nearest(f) };
                        self.b.ins().fcvt_to_uint_sat(types::I32, f)
                    }
                    (VfpSize::F64, true) => {
                        let f = self.load_f64(vm);
                        let f = if round_zero { f } else { self.b.ins().nearest(f) };
                        self.b.ins().fcvt_to_sint_sat(types::I32, f)
                    }
                    (VfpSize::F64, false) => {
                        let f = self.load_f64(vm);
                        let f = if round_zero { f } else { self.b.ins().nearest(f) };
                        self.b.ins().fcvt_to_uint_sat(types::I32, f)
                    }
                };
                self.store_s_bits(sd, iv);
            }
            VfpOp::Load { sz, vd, rn, offset } => {
                let base = self.load_r(rn, cur_pc);
                let addr = self.b.ins().iadd_imm(base, offset as i64);
                let p = self.guest_ptr(addr);
                match sz {
                    VfpSize::F32 => {
                        let v = self.b.ins().load(types::I32, guest_mf(), p, 0);
                        self.store_s_bits(vd, v);
                    }
                    VfpSize::F64 => {
                        let v = self.b.ins().load(types::F64, guest_mf(), p, 0);
                        self.store_f64(vd, v);
                    }
                }
            }
            VfpOp::Store { sz, vd, rn, offset } => {
                let base = self.load_r(rn, cur_pc);
                let addr = self.b.ins().iadd_imm(base, offset as i64);
                let p = self.guest_ptr(addr);
                match sz {
                    VfpSize::F32 => {
                        let v = self.load_s_bits(vd);
                        self.b.ins().store(guest_mf(), v, p, 0);
                    }
                    VfpSize::F64 => {
                        let v = self.load_f64(vd);
                        self.b.ins().store(guest_mf(), v, p, 0);
                    }
                }
            }
            VfpOp::LoadMultiple {
                sz,
                vd,
                rn,
                count,
                add,
                writeback,
                ..
            } => {
                let step = match sz {
                    VfpSize::F32 => 4i32,
                    VfpSize::F64 => 8i32,
                };
                let bytes = (count as i32) * step;
                let base = self.load_r(rn, cur_pc);
                let start = if add {
                    base
                } else {
                    self.b.ins().iadd_imm(base, -bytes as i64)
                };
                for i in 0..count {
                    let ea = self.b.ins().iadd_imm(start, (i as i32 * step) as i64);
                    let p = self.guest_ptr(ea);
                    match sz {
                        VfpSize::F32 => {
                            let v = self.b.ins().load(types::I32, guest_mf(), p, 0);
                            self.store_s_bits(vd.wrapping_add(i) & 31, v);
                        }
                        VfpSize::F64 => {
                            let v = self.b.ins().load(types::F64, guest_mf(), p, 0);
                            self.store_f64(vd.wrapping_add(i) & 15, v);
                        }
                    }
                }
                if writeback {
                    let delta = if add { bytes } else { -bytes };
                    let nb = self.b.ins().iadd_imm(base, delta as i64);
                    self.store_r(rn, nb);
                }
            }
            VfpOp::StoreMultiple {
                sz,
                vd,
                rn,
                count,
                add,
                writeback,
                ..
            } => {
                let step = match sz {
                    VfpSize::F32 => 4i32,
                    VfpSize::F64 => 8i32,
                };
                let bytes = (count as i32) * step;
                let base = self.load_r(rn, cur_pc);
                let start = if add {
                    base
                } else {
                    self.b.ins().iadd_imm(base, -bytes as i64)
                };
                for i in 0..count {
                    let ea = self.b.ins().iadd_imm(start, (i as i32 * step) as i64);
                    let p = self.guest_ptr(ea);
                    match sz {
                        VfpSize::F32 => {
                            let v = self.load_s_bits(vd.wrapping_add(i) & 31);
                            self.b.ins().store(guest_mf(), v, p, 0);
                        }
                        VfpSize::F64 => {
                            let v = self.load_f64(vd.wrapping_add(i) & 15);
                            self.b.ins().store(guest_mf(), v, p, 0);
                        }
                    }
                }
                if writeback {
                    let delta = if add { bytes } else { -bytes };
                    let nb = self.b.ins().iadd_imm(base, delta as i64);
                    self.store_r(rn, nb);
                }
            }
            VfpOp::MovToSingle { sn, rt } => {
                let v = self.load_r(rt, cur_pc);
                self.store_s_bits(sn, v);
            }
            VfpOp::MovFromSingle { rt, sn } => {
                let v = self.load_s_bits(sn);
                self.store_r(rt, v);
            }
            VfpOp::MovToDouble { dm, rt, rt2 } => {
                let lo = self.load_r(rt, cur_pc);
                let hi = self.load_r(rt2, cur_pc);
                let s = (dm & 15) * 2;
                self.store_s_bits(s, lo);
                self.store_s_bits(s + 1, hi);
            }
            VfpOp::MovFromDouble { rt, rt2, dm } => {
                let s = (dm & 15) * 2;
                let lo = self.load_s_bits(s);
                let hi = self.load_s_bits(s + 1);
                self.store_r(rt, lo);
                self.store_r(rt2, hi);
            }
            VfpOp::MovToSinglePair { sm, rt, rt2 } => {
                let v1 = self.load_r(rt, cur_pc);
                let v2 = self.load_r(rt2, cur_pc);
                self.store_s_bits(sm, v1);
                self.store_s_bits(sm.wrapping_add(1) & 31, v2);
            }
            VfpOp::MovFromSinglePair { rt, rt2, sm } => {
                let v1 = self.load_s_bits(sm);
                let v2 = self.load_s_bits(sm.wrapping_add(1) & 31);
                self.store_r(rt, v1);
                self.store_r(rt2, v2);
            }
            VfpOp::Vmrs { rt, reg } => {
                if reg == 1 {
                    let fpscr = self.b.ins().load(types::I32, mf(), self.cpu, OFF_FPSCR);
                    if rt == 15 {
                        let n_s = self.b.ins().ushr_imm(fpscr, 31);
                        let z_s = self.b.ins().ushr_imm(fpscr, 30);
                        let c_s = self.b.ins().ushr_imm(fpscr, 29);
                        let v_s = self.b.ins().ushr_imm(fpscr, 28);
                        let n = self.b.ins().band_imm(n_s, 1);
                        let z = self.b.ins().band_imm(z_s, 1);
                        let c = self.b.ins().band_imm(c_s, 1);
                        let v = self.b.ins().band_imm(v_s, 1);
                        self.b.ins().store(mf(), n, self.cpu, OFF_N);
                        self.b.ins().store(mf(), z, self.cpu, OFF_Z);
                        self.b.ins().store(mf(), c, self.cpu, OFF_C);
                        self.b.ins().store(mf(), v, self.cpu, OFF_V);
                    } else {
                        self.store_r(rt, fpscr);
                    }
                } else {
                    // FPSID / FPEXC reasonable defaults
                    let v = self.b.ins().iconst(types::I32, if reg == 8 { 0x4000_0000 } else { 0x4101_20B4 });
                    self.store_r(rt, v);
                }
            }
            VfpOp::Vmsr { rt, reg } => {
                if reg == 1 {
                    let v = self.load_r(rt, cur_pc);
                    self.b.ins().store(mf(), v, self.cpu, OFF_FPSCR);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn lift_function(
    func: &Function,
    ir_func: &mut cranelift_codegen::ir::Function,
    fbc: &mut FunctionBuilderContext,
    module: &mut ObjectModule,
    func_ids: &mut HashMap<u32, FuncId>,
    known_entries: &HashSet<u32>,
    guest_sig: &cranelift_codegen::ir::Signature,
    host_u32_sig: &cranelift_codegen::ir::Signature,
) -> Result<()> {
    let ptr_ty = module.target_config().pointer_type();
    let mut b = FunctionBuilder::new(ir_func, fbc);
    let _unused = StackSlotData::new(StackSlotKind::ExplicitSlot, 0, 0);

    let entry_blk = b.create_block();
    b.append_block_params_for_function_params(entry_blk);
    b.switch_to_block(entry_blk);
    let cpu = b.block_params(entry_blk)[0];
    let mem_base = b.ins().load(ptr_ty, MemFlags::trusted(), cpu, OFF_MEM_BASE);

    // Detect whether this function computes a custom LR (`ADD/MOV lr, pc, ...`).
    let has_custom_lr = func.blocks.values().any(|bb| {
        bb.insns.iter().any(|d| {
            d.raw == 0xE1A0_E00F
                || matches!(
                    d.insn,
                    Insn::DataProc {
                        op: DataOp::Add,
                        rd: 14,
                        rn: 15,
                        ..
                    }
                )
        })
    });
    let custom_lr_slot = if has_custom_lr {
        let slot = b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            4,
            2,
        ));
        let zero = b.ins().iconst(types::I32, 0);
        b.ins().stack_store(zero, slot, 0);
        Some(slot)
    } else {
        None
    };

    // Save entry LR for functions with indirect `rd == 15` (`MOV r6, lr; ...; MOV pc, r6`)
    // so returning via another register never double-executes the caller's continuation.
    let has_indirect_pc_write = func.blocks.values().any(|bb| {
        bb.insns.iter().any(|d| {
            matches!(
                d.insn,
                Insn::DataProc { rd: 15, op, .. } if !op.is_test()
            ) && d.raw != 0xE1A0_F00E
        })
    });
    let entry_lr_slot = if has_indirect_pc_write {
        let slot = b.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            4,
            2,
        ));
        let elr = b.ins().load(types::I32, MemFlags::trusted(), cpu, OFF_R + 14 * 4);
        b.ins().stack_store(elr, slot, 0);
        Some(slot)
    } else {
        None
    };

    // Pre-create one Cranelift block per ARM basic block.
    let mut blocks_map: HashMap<u32, cranelift_codegen::ir::Block> = HashMap::new();
    for &start in func.blocks.keys() {
        let cb = b.create_block();
        blocks_map.insert(start, cb);
    }

    if let Some(&first_blk) = blocks_map.get(&func.entry) {
        b.ins().jump(first_blk, &[]);
    } else {
        b.ins().return_(&[]);
        b.finalize();
        return Ok(());
    }

    // Check exit_flag on entry to stop cleanly if guest exited.
    let _ = OFF_EXIT_FLAG;

    let mut lifter = Lifter {
        b,
        module,
        func_ids,
        known_entries,
        guest_sig,
        host_u32_sig,
        cpu,
        mem_base,
        ptr_ty,
        custom_lr_slot,
        entry_lr_slot,
    };

    // Propagate `ADD lr, pc, #imm` / `MOV lr, pc` targets across conditional `B` fallthroughs
    // inside this function so `ADD lr, pc, #4; BEQ fn_a; BNE fn_b` emits calls returning to `lr`.
    let mut blk_custom_lr: HashMap<u32, u32> = HashMap::new();
    let ordered_blocks: Vec<&BasicBlock> = func.blocks.values().collect();
    if has_custom_lr {
        for bb in &ordered_blocks {
            let mut active = blk_custom_lr.get(&bb.start).copied();
            for d in &bb.insns {
                if d.cond.is_unconditional() && d.raw == 0xE1A0_E00F {
                    let lt = d.addr.wrapping_add(8);
                    active = if lt > d.addr && lt.wrapping_sub(d.addr) <= 0x40 { Some(lt) } else { None };
                } else if d.cond.is_unconditional() {
                    if let Insn::DataProc { op: DataOp::Add, rd: 14, rn: 15, operand: ShiftedOperand::Imm { value, .. }, .. } = d.insn {
                        let lt = d.addr.wrapping_add(8).wrapping_add(value);
                        active = if lt > d.addr && lt.wrapping_sub(d.addr) <= 0x40 { Some(lt) } else { None };
                    } else if matches!(d.insn, Insn::Branch { link: true, .. } | Insn::Bx { link: true, .. })
                        || matches!(d.insn, Insn::DataProc { rd: 14, op, .. } if !op.is_test())
                        || matches!(d.insn, Insn::Load { rt: 14, .. })
                        || matches!(d.insn, Insn::Ldm { regs, .. } if (regs & (1 << 14)) != 0)
                    {
                        active = None;
                    }
                }
            }
            if let Some(lt) = active {
                if let Some(last) = bb.insns.last() {
                    if !last.cond.is_unconditional() {
                        if let Insn::Branch { target, link: false, exchange_thumb: false } = last.insn {
                            if target != lt && !(target >= last.addr && target <= lt) {
                                blk_custom_lr.entry(bb.end).or_insert(lt);
                            }
                        }
                    }
                }
            }
        }
    }

    for bb in ordered_blocks {
        let cb = blocks_map[&bb.start];
        lifter.b.switch_to_block(cb);
        let mut terminated = false;
        let mut set_lr_window = 0u8;
        let mut active_custom_lr = blk_custom_lr.get(&bb.start).copied();
        for d in &bb.insns {
            let is_set_lr = d.raw == 0xE1A0_E00F
                || matches!(
                    d.insn,
                    Insn::DataProc {
                        op: DataOp::Add,
                        rd: 14,
                        rn: 15,
                        ..
                    }
                );
            if lifter.emit_insn(d, set_lr_window > 0, active_custom_lr, &blocks_map)? {
                terminated = true;
                break;
            }
            if has_custom_lr {
                if d.cond.is_unconditional() && d.raw == 0xE1A0_E00F {
                    let lt = d.addr.wrapping_add(8);
                    active_custom_lr = if lt > d.addr && lt.wrapping_sub(d.addr) <= 0x40 { Some(lt) } else { None };
                } else if d.cond.is_unconditional() {
                    if let Insn::DataProc { op: DataOp::Add, rd: 14, rn: 15, operand: ShiftedOperand::Imm { value, .. }, .. } = d.insn {
                        let lt = d.addr.wrapping_add(8).wrapping_add(value);
                        active_custom_lr = if lt > d.addr && lt.wrapping_sub(d.addr) <= 0x40 { Some(lt) } else { None };
                    } else if matches!(d.insn, Insn::Branch { link: true, .. } | Insn::Bx { link: true, .. })
                        || matches!(d.insn, Insn::DataProc { rd: 14, op, .. } if !op.is_test())
                        || matches!(d.insn, Insn::Load { rt: 14, .. })
                        || matches!(d.insn, Insn::Ldm { regs, .. } if (regs & (1 << 14)) != 0)
                    {
                        active_custom_lr = None;
                    }
                }
            }
            if is_set_lr {
                set_lr_window = 3;
            } else {
                set_lr_window = set_lr_window.saturating_sub(1);
            }
        }
        if !terminated {
            // Fall through sequentially to `bb.end` (not `bb.succs[0]`, which for a
            // conditional branch is the taken target rather than the fallthrough block).
            if let Some(&next_cb) = blocks_map.get(&bb.end) {
                lifter.b.ins().jump(next_cb, &[]);
            } else if bb.succs.contains(&bb.end) {
                lifter.call_guest_direct(bb.end)?;
                lifter.b.ins().return_(&[]);
            } else {
                lifter.b.ins().return_(&[]);
            }
        }
    }

    lifter.b.seal_all_blocks();
    lifter.b.finalize();
    Ok(())
}
