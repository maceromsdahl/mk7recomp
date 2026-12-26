use std::collections::{BTreeMap, BTreeSet, VecDeque};

use crate::decode::decode_arm;
use crate::insn::{AddrOffset, Cond, DataOp, DecodedInsn, Insn};

#[derive(Debug, Clone)]
pub struct BasicBlock {
    pub start: u32,
    pub end: u32, // exclusive
    pub insns: Vec<DecodedInsn>,
    pub succs: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct Function {
    pub entry: u32,
    pub blocks: BTreeMap<u32, BasicBlock>,
}

#[derive(Debug, Clone)]
pub struct AnalysisReport {
    pub text_base: u32,
    pub text_size: u32,
    pub function_count: usize,
    pub block_count: usize,
    pub decoded_insns: usize,
    pub unknown_insns: usize,
    pub indirect_branches: usize,
    pub svc_counts: BTreeMap<u32, usize>,
    pub vfp_count: usize,
    pub ldrex_count: usize,
    pub tls_mrc_count: usize,
    pub sample_unknowns: Vec<(u32, u32)>,
    pub text_coverage_pct: f64,
    pub linear_unknown_pct: f64,
}

impl AnalysisReport {
    pub fn reachable_decode_pct(&self) -> f64 {
        let total = self.decoded_insns + self.unknown_insns;
        if total == 0 {
            return 0.0;
        }
        (self.decoded_insns as f64 * 100.0) / (total as f64)
    }
}

fn read_u32(mem: &[u8], base: u32, addr: u32) -> Option<u32> {
    if addr & 3 != 0 || addr < base {
        return None;
    }
    let off = (addr - base) as usize;
    if off + 4 > mem.len() {
        return None;
    }
    Some(u32::from_le_bytes([
        mem[off],
        mem[off + 1],
        mem[off + 2],
        mem[off + 3],
    ]))
}

fn custom_lr_target(d: &DecodedInsn) -> Option<u32> {
    use crate::insn::ShiftedOperand;
    if !d.cond.is_unconditional() {
        return None;
    }
    if d.raw == 0xE1A0_E00F {
        return Some(d.addr.wrapping_add(8));
    }
    if let Insn::DataProc {
        op: DataOp::Add,
        rd: 14,
        rn: 15,
        operand: ShiftedOperand::Imm { value, .. },
        ..
    } = d.insn
    {
        return Some(d.addr.wrapping_add(8).wrapping_add(value));
    }
    None
}

fn is_terminator(d: &DecodedInsn) -> bool {
    match d.insn {
        Insn::Branch { link: false, .. } => true,
        Insn::Bx { link: false, .. } => true,
        Insn::Ldm { regs, .. } if (regs & (1 << 15)) != 0 => true,
        Insn::Load { rt: 15, .. } => true,
        Insn::DataProc {
            rd: 15,
            op,
            ..
        } if !op.is_test() => true,
        Insn::Unknown(_) => true,
        _ => false,
    }
}

fn is_in_range(addr: u32, base: u32, size: u32) -> bool {
    addr >= base && addr < base.saturating_add(size) && (addr & 3) == 0
}

/// Analyze a decompressed `.code` image starting at `text_base` (typically `0x0010_0000`).
///
/// Seeds function discovery from:
/// 1. CRT0 entry point (`text_base`)
/// 2. Direct `BL` call targets
/// 3. Valid aligned code pointers stored inside `.ro`/`.data` (vtables & callbacks)
/// 4. High-confidence ARM function prologues (`STMFD SP!, {..., LR}`)
pub fn analyze_code(
    code: &[u8],
    text_base: u32,
    text_size: u32,
    ro_offset: usize,
    ro_len: usize,
    data_offset: usize,
    data_len: usize,
) -> (Vec<Function>, AnalysisReport) {
    let text_bytes = &code[..(text_size as usize).min(code.len())];
    let text_end = text_base + text_bytes.len() as u32;

    let mut seeds: BTreeSet<u32> = BTreeSet::new();
    seeds.insert(text_base);

    // Seed from .ro / .data aligned words that point into .text
    let mut scan_ptrs = |start_off: usize, len: usize| {
        let end = (start_off + len).min(code.len());
        let mut off = start_off;
        while off + 4 <= end {
            let v = u32::from_le_bytes([code[off], code[off + 1], code[off + 2], code[off + 3]]);
            if is_in_range(v, text_base, text_bytes.len() as u32) {
                // Check the first 3 words for a prologue (RVCT often hoists `LDR`/`MVN` before `PUSH {..., LR}`).
                let mut looks_like_fn = false;
                for k in 0..3u32 {
                    if let Some(w) = read_u32(text_bytes, text_base, v + k * 4) {
                        let is_push_lr = (w & 0xFFFF_4000) == 0xE92D_4000;
                        let is_str_lr = w == 0xE52D_E004;
                        let is_sub_sp = (w & 0xFFFF_F000) == 0xE24D_D000;
                        let is_bx_lr = k == 0 && w == 0xE12F_FF1E;
                        let is_mov_r12_sp = k == 0 && w == 0xE1A0_C00D;
                        if is_push_lr || is_str_lr || is_sub_sp || is_bx_lr || is_mov_r12_sp {
                            looks_like_fn = true;
                            break;
                        }
                    }
                }
                if looks_like_fn {
                    seeds.insert(v);
                }
            }
            off += 4;
        }
    };
    scan_ptrs(ro_offset, ro_len);
    scan_ptrs(data_offset, data_len);

    // Seed unmistakable STMFD SP!, {..., LR} prologues, generic RVCT `.init_array`
    // relative-offset constructor tables, and `.text` literal-pool pointers targeting
    // valid 3-word prologues (catches callbacks passed to `__aeabi_vec_ctor_nocookie`, etc.).
    let mut off = 0usize;
    while off + 4 <= text_bytes.len() {
        let w = u32::from_le_bytes([
            text_bytes[off],
            text_bytes[off + 1],
            text_bytes[off + 2],
            text_bytes[off + 3],
        ]);
        if (w & 0xFFFF_4000) == 0xE92D_4000 {
            seeds.insert(text_base + off as u32);
        } else if is_in_range(w, text_base, text_bytes.len() as u32) {
            // Candidate literal-pool pointer into .text (prologue within 2 words, or short leaf ending in BX LR)
            let mut matched = false;
            for k in 0..8u32 {
                if let Some(tw) = read_u32(text_bytes, text_base, w + k * 4) {
                    let is_tail_b = (tw >> 24) == 0xEA && {
                        let off24 = (((tw & 0x00FF_FFFF) << 8) as i32) >> 6;
                        let tgt = (w + k * 4).wrapping_add(8).wrapping_add(off24 as u32);
                        is_in_range(tgt, text_base, text_bytes.len() as u32)
                    };
                    if (k < 2 && ((tw & 0xFFFF_4000) == 0xE92D_4000 || tw == 0xE52D_E004))
                        || tw == 0xE12F_FF1E
                        || is_tail_b
                    {
                        matched = true;
                        break;
                    }
                    // Bail early on unknown/literal words to avoid false positives
                    if matches!(decode_arm(w + k * 4, tw).insn, Insn::Unknown(_)) {
                        break;
                    }
                } else {
                    break;
                }
            }
            if matched {
                seeds.insert(w);
            }
        }
        // Detect RVCT relative .init_array loader pattern
        if off + 16 <= text_bytes.len() && (w & 0xFFFF_F000) == 0xE59F_4000 {
            let w1 = read_u32(text_bytes, text_base, text_base + off as u32 + 4).unwrap_or(0);
            let w2 = read_u32(text_bytes, text_base, text_base + off as u32 + 8).unwrap_or(0);
            let w3 = read_u32(text_bytes, text_base, text_base + off as u32 + 12).unwrap_or(0);
            if w1 == 0xE08F_4004 && (w2 & 0xFFFF_F000) == 0xE59F_5000 && w3 == 0xE08F_5005 {
                let pc0 = text_base + off as u32;
                let off4 = w & 0xFFF;
                let off5 = w2 & 0xFFF;
                if let (Some(rel4), Some(rel5)) = (
                    read_u32(text_bytes, text_base, pc0 + 8 + off4),
                    read_u32(text_bytes, text_base, pc0 + 16 + off5),
                ) {
                    let start = (pc0 + 12).wrapping_add(rel4);
                    let end = (pc0 + 20).wrapping_add(rel5);
                    if start >= text_base && end <= text_end && start <= end && (end - start) < 0x10_000 {
                        let mut p = start;
                        while p < end {
                            if let Some(delta) = read_u32(text_bytes, text_base, p) {
                                let tgt = p.wrapping_add(delta);
                                if is_in_range(tgt, text_base, text_bytes.len() as u32) {
                                    seeds.insert(tgt);
                                }
                            }
                            p += 4;
                        }
                    }
                }
            }
        }
        off += 4;
    }

    // BFS over discovered functions and basic blocks
    let mut discovered_funcs: BTreeSet<u32> = BTreeSet::new();
    let mut func_queue: VecDeque<u32> = seeds.into_iter().collect();
    let mut visited_words: BTreeSet<u32> = BTreeSet::new();
    let mut functions: Vec<Function> = Vec::new();

    let mut svc_counts: BTreeMap<u32, usize> = BTreeMap::new();
    let mut decoded_insns = 0usize;
    let mut unknown_insns = 0usize;
    let mut indirect_branches = 0usize;
    let mut vfp_count = 0usize;
    let mut ldrex_count = 0usize;
    let mut tls_mrc_count = 0usize;
    let mut block_count = 0usize;
    let mut sample_unknowns: Vec<(u32, u32)> = Vec::new();

    while let Some(func_entry) = func_queue.pop_front() {
        if !discovered_funcs.insert(func_entry) {
            continue;
        }
        if !is_in_range(func_entry, text_base, text_bytes.len() as u32) {
            continue;
        }

        let mut blocks: BTreeMap<u32, BasicBlock> = BTreeMap::new();
        let mut blk_queue: VecDeque<u32> = VecDeque::new();
        let mut blk_custom_lr: BTreeMap<u32, u32> = BTreeMap::new();
        blk_queue.push_back(func_entry);

        while let Some(blk_start) = blk_queue.pop_front() {
            if blocks.contains_key(&blk_start)
                || !is_in_range(blk_start, text_base, text_bytes.len() as u32)
            {
                continue;
            }
            let mut pc = blk_start;
            let mut insns: Vec<DecodedInsn> = Vec::new();
            let mut succs = Vec::new();
            let mut active_lr: Option<u32> = blk_custom_lr.get(&blk_start).copied();

            loop {
                if pc >= text_end || insns.len() >= 4096 {
                    break;
                }
                let Some(word) = read_u32(text_bytes, text_base, pc) else {
                    break;
                };
                let d = decode_arm(pc, word);
                visited_words.insert(pc);

                match d.insn {
                    Insn::Unknown(raw) => {
                        unknown_insns += 1;
                        if sample_unknowns.len() < 24 {
                            sample_unknowns.push((pc, raw));
                        }
                    }
                    Insn::Svc { imm } => {
                        decoded_insns += 1;
                        *svc_counts.entry(imm).or_insert(0) += 1;
                    }
                    Insn::Vfp(_) => {
                        decoded_insns += 1;
                        vfp_count += 1;
                    }
                    Insn::Ldrex { .. } | Insn::Strex { .. } => {
                        decoded_insns += 1;
                        ldrex_count += 1;
                    }
                    Insn::Coproc(crate::insn::CoprocOp::Mrc {
                        cp: 15,
                        opc1: 0,
                        crn: 13,
                        crm: 0,
                        opc2: 3,
                        ..
                    }) => {
                        decoded_insns += 1;
                        tls_mrc_count += 1;
                    }
                    _ => {
                        decoded_insns += 1;
                    }
                }

                // Follow direct BL targets as new functions
                if let Insn::Branch {
                    target,
                    link: true,
                    exchange_thumb: false,
                } = d.insn
                {
                    if is_in_range(target, text_base, text_bytes.len() as u32)
                        && !discovered_funcs.contains(&target)
                    {
                        func_queue.push_back(target);
                    }
                }

                // Detect basic-block-ending control flow.
                // Note: compiler-emitted `ADD lr, pc, #4; ...; MOV pc, rX` or `MOV lr, pc; MOV pc, rX` acts like `BLX rX`.
                let prev_set_lr = insns.iter().rev().take(3).any(|prev| {
                    matches!(
                        prev.insn,
                        Insn::DataProc {
                            op: DataOp::Add | DataOp::Mov,
                            rd: 14,
                            ..
                        }
                    ) && (prev.raw & 0x000F_0000) == 0x000F_0000
                        || prev.raw == 0xE1A0_E00F
                });
                let is_mov_pc_call = prev_set_lr
                    && matches!(
                        d.insn,
                        Insn::DataProc {
                            op: DataOp::Mov,
                            rd: 15,
                            ..
                        }
                    );
                if let Some(lr_tgt) = custom_lr_target(&d) {
                    if lr_tgt > pc
                        && lr_tgt.wrapping_sub(pc) <= 0x40
                        && is_in_range(lr_tgt, text_base, text_bytes.len() as u32)
                    {
                        active_lr = Some(lr_tgt);
                        if !blocks.contains_key(&lr_tgt) {
                            blk_queue.push_back(lr_tgt);
                        }
                    } else {
                        active_lr = None;
                    }
                } else if matches!(d.insn, Insn::Branch { link: true, .. } | Insn::Bx { link: true, .. })
                    || matches!(d.insn, Insn::DataProc { rd: 14, op, .. } if !op.is_test())
                    || matches!(d.insn, Insn::Load { rt: 14, .. })
                    || matches!(d.insn, Insn::Ldm { regs, .. } if (regs & (1 << 14)) != 0)
                {
                    active_lr = None;
                }

                if let Some(lr_tgt) = active_lr {
                    if pc >= lr_tgt {
                        active_lr = None;
                    }
                }
                let term = is_terminator(&d) && !is_mov_pc_call;
                if term {
                    match d.insn {
                        Insn::Branch {
                            target,
                            link: false,
                            exchange_thumb: false,
                        } => {
                            let is_custom_lr_call = active_lr.is_some_and(|lr_tgt| {
                                lr_tgt > pc && target != lr_tgt && !(target >= pc && target <= lr_tgt)
                            });
                            if is_custom_lr_call {
                                let lr_tgt = active_lr.unwrap();
                                if is_in_range(target, text_base, text_bytes.len() as u32)
                                    && !discovered_funcs.contains(&target)
                                {
                                    func_queue.push_back(target);
                                }
                                succs.push(lr_tgt);
                                blk_queue.push_back(lr_tgt);
                                if !d.cond.is_unconditional() && pc + 4 < text_end {
                                    blk_custom_lr.entry(pc + 4).or_insert(lr_tgt);
                                    succs.push(pc + 4);
                                    blk_queue.push_back(pc + 4);
                                }
                            } else {
                                if is_in_range(target, text_base, text_bytes.len() as u32) {
                                    succs.push(target);
                                    blk_queue.push_back(target);
                                }
                                if !d.cond.is_unconditional() && pc + 4 < text_end {
                                    succs.push(pc + 4);
                                    blk_queue.push_back(pc + 4);
                                }
                            }
                        }
                        Insn::Bx { .. } => {
                            indirect_branches += 1;
                            if !d.cond.is_unconditional() && pc + 4 < text_end {
                                succs.push(pc + 4);
                                blk_queue.push_back(pc + 4);
                            }
                        }
                        Insn::Ldm { regs, .. } if (regs & (1 << 15)) != 0 => {
                            if !d.cond.is_unconditional() && pc + 4 < text_end {
                                succs.push(pc + 4);
                                blk_queue.push_back(pc + 4);
                            }
                        }
                        Insn::Load {
                            rt: 15,
                            rn: 15,
                            offset: AddrOffset::Imm(imm),
                            ..
                        } => {
                            // Indirect jump via literal pool
                            indirect_branches += 1;
                            let pool_addr = pc.wrapping_add(8).wrapping_add(imm as u32);
                            if let Some(target) = read_u32(text_bytes, text_base, pool_addr) {
                                if is_in_range(target, text_base, text_bytes.len() as u32) {
                                    succs.push(target);
                                    blk_queue.push_back(target);
                                }
                            }
                            if !d.cond.is_unconditional() && pc + 4 < text_end {
                                succs.push(pc + 4);
                                blk_queue.push_back(pc + 4);
                            }
                        }
                        Insn::Load { rt: 15, .. } => {
                            indirect_branches += 1;
                            if !d.cond.is_unconditional() && pc + 4 < text_end {
                                succs.push(pc + 4);
                                blk_queue.push_back(pc + 4);
                            }
                        }
                        Insn::DataProc { rd: 15, op: DataOp::Mov, .. }
                        | Insn::DataProc { rd: 15, .. } => {
                            indirect_branches += 1;
                            if !d.cond.is_unconditional() && pc + 4 < text_end {
                                succs.push(pc + 4);
                                blk_queue.push_back(pc + 4);
                            }
                        }
                        _ => {}
                    }
                    insns.push(d);
                    pc += 4;
                    break;
                }

                // If unconditional non-terminator wait — nothing else terminates.
                let _ = Cond::Al;
                insns.push(d);
                pc += 4;

                // Stop falling through into an already-known block start or function prologue
                if pc < text_end && blocks.contains_key(&pc) {
                    succs.push(pc);
                    break;
                }
            }

            block_count += 1;
            blocks.insert(
                blk_start,
                BasicBlock {
                    start: blk_start,
                    end: pc,
                    insns,
                    succs,
                },
            );
        }

        functions.push(Function {
            entry: func_entry,
            blocks,
        });
    }

    // Linear unknown rate across all of .text (includes literal pools as expected)
    let mut linear_unk = 0usize;
    let total_words = text_bytes.len() / 4;
    for i in 0..total_words {
        let addr = text_base + (i as u32) * 4;
        let w = u32::from_le_bytes([
            text_bytes[i * 4],
            text_bytes[i * 4 + 1],
            text_bytes[i * 4 + 2],
            text_bytes[i * 4 + 3],
        ]);
        if matches!(decode_arm(addr, w).insn, Insn::Unknown(_)) {
            linear_unk += 1;
        }
    }

    let text_coverage_pct = if total_words > 0 {
        (visited_words.len() as f64 * 100.0) / (total_words as f64)
    } else {
        0.0
    };
    let linear_unknown_pct = if total_words > 0 {
        (linear_unk as f64 * 100.0) / (total_words as f64)
    } else {
        0.0
    };

    let report = AnalysisReport {
        text_base,
        text_size: text_bytes.len() as u32,
        function_count: functions.len(),
        block_count,
        decoded_insns,
        unknown_insns,
        indirect_branches,
        svc_counts,
        vfp_count,
        ldrex_count,
        tls_mrc_count,
        sample_unknowns,
        text_coverage_pct,
        linear_unknown_pct,
    };

    (functions, report)
}

/// Recover the CFG of a single function starting at `entry` (used for on-demand compilation
/// of indirect branch targets discovered at runtime).
pub fn analyze_single_function(code: &[u8], text_base: u32, text_size: u32, entry: u32) -> Function {
    let text_bytes = &code[..(text_size as usize).min(code.len())];
    let text_end = text_base + text_bytes.len() as u32;
    let mut blocks: BTreeMap<u32, BasicBlock> = BTreeMap::new();
    let mut blk_queue: VecDeque<u32> = VecDeque::new();
    let mut blk_custom_lr: BTreeMap<u32, u32> = BTreeMap::new();
    if is_in_range(entry, text_base, text_bytes.len() as u32) {
        blk_queue.push_back(entry);
    }

    while let Some(blk_start) = blk_queue.pop_front() {
        if blocks.contains_key(&blk_start)
            || !is_in_range(blk_start, text_base, text_bytes.len() as u32)
        {
            continue;
        }
        let mut pc = blk_start;
        let mut insns: Vec<DecodedInsn> = Vec::new();
        let mut succs = Vec::new();
        let mut active_lr: Option<u32> = blk_custom_lr.get(&blk_start).copied();

        loop {
            if pc >= text_end || insns.len() >= 4096 {
                break;
            }
            let Some(word) = read_u32(text_bytes, text_base, pc) else {
                break;
            };
            let d = decode_arm(pc, word);
            let prev_set_lr = insns.iter().rev().take(3).any(|prev| {
                matches!(
                    prev.insn,
                    Insn::DataProc {
                        op: DataOp::Add | DataOp::Mov,
                        rd: 14,
                        ..
                    }
                ) && (prev.raw & 0x000F_0000) == 0x000F_0000
                    || prev.raw == 0xE1A0_E00F
            });
            let is_mov_pc_call = prev_set_lr
                && matches!(
                    d.insn,
                    Insn::DataProc {
                        op: DataOp::Mov,
                        rd: 15,
                        ..
                    }
                );
            if let Some(lr_tgt) = custom_lr_target(&d) {
                if lr_tgt > pc
                    && lr_tgt.wrapping_sub(pc) <= 0x40
                    && is_in_range(lr_tgt, text_base, text_bytes.len() as u32)
                {
                    active_lr = Some(lr_tgt);
                    if !blocks.contains_key(&lr_tgt) {
                        blk_queue.push_back(lr_tgt);
                    }
                } else {
                    active_lr = None;
                }
            } else if matches!(d.insn, Insn::Branch { link: true, .. } | Insn::Bx { link: true, .. })
                || matches!(d.insn, Insn::DataProc { rd: 14, op, .. } if !op.is_test())
                || matches!(d.insn, Insn::Load { rt: 14, .. })
                || matches!(d.insn, Insn::Ldm { regs, .. } if (regs & (1 << 14)) != 0)
            {
                active_lr = None;
            }
            if let Some(lr_tgt) = active_lr {
                if pc >= lr_tgt {
                    active_lr = None;
                }
            }
            let term = is_terminator(&d) && !is_mov_pc_call;
            if term {
                match d.insn {
                    Insn::Branch {
                        target,
                        link: false,
                        exchange_thumb: false,
                    } => {
                        let is_custom_lr_call = active_lr.is_some_and(|lr_tgt| {
                            lr_tgt > pc && target != lr_tgt && !(target >= pc && target <= lr_tgt)
                        });
                        if is_custom_lr_call {
                            let lr_tgt = active_lr.unwrap();
                            succs.push(lr_tgt);
                            blk_queue.push_back(lr_tgt);
                            if !d.cond.is_unconditional() && pc + 4 < text_end {
                                blk_custom_lr.entry(pc + 4).or_insert(lr_tgt);
                                succs.push(pc + 4);
                                blk_queue.push_back(pc + 4);
                            }
                        } else {
                            if is_in_range(target, text_base, text_bytes.len() as u32) {
                                succs.push(target);
                                blk_queue.push_back(target);
                            }
                            if !d.cond.is_unconditional() && pc + 4 < text_end {
                                succs.push(pc + 4);
                                blk_queue.push_back(pc + 4);
                            }
                        }
                    }
                    Insn::Load {
                        rt: 15,
                        rn: 15,
                        offset: AddrOffset::Imm(imm),
                        ..
                    } => {
                        let pool_addr = pc.wrapping_add(8).wrapping_add(imm as u32);
                        if let Some(target) = read_u32(text_bytes, text_base, pool_addr) {
                            if is_in_range(target, text_base, text_bytes.len() as u32) {
                                succs.push(target);
                                blk_queue.push_back(target);
                            }
                        }
                        if !d.cond.is_unconditional() && pc + 4 < text_end {
                            succs.push(pc + 4);
                            blk_queue.push_back(pc + 4);
                        }
                    }
                    Insn::Bx { .. } | Insn::Load { rt: 15, .. } | Insn::DataProc { rd: 15, .. } => {
                        if !d.cond.is_unconditional() && pc + 4 < text_end {
                            succs.push(pc + 4);
                            blk_queue.push_back(pc + 4);
                        }
                    }
                    Insn::Ldm { regs, .. }
                        if (regs & (1 << 15)) != 0
                            && !d.cond.is_unconditional()
                            && pc + 4 < text_end =>
                    {
                        succs.push(pc + 4);
                        blk_queue.push_back(pc + 4);
                    }
                    _ => {}
                }
                insns.push(d);
                pc += 4;
                break;
            }
            insns.push(d);
            pc += 4;
            if pc < text_end && blocks.contains_key(&pc) {
                succs.push(pc);
                break;
            }
        }

        blocks.insert(
            blk_start,
            BasicBlock {
                start: blk_start,
                end: pc,
                insns,
                succs,
            },
        );
    }

    Function { entry, blocks }
}
