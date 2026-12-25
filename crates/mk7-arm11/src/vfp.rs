use crate::insn::{VfpOp, VfpSize};
use crate::insn::Insn;

/// Decode a VFPv2 coprocessor 10/11 instruction word.
pub fn decode_vfp(word: u32) -> Option<Insn> {
    let cp = (word >> 8) & 0xF;
    if cp != 10 && cp != 11 {
        return None;
    }
    let sz = if cp == 11 { VfpSize::F64 } else { VfpSize::F32 };
    let top3 = (word >> 25) & 0x7;

    // 64-bit / dual-single core <-> VFP transfer (VMOV Dm, Rt, Rt2 or Sm, Sm1, Rt, Rt2)
    if (word & 0x0FE0_00F0) == 0x0C40_0010 {
        let to_vfp = ((word >> 20) & 1) == 0;
        let rt2 = ((word >> 16) & 0xF) as u8;
        let rt = ((word >> 12) & 0xF) as u8;
        let m = ((word >> 5) & 1) as u8;
        let vm = (word & 0xF) as u8;
        let op = if cp == 11 {
            let dm = (m << 4) | vm;
            if to_vfp {
                VfpOp::MovToDouble { dm, rt, rt2 }
            } else {
                VfpOp::MovFromDouble { rt, rt2, dm }
            }
        } else {
            let sm = (vm << 1) | m;
            if to_vfp {
                VfpOp::MovToSinglePair { sm, rt, rt2 }
            } else {
                VfpOp::MovFromSinglePair { rt, rt2, sm }
            }
        };
        return Some(Insn::Vfp(op));
    }

    // Load/Store and Load/Store Multiple (bits 27..25 == 110)
    if top3 == 0b110 {
        let p = ((word >> 24) & 1) != 0;
        let u = ((word >> 23) & 1) != 0;
        let d = ((word >> 22) & 1) as u8;
        let w = ((word >> 21) & 1) != 0;
        let l = ((word >> 20) & 1) != 0;
        let rn = ((word >> 16) & 0xF) as u8;
        let vd_lo = ((word >> 12) & 0xF) as u8;
        let imm8 = (word & 0xFF) as u8;
        let vd = if cp == 11 {
            (d << 4) | vd_lo
        } else {
            (vd_lo << 1) | d
        };

        if p && !w {
            // VLDR / VSTR
            let mag = (imm8 as i32) * 4;
            let offset = if u { mag } else { -mag };
            return Some(Insn::Vfp(if l {
                VfpOp::Load { sz, vd, rn, offset }
            } else {
                VfpOp::Store { sz, vd, rn, offset }
            }));
        } else if p != u || w {
            // VLDM / VSTM / VPUSH / VPOP
            let count = if cp == 11 { imm8 / 2 } else { imm8 };
            return Some(Insn::Vfp(if l {
                VfpOp::LoadMultiple {
                    sz,
                    vd,
                    rn,
                    count,
                    add: u,
                    pre: p,
                    writeback: w,
                }
            } else {
                VfpOp::StoreMultiple {
                    sz,
                    vd,
                    rn,
                    count,
                    add: u,
                    pre: p,
                    writeback: w,
                }
            }));
        }
        return None;
    }

    // Core <-> VFP single / system register transfer (bits 27..24 == 1110, bit4 == 1)
    if (word & 0x0F00_0010) == 0x0E00_0010 {
        let opc1 = (word >> 21) & 0x7;
        let l = ((word >> 20) & 1) != 0;
        let vn_hi = ((word >> 16) & 0xF) as u8;
        let rt = ((word >> 12) & 0xF) as u8;
        let n = ((word >> 7) & 1) as u8;
        let opc2 = (word >> 5) & 0x3;
        let vn_lo = (word & 0xF) as u8;

        if cp == 10 && opc1 == 0b000 && opc2 == 0b00 && vn_lo == 0 {
            let sn = (vn_hi << 1) | n;
            return Some(Insn::Vfp(if l {
                VfpOp::MovFromSingle { rt, sn }
            } else {
                VfpOp::MovToSingle { sn, rt }
            }));
        }
        if cp == 10 && opc1 == 0b111 && opc2 == 0b00 && vn_lo == 0 {
            return Some(Insn::Vfp(if l {
                VfpOp::Vmrs { rt, reg: vn_hi }
            } else {
                VfpOp::Vmsr { rt, reg: vn_hi }
            }));
        }
        // VFPv2 32-bit lane move on cp11 (VMOV Dn[x], Rt)
        if cp == 11 && opc2 == 0b00 && vn_lo == 0 && (opc1 & 0b011) == 0 {
            let d = (opc1 >> 2) as u8;
            let dm = (n << 4) | vn_hi;
            let sn = dm.wrapping_mul(2).wrapping_add(d);
            if sn < 32 {
                return Some(Insn::Vfp(if l {
                    VfpOp::MovFromSingle { rt, sn }
                } else {
                    VfpOp::MovToSingle { sn, rt }
                }));
            }
        }
        return None;
    }

    // VFP data processing (bits 27..24 == 1110, bit4 == 0)
    if (word & 0x0F00_0010) == 0x0E00_0000 {
        let p = ((word >> 23) & 1) != 0;
        let d = ((word >> 22) & 1) as u8;
        let q = ((word >> 21) & 1) != 0;
        let r = ((word >> 20) & 1) != 0;
        let vn_lo = ((word >> 16) & 0xF) as u8;
        let vd_lo = ((word >> 12) & 0xF) as u8;
        let n = ((word >> 7) & 1) as u8;
        let s = ((word >> 6) & 1) != 0;
        let m = ((word >> 5) & 1) as u8;
        let vm_lo = (word & 0xF) as u8;

        let (vd, vn, vm) = if cp == 11 {
            ((d << 4) | vd_lo, (n << 4) | vn_lo, (m << 4) | vm_lo)
        } else {
            ((vd_lo << 1) | d, (vn_lo << 1) | n, (vm_lo << 1) | m)
        };

        let opc = ((p as u8) << 2) | ((q as u8) << 1) | (r as u8);
        return match (opc, s) {
            (0b000, false) => Some(Insn::Vfp(VfpOp::Mla { sz, vd, vn, vm })),
            (0b000, true) => Some(Insn::Vfp(VfpOp::Mls { sz, vd, vn, vm })),
            (0b001, false) => Some(Insn::Vfp(VfpOp::NMls { sz, vd, vn, vm })),
            (0b001, true) => Some(Insn::Vfp(VfpOp::NMla { sz, vd, vn, vm })),
            (0b010, false) => Some(Insn::Vfp(VfpOp::Mul { sz, vd, vn, vm })),
            (0b010, true) => Some(Insn::Vfp(VfpOp::NMul { sz, vd, vn, vm })),
            (0b011, false) => Some(Insn::Vfp(VfpOp::Add { sz, vd, vn, vm })),
            (0b011, true) => Some(Insn::Vfp(VfpOp::Sub { sz, vd, vn, vm })),
            (0b100, false) => Some(Insn::Vfp(VfpOp::Div { sz, vd, vn, vm })),
            (0b111, _) => {
                // For VFPv2 unary/convert/compare (`opc=0b111`), the sub-op selector bit is bit 7 (`n`),
                // NOT bit 6 (`s`, which is always 1 for these encodings).
                let e = n != 0;
                let opc2 = vn_lo;
                match opc2 {
                    0b0000 => Some(Insn::Vfp(if e {
                        VfpOp::Abs { sz, vd, vm }
                    } else {
                        VfpOp::MovReg { sz, vd, vm }
                    })),
                    0b0001 => Some(Insn::Vfp(if e {
                        VfpOp::Sqrt { sz, vd, vm }
                    } else {
                        VfpOp::Neg { sz, vd, vm }
                    })),
                    0b0100 => Some(Insn::Vfp(VfpOp::Cmp {
                        sz,
                        vd,
                        vm,
                        zero: false,
                        quiet: !e,
                    })),
                    0b0101 => Some(Insn::Vfp(VfpOp::Cmp {
                        sz,
                        vd,
                        vm: 0,
                        zero: true,
                        quiet: !e,
                    })),
                    0b0111 => {
                        if cp == 10 {
                            let dd = (d << 4) | vd_lo;
                            Some(Insn::Vfp(VfpOp::CvtF64F32 { dd, sm: vm }))
                        } else {
                            let sd = (vd_lo << 1) | d;
                            Some(Insn::Vfp(VfpOp::CvtF32F64 { sd, dm: vm }))
                        }
                    }
                    0b1000 => {
                        let sm = (vm_lo << 1) | m;
                        Some(Insn::Vfp(VfpOp::CvtIntToFloat {
                            sz,
                            vd,
                            sm,
                            signed: e,
                        }))
                    }
                    0b1100 | 0b1101 => {
                        let sd = (vd_lo << 1) | d;
                        Some(Insn::Vfp(VfpOp::CvtFloatToInt {
                            sz,
                            sd,
                            vm,
                            signed: opc2 == 0b1101,
                            round_zero: e,
                        }))
                    }
                    _ => None,
                }
            }
            _ => None,
        };
    }

    None
}
