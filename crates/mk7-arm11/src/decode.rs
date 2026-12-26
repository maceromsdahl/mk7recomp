use crate::insn::{
    AddrOffset, Cond, CoprocOp, DataOp, DecodedInsn, ExtOp, Insn, LoadStoreSize, RevOp, SatOp,
    ShiftKind, ShiftedOperand,
};
use crate::vfp::decode_vfp;

fn shift_kind(bits: u32) -> ShiftKind {
    match bits & 0x3 {
        0 => ShiftKind::Lsl,
        1 => ShiftKind::Lsr,
        2 => ShiftKind::Asr,
        _ => ShiftKind::Ror,
    }
}

fn sign_extend_24(v: u32) -> i32 {
    ((v << 8) as i32) >> 8
}

/// Decode one 32-bit ARMv6K + VFPv2 instruction word at `addr`.
pub fn decode_arm(addr: u32, word: u32) -> DecodedInsn {
    let cond = Cond::from_u32(word >> 28);
    let insn = if cond == Cond::Nv {
        decode_unconditional(addr, word)
    } else {
        decode_conditional(addr, word)
    };
    DecodedInsn {
        addr,
        raw: word,
        cond,
        insn,
    }
}

fn decode_unconditional(addr: u32, word: u32) -> Insn {
    // BLX (immediate): 1111 101 H imm24
    if (word >> 25) == 0b111_1101 {
        let h = (word >> 24) & 1;
        let off = (sign_extend_24(word & 0x00FF_FFFF) << 2) | ((h as i32) << 1);
        let target = addr.wrapping_add(8).wrapping_add(off as u32);
        return Insn::Branch {
            target,
            link: true,
            exchange_thumb: true,
        };
    }
    // PLD (imm/reg): 1111 01x1 x101 Rn 1111 ...
    if (word & 0xFD70_F000) == 0xF550_F000 {
        let add = ((word >> 23) & 1) != 0;
        let rn = ((word >> 16) & 0xF) as u8;
        let offset = if ((word >> 25) & 1) == 0 {
            let imm = (word & 0xFFF) as i32;
            AddrOffset::Imm(if add { imm } else { -imm })
        } else {
            let rm = (word & 0xF) as u8;
            let amt = ((word >> 7) & 0x1F) as u8;
            let sk = shift_kind(word >> 5);
            let kind = if sk == ShiftKind::Ror && amt == 0 {
                ShiftKind::Rrx
            } else {
                sk
            };
            AddrOffset::Reg {
                rm,
                add,
                kind,
                amount: amt,
            }
        };
        return Insn::Pld { rn, offset };
    }
    // CLREX: 0xF57FF01F
    if word == 0xF57F_F01F {
        return Insn::Clrex;
    }
    // DSB / DMB / ISB: 0xF57FF04x / 5x / 6x
    if (word & 0xFFFF_FFF0) == 0xF57F_F040 {
        return Insn::Barrier { kind: 1 };
    }
    if (word & 0xFFFF_FFF0) == 0xF57F_F050 {
        return Insn::Barrier { kind: 0 };
    }
    if (word & 0xFFFF_FFF0) == 0xF57F_F060 {
        return Insn::Barrier { kind: 2 };
    }
    // SETEND: 1111 0001 0000 0001 0000 00E0 0000 0000
    if (word & 0xFFFF_FDFF) == 0xF101_0000 {
        return Insn::SetEnd {
            big_endian: ((word >> 9) & 1) != 0,
        };
    }
    // CPS: 1111 0001 0000 ...
    if (word & 0xFFF1_0020) == 0xF100_0000 {
        return Insn::Cps { raw: word };
    }
    // Unconditional coprocessor space (CDP2/LDC2/STC2/MCR2/MRC2)
    if (word & 0x0E00_0000) == 0x0C00_0000 || (word & 0x0F00_0000) == 0x0E00_0000 {
        let cp = ((word >> 8) & 0xF) as u8;
        return Insn::Coproc(CoprocOp::Generic { cp, raw: word });
    }
    Insn::Unknown(word)
}

fn decode_conditional(addr: u32, word: u32) -> Insn {
    let top3 = (word >> 25) & 0x7;

    match top3 {
        // Branch / Branch with Link
        0b101 => {
            let link = ((word >> 24) & 1) != 0;
            let off = sign_extend_24(word & 0x00FF_FFFF) << 2;
            let target = addr.wrapping_add(8).wrapping_add(off as u32);
            Insn::Branch {
                target,
                link,
                exchange_thumb: false,
            }
        }
        // LDM / STM
        0b100 => {
            let pre = ((word >> 24) & 1) != 0;
            let add = ((word >> 23) & 1) != 0;
            let s = ((word >> 22) & 1) != 0;
            let writeback = ((word >> 21) & 1) != 0;
            let load = ((word >> 20) & 1) != 0;
            let rn = ((word >> 16) & 0xF) as u8;
            let regs = (word & 0xFFFF) as u16;
            if load {
                Insn::Ldm {
                    rn,
                    regs,
                    pre,
                    add,
                    writeback,
                    user_or_cpsr: s,
                }
            } else {
                Insn::Stm {
                    rn,
                    regs,
                    pre,
                    add,
                    writeback,
                    user: s,
                }
            }
        }
        // SVC or Coprocessor
        0b111 => {
            if ((word >> 24) & 1) != 0 {
                Insn::Svc {
                    imm: word & 0x00FF_FFFF,
                }
            } else {
                if let Some(vfp) = decode_vfp(word) {
                    return vfp;
                }
                decode_coproc(word)
            }
        }
        0b110 => {
            if let Some(vfp) = decode_vfp(word) {
                return vfp;
            }
            decode_coproc(word)
        }
        // Single Word/Byte Load/Store (immediate)
        0b010 => decode_single_ls(word, false),
        // Single Word/Byte Load/Store (register) OR ARMv6K Media
        0b011 => {
            if ((word >> 4) & 1) == 0 {
                decode_single_ls(word, true)
            } else {
                decode_media(word)
            }
        }
        // Data processing immediate / MSR immediate
        0b001 => {
            let op_bits = (word >> 21) & 0xF;
            let s = ((word >> 20) & 1) != 0;
            let rn = ((word >> 16) & 0xF) as u8;
            let rd = ((word >> 12) & 0xF) as u8;
            let rot = (((word >> 8) & 0xF) * 2) as u8;
            let imm8 = word & 0xFF;
            let value = imm8.rotate_right(rot as u32);
            let operand = ShiftedOperand::Imm { value, rot };

            if !s && (op_bits == 0b1001 || op_bits == 0b1011) {
                let spsr = op_bits == 0b1011;
                return Insn::Msr {
                    spsr,
                    mask: rn,
                    value: operand,
                };
            }
            if !s && (op_bits == 0b1000 || op_bits == 0b1010) {
                return Insn::Unknown(word);
            }
            Insn::DataProc {
                op: DataOp::from_u32(op_bits),
                set_flags: s,
                rn,
                rd,
                operand,
            }
        }
        // Data processing register / Misc / Multiplies / Extra load/store / Exclusives
        0b000 => decode_group0(word),
        _ => Insn::Unknown(word),
    }
}

fn decode_coproc(word: u32) -> Insn {
    let cp = ((word >> 8) & 0xF) as u8;
    if (word & 0x0F00_0010) == 0x0E00_0010 {
        let opc1 = ((word >> 21) & 0x7) as u8;
        let is_mrc = ((word >> 20) & 1) != 0;
        let crn = ((word >> 16) & 0xF) as u8;
        let rt = ((word >> 12) & 0xF) as u8;
        let opc2 = ((word >> 5) & 0x7) as u8;
        let crm = (word & 0xF) as u8;
        // CP15 barriers (ARMv6K uses MCR p15, 0, Rd, c7, c10, 4/5)
        if cp == 15 && !is_mrc && opc1 == 0 && crn == 7 && crm == 10 && opc2 == 4 {
            return Insn::Barrier { kind: 1 };
        }
        if cp == 15 && !is_mrc && opc1 == 0 && crn == 7 && crm == 10 && opc2 == 5 {
            return Insn::Barrier { kind: 0 };
        }
        if cp == 15 && !is_mrc && opc1 == 0 && crn == 7 && crm == 5 && opc2 == 4 {
            return Insn::Barrier { kind: 2 };
        }
        return Insn::Coproc(if is_mrc {
            CoprocOp::Mrc {
                cp,
                opc1,
                rt,
                crn,
                crm,
                opc2,
            }
        } else {
            CoprocOp::Mcr {
                cp,
                opc1,
                rt,
                crn,
                crm,
                opc2,
            }
        });
    }
    Insn::Coproc(CoprocOp::Generic { cp, raw: word })
}

fn decode_single_ls(word: u32, is_reg: bool) -> Insn {
    let pre = ((word >> 24) & 1) != 0;
    let add = ((word >> 23) & 1) != 0;
    let byte = ((word >> 22) & 1) != 0;
    let w = ((word >> 21) & 1) != 0;
    let load = ((word >> 20) & 1) != 0;
    let rn = ((word >> 16) & 0xF) as u8;
    let rt = ((word >> 12) & 0xF) as u8;
    let size = if byte {
        LoadStoreSize::Byte
    } else {
        LoadStoreSize::Word
    };
    let user_mode = !pre && w;
    let writeback = if pre { w } else { true };

    let offset = if is_reg {
        let rm = (word & 0xF) as u8;
        let amt = ((word >> 7) & 0x1F) as u8;
        let sk = shift_kind(word >> 5);
        let kind = if sk == ShiftKind::Ror && amt == 0 {
            ShiftKind::Rrx
        } else {
            sk
        };
        AddrOffset::Reg {
            rm,
            add,
            kind,
            amount: amt,
        }
    } else {
        let imm = (word & 0xFFF) as i32;
        AddrOffset::Imm(if add { imm } else { -imm })
    };

    if load {
        Insn::Load {
            size,
            rt,
            rn,
            offset,
            pre,
            writeback,
            user_mode,
        }
    } else {
        Insn::Store {
            size,
            rt,
            rn,
            offset,
            pre,
            writeback,
            user_mode,
        }
    }
}

fn decode_group0(word: u32) -> Insn {
    let bit4 = ((word >> 4) & 1) != 0;
    let bit7 = ((word >> 7) & 1) != 0;
    let op_bits = (word >> 21) & 0xF;
    let s = ((word >> 20) & 1) != 0;

    // Multiplies, swaps, exclusives, extra loads/stores (bit7=1 && bit4=1)
    if bit4 && bit7 {
        let op2 = (word >> 5) & 0x3;
        if op2 == 0 {
            let bits24_20 = (word >> 20) & 0x1F;
            let rd = ((word >> 16) & 0xF) as u8;
            let rn = ((word >> 12) & 0xF) as u8;
            let rs = ((word >> 8) & 0xF) as u8;
            let rm = (word & 0xF) as u8;
            return match bits24_20 {
                0x00 | 0x01 => Insn::Mul {
                    rd,
                    rm,
                    rs,
                    rn: None,
                    set_flags: s,
                },
                0x02 | 0x03 => Insn::Mul {
                    rd,
                    rm,
                    rs,
                    rn: Some(rn),
                    set_flags: s,
                },
                0x08 | 0x09 => Insn::MulLong {
                    rd_lo: rn,
                    rd_hi: rd,
                    rm,
                    rs,
                    signed: false,
                    accumulate: false,
                    set_flags: s,
                },
                0x0A | 0x0B => Insn::MulLong {
                    rd_lo: rn,
                    rd_hi: rd,
                    rm,
                    rs,
                    signed: false,
                    accumulate: true,
                    set_flags: s,
                },
                0x0C | 0x0D => Insn::MulLong {
                    rd_lo: rn,
                    rd_hi: rd,
                    rm,
                    rs,
                    signed: true,
                    accumulate: false,
                    set_flags: s,
                },
                0x0E | 0x0F => Insn::MulLong {
                    rd_lo: rn,
                    rd_hi: rd,
                    rm,
                    rs,
                    signed: true,
                    accumulate: true,
                    set_flags: s,
                },
                0x10 => Insn::Swp {
                    byte: false,
                    rt: rn,
                    rt2: rm,
                    rn: rd,
                },
                0x14 => Insn::Swp {
                    byte: true,
                    rt: rn,
                    rt2: rm,
                    rn: rd,
                },
                0x18 => Insn::Strex {
                    size: 4,
                    rd: rn,
                    rt: rm,
                    rn: rd,
                },
                0x19 => Insn::Ldrex {
                    size: 4,
                    rt: rn,
                    rn: rd,
                },
                0x1A => Insn::Strex {
                    size: 8,
                    rd: rn,
                    rt: rm,
                    rn: rd,
                },
                0x1B => Insn::Ldrex {
                    size: 8,
                    rt: rn,
                    rn: rd,
                },
                0x1C => Insn::Strex {
                    size: 1,
                    rd: rn,
                    rt: rm,
                    rn: rd,
                },
                0x1D => Insn::Ldrex {
                    size: 1,
                    rt: rn,
                    rn: rd,
                },
                0x1E => Insn::Strex {
                    size: 2,
                    rd: rn,
                    rt: rm,
                    rn: rd,
                },
                0x1F => Insn::Ldrex {
                    size: 2,
                    rt: rn,
                    rn: rd,
                },
                _ => Insn::Unknown(word),
            };
        }

        // Extra load/store (H, SB, SH, D)
        let pre = ((word >> 24) & 1) != 0;
        let add = ((word >> 23) & 1) != 0;
        let imm_mode = ((word >> 22) & 1) != 0;
        let w = ((word >> 21) & 1) != 0;
        let l = ((word >> 20) & 1) != 0;
        let rn = ((word >> 16) & 0xF) as u8;
        let rt = ((word >> 12) & 0xF) as u8;
        let offset = if imm_mode {
            let imm = ((((word >> 8) & 0xF) << 4) | (word & 0xF)) as i32;
            AddrOffset::Imm(if add { imm } else { -imm })
        } else {
            AddrOffset::Reg {
                rm: (word & 0xF) as u8,
                add,
                kind: ShiftKind::Lsl,
                amount: 0,
            }
        };
        let writeback = if pre { w } else { true };

        return match (l, op2) {
            (false, 0b01) => Insn::Store {
                size: LoadStoreSize::Half,
                rt,
                rn,
                offset,
                pre,
                writeback,
                user_mode: false,
            },
            (true, 0b01) => Insn::Load {
                size: LoadStoreSize::Half,
                rt,
                rn,
                offset,
                pre,
                writeback,
                user_mode: false,
            },
            (true, 0b10) => Insn::Load {
                size: LoadStoreSize::SignedByte,
                rt,
                rn,
                offset,
                pre,
                writeback,
                user_mode: false,
            },
            (true, 0b11) => Insn::Load {
                size: LoadStoreSize::SignedHalf,
                rt,
                rn,
                offset,
                pre,
                writeback,
                user_mode: false,
            },
            (false, 0b10) => Insn::Load {
                size: LoadStoreSize::Double,
                rt,
                rn,
                offset,
                pre,
                writeback,
                user_mode: false,
            },
            (false, 0b11) => Insn::Store {
                size: LoadStoreSize::Double,
                rt,
                rn,
                offset,
                pre,
                writeback,
                user_mode: false,
            },
            _ => Insn::Unknown(word),
        };
    }

    // Misc instructions (bits 24..23 == 10, bit20 == 0)
    if ((word >> 23) & 0x3) == 0b10 && !s {
        let op2 = (word >> 4) & 0xF;
        let rn = ((word >> 16) & 0xF) as u8;
        let rd = ((word >> 12) & 0xF) as u8;
        let rm = (word & 0xF) as u8;
        let rs = ((word >> 8) & 0xF) as u8;

        // DSP halfword multiplies (bit7=1, bit4=0)
        if bit7 && !bit4 {
            return Insn::DspMul {
                raw: word,
                rd: rn,
                rn: rd,
                rm,
                rs,
            };
        }

        return match (op_bits & 0x3, op2) {
            (0b00, 0) | (0b10, 0) => Insn::Mrs {
                rd,
                spsr: (op_bits & 0x2) != 0,
            },
            (0b01, 0) | (0b11, 0) => Insn::Msr {
                spsr: (op_bits & 0x2) != 0,
                mask: rn,
                value: ShiftedOperand::RegImm {
                    rm,
                    kind: ShiftKind::Lsl,
                    amount: 0,
                },
            },
            (0b01, 0b0001) => Insn::Bx { rm, link: false },
            (0b11, 0b0001) => Insn::Clz { rd, rm },
            (0b01, 0b0011) => Insn::Bx { rm, link: true },
            (0b01, 0b0111) => Insn::Bkpt {
                imm: ((((word >> 8) & 0xFFF) << 4) | (word & 0xF)) as u16,
            },
            (0b00, 0b0101) => Insn::Saturated {
                op: SatOp::QAdd,
                rd,
                rn,
                rm,
            },
            (0b01, 0b0101) => Insn::Saturated {
                op: SatOp::QSub,
                rd,
                rn,
                rm,
            },
            (0b10, 0b0101) => Insn::Saturated {
                op: SatOp::QDAdd,
                rd,
                rn,
                rm,
            },
            (0b11, 0b0101) => Insn::Saturated {
                op: SatOp::QDSub,
                rd,
                rn,
                rm,
            },
            _ => Insn::Unknown(word),
        };
    }

    // Standard Data Processing (register / register-shifted-register)
    let rn = ((word >> 16) & 0xF) as u8;
    let rd = ((word >> 12) & 0xF) as u8;
    let rm = (word & 0xF) as u8;
    let operand = if bit4 {
        let rs = ((word >> 8) & 0xF) as u8;
        let kind = shift_kind(word >> 5);
        ShiftedOperand::RegReg { rm, kind, rs }
    } else {
        let amount = ((word >> 7) & 0x1F) as u8;
        let sk = shift_kind(word >> 5);
        let kind = if sk == ShiftKind::Ror && amount == 0 {
            ShiftKind::Rrx
        } else {
            sk
        };
        ShiftedOperand::RegImm { rm, kind, amount }
    };
    Insn::DataProc {
        op: DataOp::from_u32(op_bits),
        set_flags: s,
        rn,
        rd,
        operand,
    }
}

fn decode_media(word: u32) -> Insn {
    let op1 = (word >> 20) & 0x1F;
    let op2 = (word >> 5) & 0x7;
    let rn = ((word >> 16) & 0xF) as u8;
    let rd = ((word >> 12) & 0xF) as u8;
    let rm = (word & 0xF) as u8;
    let rot = (((word >> 10) & 0x3) * 8) as u8;

    // Sign/Zero extend (SXT*, UXT*, SXTA*, UXTA*)
    if op2 == 0b011 {
        let op = match op1 {
            0b01000 => Some(ExtOp::Sxtb16),
            0b01010 => Some(ExtOp::Sxtb),
            0b01011 => Some(ExtOp::Sxth),
            0b01100 => Some(ExtOp::Uxtb16),
            0b01110 => Some(ExtOp::Uxtb),
            0b01111 => Some(ExtOp::Uxth),
            _ => None,
        };
        if let Some(op) = op {
            return Insn::Extend {
                op,
                rd,
                rn: if rn == 15 { None } else { Some(rn) },
                rm,
                rot,
            };
        }
    }
    if op2 == 0b001 && op1 == 0b01011 {
        return Insn::Rev {
            op: RevOp::Rev,
            rd,
            rm,
        };
    }
    if op2 == 0b101 && op1 == 0b01011 {
        return Insn::Rev {
            op: RevOp::Rev16,
            rd,
            rm,
        };
    }
    if op2 == 0b101 && op1 == 0b01111 {
        return Insn::Rev {
            op: RevOp::RevSh,
            rd,
            rm,
        };
    }
    // PKHBT / PKHTB
    if op1 == 0b01000 && (op2 & 0b011) == 0b000 {
        return Insn::Pack {
            tb: (op2 & 0b100) != 0,
            rd,
            rn,
            rm,
            shift: ((word >> 7) & 0x1F) as u8,
        };
    }
    // SSAT / USAT / SSAT16 / USAT16
    if (op1 & 0b11010) == 0b01010 {
        let signed = (op1 & 0b00100) == 0;
        if op2 == 0b001 && (op1 & 0b00001) == 0 {
            return Insn::Sat {
                signed,
                rd,
                rn: rm,
                sat_imm: ((word >> 16) & 0xF) as u8,
                asr: false,
                shift: 0,
                half16: true,
            };
        }
        return Insn::Sat {
            signed,
            rd,
            rn: rm,
            sat_imm: ((word >> 16) & 0x1F) as u8,
            asr: ((word >> 6) & 1) != 0,
            shift: ((word >> 7) & 0x1F) as u8,
            half16: false,
        };
    }
    // Guard against genuine undefined encoding 0xE7F... (UDF)
    if (word & 0x0FF0_00F0) == 0x07F0_00F0 {
        return Insn::Unknown(word);
    }
    // Remaining ARMv6K parallel add/sub, SEL, USAD8, SMLAD/SMUAD/SMMUL/SMMLA
    if (word & 0x0F00_0000) == 0x0600_0000 || (word & 0x0F00_0000) == 0x0700_0000 {
        return Insn::ParallelMedia { raw: word };
    }
    Insn::Unknown(word)
}
