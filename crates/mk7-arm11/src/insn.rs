/// ARM condition codes (bits 31..28).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Cond {
    Eq = 0,
    Ne = 1,
    Cs = 2,
    Cc = 3,
    Mi = 4,
    Pl = 5,
    Vs = 6,
    Vc = 7,
    Hi = 8,
    Ls = 9,
    Ge = 10,
    Lt = 11,
    Gt = 12,
    Le = 13,
    Al = 14,
    Nv = 15, // Unconditional instruction space in ARMv5+
}

impl Cond {
    pub fn from_u32(v: u32) -> Self {
        match v & 0xF {
            0 => Cond::Eq,
            1 => Cond::Ne,
            2 => Cond::Cs,
            3 => Cond::Cc,
            4 => Cond::Mi,
            5 => Cond::Pl,
            6 => Cond::Vs,
            7 => Cond::Vc,
            8 => Cond::Hi,
            9 => Cond::Ls,
            10 => Cond::Ge,
            11 => Cond::Lt,
            12 => Cond::Gt,
            13 => Cond::Le,
            14 => Cond::Al,
            _ => Cond::Nv,
        }
    }

    pub fn is_unconditional(self) -> bool {
        matches!(self, Cond::Al | Cond::Nv)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum DataOp {
    And = 0,
    Eor = 1,
    Sub = 2,
    Rsb = 3,
    Add = 4,
    Adc = 5,
    Sbc = 6,
    Rsc = 7,
    Tst = 8,
    Teq = 9,
    Cmp = 10,
    Cmn = 11,
    Orr = 12,
    Mov = 13,
    Bic = 14,
    Mvn = 15,
}

impl DataOp {
    pub fn from_u32(v: u32) -> Self {
        match v & 0xF {
            0 => DataOp::And,
            1 => DataOp::Eor,
            2 => DataOp::Sub,
            3 => DataOp::Rsb,
            4 => DataOp::Add,
            5 => DataOp::Adc,
            6 => DataOp::Sbc,
            7 => DataOp::Rsc,
            8 => DataOp::Tst,
            9 => DataOp::Teq,
            10 => DataOp::Cmp,
            11 => DataOp::Cmn,
            12 => DataOp::Orr,
            13 => DataOp::Mov,
            14 => DataOp::Bic,
            _ => DataOp::Mvn,
        }
    }

    pub fn is_test(self) -> bool {
        matches!(self, DataOp::Tst | DataOp::Teq | DataOp::Cmp | DataOp::Cmn)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShiftKind {
    Lsl,
    Lsr,
    Asr,
    Ror,
    Rrx,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShiftedOperand {
    /// Rotated 8-bit immediate, plus raw carry flag indicator (rotation != 0).
    Imm { value: u32, rot: u8 },
    /// Register shifted by immediate amount.
    RegImm { rm: u8, kind: ShiftKind, amount: u8 },
    /// Register shifted by bottom byte of `rs`.
    RegReg { rm: u8, kind: ShiftKind, rs: u8 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AddrOffset {
    Imm(i32),
    Reg { rm: u8, add: bool, kind: ShiftKind, amount: u8 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadStoreSize {
    Word,
    Byte,
    Half,
    SignedByte,
    SignedHalf,
    Double,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VfpSize {
    F32,
    F64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VfpOp {
    /// VFP binary / fused-style arithmetic: Vd = op(Vn, Vm).
    Add { sz: VfpSize, vd: u8, vn: u8, vm: u8 },
    Sub { sz: VfpSize, vd: u8, vn: u8, vm: u8 },
    Mul { sz: VfpSize, vd: u8, vn: u8, vm: u8 },
    NMul { sz: VfpSize, vd: u8, vn: u8, vm: u8 },
    Div { sz: VfpSize, vd: u8, vn: u8, vm: u8 },
    Mla { sz: VfpSize, vd: u8, vn: u8, vm: u8 },
    Mls { sz: VfpSize, vd: u8, vn: u8, vm: u8 },
    NMla { sz: VfpSize, vd: u8, vn: u8, vm: u8 },
    NMls { sz: VfpSize, vd: u8, vn: u8, vm: u8 },
    /// VFP unary operations.
    MovReg { sz: VfpSize, vd: u8, vm: u8 },
    Abs { sz: VfpSize, vd: u8, vm: u8 },
    Neg { sz: VfpSize, vd: u8, vm: u8 },
    Sqrt { sz: VfpSize, vd: u8, vm: u8 },
    /// Comparisons (writes VFP FPSCR flags).
    Cmp { sz: VfpSize, vd: u8, vm: u8, zero: bool, quiet: bool },
    /// Conversions.
    CvtF64F32 { dd: u8, sm: u8 },
    CvtF32F64 { sd: u8, dm: u8 },
    CvtIntToFloat { sz: VfpSize, vd: u8, sm: u8, signed: bool },
    CvtFloatToInt { sz: VfpSize, sd: u8, vm: u8, signed: bool, round_zero: bool },
    /// Memory ops.
    Load { sz: VfpSize, vd: u8, rn: u8, offset: i32 },
    Store { sz: VfpSize, vd: u8, rn: u8, offset: i32 },
    LoadMultiple { sz: VfpSize, vd: u8, rn: u8, count: u8, add: bool, pre: bool, writeback: bool },
    StoreMultiple { sz: VfpSize, vd: u8, rn: u8, count: u8, add: bool, pre: bool, writeback: bool },
    /// Core <-> VFP transfers.
    MovToSingle { sn: u8, rt: u8 },
    MovFromSingle { rt: u8, sn: u8 },
    MovToDouble { dm: u8, rt: u8, rt2: u8 },
    MovFromDouble { rt: u8, rt2: u8, dm: u8 },
    MovToSinglePair { sm: u8, rt: u8, rt2: u8 },
    MovFromSinglePair { rt: u8, rt2: u8, sm: u8 },
    /// System register transfers (FPSID=0, FPSCR=1, FPEXC=8).
    Vmrs { rt: u8, reg: u8 },
    Vmsr { rt: u8, reg: u8 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CoprocOp {
    Mrc { cp: u8, opc1: u8, rt: u8, crn: u8, crm: u8, opc2: u8 },
    Mcr { cp: u8, opc1: u8, rt: u8, crn: u8, crm: u8, opc2: u8 },
    Generic { cp: u8, raw: u32 },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtOp {
    Sxtb,
    Sxth,
    Sxtb16,
    Uxtb,
    Uxth,
    Uxtb16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SatOp {
    QAdd,
    QSub,
    QDAdd,
    QDSub,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RevOp {
    Rev,
    Rev16,
    RevSh,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Insn {
    DataProc {
        op: DataOp,
        set_flags: bool,
        rn: u8,
        rd: u8,
        operand: ShiftedOperand,
    },
    Mul {
        rd: u8,
        rm: u8,
        rs: u8,
        rn: Option<u8>,
        set_flags: bool,
    },
    MulLong {
        rd_lo: u8,
        rd_hi: u8,
        rm: u8,
        rs: u8,
        signed: bool,
        accumulate: bool,
        set_flags: bool,
    },
    DspMul {
        raw: u32,
        rd: u8,
        rn: u8,
        rm: u8,
        rs: u8,
    },
    Saturated {
        op: SatOp,
        rd: u8,
        rn: u8,
        rm: u8,
    },
    Clz {
        rd: u8,
        rm: u8,
    },
    Extend {
        op: ExtOp,
        rd: u8,
        rn: Option<u8>, // Some(rn) => *XTA* accumulate form
        rm: u8,
        rot: u8,
    },
    Rev {
        op: RevOp,
        rd: u8,
        rm: u8,
    },
    Pack {
        tb: bool,
        rd: u8,
        rn: u8,
        rm: u8,
        shift: u8,
    },
    Sat {
        signed: bool,
        rd: u8,
        rn: u8,
        sat_imm: u8,
        asr: bool,
        shift: u8,
        half16: bool,
    },
    ParallelMedia {
        raw: u32,
    },
    Load {
        size: LoadStoreSize,
        rt: u8,
        rn: u8,
        offset: AddrOffset,
        pre: bool,
        writeback: bool,
        user_mode: bool,
    },
    Store {
        size: LoadStoreSize,
        rt: u8,
        rn: u8,
        offset: AddrOffset,
        pre: bool,
        writeback: bool,
        user_mode: bool,
    },
    Ldm {
        rn: u8,
        regs: u16,
        pre: bool,
        add: bool,
        writeback: bool,
        user_or_cpsr: bool,
    },
    Stm {
        rn: u8,
        regs: u16,
        pre: bool,
        add: bool,
        writeback: bool,
        user: bool,
    },
    Ldrex {
        size: u8, // 1, 2, 4, 8
        rt: u8,
        rn: u8,
    },
    Strex {
        size: u8,
        rd: u8,
        rt: u8,
        rn: u8,
    },
    Swp {
        byte: bool,
        rt: u8,
        rt2: u8,
        rn: u8,
    },
    Clrex,
    Branch {
        target: u32,
        link: bool,
        exchange_thumb: bool,
    },
    Bx {
        rm: u8,
        link: bool,
    },
    Svc {
        imm: u32,
    },
    Mrs {
        rd: u8,
        spsr: bool,
    },
    Msr {
        spsr: bool,
        mask: u8,
        value: ShiftedOperand,
    },
    Barrier {
        kind: u8, // 0=DMB/CP15, 1=DSB, 2=ISB
    },
    Pld {
        rn: u8,
        offset: AddrOffset,
    },
    Cps {
        raw: u32,
    },
    SetEnd {
        big_endian: bool,
    },
    Bkpt {
        imm: u16,
    },
    Coproc(CoprocOp),
    Vfp(VfpOp),
    Unknown(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodedInsn {
    pub addr: u32,
    pub raw: u32,
    pub cond: Cond,
    pub insn: Insn,
}
