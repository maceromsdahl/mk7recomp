//! ARMv6K + VFPv2 instruction decoder, CFG recovery, and analysis stats for Mario Kart 7.

pub mod cfg;
pub mod decode;
pub mod insn;
pub mod vfp;

pub use cfg::{analyze_code, analyze_single_function, AnalysisReport, BasicBlock, Function};
pub use decode::decode_arm;
pub use insn::{
    AddrOffset, Cond, CoprocOp, DataOp, DecodedInsn, Insn, ShiftKind, ShiftedOperand, VfpOp,
    VfpSize,
};
