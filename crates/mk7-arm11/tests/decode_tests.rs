use mk7_arm11::{decode_arm, Cond, CoprocOp, DataOp, Insn, VfpOp, VfpSize};

#[test]
fn decodes_crt0_bl() {
    let d = decode_arm(0x0010_0000, 0xEB00_0007);
    assert_eq!(d.cond, Cond::Al);
    assert_eq!(
        d.insn,
        Insn::Branch {
            target: 0x0010_0024,
            link: true,
            exchange_thumb: false,
        }
    );
}

#[test]
fn decodes_bx_lr() {
    let d = decode_arm(0x0010_0004, 0xE12F_FF1E);
    assert_eq!(d.insn, Insn::Bx { rm: 14, link: false });
}

#[test]
fn decodes_svc_send_sync_request() {
    let d = decode_arm(0x0010_0008, 0xEF00_0032);
    assert_eq!(d.insn, Insn::Svc { imm: 0x32 });
}

#[test]
fn decodes_tls_mrc_p15() {
    let d = decode_arm(0x0010_000C, 0xEE1D_0F70);
    assert_eq!(
        d.insn,
        Insn::Coproc(CoprocOp::Mrc {
            cp: 15,
            opc1: 0,
            rt: 0,
            crn: 13,
            crm: 0,
            opc2: 3,
        })
    );
}

#[test]
fn decodes_vfp_vadd_f32() {
    // VADD.F32 S0, S1, S2: 1110 1110 0011 0000 0000 1010 1000 0001
    let d = decode_arm(0x0010_0010, 0xEE30_0A81);
    assert_eq!(
        d.insn,
        Insn::Vfp(VfpOp::Add {
            sz: VfpSize::F32,
            vd: 0,
            vn: 1,
            vm: 2,
        })
    );
}

#[test]
fn decodes_ldrex_strex() {
    let l = decode_arm(0x0010_0014, 0xE191_0F9F);
    assert_eq!(l.insn, Insn::Ldrex { size: 4, rt: 0, rn: 1 });
    let s = decode_arm(0x0010_0018, 0xE182_0F91);
    assert_eq!(s.insn, Insn::Strex { size: 4, rd: 0, rt: 1, rn: 2 });
}

#[test]
fn decodes_mov_imm() {
    let d = decode_arm(0x0010_001C, 0xE3A0_0001);
    match d.insn {
        Insn::DataProc { op, rd, set_flags, .. } => {
            assert_eq!(op, DataOp::Mov);
            assert_eq!(rd, 0);
            assert!(!set_flags);
        }
        other => panic!("unexpected: {other:?}"),
    }
}
