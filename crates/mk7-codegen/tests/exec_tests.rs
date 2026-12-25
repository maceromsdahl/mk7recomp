use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;

use mk7_arm11::{decode_arm, BasicBlock, Function};
use mk7_codegen::{compile_functions_to_objects, CpuState, GuestMemory, LoadedModule};

static mut LAST_SVC: u32 = 0;

extern "C" fn test_dispatch(_cpu: *mut CpuState, _target: u32) {}
extern "C" fn test_svc(_cpu: *mut CpuState, imm: u32) {
    unsafe {
        LAST_SVC = imm;
    }
}
extern "C" fn test_fallback(_cpu: *mut CpuState, raw: u32) {
    panic!("unexpected fallback opcode: 0x{raw:08x}");
}

#[test]
fn executes_lifted_arm_loop_vfp_tls_and_svc() {
    // 0x0010_0000: MOV r0, #0           (E3A00000)
    // 0x0010_0004: MOV r1, #10          (E3A0100A)
    // 0x0010_0008: ADD r0, r0, r1       (E0800001)  <- loop
    // 0x0010_000C: SUBS r1, r1, #1      (E2511001)
    // 0x0010_0010: BNE 0x0010_0008      (1AFFFFFC)
    // 0x0010_0014: VADD.F32 s0, s1, s2  (EE300A81)
    // 0x0010_0018: MRC p15,0,r2,c13,c0,3 (EE1D2F70)
    // 0x0010_001C: SVC #0x28            (EF000028)
    // 0x0010_0020: BX LR                (E12FFF1E)
    let words: &[(u32, u32)] = &[
        (0x0010_0000, 0xE3A0_0000),
        (0x0010_0004, 0xE3A0_100A),
        (0x0010_0008, 0xE080_0001),
        (0x0010_000C, 0xE251_1001),
        (0x0010_0010, 0x1AFF_FFFC),
        (0x0010_0014, 0xEE30_0A81),
        (0x0010_0018, 0xEE1D_2F70),
        (0x0010_001C, 0xEF00_0028),
        (0x0010_0020, 0xE12F_FF1E),
    ];

    let mut blocks = BTreeMap::new();
    blocks.insert(
        0x0010_0000,
        BasicBlock {
            start: 0x0010_0000,
            end: 0x0010_0008,
            insns: words[0..2].iter().map(|&(a, w)| decode_arm(a, w)).collect(),
            succs: vec![0x0010_0008],
        },
    );
    blocks.insert(
        0x0010_0008,
        BasicBlock {
            start: 0x0010_0008,
            end: 0x0010_0014,
            insns: words[2..5].iter().map(|&(a, w)| decode_arm(a, w)).collect(),
            succs: vec![0x0010_0008, 0x0010_0014],
        },
    );
    blocks.insert(
        0x0010_0014,
        BasicBlock {
            start: 0x0010_0014,
            end: 0x0010_0024,
            insns: words[5..9].iter().map(|&(a, w)| decode_arm(a, w)).collect(),
            succs: vec![],
        },
    );

    let func = Function {
        entry: 0x0010_0000,
        blocks,
    };

    let bundle = compile_functions_to_objects(&[func]).expect("compile failed");
    let module = LoadedModule::load_objects(&bundle.objects, &HashMap::new()).expect("load failed");
    let entry = module.entry(0x0010_0000).expect("missing entry");

    let mem = GuestMemory::new().expect("mmap failed");
    let mut cpu = CpuState::new(mem.base(), test_dispatch, test_svc, test_fallback, std::ptr::null_mut() as *mut c_void);
    cpu.s[1] = 1.5f32.to_bits();
    cpu.s[2] = 2.25f32.to_bits();
    cpu.tls_ptr = 0x1FF8_2400;

    entry(&mut cpu);

    assert_eq!(cpu.r[0], 55, "sum 1..=10 should be 55");
    assert_eq!(cpu.r[1], 0);
    assert_eq!(f32::from_bits(cpu.s[0]), 3.75f32);
    assert_eq!(cpu.r[2], 0x1FF8_2400);
    assert_eq!(unsafe { LAST_SVC }, 0x28);
}
