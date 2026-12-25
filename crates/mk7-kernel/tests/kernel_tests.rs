use mk7_kernel::{
    decode_adpcm_stream, make_ipc_header, yuv420_to_rgba8, AdpcmState, CmdBuf, Kernel, SvcArgs,
    RESULT_OK,
};

#[test]
fn kernel_connects_srv_and_opens_gsp_gpu() {
    let mut k = Kernel::new();
    let mut mem = vec![0u8; 0x4000];
    let tls = 0x1000u32;
    let name_ptr = 0x200u32;
    mem[name_ptr as usize..name_ptr as usize + 5].copy_from_slice(b"srv:\0");

    let mut r = [0u32; 16];
    let mut exit_flag = 0u32;

    // ConnectToPort("srv:")
    r[1] = name_ptr;
    {
        let mut args = SvcArgs {
            r: &mut r,
            tls_ptr: tls,
            mem_base: mem.as_mut_ptr(),
            exit_flag: &mut exit_flag,
        };
        k.handle_svc(0x2D, &mut args);
    }
    assert_eq!(r[0], RESULT_OK);
    let srv_h = r[1];

    // SendSyncRequest: GetServiceHandle("gsp::Gpu")
    let mut cmd = CmdBuf { words: [0; 64], static_bufs: [(0, 0); 16] };
    cmd.words[0] = make_ipc_header(0x0005, 4, 0);
    let svc_name = b"gsp::Gpu";
    cmd.words[1] = u32::from_le_bytes([svc_name[0], svc_name[1], svc_name[2], svc_name[3]]);
    cmd.words[2] = u32::from_le_bytes([svc_name[4], svc_name[5], svc_name[6], svc_name[7]]);
    cmd.words[3] = 8;
    cmd.words[4] = 0;
    unsafe { cmd.write_to(mem.as_mut_ptr(), tls, 5) };

    r[0] = srv_h;
    {
        let mut args = SvcArgs {
            r: &mut r,
            tls_ptr: tls,
            mem_base: mem.as_mut_ptr(),
            exit_flag: &mut exit_flag,
        };
        k.handle_svc(0x32, &mut args);
    }
    assert_eq!(r[0], RESULT_OK);
    let resp = unsafe { CmdBuf::read_from(mem.as_mut_ptr(), tls) };
    assert_eq!(resp.words[1], RESULT_OK);
    let gsp_h = resp.words[3];
    assert!(gsp_h >= 0x0001_0000);
}

#[test]
fn dsp_adpcm_decodes_frames() {
    let mut st = AdpcmState::new([0; 16]);
    let frame = [0x00u8, 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE];
    let pcm = decode_adpcm_stream(&frame, &mut st, 14);
    assert_eq!(pcm.len(), 14);
    assert_eq!(pcm[0], 1);
    assert_eq!(pcm[1], 2);
}

#[test]
fn y2r_converts_yuv420_white_and_black() {
    let mut out = vec![0u8; 4 * 4 * 4];
    let y = vec![235u8; 16];
    let u = vec![128u8; 4];
    let v = vec![128u8; 4];
    yuv420_to_rgba8(&y, &u, &v, 4, 4, 255, &mut out);
    assert!(out[0] > 250 && out[1] > 250 && out[2] > 250 && out[3] == 255);
}

#[test]
fn kernel_events_signal_and_wait() {
    let mut k = Kernel::new();
    let mut mem = vec![0u8; 0x1000];
    let mut r = [0u32; 16];
    let mut exit_flag = 0u32;
    r[1] = 0; // OneShot
    k.handle_svc(
        0x17,
        &mut SvcArgs {
            r: &mut r,
            tls_ptr: 0,
            mem_base: mem.as_mut_ptr(),
            exit_flag: &mut exit_flag,
        },
    );
    let ev = r[1];
    assert_eq!(r[0], RESULT_OK);

    r[0] = ev;
    k.handle_svc(
        0x18,
        &mut SvcArgs {
            r: &mut r,
            tls_ptr: 0,
            mem_base: mem.as_mut_ptr(),
            exit_flag: &mut exit_flag,
        },
    );
    assert_eq!(r[0], RESULT_OK);

    r[0] = ev;
    k.handle_svc(
        0x24,
        &mut SvcArgs {
            r: &mut r,
            tls_ptr: 0,
            mem_base: mem.as_mut_ptr(),
            exit_flag: &mut exit_flag,
        },
    );
    assert_eq!(r[0], RESULT_OK);
}

#[test]
fn fs_backend_persists_savedata_and_hid_writes_shared_mem() {
    use mk7_kernel::{buttons, FsBackend, HidInputState};
    let tmp = std::env::temp_dir().join("mk7_save_test.sav");
    let _ = std::fs::remove_file(&tmp);
    {
        let mut fs = FsBackend::new_stub(tmp.clone(), 0x80000);
        let fid = fs.open_save_file();
        assert_eq!(fs.file_size(fid), Some(0x80000));
        assert_eq!(fs.write_file(fid, 0x10, b"MK7!"), Some(4));
        fs.close_file(fid);
    }
    {
        let mut fs = FsBackend::new_stub(tmp.clone(), 0x80000);
        let fid = fs.open_save_file();
        assert_eq!(fs.read_file(fid, 0x10, 4), Some(b"MK7!".as_slice()));
    }
    let _ = std::fs::remove_file(&tmp);

    let mut shm = vec![0u8; 0x200];
    let mut hid = HidInputState {
        held: buttons::A | buttons::RIGHT,
        circle_x: 120,
        touch_x: 160,
        touch_y: 120,
        touch_down: true,
        ..Default::default()
    };
    unsafe { hid.write_to_shared_mem(shm.as_mut_ptr(), 0, 1234) };
    let held_out = u32::from_le_bytes(shm[0x1C..0x20].try_into().unwrap());
    assert_eq!(held_out, buttons::A | buttons::RIGHT | buttons::CPAD_RIGHT);
    let touch_down = u32::from_le_bytes(shm[0xCC..0xD0].try_into().unwrap());
    assert_eq!(touch_down, 1);
}
