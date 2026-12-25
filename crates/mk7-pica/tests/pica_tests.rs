use mk7_pica::{
    decode_texture_rgba8, emit_loading_bar_spirv, emit_tev_fragment_spirv, float24_to_f32,
    morton_index, PicaState, TevStateKey, TextureFormat,
};

#[test]
fn float24_converts_basic_values() {
    assert_eq!(float24_to_f32(0), 0.0);
    // 1.0 in PICA float24: sign=0, exp=63 (0x3F), mant=0
    assert!((float24_to_f32(0x3F_0000) - 1.0).abs() < 1e-6);
    // -2.0 in PICA float24: sign=1, exp=64 (0x40), mant=0
    assert!((float24_to_f32(0xC0_0000) + 2.0).abs() < 1e-6);
}

#[test]
fn morton_index_matches_8x8_tile_corners() {
    assert_eq!(morton_index(0, 0), 0);
    assert_eq!(morton_index(1, 0), 1);
    assert_eq!(morton_index(0, 1), 2);
    assert_eq!(morton_index(1, 1), 3);
    assert_eq!(morton_index(7, 7), 63);
}

#[test]
fn decodes_rgba8_tiled_pixel() {
    let mut tile = vec![0u8; 8 * 8 * 4];
    // 3DS RGBA8 stores A,B,G,R at pixel 0
    tile[0] = 255; // A
    tile[1] = 10;  // B
    tile[2] = 20;  // G
    tile[3] = 30;  // R
    let out = decode_texture_rgba8(&tile, 8, 8, TextureFormat::Rgba8);
    assert_eq!(&out[0..4], &[30, 20, 10, 255]);
}

#[test]
fn emits_valid_spirv_magic_for_tev_and_loading_bar() {
    for key in TevStateKey::seed_manifest() {
        let spv = emit_tev_fragment_spirv(&key);
        assert_eq!(spv[0], 0x0723_0203, "invalid SPIR-V magic");
    }
    let (vs, fs) = emit_loading_bar_spirv();
    assert_eq!(vs[0], 0x0723_0203);
    assert_eq!(fs[0], 0x0723_0203);
}

#[test]
fn pica_command_list_counts_draw_arrays() {
    let mut st = PicaState::default();
    // Write 1 to GPUREG_DRAWARRAYS (0x022E), mask=0xF, extra=0
    let words = [1u32, (0xF << 16) | 0x022E];
    st.process_command_list(&words);
    assert_eq!(st.draw_calls, 1);
}

#[test]
fn tev_manifest_round_trips_binary() {
    let seed = TevStateKey::seed_manifest();
    let encoded = TevStateKey::encode_manifest(&seed);
    assert_eq!(&encoded[0..4], b"MK7T");
    let decoded = TevStateKey::decode_manifest(&encoded).expect("decode failed");
    assert_eq!(decoded, seed);
}
