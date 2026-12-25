use mk7_cia::{blz_decompress, parse_sarc, scan_dvlb_headers, yaz0_decompress, CiaArchive, CiaError};
use std::io::Write;
use std::time::{SystemTime, UNIX_EPOCH};

#[test]
fn yaz0_passthrough_non_yaz0() {
    let raw = b"hello world 123456";
    assert_eq!(yaz0_decompress(raw).unwrap(), raw);
}

#[test]
fn yaz0_literals_and_backref() {
    // Decompresses to "abababab" (8 bytes)
    // Header: "Yaz0", out_sz=8 BE, 8 reserved bytes
    // Control byte: 0b1100_0000 -> literal 'a', literal 'b', backref count=6 (nibble 4 -> 4+2=6), dist=1 (bytes 0x40, 0x01)
    let mut src = Vec::new();
    src.extend_from_slice(b"Yaz0");
    src.extend_from_slice(&8u32.to_be_bytes());
    src.extend_from_slice(&[0u8; 8]);
    src.push(0b1100_0000);
    src.push(b'a');
    src.push(b'b');
    src.push(0x40);
    src.push(0x01);
    assert_eq!(yaz0_decompress(&src).unwrap(), b"abababab");
}

#[test]
fn blz_rejects_short_input() {
    assert!(matches!(blz_decompress(&[1, 2, 3]), Err(CiaError::Blz(_))));
}

#[test]
fn sarc_rejects_bad_magic() {
    assert!(matches!(parse_sarc(b"NOPE01234567890123456"), Err(CiaError::InvalidFormat(_))));
}

#[test]
fn dvlb_scanner_finds_valid_header() {
    let mut buf = vec![0u8; 0x40];
    // DVLB at offset 0x08 with 1 DVLE pointer, DVLP at 0x14
    buf[0x08..0x0C].copy_from_slice(b"DVLB");
    buf[0x0C..0x10].copy_from_slice(&1u32.to_le_bytes());
    buf[0x14..0x18].copy_from_slice(b"DVLP");
    buf[0x20..0x24].copy_from_slice(&32u32.to_le_bytes()); // code_words
    buf[0x28..0x2C].copy_from_slice(&19u32.to_le_bytes()); // op_descs

    let found = scan_dvlb_headers(&buf, 0x100000);
    assert_eq!(found.len(), 1);
    assert_eq!(found[0].offset, 0x100008);
    assert_eq!(found[0].dvle_count, 1);
    assert_eq!(found[0].code_words, 32);
    assert_eq!(found[0].op_desc_count, 19);
}

#[test]
fn cia_rejects_encrypted_content0() {
    // Minimal synthetic CIA with content 0 flagged encrypted (ctype=1)
    let mut data = vec![0u8; 0x2040 + 0x1000];
    data[0..4].copy_from_slice(&0x2020u32.to_le_bytes()); // header_size
    data[0x10..0x14].copy_from_slice(&0xC00u32.to_le_bytes()); // tmd_size (>= 0xB34)
    let tmd_off = 0x2040usize;
    data[tmd_off..tmd_off + 4].copy_from_slice(&0x010004u32.to_be_bytes());
    let tmd_hdr = 0x140usize;
    data[tmd_off + tmd_hdr + 0x9E..tmd_off + tmd_hdr + 0xA0].copy_from_slice(&1u16.to_be_bytes());
    let chunk_off = tmd_off + tmd_hdr + 0xC4 + 64 * 0x24;
    data[chunk_off + 6..chunk_off + 8].copy_from_slice(&1u16.to_be_bytes()); // encrypted flag

    let nonce = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
    let tmp_path = std::env::temp_dir().join(format!("mk7_enc_test_{nonce}.cia"));
    {
        let mut f = std::fs::File::create(&tmp_path).unwrap();
        f.write_all(&data).unwrap();
    }
    let res = CiaArchive::open(&tmp_path);
    let _ = std::fs::remove_file(&tmp_path);
    assert!(matches!(res, Err(CiaError::EncryptedUnsupported(_))));
}
