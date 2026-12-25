//! Xbox 360 XEX2 executable loader for XenRust.
//!
//! Parses XEX2 headers, optional headers, and security info, decrypts AES-128-CBC payloads,
//! expands basic-compressed PE images, validates PE sections, and decodes import tables.

pub mod crypto;
pub mod error;
pub mod header;
pub mod pe;

use std::path::Path;

pub use crypto::XexKeyKind;
pub use error::XexError;
pub use header::{
    BasicCompressionBlock, ChecksumTimestamp, CompressionInfo, EncryptionType, ExecutionInfo,
    FileFormatInfo, OptHeaderEntry, PageDescriptor, PageSectionType, ResourceEntry, SecurityInfo,
    StaticLibrary, TlsInfo, XexHeader, XexVersion, opt_key,
};
pub use pe::{ImportEntry, ImportKind, ImportLibrary, PeInfo, PeSection};

/// A fully parsed and loaded Xbox 360 XEX2 executable.
#[derive(Debug, Clone)]
pub struct XexImage {
    pub header: XexHeader,
    pub key_kind: XexKeyKind,
    pub pe_image: Vec<u8>,
    pub pe_info: PeInfo,
    pub import_libraries: Vec<ImportLibrary>,
}

impl XexImage {
    /// Parses, decrypts, decompresses, and inspects a complete XEX2 file from memory.
    pub fn load(xex_bytes: &[u8]) -> Result<Self, XexError> {
        let header = XexHeader::parse(xex_bytes)?;
        let (pe_image, key_kind) = crypto::extract_pe_image(xex_bytes, &header)?;
        let pe_info = PeInfo::parse(&pe_image, header.base_address())?;
        let import_libraries = pe::parse_import_libraries(xex_bytes, &header, &pe_image)?;
        Ok(Self {
            header,
            key_kind,
            pe_image,
            pe_info,
            import_libraries,
        })
    }

    /// Reads a XEX2 file from disk and loads it.
    pub fn load_file(path: &Path) -> Result<Self, Box<dyn std::error::Error>> {
        let bytes = std::fs::read(path)?;
        Ok(Self::load(&bytes)?)
    }

    /// Guest virtual base address of the loaded PE image.
    pub fn base_address(&self) -> u32 {
        self.header.base_address()
    }

    /// Guest virtual entry point address.
    pub fn entry_point(&self) -> u32 {
        self.header.entry_point.unwrap_or_else(|| {
            self.base_address()
                .wrapping_add(self.pe_info.entry_point_rva)
        })
    }

    /// Returns the slice of `pe_image` corresponding to a named PE section (e.g. `.text`, `.pdata`).
    pub fn section_bytes(&self, name: &str) -> Option<&[u8]> {
        let sec = self.pe_info.section(name)?;
        let start = sec.virtual_address.checked_sub(self.base_address())? as usize;
        let len = sec.virtual_size as usize;
        let end = start.checked_add(len)?;
        self.pe_image.get(start..end)
    }

    /// Reads a guest virtual memory slice from the loaded PE image.
    pub fn guest_slice(&self, guest_addr: u32, len: usize) -> Option<&[u8]> {
        let start = guest_addr.checked_sub(self.base_address())? as usize;
        let end = start.checked_add(len)?;
        self.pe_image.get(start..end)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aes::Aes128;
    use aes::cipher::generic_array::GenericArray;
    use aes::cipher::{BlockEncrypt, KeyInit};
    use std::path::PathBuf;

    fn encrypt_ecb_block(key: &[u8; 16], plain: &[u8; 16]) -> [u8; 16] {
        let cipher = Aes128::new(GenericArray::from_slice(key));
        let mut block = GenericArray::clone_from_slice(plain);
        cipher.encrypt_block(&mut block);
        let mut out = [0u8; 16];
        out.copy_from_slice(&block);
        out
    }

    fn encrypt_cbc_zero_iv(key: &[u8; 16], plain: &[u8]) -> Vec<u8> {
        let cipher = Aes128::new(GenericArray::from_slice(key));
        let mut iv = [0u8; 16];
        let mut out = Vec::with_capacity(plain.len());
        for chunk in plain.as_chunks::<16>().0 {
            let mut buf = [0u8; 16];
            for i in 0..16 {
                buf[i] = chunk[i] ^ iv[i];
            }
            let mut block = GenericArray::clone_from_slice(&buf);
            cipher.encrypt_block(&mut block);
            iv.copy_from_slice(&block);
            out.extend_from_slice(&block);
        }
        out
    }

    /// NIST SP 800-38A F.2.2 AES-128-CBC Decrypt test vector.
    #[test]
    fn aes_cbc_matches_nist_sp800_38a() {
        let key: [u8; 16] = [
            0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x15, 0x88, 0x09, 0xcf,
            0x4f, 0x3c,
        ];
        let iv: [u8; 16] = [
            0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08, 0x09, 0x0a, 0x0b, 0x0c, 0x0d,
            0x0e, 0x0f,
        ];
        let ciphertext: [u8; 32] = [
            0x76, 0x49, 0xab, 0xac, 0x81, 0x19, 0xb2, 0x46, 0xce, 0xe9, 0x8e, 0x9b, 0x12, 0xe9,
            0x19, 0x7d, 0x50, 0x86, 0xcb, 0x9b, 0x50, 0x72, 0x19, 0xee, 0x95, 0xdb, 0x11, 0x3a,
            0x91, 0x76, 0x78, 0xb2,
        ];
        let expected: [u8; 32] = [
            0x6b, 0xc1, 0xbe, 0xe2, 0x2e, 0x40, 0x9f, 0x96, 0xe9, 0x3d, 0x7e, 0x11, 0x73, 0x93,
            0x17, 0x2a, 0xae, 0x2d, 0x8a, 0x57, 0x1e, 0x03, 0xac, 0x9c, 0x9e, 0xb7, 0x6f, 0xac,
            0x45, 0xaf, 0x8e, 0x51,
        ];
        let mut dec = crypto::AesCbcDecryptor::new(&key, iv);
        let mut out = [0u8; 32];
        // Decrypt in two separate calls to also verify continuous IV chaining.
        dec.decrypt_into(&ciphertext[..16], &mut out[..16]).unwrap();
        dec.decrypt_into(&ciphertext[16..], &mut out[16..]).unwrap();
        assert_eq!(out, expected);
    }

    fn build_synthetic_pe(load_addr: u32) -> Vec<u8> {
        let mut pe = vec![0u8; 0x300];
        // DOS header
        pe[0..2].copy_from_slice(&0x5A4Du16.to_le_bytes());
        pe[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
        // PE header at 0x80
        pe[0x80..0x84].copy_from_slice(&0x0000_4550u32.to_le_bytes());
        // COFF header
        pe[0x84..0x86].copy_from_slice(&pe::PE_MACHINE_POWERPCBE.to_le_bytes());
        pe[0x86..0x88].copy_from_slice(&1u16.to_le_bytes()); // 1 section
        pe[0x94..0x96].copy_from_slice(&0xE0u16.to_le_bytes()); // opt header size
        pe[0x96..0x98].copy_from_slice(&0x0102u16.to_le_bytes()); // characteristics
        // Optional header at 0x98
        pe[0x98..0x9A].copy_from_slice(&0x010Bu16.to_le_bytes());
        pe[0xA8..0xAC].copy_from_slice(&0x200u32.to_le_bytes()); // entry_point_rva
        pe[0xB4..0xB8].copy_from_slice(&load_addr.to_le_bytes());
        pe[0xD0..0xD4].copy_from_slice(&0x300u32.to_le_bytes());
        pe[0xDC..0xDE].copy_from_slice(&pe::PE_SUBSYSTEM_XBOX.to_le_bytes());
        // Section header at 0x98 + 0xE0 = 0x178
        let sec = 0x178;
        pe[sec..sec + 5].copy_from_slice(b".text");
        pe[sec + 8..sec + 12].copy_from_slice(&0x100u32.to_le_bytes()); // virtual_size
        pe[sec + 12..sec + 16].copy_from_slice(&0x200u32.to_le_bytes()); // rva
        pe[sec + 16..sec + 20].copy_from_slice(&0x100u32.to_le_bytes()); // raw_size
        pe[sec + 20..sec + 24].copy_from_slice(&0x200u32.to_le_bytes()); // raw_off
        // Import records inside .text (at RVA 0x200 = var slot, 0x210 = thunk)
        // type 0, lib 0, ordinal 0x000D (ExCreateThread)
        pe[0x200..0x204].copy_from_slice(&0x0000_000Du32.to_be_bytes());
        // type 1, lib 0, ordinal 0x000D (thunk)
        pe[0x210..0x214].copy_from_slice(&0x0100_000Du32.to_be_bytes());
        pe
    }

    #[test]
    fn roundtrip_synthetic_encrypted_basic_xex2() {
        let load_addr = 0x8200_0000u32;
        let pe = build_synthetic_pe(load_addr);
        // Split PE into 2 encrypted basic blocks with a zero gap in the middle!
        // PE[0x000..0x1C0] (0x1C0 bytes), zero gap [0x1C0..0x200] (0x40 zeroes), PE[0x200..0x300] (0x100 bytes)
        assert!(pe[0x1C0..0x200].iter().all(|&b| b == 0));

        let session_key: [u8; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        let encrypted_session_key = encrypt_ecb_block(&crypto::XEX2_RETAIL_KEY, &session_key);

        let mut raw_stream = Vec::new();
        raw_stream.extend_from_slice(&pe[0x000..0x1C0]);
        raw_stream.extend_from_slice(&pe[0x200..0x300]);
        let encrypted_payload = encrypt_cbc_zero_iv(&session_key, &raw_stream);

        let mut xex = Vec::new();
        // Header (24 bytes) + 5 optional headers (40 bytes) = 0x40
        let sec_off = 0x100u32;
        let pe_data_off = 0x300u32;
        xex.extend_from_slice(b"XEX2");
        xex.extend_from_slice(&1u32.to_be_bytes()); // module_flags
        xex.extend_from_slice(&pe_data_off.to_be_bytes());
        xex.extend_from_slice(&0u32.to_be_bytes());
        xex.extend_from_slice(&sec_off.to_be_bytes());
        xex.extend_from_slice(&5u32.to_be_bytes()); // 5 opt headers

        let ffi_off = 0x40u32;
        let exec_off = 0x60u32;
        let imp_off = 0x80u32;
        // Opt headers
        xex.extend_from_slice(&opt_key::FILE_FORMAT_INFO.to_be_bytes());
        xex.extend_from_slice(&ffi_off.to_be_bytes());
        xex.extend_from_slice(&opt_key::ENTRY_POINT.to_be_bytes());
        xex.extend_from_slice(&(load_addr + 0x200).to_be_bytes());
        xex.extend_from_slice(&opt_key::IMAGE_BASE_ADDRESS.to_be_bytes());
        xex.extend_from_slice(&load_addr.to_be_bytes());
        xex.extend_from_slice(&opt_key::EXECUTION_INFO.to_be_bytes());
        xex.extend_from_slice(&exec_off.to_be_bytes());
        xex.extend_from_slice(&opt_key::IMPORT_LIBRARIES.to_be_bytes());
        xex.extend_from_slice(&imp_off.to_be_bytes());
        assert_eq!(xex.len(), ffi_off as usize);

        // FileFormatInfo (24 bytes): info_size=24, enc=1, comp=1, 2 basic blocks
        xex.extend_from_slice(&24u32.to_be_bytes());
        xex.extend_from_slice(&1u16.to_be_bytes());
        xex.extend_from_slice(&1u16.to_be_bytes());
        xex.extend_from_slice(&0x1C0u32.to_be_bytes());
        xex.extend_from_slice(&0x40u32.to_be_bytes());
        xex.extend_from_slice(&0x100u32.to_be_bytes());
        xex.extend_from_slice(&0u32.to_be_bytes());

        xex.resize(exec_off as usize, 0);
        // ExecutionInfo (24 bytes)
        xex.extend_from_slice(&0x1122_3344u32.to_be_bytes()); // media_id
        xex.extend_from_slice(&0x2053_0800u32.to_be_bytes()); // version
        xex.extend_from_slice(&0x2053_0800u32.to_be_bytes()); // base_version
        xex.extend_from_slice(&0x5553_08CDu32.to_be_bytes()); // title_id
        xex.extend_from_slice(&[0, 0, 1, 1]);
        xex.extend_from_slice(&0u32.to_be_bytes());

        xex.resize(imp_off as usize, 0);
        // ImportLibraries: 12 header + 16 string table ("xboxkrnl.exe\0\0\0\0") + (0x28 + 8) lib = 0x4C
        let str_bytes = b"xboxkrnl.exe\0\0\0\0";
        let lib_size = (0x28 + 8) as u32;
        let total_imp_size = (12 + str_bytes.len() + lib_size as usize) as u32;
        xex.extend_from_slice(&total_imp_size.to_be_bytes());
        xex.extend_from_slice(&(str_bytes.len() as u32).to_be_bytes());
        xex.extend_from_slice(&1u32.to_be_bytes());
        xex.extend_from_slice(str_bytes);
        xex.extend_from_slice(&lib_size.to_be_bytes());
        xex.extend_from_slice(&[0u8; 20]); // digest
        xex.extend_from_slice(&0u32.to_be_bytes()); // id
        xex.extend_from_slice(&0x2053_0800u32.to_be_bytes()); // version
        xex.extend_from_slice(&0x2053_0800u32.to_be_bytes()); // version_min
        xex.extend_from_slice(&0u16.to_be_bytes()); // name_index
        xex.extend_from_slice(&2u16.to_be_bytes()); // count
        xex.extend_from_slice(&(load_addr + 0x200).to_be_bytes());
        xex.extend_from_slice(&(load_addr + 0x210).to_be_bytes());

        xex.resize(sec_off as usize, 0);
        // SecurityInfo (0x184 bytes, 0 page descriptors)
        let mut sec = vec![0u8; 0x184];
        sec[0x004..0x008].copy_from_slice(&0x300u32.to_be_bytes()); // image_size
        sec[0x110..0x114].copy_from_slice(&load_addr.to_be_bytes());
        sec[0x150..0x160].copy_from_slice(&encrypted_session_key);
        xex.extend_from_slice(&sec);

        xex.resize(pe_data_off as usize, 0);
        xex.extend_from_slice(&encrypted_payload);

        let loaded = XexImage::load(&xex).expect("synthetic XEX2 should load");
        assert_eq!(loaded.key_kind, XexKeyKind::Retail);
        assert_eq!(loaded.pe_image, pe);
        assert_eq!(loaded.base_address(), load_addr);
        assert_eq!(loaded.entry_point(), load_addr + 0x200);
        assert_eq!(loaded.header.execution_info.unwrap().title_id, 0x5553_08CD);
        assert_eq!(loaded.pe_info.sections.len(), 1);
        assert_eq!(loaded.pe_info.sections[0].name, ".text");
        assert_eq!(loaded.import_libraries.len(), 1);
        let lib = &loaded.import_libraries[0];
        assert_eq!(lib.name, "xboxkrnl.exe");
        assert_eq!(lib.imports.len(), 1);
        assert_eq!(lib.imports[0].ordinal, 0x000D);
        assert_eq!(lib.imports[0].kind, ImportKind::Function);
        assert_eq!(lib.imports[0].value_address, Some(load_addr + 0x200));
        assert_eq!(lib.imports[0].thunk_address, Some(load_addr + 0x210));

        // A damaged file gives an error, not a reservation of whatever it says.
        let with = |at: u32, value: u32| {
            let mut bad = xex.clone();
            bad[at as usize..at as usize + 4].copy_from_slice(&value.to_be_bytes());
            XexImage::load(&bad)
        };
        let strings = with(imp_off + 8, u32::MAX).expect("the count is only an upper bound");
        assert_eq!(strings.import_libraries[0].name, "xboxkrnl.exe");
        assert!(with(sec_off + 4, u32::MAX).is_err(), "image size");
        assert!(with(ffi_off + 12, u32::MAX).is_err(), "zeros after a block");
    }

    #[test]
    fn rejects_invalid_magic() {
        let err = XexHeader::parse(&[0u8; 32]).unwrap_err();
        assert_eq!(err, XexError::InvalidMagic([0, 0, 0, 0]));
    }

    fn jd2015_xex_path() -> Option<PathBuf> {
        if let Ok(p) = std::env::var("XENRUST_XEX") {
            let pb = PathBuf::from(p);
            if pb.exists() {
                return Some(pb);
            }
        }
        let default = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../../Native-port/Just Dance 2015/out/extracted/default.xex");
        default.exists().then_some(default)
    }

    /// Real-game verification against Just Dance 2015 `default.xex`, `default_pe.bin`,
    /// and `default_imports.txt`. Automatically skips if the game dump is not present.
    #[test]
    fn jd2015_matches_reference_pe_and_imports() {
        let Some(xex_path) = jd2015_xex_path() else {
            return;
        };
        let loaded = XexImage::load_file(&xex_path).expect("JD2015 default.xex must load");

        assert_eq!(loaded.key_kind, XexKeyKind::Retail);
        assert_eq!(loaded.base_address(), 0x8200_0000);
        assert_eq!(loaded.entry_point(), 0x82B7_B178);
        assert_eq!(
            loaded.header.original_pe_name.as_deref(),
            Some("x360_ITF_AppFramework_f.exe")
        );
        let exec = loaded.header.execution_info.expect("execution_info");
        assert_eq!(exec.title_id, 0x5553_08CD);
        assert_eq!(exec.media_id, 0x0677_25B7);
        assert_eq!(loaded.header.security_info.region, 0x00FF_FD00);
        assert_eq!(loaded.header.static_libraries.len(), 26);

        // Byte-identical PE image verification against out/default_pe.bin
        let ref_pe = xex_path
            .parent()
            .and_then(Path::parent)
            .map(|p| p.join("default_pe.bin"));
        if let Some(ref_pe_path) = ref_pe.filter(|p| p.exists()) {
            let expected_pe = std::fs::read(&ref_pe_path).expect("read default_pe.bin");
            assert_eq!(loaded.pe_image.len(), expected_pe.len());
            assert_eq!(loaded.pe_image, expected_pe);
        }

        // PE sections verification
        let text = loaded.pe_info.section(".text").expect(".text section");
        assert_eq!(text.virtual_address, 0x823D_0000);
        assert_eq!(text.virtual_size, 0x00C1_1C20);
        let pdata = loaded.pe_info.section(".pdata").expect(".pdata section");
        assert_eq!(pdata.virtual_address, 0x8237_0800);
        assert_eq!(pdata.virtual_size, 0x0005_01F8);

        // Import library counts: 207 xboxkrnl.exe + 181 xam.xex = 388 unique imports
        let krnl = loaded
            .import_libraries
            .iter()
            .find(|l| l.name == "xboxkrnl.exe")
            .expect("xboxkrnl.exe imports");
        let xam = loaded
            .import_libraries
            .iter()
            .find(|l| l.name == "xam.xex")
            .expect("xam.xex imports");
        assert_eq!(krnl.imports.len(), 207);
        assert_eq!(xam.imports.len(), 181);
    }
}
