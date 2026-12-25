use aes::Aes128;
use aes::cipher::generic_array::GenericArray;
use aes::cipher::{BlockDecrypt, KeyInit};

use crate::error::XexError;
use crate::header::{CompressionInfo, EncryptionType, XexHeader};

/// Xbox 360 XEX2 retail master AES-128 key (from Xenia `xex_module.cc`).
pub const XEX2_RETAIL_KEY: [u8; 16] = [
    0x20, 0xB1, 0x85, 0xA5, 0x9D, 0x28, 0xFD, 0xC3, 0x40, 0x58, 0x3F, 0xBB, 0x08, 0x96, 0xBF, 0x91,
];

/// Xbox 360 XEX2 devkit master AES-128 key (all zeroes).
pub const XEX2_DEVKIT_KEY: [u8; 16] = [0u8; 16];

/// Which XEX2 master key successfully decrypted the session key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum XexKeyKind {
    Unencrypted,
    Retail,
    Devkit,
}

/// Derives the 16-byte session key by AES-128-ECB decrypting `encrypted_key` with `master_key`.
pub fn decrypt_session_key(master_key: &[u8; 16], encrypted_key: &[u8; 16]) -> [u8; 16] {
    let cipher = Aes128::new(GenericArray::from_slice(master_key));
    let mut block = GenericArray::clone_from_slice(encrypted_key);
    cipher.decrypt_block(&mut block);
    let mut out = [0u8; 16];
    out.copy_from_slice(&block);
    out
}

/// Streaming AES-128-CBC decryptor whose IV carries continuously across basic-compression blocks.
pub struct AesCbcDecryptor {
    cipher: Aes128,
    iv: [u8; 16],
}

impl AesCbcDecryptor {
    pub fn new_zero_iv(key: &[u8; 16]) -> Self {
        Self::new(key, [0u8; 16])
    }

    pub fn new(key: &[u8; 16], iv: [u8; 16]) -> Self {
        Self {
            cipher: Aes128::new(GenericArray::from_slice(key)),
            iv,
        }
    }

    /// Decrypts `ciphertext` into `dst` (same length, must be a multiple of 16 bytes),
    /// advancing the internal CBC chaining IV continuously.
    pub fn decrypt_into(&mut self, ciphertext: &[u8], dst: &mut [u8]) -> Result<(), XexError> {
        if ciphertext.len() != dst.len() {
            return Err(XexError::UnalignedCiphertext {
                block_index: 0,
                len: ciphertext.len(),
            });
        }
        let (ct_chunks, ct_rem) = ciphertext.as_chunks::<16>();
        let (pt_chunks, pt_rem) = dst.as_chunks_mut::<16>();
        if !ct_rem.is_empty() || !pt_rem.is_empty() {
            return Err(XexError::UnalignedCiphertext {
                block_index: 0,
                len: ciphertext.len(),
            });
        }
        for (ct_chunk, pt_chunk) in ct_chunks.iter().zip(pt_chunks.iter_mut()) {
            let mut block = GenericArray::clone_from_slice(ct_chunk);
            self.cipher.decrypt_block(&mut block);
            for i in 0..16 {
                pt_chunk[i] = block[i] ^ self.iv[i];
            }
            self.iv = *ct_chunk;
        }
        Ok(())
    }
}

/// Decrypts and expands the PE image contained in `xex_bytes` using `header`.
pub fn extract_pe_image(
    xex_bytes: &[u8],
    header: &XexHeader,
) -> Result<(Vec<u8>, XexKeyKind), XexError> {
    let payload_off = header.pe_data_offset as usize;
    if payload_off > xex_bytes.len() {
        return Err(XexError::InvalidBounds {
            context: "pe_data_offset",
            offset: payload_off,
            len: 0,
        });
    }
    let payload = &xex_bytes[payload_off..];

    match header.file_format.encryption {
        EncryptionType::None => {
            let img = expand_payload(payload, header, None)?;
            if !has_mz_header(&img) {
                return Err(XexError::InvalidPeHeader("missing MZ signature"));
            }
            Ok((img, XexKeyKind::Unencrypted))
        }
        EncryptionType::Normal => {
            for (kind, master) in [
                (XexKeyKind::Retail, &XEX2_RETAIL_KEY),
                (XexKeyKind::Devkit, &XEX2_DEVKIT_KEY),
            ] {
                let session_key = decrypt_session_key(master, &header.security_info.aes_key);
                // A wrong key garbles LZX block sizes: that error means "try the next key".
                match expand_payload(payload, header, Some(&session_key)) {
                    Ok(img) if has_mz_header(&img) => return Ok((img, kind)),
                    Err(e) if kind == XexKeyKind::Devkit => return Err(e),
                    _ => {}
                }
            }
            Err(XexError::DecryptionFailed)
        }
    }
}

fn has_mz_header(img: &[u8]) -> bool {
    img.len() >= 2 && img[0] == b'M' && img[1] == b'Z'
}

/// `size` as a length to reserve, or an error for a damaged file that says more than fits in the
/// console's memory.
fn image_size(size: u64) -> Result<usize, XexError> {
    const MEMORY: u64 = 512 << 20;
    if size > MEMORY {
        return Err(XexError::InvalidBounds {
            context: "image size",
            offset: 0,
            len: size as usize,
        });
    }
    Ok(size as usize)
}

fn expand_payload(
    payload: &[u8],
    header: &XexHeader,
    session_key: Option<&[u8; 16]>,
) -> Result<Vec<u8>, XexError> {
    let page_image_size = image_size(header.security_info.total_page_image_size())?;
    let mut decryptor = session_key.map(AesCbcDecryptor::new_zero_iv);

    match &header.file_format.compression {
        CompressionInfo::None => {
            let out_len = page_image_size.max(payload.len());
            let mut out = vec![0u8; out_len];
            match &mut decryptor {
                Some(dec) => {
                    let aligned_len = payload.len() & !15;
                    dec.decrypt_into(&payload[..aligned_len], &mut out[..aligned_len])?;
                }
                None => {
                    out[..payload.len()].copy_from_slice(payload);
                }
            }
            Ok(out)
        }
        CompressionInfo::Basic(blocks) => {
            let mut uncompressed_size: usize = 0;
            for b in blocks {
                uncompressed_size = uncompressed_size
                    .checked_add(b.data_size as usize)
                    .and_then(|v| v.checked_add(b.zero_size as usize))
                    .ok_or(XexError::InvalidBounds {
                        context: "basic compression total size",
                        offset: uncompressed_size,
                        len: b.data_size as usize,
                    })?;
            }
            let total_size = page_image_size.max(image_size(uncompressed_size as u64)?);
            let mut out = vec![0u8; total_size];
            let mut src_off: usize = 0;
            let mut dst_off: usize = 0;

            for (idx, block) in blocks.iter().enumerate() {
                let dlen = block.data_size as usize;
                let zlen = block.zero_size as usize;
                let src_end = src_off.checked_add(dlen).ok_or(XexError::InvalidBounds {
                    context: "basic compression source",
                    offset: src_off,
                    len: dlen,
                })?;
                if src_end > payload.len() {
                    return Err(XexError::UnexpectedEof {
                        context: "basic compression payload",
                        needed: src_end,
                        available: payload.len(),
                    });
                }
                let dst_end = dst_off.checked_add(dlen).ok_or(XexError::InvalidBounds {
                    context: "basic compression dest",
                    offset: dst_off,
                    len: dlen,
                })?;
                if dst_end > out.len() {
                    return Err(XexError::InvalidBounds {
                        context: "basic compression dest",
                        offset: dst_off,
                        len: dlen,
                    });
                }

                match &mut decryptor {
                    Some(dec) => {
                        if !dlen.is_multiple_of(16) {
                            return Err(XexError::UnalignedCiphertext {
                                block_index: idx,
                                len: dlen,
                            });
                        }
                        dec.decrypt_into(&payload[src_off..src_end], &mut out[dst_off..dst_end])?;
                    }
                    None => {
                        out[dst_off..dst_end].copy_from_slice(&payload[src_off..src_end]);
                    }
                }

                src_off = src_end;
                dst_off = dst_end.checked_add(zlen).ok_or(XexError::InvalidBounds {
                    context: "basic compression zero gap",
                    offset: dst_end,
                    len: zlen,
                })?;
            }
            Ok(out)
        }
        CompressionInfo::Normal {
            window_size,
            first_block_size,
            ..
        } => {
            let mut plain = payload.to_vec();
            if let Some(dec) = &mut decryptor {
                let aligned_len = payload.len() & !15;
                dec.decrypt_into(&payload[..aligned_len], &mut plain[..aligned_len])?;
            }
            let chunks = normal_chunks(&plain, *first_block_size)?;
            lzx_expand(&chunks, *window_size, page_image_size)
        }
    }
}

/// Splits a decrypted "normal" (LZX) payload into its compressed chunks, as Xenia's
/// `ReadImageCompressed` walks it: blocks of `[next block size: u32][SHA-1: 20 bytes]` then
/// chunks of `[size: u16 BE][LZX data]` until a zero size; each chunk is one 32 KiB LZX frame.
fn normal_chunks(plain: &[u8], first_block_size: u32) -> Result<Vec<&[u8]>, XexError> {
    let oob = |offset: usize, len: usize| XexError::InvalidBounds {
        context: "lzx block",
        offset,
        len,
    };
    let mut chunks = Vec::new();
    let (mut block, mut size) = (0usize, first_block_size as usize);
    while size != 0 {
        let header = plain.get(block..block + 24).ok_or(oob(block, 24))?;
        let next = u32::from_be_bytes([header[0], header[1], header[2], header[3]]) as usize;
        let mut p = block + 24;
        loop {
            let len = plain.get(p..p + 2).ok_or(oob(p, 2))?;
            let len = usize::from(u16::from_be_bytes([len[0], len[1]]));
            p += 2;
            if len == 0 {
                break;
            }
            chunks.push(plain.get(p..p + len).ok_or(oob(p, len))?);
            p += len;
        }
        block += size;
        size = next;
    }
    Ok(chunks)
}

/// Decompresses one continuous LZX stream of 32 KiB frames into an image of `image_size` bytes.
fn lzx_expand(chunks: &[&[u8]], window_size: u32, image_size: usize) -> Result<Vec<u8>, XexError> {
    use lzxd::{Lzxd, WindowSize};
    let window = [
        WindowSize::KB32,
        WindowSize::KB64,
        WindowSize::KB128,
        WindowSize::KB256,
        WindowSize::KB512,
        WindowSize::MB1,
        WindowSize::MB2,
        WindowSize::MB4,
        WindowSize::MB8,
        WindowSize::MB16,
        WindowSize::MB32,
    ]
    .into_iter()
    .find(|w| *w as u32 == window_size)
    .ok_or(XexError::UnsupportedCompression(2))?;
    let mut lzx = Lzxd::new(window);
    let mut out = Vec::with_capacity(image_size);
    for (chunk, data) in chunks.iter().enumerate() {
        // The stream's last frame holds only what is left of the image.
        let want = match image_size.saturating_sub(out.len()) {
            0 => lzxd::MAX_CHUNK_SIZE,
            left => left.min(lzxd::MAX_CHUNK_SIZE),
        };
        let frame = lzx
            .decompress_next(data, want)
            .map_err(|_| XexError::LzxFailed { chunk })?;
        out.extend_from_slice(frame);
    }
    out.resize(image_size.max(out.len()), 0);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An image of 4 KiB pages need not be whole 32 KiB frames: the stream's last frame is
    /// shorter, and only the image size says by how much (Xenia decompresses to `image_size`).
    #[test]
    fn an_lzx_image_whose_last_frame_is_short_expands_whole() {
        let data: Vec<u8> = (0..70_000u32)
            .map(|i| (i * 7 % 251) as u8 ^ (i >> 9) as u8)
            .collect();
        let frames = lzxc::Encoder::new(lzxc::WindowSize::KB64).encode_stream(&data);
        let chunks: Vec<&[u8]> = frames.iter().map(Vec::as_slice).collect();
        assert_eq!(lzx_expand(&chunks, 0x1_0000, data.len()).unwrap(), data);
    }
}
