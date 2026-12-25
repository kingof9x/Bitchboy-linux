//! Resolume DXV frame decompressor.
//!
//! A DXV frame is a GPU texture (DXT1, DXT5, or YCoCg stored as BC4/BC5)
//! wrapped in a light LZ-style compression. This crate undoes only that
//! wrapping and returns the texture blocks, so they can go to the GPU still
//! compressed, the same way HAP does.
//!
//! This is a port of FFmpeg's `libavcodec/dxv.c` (Vittorio Giovara, Paul B
//! Mahol and others) and its LZF reader, so it is licensed LGPL-2.1-or-later
//! like the original. Behaviour, including how far it trusts the input, was
//! kept the same so frames decode exactly as FFmpeg decodes them.

use thiserror::Error;

#[derive(Debug, Error, PartialEq, Eq)]
pub enum DxvError {
    #[error("truncated or invalid DXV frame")]
    Invalid,
    #[error("unsupported DXV header 0x{0:08x}")]
    UnsupportedHeader(u32),
    #[error("DXV frame size field says {header} bytes but {left} are left")]
    SizeMismatch { header: usize, left: usize },
}

/// Texture layout of a DXV frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DxvFormat {
    /// DXV3 "normal quality", no alpha: one BC1 texture.
    Dxt1,
    /// DXV3 "normal quality" with alpha: one BC3 texture, premultiplied alpha.
    Dxt5,
    /// DXV3 "high quality", no alpha: BC4 luma at full size and BC5 Co/Cg at
    /// half size (Co in the first half of each block, Cg in the second).
    Ycg6,
    /// DXV3 "high quality" with alpha: BC5 luma+alpha at full size and BC5
    /// Co/Cg at half size.
    Yg10,
}

impl DxvFormat {
    pub fn name(self) -> &'static str {
        match self {
            DxvFormat::Dxt1 => "DXV DXT1 (normal quality)",
            DxvFormat::Dxt5 => "DXV DXT5 (normal quality, alpha)",
            DxvFormat::Ycg6 => "DXV YCoCg (high quality)",
            DxvFormat::Yg10 => "DXV YCoCg (high quality, alpha)",
        }
    }
}

/// The decompressed textures of one frame.
#[derive(Debug, Clone)]
pub struct DxvFrame {
    pub format: DxvFormat,
    /// BC1 (DXT1), BC3 (DXT5), BC4 luma (YCG6) or BC5 luma+alpha (YG10),
    /// covering `coded_size()`.
    pub texture: Vec<u8>,
    /// BC5 Co/Cg at half size for YCG6 and YG10. It covers
    /// `chroma_blocks()` blocks.
    pub chroma: Option<Vec<u8>>,
}

const fn tag(b: &[u8; 4]) -> u32 {
    u32::from_be_bytes(*b)
}
const TAG_DXT1: u32 = tag(b"DXT1");
const TAG_DXT5: u32 = tag(b"DXT5");
const TAG_YCG6: u32 = tag(b"YCG6");
const TAG_YG10: u32 = tag(b"YG10");

/// Size of the stored texture: DXV works in 4x4 blocks, but in practice
/// widths are padded to 16 (as Resolume and FFmpeg's encoder write them).
pub fn coded_size(width: u32, height: u32) -> (usize, usize) {
    (
        width.div_ceil(16) as usize * 16,
        height.div_ceil(4) as usize * 4,
    )
}

/// Blocks across and down in the half-size chroma texture (YCG6, YG10).
/// FFmpeg rounds these down, so odd block counts lose their last column.
pub fn chroma_blocks(width: u32, height: u32) -> (usize, usize) {
    let (cw, ch) = coded_size(width, height);
    (cw / 2 / 4, ch / 2 / 4)
}

/// Read the texture format from a frame's header without decoding it.
pub fn peek_format(frame: &[u8]) -> Option<DxvFormat> {
    let t = u32::from_le_bytes(frame.get(..4)?.try_into().ok()?);
    match t {
        TAG_DXT1 => Some(DxvFormat::Dxt1),
        TAG_DXT5 => Some(DxvFormat::Dxt5),
        TAG_YCG6 => Some(DxvFormat::Ycg6),
        TAG_YG10 => Some(DxvFormat::Yg10),
        _ => {
            let old = t >> 24;
            let major = (old & 0x0F) as i32 - 1;
            if old & 0x40 != 0 {
                Some(DxvFormat::Dxt5)
            } else if old & 0x20 != 0 || major == 1 {
                Some(DxvFormat::Dxt1)
            } else {
                None
            }
        }
    }
}

/// FFmpeg's bytestream2 reader: reads past the end return zeros instead of
/// failing, and callers check `left()` where it matters.
struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn left(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }
    fn tell(&self) -> usize {
        self.pos
    }
    fn seek(&mut self, pos: usize) {
        self.pos = pos.min(self.buf.len());
    }
    fn skip(&mut self, n: usize) {
        self.pos = self.pos.saturating_add(n).min(self.buf.len());
    }
    fn u8(&mut self) -> u8 {
        if self.left() < 1 {
            self.pos = self.buf.len();
            return 0;
        }
        let v = self.buf[self.pos];
        self.pos += 1;
        v
    }
    fn peek_u8(&self) -> u8 {
        self.buf.get(self.pos).copied().unwrap_or(0)
    }
    fn le16(&mut self) -> u16 {
        if self.left() < 2 {
            self.pos = self.buf.len();
            return 0;
        }
        let v = u16::from_le_bytes([self.buf[self.pos], self.buf[self.pos + 1]]);
        self.pos += 2;
        v
    }
    fn le32(&mut self) -> u32 {
        if self.left() < 4 {
            self.pos = self.buf.len();
            return 0;
        }
        let v = u32::from_le_bytes(self.buf[self.pos..self.pos + 4].try_into().unwrap());
        self.pos += 4;
        v
    }
    /// Copy `dst.len()` bytes; short input leaves the rest zero.
    fn bytes(&mut self, dst: &mut [u8]) {
        let n = dst.len().min(self.left());
        dst[..n].copy_from_slice(&self.buf[self.pos..self.pos + n]);
        self.pos += n;
    }
    fn rest(&self) -> &'a [u8] {
        &self.buf[self.pos.min(self.buf.len())..]
    }
}

fn rl16(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}
fn rl32(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}
fn wl16(b: &mut [u8], at: usize, v: u16) {
    b[at..at + 2].copy_from_slice(&v.to_le_bytes());
}
fn wl32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_le_bytes());
}
/// Read a little-endian u32 that may run past the end (zero padded), as
/// FFmpeg's padded buffers allow.
fn rl32_padded(b: &[u8], at: usize) -> u32 {
    let mut w = [0u8; 4];
    for (i, x) in w.iter_mut().enumerate() {
        *x = b.get(at + i).copied().unwrap_or(0);
    }
    u32::from_le_bytes(w)
}

/// Decompress one DXV frame of a `width` x `height` clip.
pub fn decode_frame(frame: &[u8], width: u32, height: u32) -> Result<DxvFrame, DxvError> {
    let mut gb = Reader::new(frame);
    let (cw, ch) = coded_size(width, height);
    if cw == 0 || ch == 0 {
        return Err(DxvError::Invalid);
    }

    #[derive(Clone, Copy, PartialEq)]
    enum Method {
        Dxt1,
        Dxt5,
        Ycg6,
        Yg10,
        Lzf,
        Raw,
    }

    let t = gb.le32();
    let (format, mut method, old) = match t {
        TAG_DXT1 => (DxvFormat::Dxt1, Method::Dxt1, false),
        TAG_DXT5 => (DxvFormat::Dxt5, Method::Dxt5, false),
        TAG_YCG6 => (DxvFormat::Ycg6, Method::Ycg6, false),
        TAG_YG10 => (DxvFormat::Yg10, Method::Yg10, false),
        _ => {
            let old_type = t >> 24;
            let method = if old_type & 0x80 != 0 {
                Method::Raw
            } else {
                Method::Lzf
            };
            let format = peek_format(frame).ok_or(DxvError::UnsupportedHeader(t))?;
            (format, method, true)
        }
    };

    let size = if old {
        (t & 0x00FF_FFFF) as usize
    } else {
        let _major = gb.u8();
        let _minor = gb.u8();
        // The encoder stores the texture as is when compressing doesn't help.
        if gb.u8() != 0 {
            method = Method::Raw;
        }
        gb.skip(1);
        gb.le32() as usize
    };
    if size != gb.left() {
        return Err(DxvError::SizeMismatch {
            header: size,
            left: gb.left(),
        });
    }

    let tex_size = match format {
        DxvFormat::Dxt1 | DxvFormat::Ycg6 => cw / 4 * ch / 4 * 8,
        DxvFormat::Dxt5 | DxvFormat::Yg10 => cw / 4 * ch / 4 * 16,
    };
    let (cbw, cbh) = (cw / 2 / 4, ch / 2 / 4);
    let ctex_size = cbw * cbh * 16;
    if matches!(format, DxvFormat::Ycg6 | DxvFormat::Yg10) && cbh < 1 {
        return Err(DxvError::Invalid);
    }

    let mut tex = vec![0u8; tex_size];
    let mut ctex = Vec::new();
    match method {
        Method::Raw => {
            if gb.left() < tex_size {
                return Err(DxvError::Invalid);
            }
            gb.bytes(&mut tex);
        }
        Method::Lzf => tex = lzf_decompress(gb.rest(), tex_size)?,
        Method::Dxt1 => decompress_dxt1(&mut gb, &mut tex)?,
        Method::Dxt5 => decompress_dxt5(&mut gb, &mut tex)?,
        Method::Ycg6 | Method::Yg10 => {
            ctex = vec![0u8; ctex_size];
            let op_size = [cw * ch / 16, cw * ch / 32, cw * ch / 32, cw * ch / 16];
            let mut ops: [Vec<u8>; 4] = op_size.map(|n| vec![0u8; n]);
            let [op0, op1, op2, op3] = &mut ops;
            if method == Method::Ycg6 {
                decompress_yo(&mut gb, &mut tex, op0)?;
            } else {
                decompress_cocg(&mut gb, &mut tex, op0, op3)?;
            }
            decompress_cocg(&mut gb, &mut ctex, op1, op2)?;
        }
    }

    Ok(DxvFrame {
        format,
        texture: tex,
        chroma: matches!(format, DxvFormat::Ycg6 | DxvFormat::Yg10).then_some(ctex),
    })
}

/// LZF, as FFmpeg's `ff_lzf_uncompress`: literal runs and back references,
/// stopping once the texture is full or fewer than 3 input bytes are left.
fn lzf_decompress(src: &[u8], want: usize) -> Result<Vec<u8>, DxvError> {
    let mut out = Vec::with_capacity(want + 264);
    let mut i = 0;
    while src.len() - i > 2 && out.len() < want {
        let s = src[i] as usize;
        i += 1;
        if s < 1 << 5 {
            let l = s + 1;
            let lit = src.get(i..i + l).ok_or(DxvError::Invalid)?;
            out.extend_from_slice(lit);
            i += l;
        } else {
            let mut l = 2 + (s >> 5);
            if l == 9 {
                l += src.get(i).copied().unwrap_or(0) as usize;
                i += 1;
            }
            let off = ((s & 0x1f) << 8) + 1 + src.get(i).copied().unwrap_or(0) as usize;
            i += 1;
            if off > out.len() {
                return Err(DxvError::Invalid);
            }
            let start = out.len() - off;
            for k in 0..l {
                let b = out[start + k];
                out.push(b);
            }
        }
    }
    out.resize(want, 0);
    Ok(out)
}

/// The 2-bit "checkpoint" ops shared by DXT1 and DXT5:
/// 0 new element, 1 copy from -x, 2 from -(byte+2)*x, 3 from -(le16+0x102)*x.
struct Checkpoint {
    value: u32,
    state: u32,
}

impl Checkpoint {
    /// Returns (op, distance in u32 words).
    fn next(&mut self, gb: &mut Reader, x: usize, pos: usize) -> Result<(u32, usize), DxvError> {
        if self.state == 0 {
            if gb.left() < 4 {
                return Err(DxvError::Invalid);
            }
            self.value = gb.le32();
            self.state = 16;
        }
        let op = self.value & 3;
        self.value >>= 2;
        self.state -= 1;
        let idx = match op {
            1 => x,
            2 => (gb.u8() as usize + 2) * x,
            3 => (gb.le16() as usize + 0x102) * x,
            _ => 0,
        };
        if op >= 2 && idx > pos {
            return Err(DxvError::Invalid);
        }
        Ok((op, idx))
    }
}

/// Copy the u32 word at `pos - back` to `pos`.
fn copy_word(tex: &mut [u8], pos: usize, back: usize) -> Result<(), DxvError> {
    let from = pos.checked_sub(back).ok_or(DxvError::Invalid)?;
    if back == 0 || (pos + 1) * 4 > tex.len() {
        return Err(DxvError::Invalid);
    }
    let v = rl32(tex, from * 4);
    wl32(tex, pos * 4, v);
    Ok(())
}

fn put_word(tex: &mut [u8], pos: usize, v: u32) -> Result<(), DxvError> {
    if (pos + 1) * 4 > tex.len() {
        return Err(DxvError::Invalid);
    }
    wl32(tex, pos * 4, v);
    Ok(())
}

fn decompress_dxt1(gb: &mut Reader, tex: &mut [u8]) -> Result<(), DxvError> {
    let words = tex.len() / 4;
    if words < 2 {
        return Err(DxvError::Invalid);
    }
    let mut cp = Checkpoint { value: 0, state: 0 };
    put_word(tex, 0, gb.le32())?;
    put_word(tex, 1, gb.le32())?;
    let mut pos = 2;
    while pos + 2 <= words {
        let (op, idx) = cp.next(gb, 2, pos)?;
        if op != 0 {
            copy_word(tex, pos, idx)?;
            pos += 1;
            copy_word(tex, pos, idx)?;
            pos += 1;
        } else {
            for _ in 0..2 {
                let (op, idx) = cp.next(gb, 2, pos)?;
                if op != 0 {
                    copy_word(tex, pos, idx)?;
                } else {
                    put_word(tex, pos, gb.le32())?;
                }
                pos += 1;
            }
        }
    }
    Ok(())
}

fn decompress_dxt5(gb: &mut Reader, tex: &mut [u8]) -> Result<(), DxvError> {
    let words = tex.len() / 4;
    if words < 4 {
        return Err(DxvError::Invalid);
    }
    let mut cp = Checkpoint { value: 0, state: 0 };
    for i in 0..4 {
        put_word(tex, i, gb.le32())?;
    }
    let mut pos = 4;
    let mut run: u32 = 0;
    // Outer state shared with the checkpoint, as in FFmpeg.
    let mut value: u32 = 0;
    let mut state: u32 = 0;
    while pos + 2 <= words {
        if run > 0 {
            run -= 1;
            copy_word(tex, pos, 4)?;
            pos += 1;
            copy_word(tex, pos, 4)?;
            pos += 1;
        } else {
            if gb.left() < 1 {
                return Err(DxvError::Invalid);
            }
            if state == 0 {
                value = gb.le32();
                state = 16;
            }
            let op = value & 3;
            value >>= 2;
            state -= 1;
            match op {
                0 => {
                    // Long copy of whole 4-word blocks.
                    let mut check = gb.u8() as u32 + 1;
                    if check == 256 {
                        loop {
                            let probe = gb.le16() as u32;
                            check += probe;
                            if probe != 0xFFFF {
                                break;
                            }
                        }
                    }
                    while check > 0 && pos + 4 <= words {
                        for _ in 0..4 {
                            copy_word(tex, pos, 4)?;
                            pos += 1;
                        }
                        check -= 1;
                    }
                    continue;
                }
                1 => {
                    run = gb.u8() as u32;
                    if run == 255 {
                        loop {
                            let probe = gb.le16() as u32;
                            run += probe;
                            if probe != 0xFFFF {
                                break;
                            }
                        }
                    }
                    copy_word(tex, pos, 4)?;
                    pos += 1;
                    copy_word(tex, pos, 4)?;
                    pos += 1;
                }
                2 => {
                    let idx = 8 + 4 * gb.le16() as usize;
                    if idx > pos || pos - idx + 2 > words {
                        return Err(DxvError::Invalid);
                    }
                    copy_word(tex, pos, idx)?;
                    pos += 1;
                    copy_word(tex, pos, idx)?;
                    pos += 1;
                }
                _ => {
                    put_word(tex, pos, gb.le32())?;
                    pos += 1;
                    put_word(tex, pos, gb.le32())?;
                    pos += 1;
                }
            }
        }

        // FFmpeg's CHECKPOINT(4) here shares `value`/`state` with the code
        // above, so hand them over and take them back.
        cp.value = value;
        cp.state = state;
        let (op, idx) = cp.next(gb, 4, pos)?;
        if pos + 2 > words {
            return Err(DxvError::Invalid);
        }
        if op != 0 {
            if idx > pos || pos - idx + 2 > words {
                return Err(DxvError::Invalid);
            }
            copy_word(tex, pos, idx)?;
            pos += 1;
            copy_word(tex, pos, idx)?;
            pos += 1;
        } else {
            for _ in 0..2 {
                let (op, idx) = cp.next(gb, 4, pos)?;
                if op != 0 {
                    if idx > pos || pos - idx + 2 > words {
                        return Err(DxvError::Invalid);
                    }
                    copy_word(tex, pos, idx)?;
                } else {
                    put_word(tex, pos, gb.le32())?;
                }
                pos += 1;
            }
        }
        value = cp.value;
        state = cp.state;
    }
    Ok(())
}

// ---- Opcode streams for the YCoCg formats ----------------------------------

#[derive(Clone, Copy, Default)]
struct OpcodeEntry {
    next: i16,
    val1: u8,
    val2: u8,
}

fn fill_ltable(gb: &mut Reader, table: &mut [u32; 256]) -> Result<usize, DxvError> {
    let mut half: u32 = 512;
    let mut bits: u32 = 1023;
    let mut left: u32 = 1024;
    let mut counter = 0usize;
    let mut rshift: i32 = 10;
    let mut lshift: i32 = 30;
    let mut mask: u32 = gb.le32() >> 2;
    while left != 0 {
        if counter >= 256 {
            return Err(DxvError::Invalid);
        }
        let value = bits & mask;
        left = left.wrapping_sub(value);
        mask >>= rshift;
        lshift -= rshift;
        table[counter] = value;
        counter += 1;
        if lshift < 16 {
            if gb.left() == 0 {
                return Err(DxvError::Invalid);
            }
            let input = gb.le16() as u32;
            mask = mask.wrapping_add(input << lshift);
            lshift += 16;
        }
        if left < half {
            half >>= 1;
            bits >>= 1;
            rshift -= 1;
        }
    }
    while counter > 0 && table[counter - 1] == 0 {
        counter -= 1;
    }
    if counter == 0 {
        return Err(DxvError::Invalid);
    }
    table[counter..].fill(0);
    if lshift >= 16 {
        gb.seek(gb.tell() - 2);
    }
    Ok(counter)
}

fn fill_optable(
    table0: &[u32; 256],
    table1: &mut [OpcodeEntry; 1024],
    nb: usize,
) -> Result<(), DxvError> {
    let mut table2 = [0u32; 256];
    table2[0] = table0[0];
    for i in 0..nb.saturating_sub(1) {
        table2[i + 1] = table0[i + 1].wrapping_add(table2[i]);
    }
    let mut k = 0usize;
    if table2[0] == 0 {
        loop {
            k += 1;
            if k >= 256 {
                return Err(DxvError::Invalid);
            }
            if table2[k] != 0 {
                break;
            }
        }
    }
    let mut x: usize = 0;
    for j in 2..2 + 1024u32 {
        table1[x].val1 = k as u8;
        while k < 256 && j > table2[k] {
            k += 1;
        }
        x = x.wrapping_sub(383) & 0x3FF;
    }
    table2[..nb].copy_from_slice(&table0[..nb]);
    for e in table1.iter_mut() {
        let v0 = e.val1 as usize;
        let v1 = table2[v0];
        table2[v0] = v1.wrapping_add(1);
        if v1 == 0 {
            return Err(DxvError::Invalid);
        }
        let x = 31 - v1.leading_zeros();
        if x > 10 {
            return Err(DxvError::Invalid);
        }
        e.val2 = (10 - x) as u8;
        e.next = ((v1 << e.val2) as i32 - 1024) as i16;
    }
    Ok(())
}

fn get_opcodes(
    gb: &mut Reader,
    table: &[u32; 256],
    dst: &mut [u8],
    nb: usize,
) -> Result<(), DxvError> {
    let mut optable = [OpcodeEntry::default(); 1024];
    fill_optable(table, &mut optable, nb)?;

    let src = gb.rest();
    let size_in_bits = gb.le32() as i64;
    let endoffset = ((size_in_bits + 7) >> 3) - 4;
    if endoffset <= 0 || (gb.left() as i64) < endoffset {
        return Err(DxvError::Invalid);
    }
    let endoffset = endoffset as usize;
    let mut offset = endoffset;
    let mut next = rl32_padded(src, endoffset);
    let rshift = ((((size_in_bits & 0xFF) as i32) - 1) & 7) + 15;
    let mut lshift = 32 - rshift;
    let mut idx = ((next >> rshift) & 0x3FF) as usize;
    for d in dst.iter_mut() {
        let e = optable[idx];
        *d = e.val1;
        let val = e.val2 as i32;
        let sum = val + lshift;
        let x = (next.wrapping_shl(lshift as u32) >> 1) >> (31 - val);
        let step = (sum >> 3) as usize;
        lshift = sum & 7;
        let ni = x as i32 + e.next as i32;
        if !(0..1024).contains(&ni) {
            return Err(DxvError::Invalid);
        }
        idx = ni as usize;
        offset = offset.checked_sub(step).ok_or(DxvError::Invalid)?;
        next = rl32_padded(src, offset);
    }
    gb.skip(endoffset);
    Ok(())
}

/// Fill `dst` with one opcode stream; returns the bytes it used.
fn decompress_opcodes(gb: &mut Reader, dst: &mut [u8]) -> Result<usize, DxvError> {
    let start = gb.tell();
    let flag = gb.peek_u8();
    match flag & 3 {
        0 => {
            gb.skip(1);
            if gb.left() < dst.len() {
                return Err(DxvError::Invalid);
            }
            gb.bytes(dst);
        }
        1 => {
            gb.skip(1);
            dst.fill(gb.u8());
        }
        _ => {
            let mut table = [0u32; 256];
            let nb = fill_ltable(gb, &mut table)?;
            get_opcodes(gb, &table, dst, nb)?;
        }
    }
    Ok(gb.tell() - start)
}

fn hash16(v: u16) -> usize {
    (0x9E37_79B1u32.wrapping_mul(v as u32) >> 24) as usize
}
fn hash24(v: u32) -> usize {
    (0x9E37_79B1u32.wrapping_mul(v & 0xFF_FFFF) >> 24) as usize
}

/// State of one interleaved block stream ("cgo" in FFmpeg).
struct Cgo<'o> {
    ops: &'o [u8],
    oi: usize,
    state: i64,
    /// Hash tables of earlier 2-byte (tab0) and 3-byte (tab1) values,
    /// stored as offsets into the texture.
    tab0: [Option<usize>; 256],
    tab1: [Option<usize>; 256],
    /// Extra distance to the previous block of this stream (0 or 8).
    offset: usize,
}

impl<'o> Cgo<'o> {
    fn new(ops: &'o [u8], offset: usize) -> Self {
        Self {
            ops,
            oi: 0,
            state: 0,
            tab0: [None; 256],
            tab1: [None; 256],
            offset,
        }
    }

    fn t0(&self, i: u8) -> Result<usize, DxvError> {
        self.tab0[i as usize].ok_or(DxvError::Invalid)
    }
    fn t1(&self, i: u8) -> Result<usize, DxvError> {
        self.tab1[i as usize].ok_or(DxvError::Invalid)
    }
    fn note0(&mut self, tex: &[u8], d: usize) {
        self.tab0[hash16(rl16(tex, d))] = Some(d);
    }
    fn note1(&mut self, tex: &[u8], d: usize) {
        self.tab1[hash24(rl32(tex, d + 2))] = Some(d + 2);
    }

    /// Decode one 8-byte block at `d`.
    fn step(&mut self, gb: &mut Reader, tex: &mut [u8], d: usize) -> Result<(), DxvError> {
        if d + 8 > tex.len() {
            return Err(DxvError::Invalid);
        }
        let back = 8 + self.offset;
        let prev = d.checked_sub(back).ok_or(DxvError::Invalid)?;
        let far = |gb: &mut Reader| -> Result<usize, DxvError> {
            let v = back * (gb.le16() as usize + 1);
            d.checked_sub(v).ok_or(DxvError::Invalid)
        };
        let copy_prev = |tex: &mut [u8]| {
            let a = rl32(tex, prev);
            let b = rl32(tex, prev + 4);
            wl32(tex, d, a);
            wl32(tex, d + 4, b);
        };

        if self.state > 0 {
            copy_prev(tex);
            self.state -= 1;
            return Ok(());
        }
        let opcode = *self.ops.get(self.oi).ok_or(DxvError::Invalid)?;
        self.oi += 1;
        match opcode {
            0 => {
                let mut v = gb.u8() as i64;
                if v == 255 {
                    loop {
                        if gb.left() == 0 {
                            return Err(DxvError::Invalid);
                        }
                        let o = gb.le16();
                        v += o as i64;
                        if o != 0xFFFF {
                            break;
                        }
                    }
                }
                copy_prev(tex);
                self.state = v + 4 - 1;
            }
            1 => copy_prev(tex),
            2 => {
                let s = far(gb)?;
                let a = rl32(tex, s);
                let b = rl32(tex, s + 4);
                wl32(tex, d, a);
                wl32(tex, d + 4, b);
                self.note0(tex, d);
                self.note1(tex, d);
            }
            3 => {
                let (a, b) = (gb.le32(), gb.le32());
                wl32(tex, d, a);
                wl32(tex, d + 4, b);
                self.note0(tex, d);
                self.note1(tex, d);
            }
            4 => {
                let t3 = self.t1(gb.u8())?;
                let a = gb.le16();
                wl16(tex, d, a);
                let v = rl16(tex, t3);
                wl16(tex, d + 2, v);
                tex[d + 4] = tex[t3 + 2];
                let b = gb.le16();
                wl16(tex, d + 5, b);
                tex[d + 7] = gb.u8();
                self.note0(tex, d);
            }
            5 => {
                let t3 = self.t1(gb.u8())?;
                let a = gb.le16();
                wl16(tex, d, a);
                let b = gb.le16();
                wl16(tex, d + 2, b);
                tex[d + 4] = gb.u8();
                let v = rl16(tex, t3);
                wl16(tex, d + 5, v);
                tex[d + 7] = tex[t3 + 2];
                self.note0(tex, d);
                self.note1(tex, d);
            }
            6 => {
                let t0 = self.t1(gb.u8())?;
                let t1 = self.t1(gb.u8())?;
                let a = gb.le16();
                wl16(tex, d, a);
                let v = rl16(tex, t0);
                wl16(tex, d + 2, v);
                tex[d + 4] = tex[t0 + 2];
                let v = rl16(tex, t1);
                wl16(tex, d + 5, v);
                tex[d + 7] = tex[t1 + 2];
                self.note0(tex, d);
            }
            7 => {
                let s = far(gb)?;
                let a = gb.le16();
                wl16(tex, d, a);
                let v = rl16(tex, s + 2);
                wl16(tex, d + 2, v);
                let v = rl32(tex, s + 4);
                wl32(tex, d + 4, v);
                self.note0(tex, d);
                self.note1(tex, d);
            }
            8 => {
                let t1 = self.t0(gb.u8())?;
                let v = rl16(tex, t1);
                wl16(tex, d, v);
                let a = gb.le16();
                wl16(tex, d + 2, a);
                let b = gb.le32();
                wl32(tex, d + 4, b);
                self.note1(tex, d);
            }
            9 => {
                let t1 = self.t0(gb.u8())?;
                let t3 = self.t1(gb.u8())?;
                let v = rl16(tex, t1);
                wl16(tex, d, v);
                let v = rl16(tex, t3);
                wl16(tex, d + 2, v);
                tex[d + 4] = tex[t3 + 2];
                let a = gb.le16();
                wl16(tex, d + 5, a);
                tex[d + 7] = gb.u8();
                self.note1(tex, d);
            }
            10 => {
                let t1 = self.t0(gb.u8())?;
                let t3 = self.t1(gb.u8())?;
                let v = rl16(tex, t1);
                wl16(tex, d, v);
                let a = gb.le16();
                wl16(tex, d + 2, a);
                tex[d + 4] = gb.u8();
                let v = rl16(tex, t3);
                wl16(tex, d + 5, v);
                tex[d + 7] = tex[t3 + 2];
                self.note1(tex, d);
            }
            11 => {
                let t0 = self.t0(gb.u8())?;
                let t3 = self.t1(gb.u8())?;
                let t1 = self.t1(gb.u8())?;
                let v = rl16(tex, t0);
                wl16(tex, d, v);
                let v = rl16(tex, t3);
                wl16(tex, d + 2, v);
                tex[d + 4] = tex[t3 + 2];
                let v = rl16(tex, t1);
                wl16(tex, d + 5, v);
                tex[d + 7] = tex[t1 + 2];
            }
            12 => {
                let t1 = self.t0(gb.u8())?;
                let s = far(gb)?;
                let v = rl16(tex, t1);
                wl16(tex, d, v);
                let v = rl16(tex, s + 2);
                wl16(tex, d + 2, v);
                let v = rl32(tex, s + 4);
                wl32(tex, d + 4, v);
                self.note1(tex, d);
            }
            13 => {
                let v = rl16(tex, prev);
                wl16(tex, d, v);
                let a = gb.le16();
                wl16(tex, d + 2, a);
                let b = gb.le32();
                wl32(tex, d + 4, b);
                self.note1(tex, d);
            }
            14 => {
                let t3 = self.t1(gb.u8())?;
                let v = rl16(tex, prev);
                wl16(tex, d, v);
                let v = rl16(tex, t3);
                wl16(tex, d + 2, v);
                tex[d + 4] = tex[t3 + 2];
                let a = gb.le16();
                wl16(tex, d + 5, a);
                tex[d + 7] = gb.u8();
                self.note1(tex, d);
            }
            15 => {
                let t3 = self.t1(gb.u8())?;
                let v = rl16(tex, prev);
                wl16(tex, d, v);
                let a = gb.le16();
                wl16(tex, d + 2, a);
                tex[d + 4] = gb.u8();
                let v = rl16(tex, t3);
                wl16(tex, d + 5, v);
                tex[d + 7] = tex[t3 + 2];
                self.note1(tex, d);
            }
            16 => {
                let t3 = self.t1(gb.u8())?;
                let t1 = self.t1(gb.u8())?;
                let v = rl16(tex, prev);
                wl16(tex, d, v);
                let v = rl16(tex, t3);
                wl16(tex, d + 2, v);
                tex[d + 4] = tex[t3 + 2];
                let v = rl16(tex, t1);
                wl16(tex, d + 5, v);
                tex[d + 7] = tex[t1 + 2];
            }
            17 => {
                let s = far(gb)?;
                let v = rl16(tex, prev);
                wl16(tex, d, v);
                let v = rl16(tex, s + 2);
                wl16(tex, d + 2, v);
                let v = rl32(tex, s + 4);
                wl32(tex, d + 4, v);
                self.note1(tex, d);
            }
            _ => {}
        }
        Ok(())
    }
}

/// Read a stream's opcode header and fill its opcode tables. Returns each
/// table's real length and where the stream ends; leaves `gb` at the start
/// of the block data.
fn read_op_tables<const N: usize>(
    gb: &mut Reader,
    ops: [&mut [u8]; N],
) -> Result<([usize; N], usize), DxvError> {
    let header_len = 4 + 4 * N;
    let op_offset = gb.le32() as usize;
    let sizes: [usize; N] = std::array::from_fn(|_| gb.le32() as usize);
    let data_start = gb.tell();
    if op_offset < header_len || op_offset - header_len > gb.left() {
        return Err(DxvError::Invalid);
    }
    gb.skip(op_offset - header_len);
    let mut used = 0;
    for (buf, &size) in ops.into_iter().zip(&sizes) {
        if size > buf.len() {
            return Err(DxvError::Invalid);
        }
        used += decompress_opcodes(gb, &mut buf[..size])?;
    }
    gb.seek(data_start);
    Ok((sizes, data_start - header_len + op_offset + used))
}

/// BC4 luma (YCG6): one stream of 8-byte blocks.
fn decompress_yo(gb: &mut Reader, tex: &mut [u8], op: &mut [u8]) -> Result<(), DxvError> {
    let ([n], end) = read_op_tables(gb, [&mut *op])?;
    if tex.len() < 8 {
        return Err(DxvError::Invalid);
    }
    let mut s = Cgo::new(&op[..n], 0);
    let (a, b) = (gb.le32(), gb.le32());
    wl32(tex, 0, a);
    wl32(tex, 4, b);
    s.note0(tex, 0);
    s.note1(tex, 0);
    let mut d = 8;
    while d < tex.len() {
        s.step(gb, tex, d)?;
        d += 8;
    }
    gb.seek(end);
    Ok(())
}

/// BC5 (two BC4 halves per 16-byte block): two interleaved streams.
fn decompress_cocg(
    gb: &mut Reader,
    tex: &mut [u8],
    op0: &mut [u8],
    op1: &mut [u8],
) -> Result<(), DxvError> {
    let ([n0, n1], end) = read_op_tables(gb, [&mut *op0, &mut *op1])?;
    if tex.len() < 16 {
        return Err(DxvError::Invalid);
    }
    let mut s0 = Cgo::new(&op0[..n0], 8);
    let mut s1 = Cgo::new(&op1[..n1], 8);
    for i in 0..4 {
        let v = gb.le32();
        wl32(tex, i * 4, v);
    }
    s0.note0(tex, 0);
    s0.note1(tex, 0);
    s1.note0(tex, 8);
    s1.note1(tex, 8);
    let mut d = 16;
    while d + 10 < tex.len() {
        s0.step(gb, tex, d)?;
        d += 8;
        s1.step(gb, tex, d)?;
        d += 8;
    }
    gb.seek(end);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header(tag: &[u8; 4], raw: bool, body: &[u8]) -> Vec<u8> {
        let mut v = u32::from_be_bytes(*tag).to_le_bytes().to_vec();
        v.extend([4, 0, raw as u8, 0]);
        v.extend((body.len() as u32).to_le_bytes());
        v.extend_from_slice(body);
        v
    }

    #[test]
    fn raw_dxt1_is_copied() {
        let tex: Vec<u8> = (0..8 * 4 * 2).map(|i| i as u8).collect();
        let f = decode_frame(&header(b"DXT1", true, &tex), 16, 8).unwrap();
        assert_eq!(f.format, DxvFormat::Dxt1);
        assert_eq!(f.texture, tex);
        assert!(f.chroma.is_none());
    }

    #[test]
    fn dxt1_literals_and_copies() {
        // 16x4 px = 4 blocks = 8 words. First two words come as is; then
        // checkpoint ops 1 (01 binary) copy two words from 2 back each time.
        let mut body = vec![];
        body.extend(0x1111_1111u32.to_le_bytes());
        body.extend(0x2222_2222u32.to_le_bytes());
        body.extend(0b01_01_01u32.to_le_bytes());
        let f = decode_frame(&header(b"DXT1", false, &body), 16, 4).unwrap();
        for b in 1..4 {
            assert_eq!(f.texture[b * 8..b * 8 + 8], f.texture[0..8]);
        }
    }

    #[test]
    fn dxt1_new_words() {
        // Op 0 then two op-0 checkpoints, three times: new words from the
        // input.
        let mut body = vec![];
        body.extend(1u32.to_le_bytes());
        body.extend(2u32.to_le_bytes());
        body.extend(0u32.to_le_bytes());
        for w in 3..9u32 {
            body.extend(w.to_le_bytes());
        }
        let f = decode_frame(&header(b"DXT1", false, &body), 16, 4).unwrap();
        let words: Vec<u32> = f
            .texture
            .chunks(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(words, [1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn size_mismatch_is_error() {
        let mut f = header(b"DXT1", true, &[0; 64]);
        f.pop();
        assert!(matches!(
            decode_frame(&f, 16, 8),
            Err(DxvError::SizeMismatch { .. })
        ));
    }

    #[test]
    fn lzf_round_trip() {
        // "abc" literal, then a back reference of 6 bytes at distance 3.
        // FFmpeg stops with 2 bytes left, so real streams end with padding.
        let src = [2, b'a', b'b', b'c', (4 << 5), 2, 0];
        assert_eq!(lzf_decompress(&src, 9).unwrap(), b"abcabcabc");
    }

    #[test]
    fn old_header_lzf() {
        // Old DXV2 header: 24-bit size, type 0x22 = DXT1 + version 2 (LZF).
        // 16x4 px = 32 bytes: an 8-byte literal, then 24 bytes copied from
        // 8 back.
        let tex = [7u8; 32];
        let lzf: Vec<u8> = [7u8, 7, 7, 7, 7, 7, 7, 7, 7, (7 << 5), 15, 7].to_vec();
        let mut f = ((lzf.len() as u32) | (0x22 << 24)).to_le_bytes().to_vec();
        f.extend(&lzf);
        let d = decode_frame(&f, 16, 4).unwrap();
        assert_eq!(d.format, DxvFormat::Dxt1);
        assert_eq!(d.texture, tex);
    }

    #[test]
    fn garbage_does_not_panic() {
        let mut seed = 12345u32;
        for len in 0..400 {
            for t in [b"DXT1", b"DXT5", b"YCG6", b"YG10"] {
                let body: Vec<u8> = (0..len)
                    .map(|_| {
                        seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
                        (seed >> 16) as u8
                    })
                    .collect();
                let _ = decode_frame(&header(t, false, &body), 16, 16);
            }
        }
    }
}
