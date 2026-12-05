//! Minimal .npz reader/writer compatible with numpy's np.savez / np.load.
//! np.savez writes STORED (uncompressed) zip entries, each an .npy v1.0 file
//! ('<f4' little-endian). Reading needs no decompression; writing uses the
//! same stored layout with correct CRC32 so numpy can read Rust checkpoints.

use std::collections::BTreeMap;

// ---------------------------------------------------------------- CRC32
fn crc32(data: &[u8]) -> u32 {
    static mut TABLE: [u32; 256] = [0; 256];
    static INIT: std::sync::Once = std::sync::Once::new();
    unsafe {
        INIT.call_once(|| {
            for i in 0..256u32 {
                let mut c = i;
                for _ in 0..8 {
                    c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
                }
                TABLE[i as usize] = c;
            }
        });
        let mut c = 0xFFFF_FFFFu32;
        for &b in data {
            c = TABLE[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
        }
        c ^ 0xFFFF_FFFF
    }
}

// ---------------------------------------------------------------- npy payload
fn npy_header(rows: usize, cols: usize) -> Vec<u8> {
    let dict = format!(
        "{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, {}), }}",
        rows, cols
    );
    let mut h = dict.into_bytes();
    let total = 10 + h.len() + 1; // magic(6)+ver(2)+hlen(2)+dict+newline
    let pad = (64 - (total % 64)) % 64;
    for _ in 0..pad {
        h.push(b' ');
    }
    h.push(b'\n');
    let mut out = Vec::with_capacity(10 + h.len());
    out.extend_from_slice(&[0x93u8, b'N', b'U', b'M', b'P', b'Y']);
    out.extend_from_slice(&[1, 0]);
    out.extend_from_slice(&(h.len() as u16).to_le_bytes());
    out.extend_from_slice(&h);
    out
}

fn parse_npy(buf: &[u8]) -> Option<(usize, usize, usize)> {
    // returns (rows, cols, data_offset)
    if buf.len() < 10 || &buf[0..6] != &[0x93, b'N', b'U', b'M', b'P', b'Y'] {
        return None;
    }
    let hlen = u16::from_le_bytes([buf[8], buf[9]]) as usize;
    let hdr = std::str::from_utf8(&buf[10..10 + hlen]).ok()?;
    let dscr: Vec<&str> = hdr
        .split(|c| c == '(' || c == ')')
        .nth(1)?
        .split(',')
        .filter(|s| !s.trim().is_empty())
        .collect();
    let mut dims = [1usize; 2];
    for (i, d) in dscr.iter().enumerate().take(2) {
        dims[i] = d.trim().parse().ok()?;
    }
    Some((dims[0], dims[1], 10 + hlen))
}

// ---------------------------------------------------------------- zip
struct Entry {
    name: String,
    offset: usize,     // local header offset in file
    size: usize,       // uncompressed == stored size
}

fn read_u16(b: &[u8], o: usize) -> usize {
    u16::from_le_bytes([b[o], b[o + 1]]) as usize
}
fn read_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]])
}

/// Read an npz file into name -> flat f32 vector (row-major) + shape.
pub struct Npz {
    pub arrays: BTreeMap<String, (usize, usize, Vec<f32>)>,
}

impl Npz {
    pub fn read(path: &str) -> std::io::Result<Self> {
        let buf = std::fs::read(path)?;
        if buf.len() < 22 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "zip too small"));
        }
        // locate EOCD from the end
        let mut eocd = None;
        let mut i = buf.len() - 22;
        loop {
            if read_u32(&buf, i) == 0x0605_4B50 {
                eocd = Some(i);
                break;
            }
            if i == 0 {
                break;
            }
            i -= 1;
        }
        let eocd = eocd.ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "no EOCD"))?;
        let n_entries = read_u16(&buf, eocd + 10);
        let cd_off = read_u32(&buf, eocd + 16) as usize;
        let mut entries = Vec::with_capacity(n_entries);
        let mut p = cd_off;
        for _ in 0..n_entries {
            // central directory file header
            if read_u32(&buf, p) != 0x0201_4B50 {
                return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "bad CD"));
            }
            let method = read_u16(&buf, p + 10);
            let size = read_u32(&buf, p + 24) as usize;
            let name_len = read_u16(&buf, p + 28);
            let extra_len = read_u16(&buf, p + 30);
            let comment_len = read_u16(&buf, p + 32);
            let lho = read_u32(&buf, p + 42) as usize;
            let name = String::from_utf8_lossy(&buf[p + 46..p + 46 + name_len]).into_owned();
            if method != 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("compressed entry {} (only stored npz supported)", name),
                ));
            }
            entries.push(Entry { name, offset: lho, size });
            p += 46 + name_len + extra_len + comment_len;
        }
        let mut arrays = BTreeMap::new();
        for e in entries {
            let base = e.offset;
            // local header: skip name + extra using its own lengths
            let name_len = read_u16(&buf, base + 26);
            let extra_len = read_u16(&buf, base + 28);
            let data = base + 30 + name_len + extra_len;
            let raw = &buf[data..data + e.size];
            let key = e.name.trim_end_matches(".npy").to_string();
            if let Some((r, c, off)) = parse_npy(raw) {
                let n = r * c;
                if raw.len() < off + n * 4 {
                    return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "npy truncated"));
                }
                let v = (0..n)
                    .map(|k| f32::from_le_bytes([raw[off + 4 * k], raw[off + 4 * k + 1], raw[off + 4 * k + 2], raw[off + 4 * k + 3]]))
                    .collect::<Vec<f32>>()
                    .into_iter()
                    .collect::<Vec<f32>>();
                arrays.insert(key, (r, c, v));
            }
        }
        Ok(Npz { arrays })
    }

    pub fn get(&self, name: &str) -> Option<&(usize, usize, Vec<f32>)> {
        self.arrays.get(name)
    }

    pub fn write(path: &str, arrays: &[(&str, usize, usize, &[f32])]) -> std::io::Result<()> {
        let mut body: Vec<u8> = Vec::new();
        let mut central: Vec<u8> = Vec::new();
        for (name, r, c, data) in arrays {
            let lho = body.len();
            let mut npy = npy_header(*r, *c);
            npy.extend_from_slice(unsafe {
                std::slice::from_raw_parts(data.as_ptr() as *const u8, data.len() * 4)
            });
            let crc = crc32(&npy);
            let name_b = format!("{}.npy", name).into_bytes();
            // local file header
            body.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
            body.extend_from_slice(&[20, 0]); // version
            body.extend_from_slice(&[0, 0]); // flags
            body.extend_from_slice(&[0, 0]); // stored
            body.extend_from_slice(&[0, 0, 0, 0]); // time/date
            body.extend_from_slice(&crc.to_le_bytes());
            body.extend_from_slice(&(npy.len() as u32).to_le_bytes()); // csize
            body.extend_from_slice(&(npy.len() as u32).to_le_bytes()); // usize
            body.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
            body.extend_from_slice(&[0, 0]); // extra len
            body.extend_from_slice(&name_b);
            body.extend_from_slice(&npy);
            // central directory entry
            central.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
            central.extend_from_slice(&[20, 0, 20, 0]); // versions
            central.extend_from_slice(&[0, 0, 0, 0]); // flags + method
            central.extend_from_slice(&[0, 0, 0, 0]); // time/date
            central.extend_from_slice(&crc.to_le_bytes());
            central.extend_from_slice(&(npy.len() as u32).to_le_bytes());
            central.extend_from_slice(&(npy.len() as u32).to_le_bytes());
            central.extend_from_slice(&(name_b.len() as u16).to_le_bytes());
            central.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0]); // extra+comment+disk+attrs
            central.extend_from_slice(&[0, 0, 0, 0]); // ext attrs
            central.extend_from_slice(&(lho as u32).to_le_bytes());
            central.extend_from_slice(&name_b);
        }
        let cd_off = body.len();
        let mut out = body;
        out.extend_from_slice(&central);
        // EOCD
        out.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
        out.extend_from_slice(&[0, 0, 0, 0]); // disk
        out.extend_from_slice(&(arrays.len() as u16).to_le_bytes());
        out.extend_from_slice(&(arrays.len() as u16).to_le_bytes());
        out.extend_from_slice(&(central.len() as u32).to_le_bytes());
        out.extend_from_slice(&(cd_off as u32).to_le_bytes());
        out.extend_from_slice(&[0, 0]); // comment len
        std::fs::write(path, out)
    }
}
