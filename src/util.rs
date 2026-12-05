//! Small utilities: timing, RSS, arg parsing, json output.

pub fn now_s() -> f64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs_f64()
}

pub struct Stopwatch {
    t0: f64,
}

impl Stopwatch {
    pub fn start() -> Self {
        Stopwatch { t0: now_s() }
    }
    pub fn lap(&self) -> f64 {
        now_s() - self.t0
    }
}

pub fn read_status_kb(field: &str) -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    for line in s.lines() {
        if line.starts_with(field) {
            let kb: f64 = line.split_whitespace().nth(1).unwrap_or("0").parse().unwrap_or(0.0);
            return kb / 1024.0; // MB
        }
    }
    0.0
}

pub fn rss_mb() -> f64 {
    read_status_kb("VmRSS:")
}

pub fn peak_rss_mb() -> f64 {
    read_status_kb("VmHWM:")
}

/// Tiny CLI: --key value pairs.
pub fn args_map() -> std::collections::HashMap<String, String> {
    let mut m = std::collections::HashMap::new();
    let a: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i + 1 < a.len() {
        if a[i].starts_with("--") {
            m.insert(a[i][2..].to_string(), a[i + 1].clone());
            i += 2;
        } else {
            i += 1;
        }
    }
    m
}

pub fn write_json(path: &str, v: &serde_json::Value) {
    if let Some(dir) = std::path::Path::new(path).parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    std::fs::write(path, serde_json::to_string_pretty(v).unwrap()).expect("write json");
}

/// Read corpus split bytes.
pub fn read_bytes(path: &str) -> Vec<u8> {
    std::fs::read(path).expect("corpus file")
}

/// ParamStore: named f32 matrices loaded from flat-bin dirs produced by
/// scripts/export_params.py (manifest.json + one .f32 file per param).
pub struct ParamStore {
    pub names: Vec<String>,
    pub mats: Vec<crate::mat::Mat>,
}

impl ParamStore {
    pub fn load_dir(dir: &str) -> Self {
        let manifest: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(format!("{dir}/manifest.json")).unwrap())
                .unwrap();
        let obj = manifest.as_object().unwrap();
        let mut names = Vec::new();
        let mut mats = Vec::new();
        for (name, shape) in obj {
            let shape: Vec<usize> = shape.as_array().unwrap().iter().map(|x| x.as_u64().unwrap() as usize).collect();
            let (r, c) = match shape.len() {
                1 => (1usize, shape[0]),
                2 => (shape[0], shape[1]),
                _ => panic!("unsupported rank for {name}"),
            };
            let m = crate::mat::Mat::from_f32_file(
                std::path::Path::new(&format!("{dir}/{name}.f32")),
                r,
                c,
            )
            .unwrap_or_else(|e| panic!("param {name}: {e}"));
            names.push(name.clone());
            mats.push(m);
        }
        ParamStore { names, mats }
    }

    pub fn get(&self, name: &str) -> &crate::mat::Mat {
        let i = self.names.iter().position(|n| n == name).unwrap_or_else(|| panic!("param {name}"));
        &self.mats[i]
    }

    pub fn get_mut(&mut self, name: &str) -> &mut crate::mat::Mat {
        let i = self.names.iter().position(|n| n == name).unwrap_or_else(|| panic!("param {name}"));
        &mut self.mats[i]
    }

    pub fn n_params(&self) -> usize {
        self.mats.iter().map(|m| m.d.len()).sum()
    }

    pub fn clone_mats(&self) -> Vec<crate::mat::Mat> {
        self.mats.clone()
    }
}
