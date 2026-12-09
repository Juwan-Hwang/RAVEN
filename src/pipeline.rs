//! Accepted search stack as one library entry point, shared by `raven_eval --pipeline 1`
//! and the Python binding (ann-benchmarks path), so production gets exactly what was measured.
//!
//! Stack (all accepted 2026-10-29/30 on SIFT1M + GloVe-100):
//! - H09a/H09b: nav dedup + SQ4 upper-layer navigation, trajectory carry into Layer 0
//! - H08b: upper-layer nav rebuilt with m=32, k=16
//! - H17: SQ4 per-dim MSE-adaptive range
//! - H07a: dimension permutation by neighbour-pair energy + exact segmented early abandon
//! - H02: BFS node reorder (ids translated back; results bit-identical)
//! - H20v2: build-time search_degree calibration on neighbour-midpoint queries (no test data)
//! - H13a lookahead prefetch is inside the searcher (RAVEN_LA, default 0 since round 8: GloVe gain <3%)

use crate::bench::util::{bfs_order_pub, remap_sq4, reorder_consume};
use std::borrow::Cow;
use crate::build::ChaCha8Rng;
use crate::graph::navigation::LayeredNavigation;
use crate::graph::vamana::{GraphSearcher, L0Opts, NavOpts};
use crate::graph::VamanaGraph;
use crate::quant::SQ4Dataset;
use std::time::Instant;

/// R109 vibe-ready：构建期（prepare）自管线程（`std::thread::scope`：lp_auto 协方差、project_all、lp_fidelity）的线程数覆盖。
/// 0 = 旧行为（`available_parallelism()`，受进程 CPU 亲和性影响）；>0 = 固定线程数（Python `Index(build_threads=…)` 在 build/searcher 期间设置）。
/// 注意 lp_auto 的协方差按线程分块累加（f32 块内 → f64 块间），线程数不同 → 投影矩阵末位可能不同；固定线程数让结果与机器核数、亲和性无关。
pub static PREP_NT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// 构建期自管线程数：PREP_NT > 0 时用它，否则 `available_parallelism()`（旧行为）
pub fn prep_threads() -> usize {
    let o = PREP_NT.load(std::sync::atomic::Ordering::Relaxed);
    if o > 0 { o } else { std::thread::available_parallelism().map(|t| t.get()).unwrap_or(1) }
}

#[derive(Clone, Debug)]
pub struct PipelineOpts {
    pub nav_rebuild_m: usize,
    pub nav_rebuild_k: usize,
    pub sq4_clip: f32,
    pub early_abandon: bool,
    pub perm_near: bool,
    pub reorder: bool,
    /// None = auto-calibrate among `sd_cands`
    pub search_degree: Option<usize>,
    pub sd_cands: Vec<usize>,
    pub sd_calib_n: usize,
    pub sd_calib_recall: f64,
    pub rerank: usize,
    pub po: usize,
    pub k: usize,
    /// R33 HR 模式（SV-3b 高召回确认段，ef ≥ gate 时启用；gate 构建期留一标定，无赢档则不构建）；RAVEN_HR=0/1 覆盖。
    /// 默认只在 x86_64 开：x86 过 CHARTER 档位门控规则（GloVe@0.95 +47.1% 4/4，未启用档逐位一致）；ARM 两次 A/B 未达 (b)（R33-1d）
    pub hr: bool,
    /// HR 单元数（0 = 自动 n/512 取 2 的幂）
    pub hr_nl: usize,
    /// HR 只在 n ≥ hr_min_n 时构建
    pub hr_min_n: usize,
    /// HR k-means 结果缓存文件（None = 不缓存）
    pub hr_cache: Option<String>,
    /// R66：SQ4 小码补零门控的程序化覆盖（None = 读环境变量 RAVEN_SQ4_PAD_SMALL，缺省 16；0 = 关 = 旧 pad32）。
    /// 进程内 A/B（raven_eval RAVEN_ABX）用它在同一进程建 pad32 / pad16 两条管线，不靠改环境变量。
    pub sq4_pad_small: Option<usize>,
    /// R67b/R68 ADC16：低维（码长补到 16 B，dim ≤ 32）时 L0 导航用非对称距离（数据 4 bit 码、查询 f32、逐维步长加权）。
    /// None = 读环境变量 RAVEN_SQ4_ADC（x86_64 缺省 1，aarch64 缺省 0）；进程内 A/B 用 Some(true/false) 程序化设定。
    pub sq4_adc: Option<bool>,
}

impl Default for PipelineOpts {
    fn default() -> Self {
        PipelineOpts {
            nav_rebuild_m: 32,
            nav_rebuild_k: 16,
            sq4_clip: -1.0,
            early_abandon: true,
            perm_near: true,
            reorder: true,
            search_degree: None,
            sd_cands: vec![24, 32, 40, 0],
            sd_calib_n: 300,
            sd_calib_recall: 0.95,
            rerank: 10,
            po: 16,
            k: 10,
            hr: true, // R35：两平台默认开 HR（映射 v2）。ARM 档位门控 (a) 8 轮进程级无回退、(b) GloVe@0.95 配对 6/6 +23…+45%（steal<5%）；x86 自 R33/R34
            hr_nl: 0,
            hr_min_n: 200_000,
            hr_cache: None,
            sq4_pad_small: None,
            sq4_adc: None,
        }
    }
}

pub struct Prepared {
    pub graph: VamanaGraph,
    /// H42b：64B 对齐
    pub vectors: crate::memory::aligned::AlignedBuf<f32>,
    pub sq4: SQ4Dataset,
    pub perm: Vec<usize>,
    pub l0: L0Opts,
    pub nav_opts: NavOpts,
    pub sd: usize,
    pub rerank: usize,
    pub po: usize,
    /// new id -> caller's original id (None when not reordered)
    pub new_to_old: Option<Vec<u32>>,
    /// H53：数据全为 0..=255 整数时的 u8 无损 rerank 副本
    pub vec_u8: Option<crate::memory::aligned::AlignedBuf<u8>>,
    /// R37 LP：低秩投影（m×dim 行主序；空 = 关闭）
    pub proj: Vec<f32>,
    pub proj_m: usize,
    /// R33 HR 模式索引（None = 未构建，searcher 永远走原路径）
    pub hr: Option<crate::graph::cellconfirm::CellConfirm>,
    /// R42 LPX：LP 开启时另存全维 SQ4 码（near 维序），按 ef 计划在高召回段切回全维码
    pub sq4_full: Option<SQ4Dataset>,
    pub perm_full: Vec<usize>,
    pub lpx: Option<LpxPlan>,
    pub lpx_k: usize,
    /// R54 SDX（原创"分段度数计划"）：sd-auto 选了截断度数（sd≠0）时，ef > ef_max 段改走全度数（ef 按召回匹配映射）。
    /// 截断度数在高召回段封顶（fashion sd=40 ef60 0.982，全度数 ef32 0.993），单一 sd 只按 0.95 目标标定。
    pub sdx: Option<LpxPlan>,
    /// R104 hrgate：HR 门槛标定的原路径基线是否为旧的截断度数路径（RAVEN_HRG_SDX=0 或 H217B 关；PLAN 里记 hrg=sd）
    pub hrg_legacy: bool,
    /// R54：SDX 全度数段自己的 LPX 计划（全度数下 LP/全维码切换点不同：fashion sd40 标定 ef_max 60，sd0 标定 ≈25）
    pub lpx_sdx: Option<LpxPlan>,
    /// R68 ADC16 v3：true 时用 [`Prepared::run_auto`] / `GraphSearcher::search_auto_adc` 的独立搜索链（构造时一次决定；
    /// 缺省对称 4 bit 搜索函数与 主线 相同，不含任何 ADC 分支）
    pub adc16: bool,
    /// R84 H85 ADQ（非对称 SQ4 内积导航，单位范数数据；RAVEN_SQ4_ADQ）
    pub adq: bool,
    /// R99 H210c（第 16 棒，代码判据版 H210）：Some((e_sw, rr)) 时 ef ≥ e_sw 段不走 HR，改走原路径 + 整池 f32 精排（rerank 宽度 rr）。
    /// 由 HR 门标定在同一批 LOO 查询上判定（ef ≥ gate 的网格上 H210 同召回耗时 ≤ 0.95×HR 且从 e_sw 起连续赢）；判负 = None，与主线逐位相同。
    /// RAVEN_H210=0 关（与主线逐位相同）；RAVEN_H210_RR 改精排宽度（缺省 100）。
    pub h210: Option<(usize, usize)>,
    /// R102 lpxdet：H217b 开关在 prepare 时读一次 env（原 h217b_on() 在每次 searcher_k 构造 HR 档时读 env）
    pub h217b: bool,
    /// R106 H257（原创“查询流 OOD 守卫”）：SDX 截断段的召回是在库内派生查询（中点/LOO）上标定的；跨模态（OOD）查询流
    /// （laion 文本→图像：sd40 截断段 ef200 测试召回 0.845，中点标定 0.985）上截断段几乎无用。前 OOD_W 个查询观测
    /// 截断段一致度（截断 ef_max 与全度数 2·ef_max 的 top-k 重合，H257b，R106（九）取代距离判据：coco 距离判 OOD 但截断段无损），
    /// 比构建期中点查询的一致度低 > RAVEN_OOD_DELTA（0.05）→ 判 OOD，
    /// 此后 searcher_plain 一律走全度数（不经 SDX 截断段）。R106（八）起缺省开；RAVEN_OOD=0 关（= 0361b5f1 逐位相同）。ID 集判 ID 后计划不变。
    pub ood_ref: f32,
    pub ood_state: std::sync::atomic::AtomicU8,
    pub ood_seen: std::sync::atomic::AtomicU32,
    pub ood_far: std::sync::atomic::AtomicU32,
    /// R106 H257d：LPX（LP 导航码）同代价对照参考 gap 与流累计；lp_off = 判 LP 码在本查询流上失效 → 全维码导航。
    /// sdx_off = SDX 截断段关闭（H257c）。二者独立判定。
    pub ood_ref_lp: f32,
    pub ood_far_lp: std::sync::atomic::AtomicU32,
    pub sdx_off: std::sync::atomic::AtomicBool,
    pub lp_off: std::sync::atomic::AtomicBool,
    /// OOD 守卫判 sdx OFF 时的低 ef 截断上限（0 = 无，= 旧行为全度数）。守卫窗口内同一批流查询上，
    /// 在 SDX 截断段候选 ef_j = ef_max·j/8（j=4..7）测截断 ef_j 与全度数 map(ef_j)（构建期标定认为同召回）的一致度差；
    /// 取差 ≤ ref + τ 的最大 ef_j：ef ≤ 上限仍走截断段（低召回段截断度数在 OOD 流上仍更省），其上全度数（= 旧 OFF）。
    /// 只用计数（top-k 重合），不计时；RAVEN_OOD_CAP=0 关（与旧版逐位相同）。
    pub ood_cap_far: [std::sync::atomic::AtomicU32; 4],
    pub sdx_cap: std::sync::atomic::AtomicUsize,
    /// 守卫判 sdx OFF 时 ef ≤ sdx_cap 截断段的搜索度（0 = 用 PLAN sd，= 旧行为）。构建期在 sd-auto 同一批中点查询上
    /// 按计数代价、低召回目标（RAVEN_SDLO_RECALL，缺省 0.90）在 sd 候选（非 0）里重选；须比 sd 便宜 ≥5%（RAVEN_SDLO_MARGIN）才取。
    /// 只在 sdx_off 且 ef ≤ cap 时生效；非 0 时进 PLAN（sdlo=）。RAVEN_SDLO=0 关（与旧版逐位相同）。
    pub sdlo: usize,
    /// sd-auto 中点查询与真值阈值缓存（nc, k, qv, thr）；同一 Prepared 上各标定逐位同一批，只算一次暴力真值
    pub sdcal: std::sync::OnceLock<(usize, usize, Vec<f32>, Vec<f64>)>,
    /// 自动选择规则 1（LPRR 宽精排级联）：LP 码 ef 网格上逐段的级联档位 (ef, arm)，arm 0 = 关；
    /// 构建期在 H210c/HR 门同一批 LOO 查询（seed 33）上按计数代价标定，档位见 [`crate::graph::vamana::adq::LprrCfg::arm`]。空 = 全关（与旧版逐位相同）。
    pub lprr: Vec<(usize, u8)>,
    /// 规则 2（逐 ef 段 sd）：SDX 高 ef 段的搜索度（0 = 全度数，= 旧行为）
    pub sdx_sd: usize,
    /// 规则 3：多行 LP 码在整码预取下走计数模型 × κ（构建期判定是否适用）
    pub lpx_k3: bool,
    /// 规则 3 确定性：只有当 LPX 判定在 κ∈[1,3] 内会变（κ 敏感）时才跑微基准并在此记下实测 κ（进 PLAN lpxk=）；
    /// κ 不敏感（判定在整个钳位区间相同，迄今所有集）→ 不测、不进 PLAN，PLAN 与机器计时无关、逐进程确定。
    pub lpx_kappa: std::sync::OnceLock<f64>,
    /// κ 微基准实测值缓存（主段/高 ef 段两次 LPX 标定共用一次测量；不进 PLAN）
    /// 缓存 (κ_m = 0.05 网格/钳位/死区后的值, raw = 未钳位中位数)；raw 用于有效性检查（见 calibrate_lpx）
    pub lpx_kappa_meas: std::sync::OnceLock<(f64, f64)>,
    /// LOO 标定查询（seed 33）与其第 k 名阈值的缓存 (k, nc, qids, thr)，HR 门 / H210c / LPRR 共用（同一计算，结果不变）
    pub loo: std::sync::OnceLock<(usize, usize, Vec<usize>, Vec<f32>)>,
    /// DPC（双投影码）：LPCL 档（m=256 缓存行档，LPX 关）选中且 m=128 投影方差占比 ≥ RAVEN_DPC_FRAC（0.75）时另建 LP128 码
    /// （自带投影矩阵，search_sq4 自行投影查询）；构建期计数标定（见 [`calibrate_dpc`]）判负 → None，与旧路径逐位相同。
    pub sq4_lo: Option<SQ4Dataset>,
    /// DPC 计划：截断主段（搜索度 = PLAN sd）ef ≤ ef_max 时改走 LP128 码，ef 按 (主码 ef, LP128 ef) 召回匹配对插值映射。
    pub dpc: Option<DpcPlan>,
    /// LWP（低 ef 宽精排池）：截断主段（sd = PLAN sd，无 DPC、无 LPRR 计划、ADQ 链）ef ≤ ef_max 时，
    /// 以更小的导航 ef 搜索并把精排池加宽到 ef + ceil(f·ef)（多出的“算过码距离但排在 ef 外”的候选直接 f32 精排）。
    /// 构建期计数标定（见 [`calibrate_lwp`]）判负 → None，与旧路径逐位相同。RAVEN_LWP=0 整体关。
    pub lwp: Option<LwpPlan>,
}

/// LWP 计划（见 [`calibrate_lwp`]）
#[derive(Clone, Debug)]
pub struct LwpPlan {
    pub ef_max: usize,
    /// 加宽系数 f（池容量 = ef_b + ceil(f·ef_b)）
    pub f: f32,
    /// (主段 ef, 同召回的加宽导航 ef_b)，按主段 ef 升序
    pub pairs: Vec<(usize, usize)>,
}

impl LwpPlan {
    /// 主段 ef → 加宽导航 ef_b：网格对之间线性插值（向上取整）；首点以下按首点比例缩放。
    /// 下限 = 使加宽后池容量 ≥ k 的最小 ef_b（ceil(k/(1+f))），不再钳到 k（加宽池本身就能给出 k 个候选）。
    pub fn map(&self, ef: usize, k: usize) -> usize {
        let lo = ((k as f64) / (1.0 + self.f as f64)).ceil() as usize;
        let p = &self.pairs;
        let e = if ef <= p[0].0 { (ef as f64 * p[0].1 as f64 / p[0].0 as f64).ceil() as usize } else {
            let mut r = p[p.len() - 1].1;
            for w in p.windows(2) {
                if ef <= w[1].0 { let f = (ef - w[0].0) as f64 / (w[1].0 - w[0].0) as f64; r = (w[0].1 as f64 + f * (w[1].1 as f64 - w[0].1 as f64)).ceil() as usize; break; }
            }
            r
        };
        e.max(lo).max(1)
    }
}

/// DPC 计划（见 [`calibrate_dpc`]）
#[derive(Clone, Debug)]
pub struct DpcPlan {
    pub ef_max: usize,
    /// (主码 ef, 同召回 LP128 码 ef)，按主码 ef 升序
    pub pairs: Vec<(usize, usize)>,
}

impl DpcPlan {
    /// 主码 ef → LP128 码 ef：网格对之间线性插值（向上取整）；首点以下按首点比例缩放
    pub fn map(&self, ef: usize, k: usize) -> usize {
        let p = &self.pairs;
        if ef <= p[0].0 { return ((ef as f64 * p[0].1 as f64 / p[0].0 as f64).ceil() as usize).max(k); }
        for w in p.windows(2) {
            if ef <= w[1].0 { let f = (ef - w[0].0) as f64 / (w[1].0 - w[0].0) as f64; return ((w[0].1 as f64 + f * (w[1].1 as f64 - w[0].1 as f64)).ceil() as usize).max(k); }
        }
        p[p.len() - 1].1.max(k)
    }
}

/// LPCL 选中时的候选 LP128 投影（load_lp_v 写，prepare 取走）
static DPC_PROJ: std::sync::Mutex<Vec<f32>> = std::sync::Mutex::new(Vec::new());
/// LWP 采纳后 DPC 缺省关（判负；所有实测均为 RAVEN_DPC=0）；RAVEN_DPC=1 开。
fn dpc_env_on() -> bool { std::env::var("RAVEN_DPC").map(|v| v != "0" && !v.is_empty()).unwrap_or(false) }

pub const OOD_W: u32 = 64;

/// R42 LPX（原创"双码 ef 计划"）：构建期留一标定 LP 码与全维码各自的 (ef → 召回, 耗时) 曲线；
/// ef ≤ ef_max 走 LP 码（低/中召回段每码字节少），ef > ef_max 时按"LP 在该 ef 的标定召回 → 全维码达到同召回的 ef"映射后走全维码，
/// 使对外 ef 扫描得到两条曲线的下包络，而不是在高召回段被粗码导航拖慢（fashion @0.99 −4%、@0.995 −12% 的修复）。
#[derive(Clone, Debug)]
pub struct LpxPlan {
    pub ef_max: usize,
    /// (ef, 单调化召回) 网格
    pub lp: Vec<(usize, f64)>,
    pub full: Vec<(usize, f64)>,
    /// 全维码 ef / LP ef（切换点召回匹配）
    pub scale: f64,
}

impl LpxPlan {
    fn interp(c: &[(usize, f64)], ef: usize) -> f64 {
        if ef <= c[0].0 { return c[0].1; }
        for w in c.windows(2) { if ef <= w[1].0 { let f = (ef - w[0].0) as f64 / (w[1].0 - w[0].0) as f64; return w[0].1 + f * (w[1].1 - w[0].1); } }
        c[c.len() - 1].1
    }
    /// 全维码 ef：达到 LP@ef 标定召回的最小 ef（网格间按召回线性插值）
    pub fn match_ef(&self, ef: usize, k: usize) -> usize {
        let r = Self::interp(&self.lp, ef);
        if r <= self.full[0].1 { return self.full[0].0.max(k); }
        for w in self.full.windows(2) {
            if r <= w[1].1 {
                let f = if w[1].1 > w[0].1 { (r - w[0].1) / (w[1].1 - w[0].1) } else { 1.0 };
                return ((w[0].0 as f64 + f * (w[1].0 - w[0].0) as f64).ceil() as usize).max(k);
            }
        }
        self.full[self.full.len() - 1].0.max(k)
    }
    /// ef > ef_max 时的全维码 ef = ceil(ef × scale)（scale 在切换点按召回匹配求得；LOO 召回在全维码上易饱和，
    /// 故不逐点匹配，以免高 ef 段映射封顶、对外扫描到不了更高召回）
    /// R49c：切换点之后从匹配 ef 起逐步加（m0 = round(ef_max·scale)，之后每 1/scale 个用户 ef 加 1）。
    /// 旧 ceil(ef·scale) 在 ef_max 刚过时跳过匹配点（fashion ef_max 25、scale 0.44：ef26→12，0.967 的全维 ef11 无用户 ef 可达）。
    pub fn map(&self, ef: usize, k: usize) -> usize {
        if self.ef_max == 0 || self.ef_max == usize::MAX || ef <= self.ef_max { return ((ef as f64 * self.scale).ceil() as usize).max(k); }
        let m0 = (self.ef_max as f64 * self.scale).round() as usize;
        (m0 + ((ef - self.ef_max) as f64 * self.scale).floor() as usize).max(k)
    }
}

impl Prepared {
    /// ef ≥ HR 门槛且已构建 HR 时返回 HR 模式 searcher（图段 ef = E），否则与 [`Self::searcher_plain`] 相同。
    pub fn searcher(&self, ef: usize) -> GraphSearcher<'_> { self.searcher_k(ef, 10) }
    /// R68：按管线构造时定下的导航模式分派（ADC16 → 独立搜索链；否则 = `s.search_auto`，原路径原代码）
    #[inline(always)]
    pub fn run_auto(&self, s: &mut GraphSearcher<'_>, q: &[f32], k: usize) -> Vec<(u32, f32)> { if self.adq { s.search_auto_adq(q, k) } else if self.adc16 { s.search_auto_adc(q, k) } else { s.search_auto(q, k) } }
    /// R68：同 [`Self::run_auto`]，不经 HR（= `s.search_sq4`）
    #[inline(always)]
    pub fn run_sq4(&self, s: &mut GraphSearcher<'_>, q: &[f32], k: usize) -> Vec<(u32, f32)> { if self.adq { s.search_sq4_adq(q, k) } else if self.adc16 { s.search_sq4_adc(q, k) } else { s.search_sq4(q, k) } }

    /// R36-5：k 感知入口（HR 图段 E ≥ k；k ≤ 10 时与 [`Self::searcher`] 完全相同）
    pub fn searcher_k(&self, ef: usize, k: usize) -> GraphSearcher<'_> {
        if let (Some((esw, rr)), Some(_)) = (self.h210, &self.hr) {
            if ef >= esw { let mut s = self.searcher_plain(ef); s.with_rerank_factor(rr); return s; }
        }
        if let Some(cc) = &self.hr {
            if let Some((e, pc)) = cc.plan_k(ef, k) {
                // R99-11 H217b：SDX 计划现在在 HR 开启时也标定（供门槛以下档位用）；HR 档位仍走截断度数原路径，与 H217（630f1166）HR 档逐位相同。
                let mut s = if self.h217b { self.searcher_plain_sd(e) } else { self.searcher_plain(e) };
                s.with_cell_confirm(cc, pc);
                return s;
            }
        }
        self.searcher_plain(ef)
    }

    /// 查询期模式 "o"（LPRR 关）的编码（远离 2+sd 的 "s<sd>" 编码区间）
    pub const QM_LPRR_OFF: u32 = 1 << 30;

    /// 查询期段覆盖（VIBE 查询网格的 "<ef>f" / "<ef>s<sd>" 条目，与数据无关的同一网格；不改 PLAN、不改构建）。
    /// mode 0 = [`Self::searcher_k`]（逐位同旧路径）；1 = 高 ef 段（SDX 全度数段，度数 sdx_sd、段自身 LPX 计划）
    /// 直接在内部 ef = max(ef, k) 搜索——填补“截断段最后一点 → 全度数段首点”之间的前沿缝（yahoo ef150 0.9395 → ef160 0.9818）；
    /// 无 SDX 计划或 OOD 守卫已关截断段时等同 mode 0；2 + sd = 原路径强制搜索度 sd（不经 SDX 切换与 HR，LPX/LPRR 计划照常）。
    pub fn searcher_mode(&self, ef: usize, k: usize, mode: u32) -> GraphSearcher<'_> {
        match mode {
            0 => self.searcher_k(ef, k),
            1 => match &self.sdx {
                Some(_) if !self.sdx_off.load(std::sync::atomic::Ordering::Relaxed) =>
                    // 不再钳到 max(ef, k)——ef<k 时全度数段与截断段一样按 ef 搜索（池/精排仍返回 k 个），给前沿缝更低的全度数点
                    // （例如 landmark 上 100f 召回已高于 0.99 目标）；ef ≥ k 的条目与钳位版本逐位相同。
                    self.plain_with(ef, self.sdx_sd, self.lpx_sdx.as_ref().or(self.lpx.as_ref())),
                // 守卫关截断段但保留低 ef 截断上限时，"f" 仍给全度数点（= 旧 OFF 下的 searcher_plain），不随上限变截断
                Some(_) if self.sdx_cap.load(std::sync::atomic::Ordering::Relaxed) > 0 =>
                    self.plain_with(ef, 0, self.lpx_sdx.as_ref().or(self.lpx.as_ref())),
                _ => self.searcher_k(ef, k),
            },
            // mode QM_LPRR_OFF = 原路径（同 mode 0）但卸下 LPRR 级联（"off" 档）。LPRR 档位按构建期 LOO 标定选定，
            // 而测试流可能比 LOO 容易得多（celeba：ef200 off LOO 0.966 / 测试流 0.997），z 档的召回封顶在测试流上成为前沿缝
            // （celeba z1 段 0.977 平台 → ef200 off 0.997）。与数据无关的网格点，不改 PLAN/构建；无 LPRR 计划时与 mode 0 同。
            Self::QM_LPRR_OFF => { let mut s = self.searcher_k(ef, k); s.without_lprr(); s }
            m => {
                let sd = (m - 2) as usize;
                if self.sdx_off.load(std::sync::atomic::Ordering::Relaxed) { return self.plain_with(ef, sd, self.lpx_sdx.as_ref().or(self.lpx.as_ref())); }
                self.seg_main(ef, sd)
            }
        }
    }

    /// R106 H257：OOD 守卫状态（0 关，1 观测中，2 判 ID，3 判 OOD）
    #[inline(always)]
    pub fn ood_pending(&self) -> bool { self.ood_state.load(std::sync::atomic::Ordering::Relaxed) == 1 }
    /// 观测一个查询的结果；返回 true 表示刚判定为 OOD（调用方须丢弃缓存的 searcher）。
    #[cold] #[inline(never)]
    pub fn ood_observe(&self, q: &[f32], _res: &[(u32, f32)]) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        if self.ood_state.load(Relaxed) != 1 { return false; }
        let (ht, hf, _) = sdx_agree(self, q);
        let (lt, lf, _) = lpx_agree(self, q);
        let far = self.ood_far.fetch_add((hf + 4096 - ht) as u32, Relaxed) + (hf + 4096 - ht) as u32;
        let farl = self.ood_far_lp.fetch_add((lf + 4096 - lt) as u32, Relaxed) + (lf + 4096 - lt) as u32;
        let capc = ood_cap_cands(self);
        for (j, &e) in capc.iter().enumerate() {
            if e == 0 { continue; }
            let (ct, cf, _) = sdx_agree_at(self, q, e);
            self.ood_cap_far[j].fetch_add((cf + 4096 - ct) as u32, Relaxed);
        }
        let seen = self.ood_seen.fetch_add(1, Relaxed) + 1;
        if seen < OOD_W { return false; }
        let den = (seen as usize * self.lpx_k.max(1)) as f32;
        let obs = (far as f32 - 4096.0 * seen as f32) / den;
        let obl = (farl as f32 - 4096.0 * seen as f32) / den;
        let so = self.sdx.is_some() && obs > self.ood_ref + ood_tau();
        let lo = lpx_probe_ef(self).is_some() && std::env::var("RAVEN_OOD_LP").map(|v| v != "0").unwrap_or(true) && obl > self.ood_ref_lp + ood_tau();
        if self.ood_state.compare_exchange(1, 2, Relaxed, Relaxed).is_ok() {
            let mut cap = 0usize; let mut cs = String::new();
            if so {
                for (j, &e) in capc.iter().enumerate() {
                    if e == 0 { continue; }
                    let g = (self.ood_cap_far[j].load(Relaxed) as f32 - 4096.0 * seen as f32) / den;
                    cs.push_str(&format!(" ef{e}:{g:.4}"));
                    if g <= self.ood_ref + ood_tau() { cap = cap.max(e); }
                }
            }
            self.sdx_cap.store(cap, Relaxed);
            self.sdx_off.store(so, Relaxed); self.lp_off.store(lo, Relaxed);
            if so && !capc.iter().all(|&e| e == 0) { eprintln!("auto OOD cap: trunc-vs-full gap at low-ef candidates{cs} (limit {:.4}) -> trunc segment kept for ef <= {cap}", self.ood_ref + ood_tau()); }
            eprintln!("R106 OOD guard: stream full-trunc gap {obs:.4} vs ref {:.4}; LP gap {obl:.4} vs ref {:.4} (delta {:.3}) over {seen} q -> sdx {} lp {}", self.ood_ref, self.ood_ref_lp, ood_tau(), if so { "OFF (OOD)" } else { "kept" }, if lo { "OFF (OOD, full codes)" } else { "kept" });
            return so || lo;
        }
        false
    }

    /// 原路径 searcher（不挂 HR）
    pub fn searcher_plain(&self, ef: usize) -> GraphSearcher<'_> {
        if self.sdx_off.load(std::sync::atomic::Ordering::Relaxed) {
            if ef <= self.sdx_cap.load(std::sync::atomic::Ordering::Relaxed) { return self.seg_main(ef, if self.sdlo != 0 { self.sdlo } else { self.sd }); }
            return self.plain_with(ef, 0, self.lpx_sdx.as_ref().or(self.lpx.as_ref()));
        }
        if let Some(x) = &self.sdx {
            if ef > x.ef_max { return self.plain_with(x.map(ef, self.lpx_k), self.sdx_sd, self.lpx_sdx.as_ref().or(self.lpx.as_ref())); }
        }
        self.seg_main(ef, self.sd)
    }

    /// 截断主段 searcher（DPC 计划在 ef ≤ ef_max 且 sd = PLAN sd 时走 LP128 码；否则 = plain_with(ef, sd, lpx)，逐位同旧路径）
    #[inline]
    pub fn seg_main(&self, ef: usize, sd: usize) -> GraphSearcher<'_> {
        if let (Some(d), Some(_)) = (&self.dpc, &self.sq4_lo) {
            if ef <= d.ef_max && sd == self.sd { return self.searcher_lo(d.map(ef, self.lpx_k), sd); }
        }
        if let Some(w) = &self.lwp {
            if ef <= w.ef_max && sd == self.sd { let mut s = self.plain_with(w.map(ef, self.lpx_k), sd, self.lpx.as_ref()); s.with_pool_widen(w.f); return s; }
        }
        self.plain_with(ef, sd, self.lpx.as_ref())
    }
    /// LP128 码 searcher（码自带投影；无 LPRR；rerank 下限与 LP 路径相同）。无 LP128 码时 = searcher_lp。
    pub fn searcher_lo(&self, ef: usize, sd: usize) -> GraphSearcher<'_> {
        let Some(l) = &self.sq4_lo else { let mut s = self.searcher_lp(ef); s.with_search_degree(sd); return s; };
        let mut s = GraphSearcher::new(&self.vectors, &self.graph, ef);
        s.with_prefetch_offset(self.po);
        let rr = self.rerank.max(std::env::var("RAVEN_LP_RR").ok().and_then(|x| x.parse().ok()).unwrap_or(5));
        s.with_rerank_factor(rr);
        s.with_sq4(l);
        s.with_nav_opts(self.nav_opts);
        s.with_l0_opts(self.l0);
        s.with_search_degree(sd);
        if let Some(v) = &self.vec_u8 { s.with_vec_u8(v); }
        s
    }

    /// 原路径 searcher，度数 = self.sd（不经 SDX 计划）
    pub fn searcher_plain_sd(&self, ef: usize) -> GraphSearcher<'_> { self.plain_with(ef, self.sd, self.lpx.as_ref()) }

    /// R54：指定度数与 LPX 计划的原路径 searcher（sd = self.sd、lpx = self.lpx 时与 R42–R53 searcher_plain 逐位相同）
    pub fn plain_with(&self, ef: usize, sd: usize, lpx: Option<&LpxPlan>) -> GraphSearcher<'_> {
        if self.sq4_full.is_some() && self.lp_off.load(std::sync::atomic::Ordering::Relaxed) { let mut s = self.searcher_full(ef); s.with_search_degree(sd); return s; }
        let mut s = match (&self.sq4_full, lpx) {
            (Some(_), Some(pl)) if ef > pl.ef_max => self.searcher_full(pl.map(ef, self.lpx_k)),
            _ => self.searcher_lp(ef),
        };
        s.with_search_degree(sd);
        s
    }

    /// R42 LPX：全维码 searcher（LP 开启且保留全维码时；否则等同 searcher_lp）
    pub fn searcher_full(&self, ef: usize) -> GraphSearcher<'_> {
        let Some(f) = &self.sq4_full else { return self.searcher_lp(ef) };
        let mut s = GraphSearcher::new(&self.vectors, &self.graph, ef);
        s.with_prefetch_offset(self.po);
        s.with_rerank_factor(self.rerank);
        s.with_sq4(f);
        s.with_nav_opts(self.nav_opts);
        s.with_l0_opts(self.l0);
        s.with_search_degree(self.sd);
        if !self.perm_full.is_empty() { s.with_sq4_perm(&self.perm_full); }
        if let Some(v) = &self.vec_u8 { s.with_vec_u8(v); }
        s
    }

    /// 原路径（LP 码若开启）searcher，不经 LPX 计划
    pub fn searcher_lp(&self, ef: usize) -> GraphSearcher<'_> {
        let mut s = GraphSearcher::new(&self.vectors, &self.graph, ef);
        s.with_prefetch_offset(self.po);
        // R37 LP：投影空间码排序更粗，rerank 宽度下限 RAVEN_LP_RR（R99 缺省 20→5：mnist Intel @0.99 +12–30%、ccnews @0.95 +4–12% @0.99 +3–8%，maxrec 不变）
        let rr = if self.proj_m > 0 { self.rerank.max(std::env::var("RAVEN_LP_RR").ok().and_then(|x| x.parse().ok()).unwrap_or(5)) } else { self.rerank };
        s.with_rerank_factor(rr);
        s.with_sq4(&self.sq4);
        s.with_nav_opts(self.nav_opts);
        s.with_l0_opts(self.l0);
        s.with_search_degree(self.sd);
        if self.proj_m > 0 {
            // R42c：投影矩阵已挂在 self.sq4.params.proj 上（search_sq4 自行投影）
            // R95 LPRR-C：LP 导航 + 全维码中间级精排（RAVEN_LPRR_C=1；需 LPX 全维码，缺省关）
            if let Some(f) = &self.sq4_full { if self.adq {
                // 规则 1：构建期标定的逐 ef 段级联档位优先；未标定（空计划）时 env 路径与旧行为相同
                if let Some(c) = self.lprr_at(ef) { s.with_lprr(f, &self.perm_full, c); }
                else if crate::graph::vamana::adq::lprr_c_cfg().0 { s.with_rr_full(f, &self.perm_full); }
            } }
        } else if !self.perm.is_empty() {
            s.with_sq4_perm(&self.perm);
        }
        if let Some(v) = &self.vec_u8 { s.with_vec_u8(v); }
        s
    }
    /// 规则 1：ef 处的级联参数（不大于 ef 的最大网格点的档位；ef 低于网格时取首点）
    #[inline]
    pub fn lprr_at(&self, ef: usize) -> Option<crate::graph::vamana::adq::LprrCfg> {
        if self.lprr.is_empty() { return None; }
        let i = self.lprr.partition_point(|x| x.0 <= ef);
        let arm = self.lprr[i.saturating_sub(1)].1;
        crate::graph::vamana::adq::LprrCfg::arm(arm)
    }
    #[inline]
    pub fn orig_id(&self, id: u32) -> u32 {
        match &self.new_to_old { Some(m) => m[id as usize], None => id }
    }
}

/// Dimension order by descending SQ4 code energy over graph-neighbour pairs (H07 "near").
#[cold] #[inline(never)] // R102 coldcal: prepare-time only, keep out of hot .text
pub fn near_perm(graph: &VamanaGraph, codes: &[u8], cb: usize, n: usize, dim: usize) -> Vec<usize> {
    let nib = |c: &[u8], d: usize| -> i32 { ((c[d / 2] >> ((d % 2) * 4)) & 0x0F) as i32 };
    let mut e = vec![0f64; dim];
    let step = (n / 20000).max(1);
    let st = graph.storage();
    for i in (0..n).step_by(step) {
        let ci = &codes[i * cb..(i + 1) * cb];
        for &j in st.neighbors(i as u32) {
            let cj = &codes[j as usize * cb..(j as usize + 1) * cb];
            for d in 0..dim {
                let t = nib(ci, d) - nib(cj, d);
                e[d] += (t * t) as f64;
            }
        }
    }
    let mut perm: Vec<usize> = (0..dim).collect();
    perm.sort_by(|&a, &b| e[b].total_cmp(&e[a]).then(a.cmp(&b)));
    perm
}

fn l2(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(x, y)| { let d = (*x - *y) as f64; d * d }).sum()
}

/// Build the accepted stack on top of a built graph. Vectors must already be in the metric's
/// L2 form (angular: L2-normalised).
pub fn prepare(graph: VamanaGraph, vectors: Vec<f32>, dim: usize, o: &PipelineOpts) -> Prepared {
    prepare_cow(graph, Cow::Owned(vectors), dim, o)
}

/// 低内存：同 [`prepare`]，向量可借用（Python 端 C 连续 numpy 零拷贝）或拥有。
/// 只改内存时序：重排为消费式（建新即释放旧图/旧 SQ4/旧向量），f32 直接写入 64B 对齐缓冲；
/// LP 码不物化 n×m 投影（见 [`lp_codes_lowmem`]）。PLAN、码、图、搜索结果与旧实现逐位相同。
pub fn prepare_cow(mut graph: VamanaGraph, vectors: Cow<'_, [f32]>, dim: usize, o: &PipelineOpts) -> Prepared {
    let n = graph.len();
    // H49 visited 位图：默认开（第 8 轮合入：SIFT1M +9.5% 9/9、GloVe +15.7% 9/9）；RAVEN_VBITS=0 关闭
    if std::env::var("RAVEN_VBITS").map(|v| v != "0").unwrap_or(true) {
        crate::memory::visited::VIS_BITS.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    // H135（第 12 轮）：visited 走 L1 常驻哈希集合（RAVEN_VHASH=1；默认关，待 A/B）
    if std::env::var("RAVEN_VHASH").map(|v| v == "1").unwrap_or(false) {
        crate::memory::visited::VIS_HASH.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    if std::env::var("RAVEN_VTHP").map(|v| v == "1").unwrap_or(false) {
        crate::memory::visited::VIS_HUGE.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    let mut o = o.clone();
    if let Some(v) = std::env::var("RAVEN_NAV_M").ok().and_then(|v| v.parse().ok()) { o.nav_rebuild_m = v; }
    if let Some(v) = std::env::var("RAVEN_NAV_K").ok().and_then(|v| v.parse().ok()) { o.nav_rebuild_k = v; }
    let o = &o;
    // R98 H184：建图期可能未建导航层 → nav_rebuild_m=0 时也补建（m=32,k=16）
    if o.nav_rebuild_m > 0 || graph.layered_nav().is_none() {
        let (m, k) = if o.nav_rebuild_m > 0 { (o.nav_rebuild_m, o.nav_rebuild_k) } else { (32, 16) };
        let t = std::time::Instant::now();
        let nav = LayeredNavigation::build(&vectors, dim, graph.storage(), graph.entry_point(), m, k);
        eprintln!("[prepare] nav m={m} k={k} {:.2}s", t.elapsed().as_secs_f64());
        graph.set_layered_nav(nav);
    }
    if false {
        let nav = LayeredNavigation::build(&vectors, dim, graph.storage(), graph.entry_point(), o.nav_rebuild_m, o.nav_rebuild_k);
        graph.set_layered_nav(nav);
    }
    // R37 LP：RAVEN_LP_FILE=<m×dim f32 行主序投影矩阵>，RAVEN_LP_M=m → SQ4 建在投影空间
    let (proj, proj_m) = load_lp_v(dim, &vectors, o.sq4_clip, o.k);
    let (perm, sq4, lo_pre): (Vec<usize>, SQ4Dataset, Option<SQ4Dataset>) = if proj_m > 0 {
        let rank: usize = std::env::var("RAVEN_LP_RANK").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        // R84 H85b：ADQ 的距离按逐维步长加权在查询侧完成 → LP 码不必共用步长（均匀步长让低方差主成分只剩几级），改逐维拟合。
        // R98 H188：未显式设置 RAVEN_SQ4_ADQ 时，单位范数数据缺省开 ADQ（与下方 adq 判定同一抽样口径）。
        let adq_pre = std::env::var("RAVEN_SQ4_ADQ").map(|v| v != "0").unwrap_or_else(|_| unit_norm_sample(&vectors, dim)) && std::env::var("RAVEN_ADQ_LPU").map(|v| v != "1").unwrap_or(true);
        // 低内存：分块投影编码（逐位同旧路径）；clip==0 / 关闭 / 抽样口径不符 → 旧路径（整份 n×m 投影）
        let mut q = match lp_codes_lowmem(&vectors, dim, &proj, proj_m, o.sq4_clip, adq_pre, rank) {
            Some(q) => q,
            None => {
                let pb = project_all(&vectors, dim, &proj, proj_m);
                if adq_pre { SQ4Dataset::build_clipped(&pb, proj_m, o.sq4_clip) } else { SQ4Dataset::build_uniform_clipped(&pb, proj_m, o.sq4_clip, rank) }
            }
        };
        if adq_pre { eprintln!("R84 ADQ: LP codes per-dim step (RAVEN_ADQ_LPU=1 restores uniform)"); }
        q.params.proj = proj.clone();
        // 候选 LP128 码（与主 LP 码同一编码口径：同 clip、同 ADQ 逐维步长/均匀步长）。PNR/ANL（实验开关）开时不建。
        let pl = std::mem::take(&mut *DPC_PROJ.lock().unwrap());
        let excl = std::env::var("RAVEN_ADQ_PNR").is_ok() || std::env::var("RAVEN_ADQ_L2").map(|v| v == "1").unwrap_or(false);
        let lo = if !pl.is_empty() && !excl {
            let lm = pl.len() / dim;
            let mut c = match lp_codes_lowmem(&vectors, dim, &pl, lm, o.sq4_clip, adq_pre, rank) {
                Some(c) => c,
                None => { let pb = project_all(&vectors, dim, &pl, lm); if adq_pre { SQ4Dataset::build_clipped(&pb, lm, o.sq4_clip) } else { SQ4Dataset::build_uniform_clipped(&pb, lm, o.sq4_clip, rank) } }
            };
            c.params.proj = pl;
            Some(c)
        } else { None };
        (Vec::new(), q, lo)
    } else {
    let plain = SQ4Dataset::build_clipped(&vectors, dim, o.sq4_clip);
    let perm: Vec<usize> = if o.perm_near { near_perm(&graph, &plain.codes, plain.code_bytes, n, dim) } else { Vec::new() };
    let sq4 = if o.perm_near { drop(plain); SQ4Dataset::build_permuted_clipped(&vectors, dim, &perm, o.sq4_clip) } else { plain };
    (perm, sq4, None) };
    // R42 LPX：LP 开启时另建全维码（与非 LP 路径相同的 near 维序 + 截断），供高召回段切换（RAVEN_LPX=0 关）
    let lpx_on = proj_m > 0 && !H178_NOLPX.load(std::sync::atomic::Ordering::Relaxed) && std::env::var("RAVEN_LPX").map(|v| v != "0").unwrap_or(true);
    let full_pre: Option<(Vec<usize>, SQ4Dataset)> = if lpx_on {
        let plain = SQ4Dataset::build_clipped(&vectors, dim, o.sq4_clip);
        if o.perm_near {
            let perm = near_perm(&graph, &plain.codes, plain.code_bytes, n, dim); drop(plain);
            let f = SQ4Dataset::build_permuted_clipped(&vectors, dim, &perm, o.sq4_clip); Some((perm, f))
        } else { Some((Vec::new(), plain)) }
    } else { None };
    let mut l0 = L0Opts::default();
    // H111：RAVEN_L0EA=0 关闭 L0 精确分段提前放弃（结果逐位一致）
    // H111b（第 11 轮，口径修订后）：aarch64 默认关闭（SIFT +9.6–12.5%、GloVe +9.6–13.0%，12/12 点，正反序 3 轮，召回/hops 逐位一致）；
    // R28（x86 s1l：l0ea=0 + novis=2 对 x86 旧默认 3 轮 SIFT +8.1…+12.2%、GloVe +11.6…+16.4%，12/12，召回逐位一致）→ x86 也默认关闭。RAVEN_L0EA=1/0 可覆盖
    let l0ea = o.early_abandon && std::env::var("RAVEN_L0EA").map(|v| v != "0").unwrap_or(false);
    if l0ea && o.perm_near {
        let nchk = dim / 32;
        let seg_mask: u32 = if nchk >= 2 { ((1u64 << (nchk - 1).min(32)) - 1) as u32 } else { 0 };
        l0.early_abandon = true;
        l0.check_mask = seg_mask & 0xFF;
        l0.gran16 = false;
    }
    // H46 距离比终止（实验开关，默认关闭）：RAVEN_STOP_GAMMA / RAVEN_STOP_K / RAVEN_STOP_MIN
    if let Some(g) = std::env::var("RAVEN_STOP_GAMMA").ok().and_then(|v| v.parse::<f32>().ok()) {
        l0.stop_gamma = g;
        l0.stop_k = std::env::var("RAVEN_STOP_K").ok().and_then(|v| v.parse().ok()).unwrap_or(10);
        l0.stop_min = std::env::var("RAVEN_STOP_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    }
    let envu = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let nav_opts = NavOpts { dedup: true, sq4: true, carry: envu("RAVEN_NAV_CARRY", 100000), stop_level: envu("RAVEN_NAV_STOP", 1) as _ };
    // 低内存：旧实现借用重排，元组遮蔽使旧图/旧 SQ4/原始向量一直存活到函数末尾（imagenet-512 多 2.6 GB+）；
    // 改为消费式重排（结果逐位相同），不重排时也在此一次性转成对齐缓冲并释放源（替代原先末尾的 `into()` 拷贝）。
    let (graph, vectors, sq4, new_to_old, full_pre, mut sq4_lo): (VamanaGraph, crate::memory::aligned::AlignedBuf<f32>, SQ4Dataset, Option<Vec<u32>>, Option<(Vec<usize>, SQ4Dataset)>, Option<SQ4Dataset>) = if o.reorder {
        let o2n = bfs_order_pub(&graph);
        let (g, s4, v, n2o) = reorder_consume(graph, sq4, vectors, dim, &o2n);
        let fp = full_pre.map(|(pm, f)| { let r = remap_sq4(&f, &o2n); drop(f); (pm, r) });
        let lr = lo_pre.map(|f| { let r = remap_sq4(&f, &o2n); drop(f); r });
        (g, v, s4, Some(n2o), fp, lr)
    } else {
        let v = crate::memory::aligned::AlignedBuf::<f32>::from_slice(&vectors[..]);
        drop(vectors);
        (graph, v, sq4, None, full_pre, lo_pre)
    };
    let (perm_full, mut sq4_full) = match full_pre { Some((pm, f)) => (pm, Some(f)), None => (Vec::new(), None) };
    // R65：RAVEN_SQ4_PAD 显式给出时全局生效（旧行为）；否则缺省 32，另有门控 RAVEN_SQ4_PAD_SMALL=N（缺省 0=关）：
    // 原码长 <=N 字节时补到 N（glove-25 13B→16B，R64p5 测试机 召回逐位一致、每查询 −8…−14%，待安静机 A/A 标定后的同轮复核）。
    // 只影响码长 <=N 的低维集；gist/glove-100/sift/fashion 等码长 >16B 不受影响。
    // R66：缺省改为 16（只作用于原码长 <=16B 的集，即 dim<=32；ann-b 中只有 glove-25）。依据 R66 进程内 A/B（测试机 单核，40 reps × 20 块）：
    //   glove-25 召回逐位一致，逐 ef 中位 Δt/q −5.0…−7.0%（95% CI 全 <0），同法 A/A CI 在 ±0.9% 内；sift1m（64B 码）门控不生效，|Δ| ≤1.1%。
    //   RAVEN_SQ4_PAD_SMALL=0 复原旧行为（pad32）。
    let pad_small = o.sq4_pad_small.unwrap_or_else(|| envu("RAVEN_SQ4_PAD_SMALL", 16));
    let pad_for = |cb: usize| -> usize {
        match std::env::var("RAVEN_SQ4_PAD").ok().and_then(|v| v.parse::<usize>().ok()) {
            Some(v) => v,
            None => crate::quant::sq4::SQ4Dataset::pad_mult_for(cb, 32, pad_small),
        }
    };
    if let Some(f) = sq4_full.as_mut() { let m = pad_for(f.code_bytes); f.pad_codes(m); }
    if let Some(f) = sq4_lo.as_mut() { let m = pad_for(f.code_bytes); f.pad_codes(m); }
    let mut sq4 = sq4;
    // H87/H89 接受：码长补零到 32B 倍数（GloVe 50B→64B，每码 1 行）。x86 +31–41%（6/6），
    // ARM（本沙箱 aarch64）独立复核 +10–13%（6/6）；两平台分别验证，非移植。RAVEN_SQ4_PAD=0 关闭
    { let m = pad_for(sq4.code_bytes); sq4.pad_codes(m); }
    // R67b/R68 ADC16（见 PipelineOpts::sq4_adc）：只在 16 B 码、无 LP 投影、L0 无提前放弃时生效。
    // R68 合入：x86_64 缺省开（R67b/R68 预登记门控：glove-25 等召回 QPS +25…+35%，CI 下界 >0；sift/fashion 码长 >16 B 不生效，
    // 缺省搜索函数不变）。aarch64 未测，缺省关。RAVEN_SQ4_ADC=0/1 覆盖。
    let adc16 = {
        let want = o.sq4_adc.unwrap_or_else(|| envu("RAVEN_SQ4_ADC", if cfg!(target_arch = "x86_64") { 1 } else { 0 }) != 0);
        let on = want && sq4.code_bytes == 16 && sq4.params.dim <= 32 && sq4.params.proj.is_empty() && !l0.is_active();
        if want && (on || std::env::var("RAVEN_SQ4_ADC").is_ok() || o.sq4_adc.is_some()) { eprintln!("R68 ADC16 requested: active={} (code_bytes={} dim={} proj={} l0_active={})", on, sq4.code_bytes, sq4.params.dim, !sq4.params.proj.is_empty(), l0.is_active()); }
        on
    };
    // R84 H85 ADQ：单位范数数据（抽样 2000 个范数都在 1±1e-3）+ 无 L0 提前放弃 + 未启用 ADC16 时可开。缺省关（RAVEN_SQ4_ADQ=1 开）。
    let adq = {
        // R98 H188：缺省由「关」改为「单位范数数据自动开」（R98 ny98/ny98c 测试机 nytimes：无 ADQ @0.95 6071/6227 vs ADQ 6920–7524，+12…+21%；
        // 所有 VIBE lane 早已显式 RAVEN_SQ4_ADQ=1）。RAVEN_SQ4_ADQ=0 关，=1 强制请求。
        let unit = unit_norm_sample(&vectors, dim);
        let want = std::env::var("RAVEN_SQ4_ADQ").ok().and_then(|v| v.parse::<usize>().ok()).map(|v| v != 0).unwrap_or(unit);
        let on = want && unit && !adc16 && !l0.is_active();
        if want { eprintln!("R84 ADQ requested: active={} (unit_norm={} adc16={} l0_active={} code_bytes={} proj={})", on, unit, adc16, l0.is_active(), sq4.code_bytes, !sq4.params.proj.is_empty()); }
        on
    };
    let integral = vectors.iter().all(|&x| x >= 0.0 && x <= 255.0 && x.fract() == 0.0);
    let vec_u8 = if integral {
        let b: Vec<u8> = vectors.iter().map(|&x| x as u8).collect();
        Some(crate::memory::aligned::AlignedBuf::from_slice(&b))
    } else { None };
    if let Some(l) = std::env::var("RAVEN_PFL").ok().and_then(|v| v.parse::<usize>().ok()) {
        crate::graph::vamana::PF_LINES.store(l, std::sync::atomic::Ordering::Relaxed);
    } else if cfg!(target_arch = "x86_64") {
        // H73'（R74）：x86_64 上 2 行码（65–128 B，如 nytimes-256 / glove-200）预取整码（R73 测试机 跨进程 nytimes ef160 −6.4%，进程内 −10%）。
        // 在准备阶段一次性决定，热搜索函数（vamana.rs 的 pfl 计算）不改 → 与 主线 逐字节相同（H73 在热函数里加判断 → sift 布局回退 +5…+11%）。
        // 写入 PF_ALL（= usize::MAX − 1，走热函数 `l => l.min(cl).max(1)` 分支 = 整码）：1 行码仍 1 行，≥4 行码仍整码（与 auto 相同），
        // 只有 3 行码（193–256 B）会变成整码 → 本索引含 3 行码时改回 auto（usize::MAX）。
        // ⚠ PF_LINES 是进程全局：同进程先后准备多个索引时以最后一次为准；后准备的 3 行码索引会把先前 2 行码索引退回 main 行为（只影响速度，不影响结果）。
        // aarch64 不变（ARM nytimes ef40 整码预取回退 3.9%）。RAVEN_PFL=1 恢复旧行为。
        const PF_ALL: usize = usize::MAX - 1;
        let cls = [Some(sq4.code_bytes), sq4_full.as_ref().map(|f| f.code_bytes)];
        let has = |n: usize| cls.iter().flatten().any(|&b| b.div_ceil(64) == n);
        if has(3) { crate::graph::vamana::PF_LINES.store(usize::MAX, std::sync::atomic::Ordering::Relaxed); }
        else if has(2) { crate::graph::vamana::PF_LINES.store(PF_ALL, std::sync::atomic::Ordering::Relaxed); }
    }
    if std::env::var("RAVEN_U8RR").map(|v| v == "1").unwrap_or(false) {
        crate::graph::refiner::U8_RR.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    // （vectors 已在重排处转成 AlignedBuf，原 `vectors.into()` 整份拷贝移除）
    // R84 H85c：ADQ + RAVEN_ADQ_NU=1 → 主码（非 LP）用共享非均匀 16 级重编码（GINGER/TurboQuant 式 Lloyd–Max 级，但不旋转：R84 oracle 旋转无益）。
    let mut sq4 = sq4;
    if adq && sq4.params.proj.is_empty() && nu_wanted(&vectors, dim) {
        let v: &[f32] = &vectors; let pm = &perm;
        sq4.nu_reencode(&|i: usize| { let r = &v[i * dim..(i + 1) * dim]; if pm.is_empty() { r.to_vec() } else { pm.iter().map(|&d| r[d]).collect() } });
    }
    // R84 H86 PNR：ADQ + RAVEN_ADQ_PNR=z（>0）→ 8 bit 码拆高/低 nibble，导航对池门槛附近的候选才读低 nibble。
    // R84 H86c：LP（投影码）也可 PNR：码维序向量 = 投影 proj·v（RAVEN_ADQ_PNR_LP=0 关）。
    let pnr_lp_ok = sq4.params.proj.is_empty() || std::env::var("RAVEN_ADQ_PNR_LP").map(|v| v != "0").unwrap_or(true);
    if adq && pnr_lp_ok && crate::quant::sq4::NU_TABLE.get().is_none() {
        if let Some(z) = std::env::var("RAVEN_ADQ_PNR").ok().and_then(|v| v.parse::<f32>().ok()).filter(|&z| z > 0.0) {
            let v: &[f32] = &vectors; let pm = &perm; let pj: Vec<f32> = sq4.params.proj.clone(); let pmm = if pj.is_empty() { 0 } else { pj.len() / dim };
            let lo = sq4.pnr_reencode(&|i: usize| { let r = &v[i * dim..(i + 1) * dim];
                if pmm > 0 { (0..pmm).map(|j| crate::pipeline::dot_f32(&pj[j * dim..(j + 1) * dim], r)).collect() }
                else if pm.is_empty() { r.to_vec() } else { pm.iter().map(|&d| r[d]).collect() } }, o.sq4_clip);
            let lo: &'static crate::memory::aligned::AlignedBuf<u8> = Box::leak(Box::new(crate::memory::aligned::AlignedBuf::<u8>::from_slice(&lo)));
            let _ = crate::quant::sq4::PNR.set(crate::quant::sq4::PnrState { hi_base: sq4.codes.as_ptr() as usize, lo_base: lo.as_ptr() as usize, z, dim: sq4.params.dim, proj_len: sq4.params.proj.len() });
            eprintln!("R84 PNR active: z={} code_bytes={}", z, sq4.code_bytes);
        }
    }
    // R85 H102 NER：RAVEN_NER=1（缺省关，待门控）→ ADQ 码做范数均衡取整（主码；LPX 全维码同样处理）。在 PNR/ANL 之前不适用 NU。
    if adq && crate::quant::sq4::NU_TABLE.get().is_none() && crate::quant::sq4::PNR.get().is_none() && ner_enabled(dim) {
        let t = std::time::Instant::now();
        let v: &[f32] = &vectors; let pm = &perm; let pj: Vec<f32> = sq4.params.proj.clone(); let pmm = if pj.is_empty() { 0 } else { pj.len() / dim };
        let a = sq4.ner_reencode(&|i: usize| { let r = &v[i * dim..(i + 1) * dim];
            if pmm > 0 { (0..pmm).map(|j| crate::pipeline::dot_f32(&pj[j * dim..(j + 1) * dim], r)).collect() }
            else if pm.is_empty() { r.to_vec() } else { pm.iter().map(|&d| r[d]).collect() } });
        let pf = &perm_full;
        let b = sq4_full.as_mut().map(|f| f.ner_reencode(&|i: usize| { let r = &v[i * dim..(i + 1) * dim]; if pf.is_empty() { r.to_vec() } else { pf.iter().map(|&d| r[d]).collect() } }));
        // LP128 码同样做 NER（码维序向量 = 自身投影）
        if let Some(l) = sq4_lo.as_mut() { let lj: Vec<f32> = l.params.proj.clone(); let lm = lj.len() / dim;
            let c = l.ner_reencode(&|i: usize| { let r = &v[i * dim..(i + 1) * dim]; (0..lm).map(|j| crate::pipeline::dot_f32(&lj[j * dim..(j + 1) * dim], r)).collect() });
            eprintln!("auto DPC NER lo={:?}", c); }
        eprintln!("R85 NER (target, flips/pt, |N-T| before, after): main={:?} full={:?} ({:.1}s)", a, b, t.elapsed().as_secs_f64());
    }
    // R85 H101 ANL：ADQ 距离补上 ‖x̂‖² 项（码空间真非对称 L2），RAVEN_ADQ_L2=1 开（缺省关，待门控）。主码与 LPX 全维码各登记一份。
    if adq && crate::quant::sq4::NU_TABLE.get().is_none() && std::env::var("RAVEN_ADQ_L2").map(|v| v == "1").unwrap_or(false) {
        let t = std::time::Instant::now();
        let lo: Option<&[u8]> = crate::quant::sq4::PNR.get().filter(|p| p.hi_base == sq4.codes.as_ptr() as usize)
            .map(|p| unsafe { std::slice::from_raw_parts(p.lo_base as *const u8, sq4.n * sq4.code_bytes) });
        let a = sq4.anl_register(lo);
        let b = sq4_full.as_ref().map(|f| f.anl_register(None));
        eprintln!("R85 ANL active: main={} full={:?} pnr_lo={} ({:.1}s)", a, b, lo.is_some(), t.elapsed().as_secs_f64());
    }
    let mut p = Prepared { graph, vectors, sq4, perm, l0, nav_opts, sd: 0, rerank: o.rerank, po: o.po, new_to_old, vec_u8, proj, proj_m, hr: None, sq4_full, perm_full, lpx: None, lpx_k: o.k, sdx: None, lpx_sdx: None, adc16, adq, h210: None, h217b: h217b_on(), hrg_legacy: false, ood_ref: 0.0, ood_state: std::sync::atomic::AtomicU8::new(0), ood_seen: std::sync::atomic::AtomicU32::new(0), ood_far: std::sync::atomic::AtomicU32::new(0), ood_ref_lp: 0.0, ood_far_lp: std::sync::atomic::AtomicU32::new(0), sdx_off: std::sync::atomic::AtomicBool::new(false), lp_off: std::sync::atomic::AtomicBool::new(false), ood_cap_far: Default::default(), sdx_cap: std::sync::atomic::AtomicUsize::new(0), sdlo: 0, sdcal: std::sync::OnceLock::new(), lprr: Vec::new(), sdx_sd: 0, lpx_k3: false, lpx_kappa: std::sync::OnceLock::new(), lpx_kappa_meas: std::sync::OnceLock::new(), loo: std::sync::OnceLock::new(), sq4_lo, dpc: None, lwp: None };
    // R97 H173 RRQ：紧凑 rerank 码（RAVEN_RRQ=8|12；缺省不装，rerank 路径不变）
    if let Some(bits) = std::env::var("RAVEN_RRQ").ok().and_then(|v| v.parse::<u32>().ok()).filter(|&b| b == 8 || b == 12) {
        let t = std::time::Instant::now();
        let top = envu("RAVEN_RRQ_F32TOP", 0);
        let r = crate::graph::refiner::Rrq::build(&p.vectors, dim, bits, top);
        eprintln!("R97 RRQ active: bits={} f32top={} bytes={} ({:.1}s)", bits, top, r.bytes(), t.elapsed().as_secs_f64());
        crate::graph::refiner::rrq_install(r);
    }
    // H81：po 自动校准（x86 默认开；RAVEN_POAUTO=0/1 覆盖）。与 sd 校准共用中点查询与真值
    let poauto = std::env::var("RAVEN_POAUTO").map(|v| v == "1").unwrap_or(false); // H85 复测撤销 H82b：收益仅 1–5%，默认关
    // R97 NV-3：低维路由图（建图时已按 lowd_route 取 R96），未显式设 RAVEN_SD 时搜索度取 96（满度附近；R97u6b：s128 ≈ s96 −1…−3%）
    let route_sd = if o.search_degree.is_none() && lowd_route(&p.vectors, dim) {
        let nn = p.graph.len(); let st = (nn / 4096).max(1);
        let mx = (0..nn).step_by(st).map(|i| p.graph.neighbors(i as u32).len()).max().unwrap_or(0);
        let sd = envu("RAVEN_LOWD_SD", 96);
        if mx > 64 { eprintln!("R97 NV-3 lowd route: graph max outdeg {mx} -> sd {sd}"); Some(sd) } else { eprintln!("R97 NV-3 lowd route: graph max outdeg {mx} <= 64 (not a routed build) -> sd calibrate"); None }
    } else { None };
    p.sd = match (o.search_degree.or(route_sd), poauto) {
        (Some(s), false) => s,
        (None, false) => calibrate_sd(&p, dim, o),
        (sd, true) => {
            let mut oo = o.clone();
            if let Some(s) = sd { oo.sd_cands = vec![s]; }
            let (sdv, po) = calibrate_sd_po(&p, dim, &oo);
            p.po = po;
            sdv
        }
    };
    // 规则 1：LP 导航 + 全维码 + ADQ 时，在 LOO 查询上标定逐 ef 段的 LPRR 级联档位（先于 LPX：LPX 比的就是实际服务的 LP 路径）。
    // 显式 env LPRR（RAVEN_LPRR_F/W/C）优先，此时不自动标定；RAVEN_LPRR_AUTO=0 关。
    if p.proj_m > 0 && p.sq4_full.is_some() && p.adq && !crate::graph::vamana::adq::lprr_path()
        && std::env::var("RAVEN_LPRR_AUTO").map(|v| v != "0").unwrap_or(true) { p.lprr = calibrate_lprr(&p, dim, o); }
    // 规则 3：多行 LP 码（proj_m·4/8 > 64 B）在整码预取下改用计数模型 × 构建期 κ（本机 LP/全维码单次访问微基准，取 0.05 网格），不再逐 ef 计时
    if p.sq4_full.is_some() && lpx_multi_model(&p, dim) { p.lpx_k3 = true; }
    if p.sq4_full.is_some() { p.lpx = Some(calibrate_lpx(&p, dim, o, p.sd, None)); }
    // R104 hrgate：SDX 计划先于 HR 门槛标定，门槛的原路径基线 = 实际服务该 ef 的原路径（截断度数 + SDX 全度数段）。
    // 旧顺序下基线是纯截断度数路径（yahoo-384 k=100：sd32 要 ef800 才到 0.990，实际 SDX 路径 ef≈175）→ HR 对稻草人判赢 → gate 130→KL 20，
    // @0.99 0.64–0.66× Glass（HR_GATE=0：1.27–1.35×）。SDX 标定不依赖 HR（plain_with 不挂 HR），所以计划本身不变。
    // RAVEN_HRG_SDX=0 恢复旧顺序（PLAN 记 hrg=sd）；H217B 关时 SDX 只在 HR 关时标定，必须在门槛之后 → 也走旧顺序。
    let sdx_first = p.h217b && std::env::var("RAVEN_HRG_SDX").map(|v| v != "0").unwrap_or(true);
    let sdx_env = std::env::var("RAVEN_SDX").map(|v| v != "0").unwrap_or(true);
    if sdx_first && p.sd != 0 && sdx_env { sdx_stage(&mut p, dim, o); }
    let hr_on = std::env::var("RAVEN_HR").map(|v| v != "0").unwrap_or(o.hr);
    if hr_on && n >= o.hr_min_n {
        p.hr = Some(build_hr(&p.vectors, dim, o));
        if std::env::var("RAVEN_HR_GATE").is_err() {
            p.hrg_legacy = !sdx_first;
            let (g, h210) = calibrate_hr_gate(&p, dim, o);
            p.h210 = if g > 0 && !kl_on(o.k, dim) { h210 } else { None };
            // R43-3 KL：标定只决定开/关（门槛网格 200–600 处 KL 计划是否赢）；开启时 KL 计划从 ef ≥ 20 起生效
            let g = if g > 0 && kl_on(o.k, dim) { 20 } else { g };
            if let Some(cc) = p.hr.as_mut() { cc.params.gate = g; }
            if g == 0 { p.hr = None; }
        }
    }
    // R99-11 H217b：旧条件 p.hr.is_none() 使 HR 一旦保留（门槛 >0），门槛以下档位就丢了 SDX 全度数计划 → 与门槛 0 的旧路径不逐位相同
    // （nytimes H217 gate 250 时 @0.85 0.83–0.91×）。H217b 开时不论 HR 是否保留都标定 SDX；RAVEN_H217B_OFF=1 恢复旧条件。
    if !sdx_first && p.sd != 0 && (p.hr.is_none() || p.h217b) && sdx_env { sdx_stage(&mut p, dim, o); }
    // 其余计划全部定下之后再标定（不改任何既有决策）；判负 → 丢弃 LP128 码，服务路径与旧版逐位相同
    if p.sq4_lo.is_some() { p.dpc = calibrate_dpc(&p, dim, o); if p.dpc.is_none() { p.sq4_lo = None; } }
    // DPC 之后（DPC 已接管低 ef 段时不标定）；判负 → None，服务路径与旧版逐位相同
    if p.dpc.is_none() && p.adq && p.lprr.is_empty() && p.sd != 0 && std::env::var("RAVEN_LWP").map(|v| v != "0").unwrap_or(true) { p.lwp = calibrate_lwp(&p, dim, o); }
    // R102：一行 PLAN（全部影响结果的构建期决策）+ 其 FNV-1a 64 哈希；同一输入两次 prepare 必须相同
    eprintln!("PLAN {} hash={:016x}", p.plan_string(), p.plan_hash());
    p
}

/// R54/R104：SDX 标定段（全度数段 LPX + SDX ef_max/scale）。R104 起缺省在 HR 门槛标定之前执行。
#[cold] #[inline(never)] // R102 coldcal: prepare-time only, keep out of hot .text
fn sdx_stage(p: &mut Prepared, dim: usize, o: &PipelineOpts) {
    {
        // 全度数段 LPX：LP 须便宜 ≥10% 才判赢（RAVEN_SDX_LPXM）。中点标定高估粗码（LP）召回：fashion LP 中点 ef40 0.990 → 测试 ≈0.97，
        // 全维码中点 ef14 0.996 → 测试 0.9925；严格判据在 ef25 处 LP/全维 ≈0.91–1.05 随噪声翻转（ef_max 20/25/∞），∞ 时 @0.99 掉 ≈30%
        // 规则 2：高 ef 段的搜索度在 {候选中 > sd 的截断度数, 0} 里按高召回目标标定（赢 ≥5% 才取截断，否则 0 = 旧行为）
        p.sdx_sd = pick_sdx_sd(p, dim, o);
        if p.sq4_full.is_some() { let m = std::env::var("RAVEN_SDX_LPXM").ok().and_then(|v| v.parse().ok()).unwrap_or(0.9); let sds = p.sdx_sd; p.lpx_sdx = Some(calibrate_lpx(p, dim, o, sds, Some(m))); }
        p.sdx = calibrate_sdx(p, dim, o);
        if p.sdx.is_none() { p.lpx_sdx = None; p.sdx_sd = 0; }
        if (p.sdx.is_some() || lpx_probe_ef(p).is_some()) && std::env::var("RAVEN_OOD").map(|v| v != "0").unwrap_or(true) { let (r, rl) = ood_reference(p, dim); p.ood_ref = r; p.ood_ref_lp = rl; p.ood_state.store(1, std::sync::atomic::Ordering::Relaxed); }
        // OOD 守卫可能在查询期关截断段（cap 保留低 ef 截断段）→ 构建期预先按低召回目标为该段选 sd（计数、确定）
        if p.sdx.is_some() && p.ood_state.load(std::sync::atomic::Ordering::Relaxed) == 1 && p.sd != 0
            && std::env::var("RAVEN_SDLO").map(|v| v != "0").unwrap_or(true)
            && std::env::var("RAVEN_OOD_CAP").map(|v| v != "0").unwrap_or(true) { p.sdlo = pick_sdlo(p, dim, o); }
    }
}

fn h217b_on() -> bool { std::env::var("RAVEN_H217B_OFF").is_err() }

impl Prepared {
    /// R102：构建期计划的规范字符串（sd、po、rerank、LP 维数、HR 门槛、H210c e_sw@rr、LPX/SDX/LPX-SDX 的 ef_max 与 scale、ADC16/ADQ）。
    /// po 只影响预取（结果逐位不变），也列出以便对照。
    #[cold] #[inline(never)] // R102 coldcal: prepare-time only, keep out of hot .text
    pub fn plan_string(&self) -> String {
        let lp = |x: &Option<LpxPlan>| match x { Some(l) => format!("{}@{:.6}", if l.ef_max == usize::MAX { "inf".to_string() } else { l.ef_max.to_string() }, l.scale), None => "none".into() };
        let gate = match self.hr.as_ref() { Some(c) => c.params.gate.to_string(), None => "off".into() };
        // R102 RC2：H210c（e_sw@rr；HR 关时 H210 不生效，记 off）
        let h210 = match (self.h210, &self.hr) { (Some((e, rr)), Some(_)) => format!("{e}@{rr}"), _ => "off".into() };
        // R104：旧门槛基线（截断度数）只在显式回退时记 hrg=sd；缺省（门槛基线含 SDX）字符串格式不变
        let hrg = if self.hrg_legacy && self.hr.is_some() { " hrg=sd" } else if self.ood_state.load(std::sync::atomic::Ordering::Relaxed) != 0 { " ood=1" } else { "" };
        // 自动选择的新决策只在非旧值时追加（旧值 → PLAN 字符串与旧版相同）
        let mut auto_sel = String::new();
        if !self.lprr.is_empty() {
            let mut segs: Vec<String> = Vec::new(); let mut i = 0;
            while i < self.lprr.len() { let a = self.lprr[i].1; let mut j = i; while j + 1 < self.lprr.len() && self.lprr[j + 1].1 == a { j += 1; }
                segs.push(format!("{}-{}:{}", self.lprr[i].0, self.lprr[j].0, if a == 0 { "off".to_string() } else { format!("z{}", a - 1) })); i = j + 1; }
            auto_sel += &format!(" lprr={}", segs.join(","));
        }
        if self.sdx.is_some() && self.sdx_sd != 0 { auto_sel += &format!(" sdx_sd={}", self.sdx_sd); }
        if let Some(kp) = self.lpx_kappa.get() { auto_sel += &format!(" lpxk={kp:.2}"); }
        if self.sdlo != 0 { auto_sel += &format!(" sdlo={}", self.sdlo); }
        if let Some(d) = &self.dpc { auto_sel += &format!(" dpc={}:{}", d.ef_max, d.pairs.iter().map(|x| format!("{}>{}", x.0, x.1)).collect::<Vec<_>>().join(",")); }
        if let Some(w) = &self.lwp { auto_sel += &format!(" lwp={}@{}:{}", w.ef_max, w.f, w.pairs.iter().map(|x| format!("{}>{}", x.0, x.1)).collect::<Vec<_>>().join(",")); }
        format!("n={} sd={} po={} rerank={} proj_m={} hr_gate={} h210={} lpx={} sdx={} lpx_sdx={} adc16={} adq={}{}{}",
            self.graph.len(), self.sd, self.po, self.rerank, self.proj_m, gate, h210, lp(&self.lpx), lp(&self.sdx), lp(&self.lpx_sdx), self.adc16 as u8, self.adq as u8, hrg, auto_sel)
    }
    #[cold] #[inline(never)] // R102 coldcal: prepare-time only, keep out of hot .text
    pub fn plan_hash(&self) -> u64 {
        self.plan_string().bytes().fold(0xcbf29ce484222325u64, |h, b| (h ^ b as u64).wrapping_mul(0x100000001b3))
    }
}

#[cold] #[inline(never)]
fn ood_tau() -> f32 { std::env::var("RAVEN_OOD_DELTA").ok().and_then(|v| v.parse().ok()).unwrap_or(0.03) }

/// R106 H257c：同代价对照——截断度数 ef_max 与全度数 map(ef_max)（SDX 标定认为二者召回相当）各自与全度数 2·ef_max 结果的
/// top-k 重合数；返回 (截断, 全度数, k)。差值反映"截断段在这些查询上是否比标定时更差"，与查询难度本身无关。
pub fn sdx_agree(p: &Prepared, q: &[f32]) -> (usize, usize, usize) {
    let x = match &p.sdx { Some(x) => x, None => return (0, 0, 0) };
    let k = p.lpx_k.max(1);
    let full = p.lpx_sdx.as_ref().or(p.lpx.as_ref());
    let mut r = p.plain_with((2 * x.ef_max).max(2 * k), 0, full);
    let mut rb: Vec<u32> = p.run_auto(&mut r, q, k).iter().take(k).map(|r| r.0).collect();
    rb.sort_unstable();
    let mut a = p.plain_with(x.ef_max.max(k), p.sd, p.lpx.as_ref());
    let ta = p.run_auto(&mut a, q, k).iter().take(k).filter(|r| rb.binary_search(&r.0).is_ok()).count();
    let mut f = p.plain_with(x.map(x.ef_max, k), p.sdx_sd, full);
    let tf = p.run_auto(&mut f, q, k).iter().take(k).filter(|r| rb.binary_search(&r.0).is_ok()).count();
    (ta, tf, k)
}

/// OOD 截断上限候选 ef_max·j/8（j=4..7，≥k，去重）；无 SDX、RAVEN_OOD_CAP=0 或 ef_max 非有限时全 0。
pub fn ood_cap_cands(p: &Prepared) -> [usize; 4] {
    let mut c = [0usize; 4];
    let Some(x) = &p.sdx else { return c };
    if std::env::var("RAVEN_OOD_CAP").map(|v| v == "0").unwrap_or(false) { return c; }
    if x.ef_max == 0 || x.ef_max >= 1 << 16 { return c; }
    let k = p.lpx_k.max(1);
    let mut last = 0;
    for j in 4..8 { let e = x.ef_max * j / 8; if e >= k && e > last && e < x.ef_max { c[j - 4] = e; last = e; } }
    c
}

/// 同 [`sdx_agree`]，截断段在 ef（≤ ef_max）处 vs 全度数 map(ef)，参照仍为全度数 2·ef_max
pub fn sdx_agree_at(p: &Prepared, q: &[f32], ef: usize) -> (usize, usize, usize) {
    let x = match &p.sdx { Some(x) => x, None => return (0, 0, 0) };
    let k = p.lpx_k.max(1);
    let full = p.lpx_sdx.as_ref().or(p.lpx.as_ref());
    let mut r = p.plain_with((2 * x.ef_max).max(2 * k), 0, full);
    let mut rb: Vec<u32> = p.run_auto(&mut r, q, k).iter().take(k).map(|r| r.0).collect();
    rb.sort_unstable();
    let mut a = p.plain_with(ef.max(k), p.sd, p.lpx.as_ref());
    let ta = p.run_auto(&mut a, q, k).iter().take(k).filter(|r| rb.binary_search(&r.0).is_ok()).count();
    let mut f = p.plain_with(x.map(ef, k), p.sdx_sd, full);
    let tf = p.run_auto(&mut f, q, k).iter().take(k).filter(|r| rb.binary_search(&r.0).is_ok()).count();
    (ta, tf, k)
}

/// R106 H257d：LP 码探测 ef——LPX 生效（有全维码、LP 计划 ef_max > 0）时取 LP 段内的一个 ef：ef_max（∞ 时 2k）。
pub fn lpx_probe_ef(p: &Prepared) -> Option<usize> {
    let pl = p.lpx.as_ref()?; p.sq4_full.as_ref()?;
    if pl.ef_max == 0 { return None; }
    let k = p.lpx_k.max(1);
    // R106 H257d-fix：强制 ∞ 常以大有限值给出（RAVEN_LPX_EFMAX=99999999），4·ef_p 会分配数百 GB → 按 ∞ 处理。
    Some(if pl.ef_max == usize::MAX || pl.ef_max >= 1 << 16 { 2 * k } else { pl.ef_max.max(k) })
}

/// R106 H257d：LP 码同代价对照——LP 码 ef_p 与全维码 match_ef(ef_p)（LPX 标定认为同召回）各与全维码 4·ef_p 结果的 top-k 重合数。
/// 跨模态查询（coco 文本→图像，LP = 图像库 PCA192）上 LP 投影丢掉查询的主要能量，LP 导航失效；库内标定看不出来。
pub fn lpx_agree(p: &Prepared, q: &[f32]) -> (usize, usize, usize) {
    let (Some(ep), Some(pl)) = (lpx_probe_ef(p), p.lpx.as_ref()) else { return (0, 0, 0) };
    let k = p.lpx_k.max(1);
    let mut g = p.searcher_full(4 * ep); g.with_search_degree(p.sd);
    let mut rb: Vec<u32> = p.run_auto(&mut g, q, k).iter().take(k).map(|r| r.0).collect();
    rb.sort_unstable();
    let mut a = p.searcher_lp(ep); a.with_search_degree(p.sd);
    let ta = p.run_auto(&mut a, q, k).iter().take(k).filter(|r| rb.binary_search(&r.0).is_ok()).count();
    let mut f = p.searcher_full(pl.match_ef(ep, k)); f.with_search_degree(p.sd);
    let tf = p.run_auto(&mut f, q, k).iter().take(k).filter(|r| rb.binary_search(&r.0).is_ok()).count();
    (ta, tf, k)
}

/// R106 H257b：构建期参考一致度（128 个 seed-106 中点查询，与 SDX 标定同一种库内派生查询）。
#[cold] #[inline(never)]
pub fn ood_reference(p: &Prepared, dim: usize) -> (f32, f32) {
    use rand::RngCore;
    use rayon::prelude::*;
    let t0 = Instant::now();
    let n = p.graph.len(); let base = &p.vectors;
    let mut rng = ChaCha8Rng::seed_from(106);
    let mut qv: Vec<f32> = Vec::with_capacity(128 * dim);
    for _ in 0..128 {
        let qi = (rng.next_u64() % n as u64) as usize;
        let nb = p.graph.neighbors(qi as u32);
        let j = if nb.is_empty() { qi } else { nb[(rng.next_u64() as usize) % nb.len()] as usize };
        qv.extend((0..dim).map(|d| 0.5 * (base[qi * dim + d] + base[j * dim + d])));
    }
    let (ht, hf, t) = (0..128usize).into_par_iter().map(|i| sdx_agree(p, &qv[i * dim..(i + 1) * dim])).reduce(|| (0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
    let r = if t == 0 { 0.0 } else { (hf as f32 - ht as f32) / t as f32 };
    let (lt, lf, tl) = (0..128usize).into_par_iter().map(|i| lpx_agree(p, &qv[i * dim..(i + 1) * dim])).reduce(|| (0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
    let rl = if tl == 0 { 0.0 } else { (lf as f32 - lt as f32) / tl as f32 };
    eprintln!("R106 OOD ref: full-trunc agreement gap {r:.4} (trunc {:.4}, full {:.4}); LP gap {rl:.4} (lp {:.4}, full {:.4}, probe ef {:?}) over 128 mid q ({:.2}s)", ht as f32 / t.max(1) as f32, hf as f32 / t.max(1) as f32, lt as f32 / tl.max(1) as f32, lf as f32 / tl.max(1) as f32, lpx_probe_ef(p), t0.elapsed().as_secs_f64());
    (r, rl)
}

/// R54 SDX 标定：中点查询（与 sd/LPX 标定同法，不碰测试数据）上测截断度数 A = searcher_plain_sd 与全度数 B 的 (ef → 召回, 耗时)，
/// 判定规则与 LPX 相同（A 在同召回下耗时 ≤ B 插值耗时则判赢；首个判负处为 ef_max）；全网格都赢 → None（行为与旧版逐位相同）。
#[cold] #[inline(never)] // R102 coldcal: prepare-time only, keep out of hot .text
pub fn calibrate_sdx(p: &Prepared, dim: usize, o: &PipelineOpts) -> Option<LpxPlan> {
    use rand::RngCore;
    use rayon::prelude::*;
    let t0 = Instant::now();
    let n = p.graph.len();
    let nc: usize = std::env::var("RAVEN_SDX_CALN").ok().and_then(|v| v.parse().ok()).unwrap_or(if n <= 200_000 { 1000 } else { 500 }).min(n);
    let k = o.k.max(1);
    let base = &p.vectors;
    let mut rng = ChaCha8Rng::seed_from(54);
    let mut qv: Vec<f32> = Vec::with_capacity(nc * dim);
    for _ in 0..nc {
        let qi = (rng.next_u64() % n as u64) as usize;
        let nb = p.graph.neighbors(qi as u32);
        let j = if nb.is_empty() { qi } else { nb[(rng.next_u64() as usize) % nb.len()] as usize };
        qv.extend((0..dim).map(|d| 0.5 * (base[qi * dim + d] + base[j * dim + d])));
    }
    let thr: Vec<f32> = (0..nc).into_par_iter().map(|ci| {
        let q = &qv[ci * dim..(ci + 1) * dim];
        let mut top: Vec<f32> = Vec::with_capacity(k + 2);
        for j in 0..n {
            let d = crate::distance::l2_simd(q, &base[j * dim..(j + 1) * dim]);
            if top.len() < k { top.push(d); if top.len() == k { top.sort_by(|a, b| a.total_cmp(b)); } }
            else if d < top[k - 1] { top[k - 1] = d; top.sort_by(|a, b| a.total_cmp(b)); }
        }
        if top.len() < k { top.sort_by(|a, b| a.total_cmp(b)); }
        top[top.len() - 1] * (1.0 + 1e-5) + 1e-6
    }).collect();
    let mk = |ef: usize, full: bool| if full { p.plain_with(ef, p.sdx_sd, p.lpx_sdx.as_ref().or(p.lpx.as_ref())) } else { p.plain_with(ef, p.sd, p.lpx.as_ref()) };
    // R102：召回与 R43-2 计数代价同一遍得到（召回遍 + novis 关计数遍，均为固定 seed-54 中点查询），逐位确定；
    // 旧版用墙钟计时（严格 margin 1.0），yahoo-384 ef150 处 ±2% 噪声使 ef_max 在 150/120 间翻转。RAVEN_CAL=time 恢复旧计时路径。
    let (timed, dump) = cal_mode();
    let cm = CostModel::platform();
    let eval = |ef: usize, full: bool| -> (f64, f64, [f64; COST_FEATS]) {
        let mut s = mk(ef, full); let mut h = 0usize;
        for ci in 0..nc {
            let q = &qv[ci * dim..(ci + 1) * dim];
            h += p.run_auto(&mut s, q, k).iter().take(k)
                .filter(|x| crate::distance::l2_simd(q, &base[x.0 as usize * dim..(x.0 as usize + 1) * dim]) <= thr[ci]).count();
        }
        let nv = crate::graph::vamana::novis_mode(); crate::graph::vamana::set_novis(0);
        let mut s = mk(ef, full); let mut fs = [0f64; COST_FEATS];
        for ci in 0..nc { let q = &qv[ci * dim..(ci + 1) * dim]; let _ = p.run_auto(&mut s, q, k);
            let f = CostModel::feats(&s, k, dim, 0); for i in 0..COST_FEATS { fs[i] += f[i] / nc as f64; } }
        crate::graph::vamana::set_novis(nv);
        (h as f64 / (nc * k) as f64, cm.cost(&fs) * 1e-3, fs)
    };
    let time_of = |ef: usize, full: bool| -> f64 {
        let mut s = mk(ef, full); let mut sink = 0usize;
        let t = Instant::now();
        for ci in 0..nc { let q = &qv[ci * dim..(ci + 1) * dim]; sink += p.run_auto(&mut s, q, k).len(); }
        let el = t.elapsed().as_secs_f64(); std::hint::black_box(sink);
        el * 1e6 / nc as f64
    };
    let efs: Vec<usize> = [10usize, 12, 15, 20, 25, 30, 40, 60, 80, 100, 150].iter().map(|&m| (m * k + 9) / 10).collect();
    let mono = |v: Vec<f64>| -> Vec<f64> { let mut m = 0f64; v.into_iter().map(|x| { m = m.max(x); m }).collect() };
    let ea: Vec<(f64, f64, [f64; COST_FEATS])> = efs.iter().map(|&e| eval(e, false)).collect();
    let eb: Vec<(f64, f64, [f64; COST_FEATS])> = efs.iter().map(|&e| eval(e, true)).collect();
    let ar = mono(ea.iter().map(|x| x.0).collect());
    let br = mono(eb.iter().map(|x| x.0).collect());
    let (mut at, mut bt): (Vec<f64>, Vec<f64>) = (ea.iter().map(|x| x.1).collect(), eb.iter().map(|x| x.1).collect());
    if timed || dump {
        let rounds: usize = std::env::var("RAVEN_SDX_CALR").ok().and_then(|v| v.parse().ok()).unwrap_or(5).max(1);
        let (mut ta, mut tb) = (vec![f64::MAX; efs.len()], vec![f64::MAX; efs.len()]);
        for rd in 0..rounds {
            let order: Vec<usize> = if rd % 2 == 0 { (0..efs.len()).collect() } else { (0..efs.len()).rev().collect() };
            for &i in &order { ta[i] = ta[i].min(time_of(efs[i], false)); tb[i] = tb[i].min(time_of(efs[i], true)); }
        }
        if dump {
            for (i, &e) in efs.iter().enumerate() {
                eprintln!("R43 CALDUMP sdx dim={dim} sd{} ef={e} us={:.3} model={:.3} feats={}", p.sd, ta[i], at[i], fmt_feats(&ea[i].2));
                eprintln!("R43 CALDUMP sdx dim={dim} full ef={e} us={:.3} model={:.3} feats={}", tb[i], bt[i], fmt_feats(&eb[i].2));
            }
        }
        if timed { at = ta; bt = tb; }
    }
    let mut btm = bt.clone(); for i in (0..btm.len().saturating_sub(1)).rev() { btm[i] = btm[i].min(btm[i + 1]); }
    let b_t_at = |r: f64| -> Option<f64> {
        if r <= br[0] { return Some(btm[0]); }
        for i in 1..efs.len() { if r <= br[i] { let f = if br[i] > br[i - 1] { (r - br[i - 1]) / (br[i] - br[i - 1]) } else { 1.0 };
            return Some((btm[i - 1].ln() + f * (btm[i].ln() - btm[i - 1].ln())).exp()); } }
        None
    };
    let br_max = br[br.len() - 1];
    // R102：模型模式下 A 须便宜 ≥5% 才判赢（迟滞，边界点不随模型误差翻转）；计时模式保留旧的严格 1.0
    let margin: f64 = std::env::var("RAVEN_SDX_MARGIN").ok().and_then(|v| v.parse().ok()).unwrap_or(if timed { 1.0 } else { 0.95 });
    let mut ef_max = 0usize; let mut msg = String::new(); let mut streak = true;
    for i in 0..efs.len() {
        // 两条曲线都饱和（≥0.999 且 A 已达 B 的最高召回）时无区分力，沿用前一判定
        let sat = br_max >= 0.999 && ar[i] >= br_max - 1e-9;
        let w = if sat { streak } else { match b_t_at(ar[i]) { Some(t) => at[i] <= margin * t, None => false } };
        msg += &format!(" ef{}: sd{} {:.4}/{:.1}us full {:.4}/{:.1}us{}", efs[i], p.sd, ar[i], at[i], br[i], bt[i], if w { " W" } else { "" });
        if streak && w { ef_max = efs[i]; } else { streak = false; }
    }
    if streak { ef_max = usize::MAX; }
    if let Some(v) = std::env::var("RAVEN_SDX_EFMAX").ok().and_then(|v| v.parse().ok()) { ef_max = v; }
    eprintln!("R54 SDX calib ({}, {nc} mid q, k={k}, margin {margin}, {:.1}s):{msg} -> ef_max {ef_max}", if timed { "timed" } else { "cost model" }, t0.elapsed().as_secs_f64());
    if ef_max == usize::MAX { return None; }
    let mut pl = LpxPlan { ef_max, lp: efs.iter().cloned().zip(ar).collect(), full: efs.iter().cloned().zip(br).collect(), scale: 1.0 };
    if ef_max > 0 { pl.scale = (pl.match_ef(ef_max, 1) as f64 / ef_max as f64).min(1.0); }
    if let Some(v) = std::env::var("RAVEN_SDX_SCALE").ok().and_then(|v| v.parse().ok()) { pl.scale = v; }
    eprintln!("R54 SDX plan: ef_max {} scale {:.3}", pl.ef_max, pl.scale);
    Some(pl)
}

/// R43-2 确定性构建期代价模型（取代计时：同一输入两次构建得到相同门控）。
/// 每查询代价（ns）= Σ c_i·f_i，特征全部来自搜索本身的计数（与计时无关、逐位确定）：
///   f0 v（图段取码节点数 = visited）、f1 v·码行数（码字节/64）、f2 v·ef/64（线性池插入移位）、
///   f3 n_r（精算行数 = rerank min(k·rf, ef) + HR 幸存者）、f4 n_r·行数（4·dim/64）、
///   f5 HR 单元扫描流式行数、f6 HR 扫描单元数、f7 HR 单元打分 NL·dim/64、f8 LP 查询投影 m·dim/64。
/// 系数按平台由离线回归给出（R43-2 拟合，每数据集自由尺度，只拟相对代价；见 LOG），RAVEN_CAL_COEF 可覆盖。
/// RAVEN_CAL=time 恢复旧的计时标定；RAVEN_CAL_DUMP=1 同时计时并打印特征（拟合用）。
#[derive(Clone, Copy, Debug)]
pub struct CostModel { pub c: [f64; COST_FEATS] }
pub const COST_FEATS: usize = 9;
impl CostModel {
    #[cold] #[inline(never)] // R102 coldcal: prepare-time only, keep out of hot .text
    pub fn platform() -> Self {
        #[cfg(target_arch = "x86_64")]
        let c = COEF_X86;
        #[cfg(not(target_arch = "x86_64"))]
        let c = COEF_ARM;
        let mut m = CostModel { c };
        if let Ok(v) = std::env::var("RAVEN_CAL_COEF") {
            let xs: Vec<f64> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
            if xs.len() == COST_FEATS { m.c.copy_from_slice(&xs); }
        }
        m
    }
    /// 一次搜索后的特征（顺序与系数一致）
    #[cold] #[inline(never)] // R102 coldcal: prepare-time only, keep out of hot .text
    pub fn feats(s: &GraphSearcher, k: usize, dim: usize, nl: usize) -> [f64; COST_FEATS] {
        let (ef, rf, cb, pe) = s.cost_shape();
        let v = s.last_visited_count() as f64;
        let rl = (4 * dim) as f64 / 64.0;
        let mut nr = (k * rf).min(ef.max(k)) as f64;
        let (mut sl, mut nc, mut nlf) = (0f64, 0f64, 0f64);
        if let Some((sur, ncell, slots, sb)) = s.hr_last_counts() { nr += sur as f64; sl = (slots * sb) as f64 / 64.0; nc = ncell as f64; nlf = (nl * dim) as f64 / 64.0; }
        // 规则 1：auto LPRR 级联时，精算行数 = 级联实际 f32 行数，另加全维码打分（随机访问码行，同 f1 口径），池插入按加宽后的容量
        if let Some((cap, ncode, nf, cbf)) = s.lprr_counts() {
            nr = nf as f64; if let Some((sur, ..)) = s.hr_last_counts() { nr += sur as f64; }
            return [v, v * cb as f64 / 64.0 + ncode as f64 * cbf as f64 / 64.0, v * cap as f64 / 64.0, nr, nr * rl, sl, nc, nlf, pe as f64 / 64.0];
        }
        // 只加宽池（无级联）时，池插入按加宽后的容量、f32 精排行数按加宽池（无加宽时 extra = 0，与旧特征逐位同）
        let wx = s.pool_widen_extra();
        if wx > 0 { let cap = ef + wx; nr = (k * rf).min(cap.max(k)) as f64; if let Some((sur, ..)) = s.hr_last_counts() { nr += sur as f64; }
            return [v, v * cb as f64 / 64.0, v * cap as f64 / 64.0, nr, nr * rl, sl, nc, nlf, pe as f64 / 64.0]; }
        [v, v * cb as f64 / 64.0, v * ef as f64 / 64.0, nr, nr * rl, sl, nc, nlf, pe as f64 / 64.0]
    }
    pub fn cost(&self, f: &[f64; COST_FEATS]) -> f64 { (0..COST_FEATS).map(|i| self.c[i] * f[i]).sum() }
}
/// R43-2 系数（ns；[v, v·码行, v·ef/64, n_r, n_r·行, 扫描行, 单元, NL·dim/64, 投影行]）。
/// x86：五台测试机 dump（GloVe-100/nytimes HR 门槛、fashion/mnist/gist/arxiv LPX、gist HR）每数据集自由尺度 NNLS，中位相对误差 3.5%；
/// 用它重放计时 dump 的门控决策：GloVe 200、nytimes 200、gist HR 0、gist/mnist LPX ∞ 与计时一致；fashion LPX 40（计时两次分别 ∞ / 60）。
/// aarch64：尚无 ARM dump，暂用同一组相对系数（ARM 上 HR 门控的 HR/原路径比 0.26–0.55，远离 0.95 判据，不敏感）。
pub const COEF_X86: [f64; COST_FEATS] = [0.0, 15.27, 2.703, 0.0, 10.06, 5.206, 0.0, 1.869, 2.697];
pub const COEF_ARM: [f64; COST_FEATS] = COEF_X86;
#[cold] #[inline(never)] // R102 coldcal: prepare-time only, keep out of hot .text
fn cal_mode() -> (bool, bool) {
    let timed = std::env::var("RAVEN_CAL").map(|v| v == "time").unwrap_or(false);
    let dump = std::env::var("RAVEN_CAL_DUMP").map(|v| v == "1").unwrap_or(false);
    (timed, dump)
}
#[cold] #[inline(never)] // R102 coldcal: prepare-time only, keep out of hot .text
fn fmt_feats(f: &[f64; COST_FEATS]) -> String { f.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>().join(",") }

/// R33：HR 门槛标定（不碰测试数据）。留一查询：抽 nc 个库内点作查询、精确 top-(k+1) 去掉自身作真值；
/// 原路径在 ef 网格上的 (召回, µs/查询) 曲线 vs HR 在候选门槛 g 处的 (召回, µs)；
/// HR 在 g 处"赢" = 其耗时 ≤ 0.95 × 原路径在同召回处的插值耗时（召回超出原路径网格时与网格最大 ef 比）。
/// 门槛 = 最小的 g，使 g 及所有更大的候选都赢；没有则返回 0（不启用）。
#[cold] #[inline(never)] // R102 coldcal: prepare-time only, keep out of hot .text
pub fn calibrate_hr_gate(p: &Prepared, dim: usize, o: &PipelineOpts) -> (usize, Option<(usize, usize)>) {
    use rand::RngCore;
    use rayon::prelude::*;
    let t0 = Instant::now();
    let cc = p.hr.as_ref().expect("hr");
    let n = p.graph.len();
    let nc: usize = std::env::var("RAVEN_HR_CALN").ok().and_then(|v| v.parse().ok()).unwrap_or(500).min(n);
    let k = o.k;
    let base = &p.vectors;
    // LOO 查询与阈值抽成 loo_set（与 LPRR 标定共用缓存；计算与旧代码逐位相同）
    let (qids, thr) = loo_set(p, dim, k, nc);
    // R34：噪声稳健标定。召回逐位确定（只算一次）；耗时按 R 轮（默认 3，RAVEN_HR_CALR）交错测量，
    // 每轮把全部原路径 ef 与全部 HR 候选各测一遍（奇数轮倒序），逐配置取最小耗时（steal/抢占只会加时，最小值稳健）。
    // 另加召回判据：原路径在 ef=200 的 LOO 召回 ≥ 0.999（易数据集，如 SIFT）→ 直接 gate 0，不比耗时。
    let mk = |ef: usize, hr: bool| { if hr { let (e, pc) = cc.plan_force(ef); let e = if cc.params.ek { e.max(k + 1) } else { e }; let mut s = if p.h217b { p.searcher_plain_sd(e) } else { p.searcher_plain(e) }; s.with_cell_confirm(cc, pc); s } else { p.searcher_plain(ef) } };
    let nl_hr = cc.nl;
    let feats_of = std::cell::RefCell::new(std::collections::HashMap::<(usize, bool), [f64; COST_FEATS]>::new());
    let recall_of = |ef: usize, hr: bool| -> f64 {
        let mut s = mk(ef, hr); let mut h = 0usize; let mut fs = [0f64; COST_FEATS];
        for (ci, &qi) in qids.iter().enumerate() {
            let q = &base[qi * dim..(qi + 1) * dim];
            let r = p.run_auto(&mut s, q, k + 1);
            h += r.iter().filter(|x| x.0 as usize != qi).take(k)
                .filter(|x| crate::distance::l2_simd(q, &base[x.0 as usize * dim..(x.0 as usize + 1) * dim]) <= thr[ci]).count();
        }
        // 计数遍：novis 关（visited 跟踪 = 取码节点数；novis 路径不计数），只取特征、不影响召回
        let nv = crate::graph::vamana::novis_mode(); crate::graph::vamana::set_novis(0);
        let mut s = mk(ef, hr);
        for &qi in &qids { let q = &base[qi * dim..(qi + 1) * dim]; let _ = p.run_auto(&mut s, q, k + 1);
            let f = CostModel::feats(&s, k + 1, dim, nl_hr); for i in 0..COST_FEATS { fs[i] += f[i] / nc as f64; } }
        crate::graph::vamana::set_novis(nv);
        feats_of.borrow_mut().insert((ef, hr), fs);
        h as f64 / (nc * k) as f64
    };
    let time_of = |ef: usize, hr: bool| -> f64 {
        let mut s = mk(ef, hr); let mut sink = 0usize;
        let t = Instant::now();
        for &qi in &qids { let q = &base[qi * dim..(qi + 1) * dim]; sink += p.run_auto(&mut s, q, k + 1).len(); }
        let el = t.elapsed().as_secs_f64(); std::hint::black_box(sink);
        el * 1e6 / nc as f64
    };
    let pefs = [60usize, 80, 100, 130, 160, 200, 250, 300, 400, 500, 600, 800];
    // R62：门槛网格下探到 60（R61n nytimes：网格下限 200 让 plain 占住 0.93–0.95 段，而 HR ef200 已快于 plain ef160 且召回更高）。
    // RAVEN_HR_GATES=逗号列表 覆盖（=200,250,300,400,500,600 复原 R34 网格）。
    let gates: Vec<usize> = std::env::var("RAVEN_HR_GATES").ok().map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect())
        .unwrap_or_else(|| vec![130usize, 160, 200]);
    // R99 H182c：两台机器固定门扫描（测试机 Zen4 R98gt182c_z5、另一台测试机 Zen5 gt182c）都是 130 全档最优或同级；200 在 另一台测试机 @0.94–0.95 慢 14–15%，
    // 300/450 在两台 @0.97 慢 8–38%。按 ef 分段的门表没有必要：网格收到 130–200。
    // R98 H182：缺省网格回到 200 起（测试机 Zen4 nytimes R98ny182_z5：LOO 标定选 gate 60/80，测试查询上 @0.90/0.93/0.95 比固定 gate 200
    // 慢 13–17% / 27–37% / 10–22%，g200 在 0.90–0.99 全档 ≥ auto 与 HR 关；LOO 低 ef 召回系统性高估 → 低门槛误判赢）。
    let rounds: usize = std::env::var("RAVEN_HR_CALR").ok().and_then(|v| v.parse().ok()).unwrap_or(3).max(1);
    let p_rec: Vec<f64> = pefs.iter().map(|&ef| recall_of(ef, false)).collect();
    let easy_r = p_rec[pefs.iter().position(|&e| e == 200).unwrap()];
    if easy_r >= 0.999 {
        eprintln!("R34 HR gate calib ({nc} LOO q, {:.1}s): plain recall@ef200 {easy_r:.4} >= 0.999 (easy) -> gate 0", t0.elapsed().as_secs_f64());
        return (0, None);
    }
    let g_rec: Vec<f64> = gates.iter().map(|&g| recall_of(g, true)).collect();
    let (timed, dump) = cal_mode();
    let cm = CostModel::platform();
    let fo = feats_of.borrow().clone();
    let model_us = |ef: usize, hr: bool| -> f64 { cm.cost(&fo[&(ef, hr)]) * 1e-3 };
    let mut p_t: Vec<f64> = pefs.iter().map(|&e| model_us(e, false)).collect();
    let mut g_t: Vec<f64> = gates.iter().map(|&g| model_us(g, true)).collect();
    if timed || dump {
        let mut tp = vec![f64::MAX; pefs.len()]; let mut tg = vec![f64::MAX; gates.len()];
        let mut cfgs: Vec<(bool, usize)> = Vec::new();
        for i in 0..pefs.len().max(gates.len()) { if i < pefs.len() { cfgs.push((false, i)); } if i < gates.len() { cfgs.push((true, i)); } }
        for rd in 0..rounds {
            let it: Vec<&(bool, usize)> = if rd % 2 == 0 { cfgs.iter().collect() } else { cfgs.iter().rev().collect() };
            for &&(hr, i) in &it {
                if hr { tg[i] = tg[i].min(time_of(gates[i], true)); } else { tp[i] = tp[i].min(time_of(pefs[i], false)); }
            }
        }
        if dump {
            for (i, &e) in pefs.iter().enumerate() { eprintln!("R43 CALDUMP hr_gate dim={dim} plain ef={e} us={:.3} model={:.3} feats={}", tp[i], p_t[i], fmt_feats(&fo[&(e, false)])); }
            for (i, &g) in gates.iter().enumerate() { eprintln!("R43 CALDUMP hr_gate dim={dim} hr ef={g} us={:.3} model={:.3} feats={}", tg[i], g_t[i], fmt_feats(&fo[&(g, true)])); }
        }
        if timed { p_t = tp; g_t = tg; }
    }
    let plain: Vec<(f64, f64)> = p_rec.iter().cloned().zip(p_t.iter().cloned()).collect();
    let t_at = |r: f64| -> f64 {
        // 原路径达到召回 r 的插值耗时（召回按网格单调化）
        let mut best_r = 0f64; let mut pts: Vec<(f64, f64)> = Vec::new();
        for &(rr, tt) in &plain { if rr > best_r { best_r = rr; pts.push((rr, tt)); } }
        if r <= pts[0].0 { return pts[0].1; }
        for w in pts.windows(2) { let ((r0, t0), (r1, t1)) = (w[0], w[1]);
            if r <= r1 { let f = (r - r0) / (r1 - r0); return (t0.ln() * (1.0 - f) + t1.ln() * f).exp(); } }
        // R99-10 H217：r 超出原路径网格最高召回时，旧代码返回最后一个网格点的耗时（钳位），等于拿 HR 在更高召回处的耗时
        // 去比原路径在更低召回处的耗时，HR 系统性吃亏（nytimes：g300 r=0.976 1859us 对 plain ef800 r=0.955 1887us 判负 → gate 0）。
        // 改为在 (-ln(1-r), ln t) 空间用最后两个单调点外推；外推不可用时视为原路径到不了（+inf）。RAVEN_H217_OFF=1 恢复旧行为。
        if std::env::var("RAVEN_H217_OFF").is_ok() { return pts.last().unwrap().1; }
        if pts.len() < 2 { return f64::INFINITY; }
        let ((r0, t0), (r1, t1)) = (pts[pts.len() - 2], pts[pts.len() - 1]);
        let (x0, x1, x) = (-(1.0 - r0).max(1e-9).ln(), -(1.0 - r1).max(1e-9).ln(), -(1.0 - r).max(1e-9).ln());
        if x1 - x0 < 1e-6 || t1 <= t0 { return f64::INFINITY; }
        let slope = (t1.ln() - t0.ln()) / (x1 - x0);
        (t1.ln() + slope * (x - x1)).exp()
    };
    let mut wins = Vec::new(); let mut msg = String::new();
    for (i, &g) in gates.iter().enumerate() {
        let (r, t) = (g_rec[i], g_t[i]); let tp = t_at(r);
        let w = t <= 0.95 * tp; wins.push(w);
        msg += &format!(" g{g}: hr r={r:.4} {t:.0}us vs plain {tp:.0}us{}", if w { " WIN" } else { "" });
    }
    let mut gate = 0;
    for i in (0..gates.len()).rev() { if wins[i] { gate = gates[i]; } else { break; } }
    let base_s = match &p.sdx { Some(x) => format!("sd{}+sdx{}@{:.3}", p.sd, x.ef_max, x.scale), None => format!("sd{}", p.sd) };
    eprintln!("R34 HR gate calib ({nc} LOO q, {}, {:.1}s, plain base {base_s}): plain {} |{msg} -> gate {gate}", if timed { "timed" } else { "cost model" }, t0.elapsed().as_secs_f64(),
              pefs.iter().zip(&plain).map(|(e, (r, t))| format!("ef{e}:{r:.4}/{t:.0}us")).collect::<Vec<_>>().join(" "));
    // R99 H210c：门开（gate>0）时，在同一批 LOO 查询上比 ef ≥ gate 段的 HR 与“原路径 + 整池 f32 精排”（H210）。
    // 判据：H210 在网格点 e 的代价 ≤ margin × HR 在同召回处的插值代价（HR 到不了该召回也算赢）；e_sw = 从网格末端往前连续赢的最小 e。
    // R102 RC2：代价缺省改用 R43-2 计数模型（召回遍 + novis 关计数遍，固定 seed-33 LOO 查询 = HR 门同一批），逐位确定；
    // margin 缺省 0.95（RAVEN_H210_MARGIN 覆盖）。RAVEN_CAL=time 恢复旧的实测路径（R 轮交错取最小）；RAVEN_CAL_DUMP=1 同时计时并打印特征。
    // RAVEN_H210_FORCE=1 跳过判定、强制 e_sw = gate（=N>1 时 e_sw = N），用于非恒等冒烟；RAVEN_H210=0 优先（关）。判负 → None（与主线逐位相同）。
    let h210_on = std::env::var("RAVEN_H210").map(|v| v != "0").unwrap_or(true);
    if gate == 0 || !h210_on { return (gate, None); }
    let rr: usize = std::env::var("RAVEN_H210_RR").ok().and_then(|v| v.parse().ok()).unwrap_or(100).max(1);
    if let Some(fv) = std::env::var("RAVEN_H210_FORCE").ok().and_then(|v| v.parse::<usize>().ok()).filter(|&v| v >= 1) {
        let esw = if fv > 1 { fv } else { gate };
        eprintln!("R99 H210c calib (rr {rr}): RAVEN_H210_FORCE={fv} -> switch ef {esw} (forced, no calibration)");
        return (gate, Some((esw, rr)));
    }
    let t1 = Instant::now();
    let es: Vec<usize> = [2usize, 3, 4, 6, 8, 12].iter().map(|&m| gate * m / 2).collect();
    let mk_f = |ef: usize| { let mut s = p.searcher_plain(ef); s.with_rerank_factor(rr); s };
    let eval_g = |hr: bool, ef: usize| -> (f64, f64, [f64; COST_FEATS]) {
        let mut h = 0usize;
        let mut s = if hr { mk(ef, true) } else { mk_f(ef) };
        for (ci, &qi) in qids.iter().enumerate() {
            let q = &base[qi * dim..(qi + 1) * dim];
            let r = p.run_auto(&mut s, q, k + 1);
            h += r.iter().filter(|x| x.0 as usize != qi).take(k)
                .filter(|x| crate::distance::l2_simd(q, &base[x.0 as usize * dim..(x.0 as usize + 1) * dim]) <= thr[ci]).count();
        }
        // 计数遍（同 HR 门 / SDX）：novis 关，只取特征，不影响召回
        let nv = crate::graph::vamana::novis_mode(); crate::graph::vamana::set_novis(0);
        let mut s = if hr { mk(ef, true) } else { mk_f(ef) }; let mut fs = [0f64; COST_FEATS];
        for &qi in &qids { let q = &base[qi * dim..(qi + 1) * dim]; let _ = p.run_auto(&mut s, q, k + 1);
            let f = CostModel::feats(&s, k + 1, dim, if hr { nl_hr } else { 0 }); for i in 0..COST_FEATS { fs[i] += f[i] / nc as f64; } }
        crate::graph::vamana::set_novis(nv);
        (h as f64 / (nc * k) as f64, cm.cost(&fs) * 1e-3, fs)
    };
    let tim_g = |hr: bool, ef: usize| -> f64 {
        let mut s = if hr { mk(ef, true) } else { mk_f(ef) }; let mut sink = 0usize;
        let t = Instant::now();
        for &qi in &qids { let q = &base[qi * dim..(qi + 1) * dim]; sink += p.run_auto(&mut s, q, k + 1).len(); }
        let el = t.elapsed().as_secs_f64(); std::hint::black_box(sink);
        el * 1e6 / nc as f64
    };
    let eh: Vec<(f64, f64, [f64; COST_FEATS])> = es.iter().map(|&e| eval_g(true, e)).collect();
    let ef_: Vec<(f64, f64, [f64; COST_FEATS])> = es.iter().map(|&e| eval_g(false, e)).collect();
    let hr_r: Vec<f64> = eh.iter().map(|x| x.0).collect();
    let f_r: Vec<f64> = ef_.iter().map(|x| x.0).collect();
    let mut hr_t: Vec<f64> = eh.iter().map(|x| x.1).collect();
    let mut f_t: Vec<f64> = ef_.iter().map(|x| x.1).collect();
    if timed || dump {
        let (mut th, mut tf) = (vec![f64::MAX; es.len()], vec![f64::MAX; es.len()]);
        for rd in 0..rounds {
            let idx: Vec<usize> = if rd % 2 == 0 { (0..es.len()).collect() } else { (0..es.len()).rev().collect() };
            for &i in &idx { th[i] = th[i].min(tim_g(true, es[i])); tf[i] = tf[i].min(tim_g(false, es[i])); }
        }
        if dump {
            for (i, &e) in es.iter().enumerate() {
                eprintln!("R43 CALDUMP h210 dim={dim} hr ef={e} us={:.3} model={:.3} feats={}", th[i], hr_t[i], fmt_feats(&eh[i].2));
                eprintln!("R43 CALDUMP h210 dim={dim} f rr={rr} ef={e} us={:.3} model={:.3} feats={}", tf[i], f_t[i], fmt_feats(&ef_[i].2));
            }
        }
        if timed { hr_t = th; f_t = tf; }
    }
    let margin: f64 = std::env::var("RAVEN_H210_MARGIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0.95);
    let hr_at = |r: f64| -> Option<f64> {
        let mut best_r = 0f64; let mut pts: Vec<(f64, f64)> = Vec::new();
        for i in 0..es.len() { if hr_r[i] > best_r { best_r = hr_r[i]; pts.push((hr_r[i], hr_t[i])); } }
        if pts.is_empty() || r > pts.last().unwrap().0 { return None; }
        if r <= pts[0].0 { return Some(pts[0].1); }
        for w in pts.windows(2) { let ((r0, t0), (r1, t1)) = (w[0], w[1]);
            if r <= r1 { let f = (r - r0) / (r1 - r0); return Some((t0.ln() * (1.0 - f) + t1.ln() * f).exp()); } }
        None
    };
    let mut fw = Vec::new(); let mut m2 = String::new();
    for i in 0..es.len() {
        let th = hr_at(f_r[i]); let w = match th { None => true, Some(t) => f_t[i] <= margin * t };
        fw.push(w);
        m2 += &format!(" ef{}: hr {:.4}/{:.1}us f {:.4}/{:.1}us{}", es[i], hr_r[i], hr_t[i], f_r[i], f_t[i], if w { " WIN" } else { "" });
    }
    let mut esw = 0usize;
    for i in (0..es.len()).rev() { if fw[i] { esw = es[i]; } else { break; } }
    let out = if esw > 0 { Some((esw, rr)) } else { None };
    eprintln!("R99 H210c calib ({}, rr {rr}, margin {margin}, {:.1}s):{m2} -> {}", if timed { "timed" } else { "cost model" }, t1.elapsed().as_secs_f64(), match out { Some((e, _)) => format!("switch ef {e}"), None => "off".into() });
    (gate, out)
}


/// LOO 标定查询（seed 33 抽 nc 个库内点；真值 = 去掉自身后的第 k 名距离，并列容差）。与 R33 HR 门原代码逐位相同；
/// 结果缓存在 Prepared.loo（同 k、nc 时复用），HR 门 / H210c / LPRR 标定共用一次暴力真值。
#[cold] #[inline(never)]
pub fn loo_set(p: &Prepared, dim: usize, k: usize, nc: usize) -> (Vec<usize>, Vec<f32>) {
    use rand::RngCore;
    use rayon::prelude::*;
    if let Some((kk, nn, q, t)) = p.loo.get() { if *kk == k && *nn == nc { return (q.clone(), t.clone()); } }
    let n = p.graph.len();
    let base = &p.vectors;
    let mut rng = ChaCha8Rng::seed_from(33);
    let qids: Vec<usize> = (0..nc).map(|_| (rng.next_u64() % n as u64) as usize).collect();
    let thr: Vec<f32> = qids.par_iter().map(|&qi| {
        let q = &base[qi * dim..(qi + 1) * dim];
        let mut top: Vec<f32> = Vec::with_capacity(k + 2);
        for j in 0..n {
            if j == qi { continue; }
            let d = crate::distance::l2_simd(q, &base[j * dim..(j + 1) * dim]);
            if top.len() < k { top.push(d); top.sort_by(|a, b| a.total_cmp(b)); }
            else if d < top[k - 1] { top[k - 1] = d; top.sort_by(|a, b| a.total_cmp(b)); }
        }
        top[k - 1] * (1.0 + 1e-5) + 1e-6
    }).collect();
    let _ = p.loo.set((k, nc, qids.clone(), thr.clone()));
    (qids, thr)
}

/// 规则 1（LPRR 宽精排级联自动标定）：LP 导航 + 全维码 + ADQ 时，在 HR 门 / H210c 同一批 LOO 查询（seed 33，nc 缺省 500）上，
/// ef 网格 k×{1,1.2,1.5,2,2.5,3,4,6,8,10} 逐点比较 关 / z0 / z1 / z2 四档（[`LprrCfg::arm`]）的 (召回, 计数代价)。
/// 档位在网格点 e 判赢 = 代价 ≤ margin（0.95）× 关档在同召回处的插值代价（关档到不了该召回时与关档最高召回点比），
/// 且召回不低于关档同 ef 召回 − eps（0.002，高 ef 段 maxrec 下降时自动关）。每点取比值最小的赢档，无赢档 = 关。
/// 全网格都关 → 返回空（计划与旧版逐位相同）。不看数据集名，只看数据决定的触发条件与标定结果。
#[cold] #[inline(never)]
pub fn calibrate_lprr(p: &Prepared, dim: usize, o: &PipelineOpts) -> Vec<(usize, u8)> {
    use crate::graph::vamana::adq::LprrCfg;
    let t0 = Instant::now();
    let n = p.graph.len();
    let nc: usize = std::env::var("RAVEN_LPRR_CALN").ok().and_then(|v| v.parse().ok()).unwrap_or(500).min(n);
    let k = o.k.max(1);
    let (qids, thr) = loo_set(p, dim, k, nc);
    let t_loo = t0.elapsed().as_secs_f64();
    let base = &p.vectors;
    let f = p.sq4_full.as_ref().expect("lprr needs full codes");
    let cm = CostModel::platform();
    let arms: Vec<u8> = std::env::var("RAVEN_LPRR_ARMS").ok().map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).collect()).unwrap_or(vec![1, 2, 3]);
    let mk = |ef: usize, arm: u8| { let mut s = p.searcher_lp(ef); if let Some(c) = LprrCfg::arm(arm) { s.with_lprr(f, &p.perm_full, c); } s };
    let eval = |ef: usize, arm: u8| -> (f64, f64) {
        let mut s = mk(ef, arm); let mut h = 0usize;
        for (ci, &qi) in qids.iter().enumerate() {
            let q = &base[qi * dim..(qi + 1) * dim];
            let r = p.run_auto(&mut s, q, k + 1);
            h += r.iter().filter(|x| x.0 as usize != qi).take(k)
                .filter(|x| crate::distance::l2_simd(q, &base[x.0 as usize * dim..(x.0 as usize + 1) * dim]) <= thr[ci]).count();
        }
        let nv = crate::graph::vamana::novis_mode(); crate::graph::vamana::set_novis(0);
        let mut s = mk(ef, arm); let mut fs = [0f64; COST_FEATS];
        for &qi in &qids { let q = &base[qi * dim..(qi + 1) * dim]; let _ = p.run_auto(&mut s, q, k + 1);
            let ft = CostModel::feats(&s, k + 1, dim, 0); for i in 0..COST_FEATS { fs[i] += ft[i] / nc as f64; } }
        crate::graph::vamana::set_novis(nv);
        (h as f64 / (nc * k) as f64, cm.cost(&fs) * 1e-3)
    };
    let efs: Vec<usize> = [10usize, 12, 15, 20, 25, 30, 40, 60, 80, 100].iter().map(|&m| (m * k + 9) / 10).collect();
    let off: Vec<(f64, f64)> = efs.iter().map(|&e| eval(e, 0)).collect();
    let res: Vec<Vec<(f64, f64)>> = arms.iter().map(|&a| efs.iter().map(|&e| eval(e, a)).collect()).collect();
    // 关档：召回单调化，代价按召回单调化（更高召回的代价不低于更低召回）
    let mut orr: Vec<f64> = Vec::new(); let mut m = 0f64; for x in &off { m = m.max(x.0); orr.push(m); }
    let mut otm: Vec<f64> = off.iter().map(|x| x.1).collect(); for i in (0..otm.len().saturating_sub(1)).rev() { otm[i] = otm[i].min(otm[i + 1]); }
    let off_at = |r: f64| -> Option<f64> {
        if r <= orr[0] { return Some(otm[0]); }
        for i in 1..efs.len() { if r <= orr[i] { let fr = if orr[i] > orr[i - 1] { (r - orr[i - 1]) / (orr[i] - orr[i - 1]) } else { 1.0 };
            return Some((otm[i - 1].ln() + fr * (otm[i].ln() - otm[i - 1].ln())).exp()); } }
        None
    };
    let margin: f64 = std::env::var("RAVEN_LPRR_MARGIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0.95);
    let eps: f64 = std::env::var("RAVEN_LPRR_EPS").ok().and_then(|v| v.parse().ok()).unwrap_or(0.002);
    let mut plan: Vec<(usize, u8)> = Vec::new(); let mut msg = String::new();
    for i in 0..efs.len() {
        msg += &format!(" ef{}: off {:.4}/{:.1}us", efs[i], off[i].0, off[i].1);
        let mut best = (0u8, 1.0f64);
        for (ai, &a) in arms.iter().enumerate() {
            let (r, c) = res[ai][i];
            let ratio = match off_at(r) { Some(t) => c / t, None => c / otm[otm.len() - 1] };
            let ok = r >= off[i].0 - eps && ratio <= margin;
            msg += &format!(" z{} {:.4}/{:.1}us{}", a - 1, r, c, if ok { "W" } else { "" });
            if ok && ratio < best.1 { best = (a, ratio); }
        }
        plan.push((efs[i], best.0));
    }
    let on = plan.iter().any(|x| x.1 != 0);
    eprintln!("auto LPRR calib (cost model, {nc} LOO q, k={k}, margin {margin}, eps {eps}, loo {t_loo:.1}s, {:.1}s):{msg} -> {}", t0.elapsed().as_secs_f64(),
              if on { plan.iter().map(|x| format!("{}:{}", x.0, if x.1 == 0 { "off".into() } else { format!("z{}", x.1 - 1) })).collect::<Vec<_>>().join(",") } else { "off".into() });
    if on { plan } else { Vec::new() }
}

/// DPC 标定（原创“双投影码 ef 计划”）：sd-auto 同一批中点查询（sdcal 缓存）+ 计数代价（novis 关计数遍 × CostModel），
/// 主段 A = plain_with(ef, sd, lpx)（截断主段的现行服务路径），候选 B = LP128 码（searcher_lo，同 sd）。
/// A 网格 ef = k·{1.0,1.1,…,3.0}（有 SDX 时只取 ≤ SDX ef_max 的点，其上不走主段），召回 ≤ RAVEN_DPC_RECALL（缺省 0.92）的点从低到高逐点判：
/// B 在 A 召回处（B 曲线单调化后按召回插值 ef、按 ln 代价插值）的代价 ≤ RAVEN_DPC_MARGIN（0.95）× A 代价才算赢；
/// 从首点起连续赢的最后一点为 ef_max；首点即负 → None。只用计数，确定。RAVEN_DPC=0 整体关（不建码、不标定）。
#[cold] #[inline(never)]
pub fn calibrate_dpc(p: &Prepared, dim: usize, o: &PipelineOpts) -> Option<DpcPlan> {
    p.sq4_lo.as_ref()?;
    let t0 = Instant::now();
    let n = p.graph.len();
    let (nc, k) = (o.sd_calib_n.min(n), o.k.max(1));
    let base = &p.vectors;
    let cal = p.sdcal.get_or_init(|| { let (a, b) = sdcal_compute(p, dim, nc, k); (nc, k, a, b) });
    let own;
    let (qv, thr): (&Vec<f32>, &Vec<f64>) = if cal.0 == nc && cal.1 == k { (&cal.2, &cal.3) } else { own = sdcal_compute(p, dim, nc, k); (&own.0, &own.1) };
    let cm = CostModel::platform();
    let eval = |lo: bool, ef: usize| -> (f64, f64) {
        let mk = || if lo { p.searcher_lo(ef, p.sd) } else { p.plain_with(ef, p.sd, p.lpx.as_ref()) };
        let mut s = mk(); let mut hit = 0usize;
        for ci in 0..nc {
            let q = &qv[ci * dim..(ci + 1) * dim];
            hit += p.run_sq4(&mut s, q, k).iter().take(k).filter(|x| l2(q, &base[x.0 as usize * dim..(x.0 as usize + 1) * dim]) <= thr[ci]).count();
        }
        let nv = crate::graph::vamana::novis_mode(); crate::graph::vamana::set_novis(0);
        let mut s = mk(); let mut c = 0f64;
        for ci in 0..nc { let q = &qv[ci * dim..(ci + 1) * dim]; let _ = p.run_sq4(&mut s, q, k); c += cm.cost(&CostModel::feats(&s, k, dim, 0)); }
        crate::graph::vamana::set_novis(nv);
        (hit as f64 / (nc * k) as f64, c * 1e-9 / nc as f64 * 1e3)
    };
    let target: f64 = std::env::var("RAVEN_DPC_RECALL").ok().and_then(|v| v.parse().ok()).unwrap_or(0.92);
    let margin: f64 = std::env::var("RAVEN_DPC_MARGIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0.95);
    let emax = match &p.sdx { Some(x) if x.ef_max != usize::MAX => x.ef_max, _ => usize::MAX };
    let mut efa: Vec<usize> = [10usize, 11, 12, 13, 14, 15, 17, 20, 25, 30].iter().map(|&m| (m * k + 9) / 10).filter(|&e| e <= emax).collect();
    efa.dedup();
    let mut efb: Vec<usize> = [10usize, 12, 14, 16, 18, 20, 23, 26, 30, 35, 40, 50, 60].iter().map(|&m| (m * k + 9) / 10).collect();
    efb.dedup();
    let mut a: Vec<(usize, f64, f64)> = Vec::new();
    for &e in &efa { let (r, c) = eval(false, e); a.push((e, r, c)); if r > target { break; } }
    let b: Vec<(usize, f64, f64)> = efb.iter().map(|&e| { let (r, c) = eval(true, e); (e, r, c) }).collect();
    // B：召回单调化（累计最大），代价按召回单调化（后缀最小）
    let mut br: Vec<f64> = Vec::new(); let mut m = 0f64; for x in &b { m = m.max(x.1); br.push(m); }
    let mut bc: Vec<f64> = b.iter().map(|x| x.2).collect(); for i in (0..bc.len().saturating_sub(1)).rev() { bc[i] = bc[i].min(bc[i + 1]); }
    let at = |r: f64| -> Option<(usize, f64)> {
        if r <= br[0] { return Some((b[0].0, bc[0])); }
        for i in 1..b.len() { if r <= br[i] {
            let f = if br[i] > br[i - 1] { (r - br[i - 1]) / (br[i] - br[i - 1]) } else { 1.0 };
            let e = (b[i - 1].0 as f64 + f * (b[i].0 as f64 - b[i - 1].0 as f64)).ceil() as usize;
            return Some((e, (bc[i - 1].ln() + f * (bc[i].ln() - bc[i - 1].ln())).exp())); } }
        None
    };
    let mut pairs: Vec<(usize, usize)> = Vec::new(); let mut msg = String::new();
    for &(e, r, c) in &a {
        if r > target { msg += &format!(" A ef{e} {r:.4}>target"); break; }
        match at(r) {
            Some((eb, cb)) => { let w = cb <= margin * c; msg += &format!(" A ef{e} {r:.4}/{c:.4} B ef{eb} {cb:.4} ({:.3}){}", cb / c, if w { "W" } else { "L" }); if !w { break; } pairs.push((e, eb.max(k))); }
            None => { msg += &format!(" A ef{e} {r:.4} B<recall"); break; }
        }
    }
    let plan = if pairs.is_empty() { None } else { Some(DpcPlan { ef_max: pairs[pairs.len() - 1].0, pairs }) };
    eprintln!("auto DPC calib (target {target}, margin {margin}, {nc} mid q, k={k}, sd {}, {:.1}s): B grid {} |{msg} -> {}", p.sd, t0.elapsed().as_secs_f64(),
              b.iter().map(|x| format!("ef{}={:.4}/{:.4}", x.0, x.1, x.2)).collect::<Vec<_>>().join(" "),
              match &plan { Some(d) => format!("LP128 for ef <= {}", d.ef_max), None => "off (LP128 code dropped)".into() });
    plan
}

/// LWP（低 ef 宽精排池）标定。只用构建期量与计数（无数据集名、不计时）：sd-auto 同一批中点查询（sdcal 缓存，seed 7）
/// + 计数代价（novis 关计数遍 × CostModel，加宽池的插入/精排行按加宽后容量计）。A = 截断主段现行路径 plain_with(ef, sd, lpx)，
/// 网格 ef = k·{1.0,…,3.0}（有 SDX 时 ≤ ef_max），只看召回 ≤ RAVEN_LWP_RECALL（0.92）的点；B_f = 同 sd、导航 ef_b、池加宽 f，
/// f ∈ RAVEN_LWP_FS（缺省 0.25,0.5,1.0），ef_b 网格 = k·{0.5,…,2.0}（且加宽池 ≥ k）。B 在 A 召回处（召回单调化、按召回插值 ef、
/// ln 代价插值）代价 ≤ RAVEN_LWP_MARGIN（0.95）× A 才赢；首点起连续赢的点构成计划。各 f 中取连续赢点最多者，同数取平均比值小者，
/// 再同取小 f（全确定性）。无赢点 → None（PLAN、服务路径与旧版逐位相同）。
#[cold] #[inline(never)]
pub fn calibrate_lwp(p: &Prepared, dim: usize, o: &PipelineOpts) -> Option<LwpPlan> {
    let t0 = Instant::now();
    let n = p.graph.len();
    let (nc, k) = (o.sd_calib_n.min(n), o.k.max(1));
    let base = &p.vectors;
    let cal = p.sdcal.get_or_init(|| { let (a, b) = sdcal_compute(p, dim, nc, k); (nc, k, a, b) });
    let own;
    let (qv, thr): (&Vec<f32>, &Vec<f64>) = if cal.0 == nc && cal.1 == k { (&cal.2, &cal.3) } else { own = sdcal_compute(p, dim, nc, k); (&own.0, &own.1) };
    let cm = CostModel::platform();
    let eval = |f: f32, ef: usize| -> (f64, f64) {
        let mk = || { let mut s = p.plain_with(ef, p.sd, p.lpx.as_ref()); if f > 0.0 { s.with_pool_widen(f); } s };
        let mut s = mk(); let mut hit = 0usize;
        for ci in 0..nc {
            let q = &qv[ci * dim..(ci + 1) * dim];
            hit += p.run_sq4(&mut s, q, k).iter().take(k).filter(|x| l2(q, &base[x.0 as usize * dim..(x.0 as usize + 1) * dim]) <= thr[ci]).count();
        }
        let nv = crate::graph::vamana::novis_mode(); crate::graph::vamana::set_novis(0);
        let mut s = mk(); let mut c = 0f64;
        for ci in 0..nc { let q = &qv[ci * dim..(ci + 1) * dim]; let _ = p.run_sq4(&mut s, q, k); c += cm.cost(&CostModel::feats(&s, k, dim, 0)); }
        crate::graph::vamana::set_novis(nv);
        (hit as f64 / (nc * k) as f64, c * 1e-9 / nc as f64 * 1e3)
    };
    let target: f64 = std::env::var("RAVEN_LWP_RECALL").ok().and_then(|v| v.parse().ok()).unwrap_or(0.92);
    let margin: f64 = std::env::var("RAVEN_LWP_MARGIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0.95);
    let fs: Vec<f32> = std::env::var("RAVEN_LWP_FS").ok().map(|v| v.split(',').filter_map(|x| x.trim().parse().ok()).filter(|&x: &f32| x > 0.0).collect()).unwrap_or(vec![0.25, 0.5, 1.0]);
    let emax = match &p.sdx { Some(x) if x.ef_max != usize::MAX => x.ef_max, _ => usize::MAX };
    let mut efa: Vec<usize> = [10usize, 11, 12, 13, 14, 15, 17, 20, 25, 30].iter().map(|&m| (m * k + 9) / 10).filter(|&e| e <= emax).collect();
    efa.dedup();
    let mut a: Vec<(usize, f64, f64)> = Vec::new();
    for &e in &efa { let (r, c) = eval(0.0, e); a.push((e, r, c)); if r > target { break; } }
    let mut msg = String::new();
    let mut best: Option<(usize, f64, f32, Vec<(usize, usize)>)> = None;
    for &f in &fs {
        let lo = ((k as f64) / (1.0 + f as f64)).ceil() as usize;
        let mut efb: Vec<usize> = [5usize, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 20].iter().map(|&m| ((m * k + 9) / 10).max(lo)).collect();
        efb.dedup();
        let b: Vec<(usize, f64, f64)> = efb.iter().map(|&e| { let (r, c) = eval(f, e); (e, r, c) }).collect();
        let mut br: Vec<f64> = Vec::new(); let mut m = 0f64; for x in &b { m = m.max(x.1); br.push(m); }
        let mut bc: Vec<f64> = b.iter().map(|x| x.2).collect(); for i in (0..bc.len().saturating_sub(1)).rev() { bc[i] = bc[i].min(bc[i + 1]); }
        let at = |r: f64| -> Option<(usize, f64)> {
            if r <= br[0] { return Some((b[0].0, bc[0])); }
            for i in 1..b.len() { if r <= br[i] {
                let t = if br[i] > br[i - 1] { (r - br[i - 1]) / (br[i] - br[i - 1]) } else { 1.0 };
                let e = (b[i - 1].0 as f64 + t * (b[i].0 as f64 - b[i - 1].0 as f64)).ceil() as usize;
                return Some((e, (bc[i - 1].ln() + t * (bc[i].ln() - bc[i - 1].ln())).exp())); } }
            None
        };
        let mut pairs: Vec<(usize, usize)> = Vec::new(); let mut lr = 0f64;
        msg += &format!(" | f{f} B {}:", b.iter().map(|x| format!("ef{}={:.4}/{:.4}", x.0, x.1, x.2)).collect::<Vec<_>>().join(" "));
        for &(e, r, c) in &a {
            if r > target { msg += &format!(" A ef{e} {r:.4}>target"); break; }
            match at(r) {
                Some((eb, cb)) => { let w = cb <= margin * c; msg += &format!(" A ef{e} {r:.4}/{c:.4} B ef{eb} {cb:.4} ({:.3}){}", cb / c, if w { "W" } else { "L" }); if !w { break; } lr += (cb / c).ln(); pairs.push((e, eb.max(lo))); }
                None => { msg += &format!(" A ef{e} {r:.4} B<recall"); break; }
            }
        }
        if !pairs.is_empty() {
            let mr = lr / pairs.len() as f64;
            let better = match &best { None => true, Some((np, bm, _, _)) => pairs.len() > *np || (pairs.len() == *np && mr < *bm) };
            if better { best = Some((pairs.len(), mr, f, pairs)); }
        }
    }
    let plan = best.map(|(_, _, f, pairs)| LwpPlan { ef_max: pairs[pairs.len() - 1].0, f, pairs });
    eprintln!("auto LWP calib (target {target}, margin {margin}, {nc} mid q, k={k}, sd {}, {:.1}s):{msg} -> {}", p.sd, t0.elapsed().as_secs_f64(),
              match &plan { Some(w) => format!("widened pool f={} for ef <= {}", w.f, w.ef_max), None => "off".into() });
    plan
}

/// OOD 关截断段后低 ef 截断段（ef ≤ cap）的 sd。sd-auto 同一批中点查询 + 计数代价，目标召回 RAVEN_SDLO_RECALL（缺省 0.90，
/// = 评测最低档）；候选 = sd_cands 中非 0 者（含 PLAN sd）。标定时暂卸 SDX 计划（只量截断段自身，ef 不经 map）。
/// 最便宜者须 ≤ margin（RAVEN_SDLO_MARGIN 0.95）× PLAN sd 代价才取，否则 0（= 用 PLAN sd）。RAVEN_SDLO=<d> 钉值。
#[cold] #[inline(never)]
pub fn pick_sdlo(p: &mut Prepared, dim: usize, o: &PipelineOpts) -> usize {
    if let Some(v) = std::env::var("RAVEN_SDLO").ok().and_then(|v| v.parse::<usize>().ok()) { return if v == p.sd { 0 } else { v }; }
    let mut cands: Vec<usize> = Vec::new();
    for &c in o.sd_cands.iter().chain(std::iter::once(&p.sd)) { if c != 0 && !cands.contains(&c) { cands.push(c); } }
    cands.sort_unstable();
    if cands.len() < 2 { return 0; }
    let t0 = Instant::now();
    let target: f64 = std::env::var("RAVEN_SDLO_RECALL").ok().and_then(|v| v.parse().ok()).unwrap_or(0.90);
    let margin: f64 = std::env::var("RAVEN_SDLO_MARGIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0.95);
    let mut oo = o.clone(); oo.sd_cands = cands.clone(); oo.sd_calib_recall = target;
    let mut costs: Vec<(usize, usize, f64)> = Vec::new();
    let sx = p.sdx.take();
    let _ = calibrate_inner_c(p, dim, &oo, false, Some(&mut costs));
    p.sdx = sx;
    let cs = costs.iter().find(|x| x.0 == p.sd).map(|x| x.2);
    let best = costs.iter().fold(None::<(usize, usize, f64)>, |a, &x| match a { Some(b) if b.2 <= x.2 => Some(b), _ => Some(x) });
    let pick = match (best, cs) { (Some(b), Some(z)) if b.0 != p.sd && b.2 <= margin * z => b.0, (Some(b), None) => b.0, _ => 0 };
    eprintln!("auto SDLO calib (target {target}, margin {margin}, {:.1}s): {} -> low-ef trunc segment sd {}", t0.elapsed().as_secs_f64(),
              costs.iter().map(|x| format!("sd{}@ef{}={:.4}", x.0, x.1, x.2)).collect::<Vec<_>>().join(" "), if pick == 0 { p.sd } else { pick });
    pick
}

/// 规则 2（逐 ef 段 sd）：SDX 高 ef 段（ef > ef_max）原来固定走全度数（sd 0）。现在在 {候选中大于 sd 的截断度数, 0} 里
/// 用 sd-auto 同一套中点查询 + 计数代价，按高召回目标（RAVEN_SDX_SD_RECALL，缺省 0.995）各求到达该召回的最小 ef 与代价；
/// 截断度数须比 0 便宜 ≥5%（RAVEN_SDX_SD_MARGIN）才取，否则 0（= 旧行为）。RAVEN_SDX_SD=<d> 钉值。
#[cold] #[inline(never)]
pub fn pick_sdx_sd(p: &Prepared, dim: usize, o: &PipelineOpts) -> usize {
    if let Some(v) = std::env::var("RAVEN_SDX_SD").ok().and_then(|v| v.parse().ok()) { return v; }
    if std::env::var("RAVEN_SDX_SD_AUTO").map(|v| v == "0").unwrap_or(false) || p.sd == 0 { return 0; }
    let mut cands: Vec<usize> = o.sd_cands.iter().copied().filter(|&c| c > p.sd).collect();
    if cands.is_empty() { return 0; }
    cands.push(0);
    let t0 = Instant::now();
    let target: f64 = std::env::var("RAVEN_SDX_SD_RECALL").ok().and_then(|v| v.parse().ok()).unwrap_or(0.995);
    let margin: f64 = std::env::var("RAVEN_SDX_SD_MARGIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0.95);
    let mut oo = o.clone(); oo.sd_cands = cands.clone(); oo.sd_calib_recall = target;
    let mut costs: Vec<(usize, usize, f64)> = Vec::new();
    let _ = calibrate_inner_c(p, dim, &oo, false, Some(&mut costs));
    let c0 = costs.iter().find(|x| x.0 == 0).map(|x| x.2);
    let best = costs.iter().filter(|x| x.0 != 0).fold(None::<(usize, usize, f64)>, |a, &x| match a { Some(b) if b.2 <= x.2 => Some(b), _ => Some(x) });
    let pick = match (best, c0) { (Some(b), Some(z)) if b.2 <= margin * z => b.0, (Some(b), None) => b.0, _ => 0 };
    eprintln!("auto SDX-SD calib (target {target}, margin {margin}, {:.1}s): {} -> high-ef segment sd {pick}", t0.elapsed().as_secs_f64(),
              costs.iter().map(|x| format!("sd{}@ef{}={:.4}", x.0, x.1, x.2)).collect::<Vec<_>>().join(" "));
    pick
}

/// 规则 3：LPX 是否走多行 LP 码计数模型（整码预取、非 RAVEN_CAL=time/model、LP 码 > 1 行；RAVEN_LPX_MULTI=time 退回逐 ef 计时）
#[cold] #[inline(never)]
pub fn lpx_multi_model(p: &Prepared, dim: usize) -> bool {
    let cl = (dim / 2).div_ceil(64); let pf = crate::graph::vamana::PF_LINES.load(std::sync::atomic::Ordering::Relaxed);
    let full_pf = cl >= 4 && (pf == usize::MAX || pf >= cl);
    let (timed0, _) = cal_mode();
    let model_forced = std::env::var("RAVEN_CAL").map(|v| v == "model").unwrap_or(false);
    full_pf && !timed0 && !model_forced && p.proj_m * 4 / 8 > 64 && std::env::var("RAVEN_LPX_MULTI").map(|v| v != "time").unwrap_or(true)
}

/// 规则 3：构建期 κ 微基准。沿图邻接随机游走（每跳取一行邻居 = 一批，先整码预取再逐个 ADQ 打分，同搜索的访问形态），
/// 分别对 LP 码与全维码测每次访问耗时，κ = (t_LP / LP 码行) / (t_全维 / 全维码行)，取 0.05 网格、钳到 [1, 3]。
/// 降噪：原版 2^18 次访问 × 9 轮取最小（共 0.05 s）两进程测得 raw 1.616 / 1.448（LP 每访问 5.56 vs 4.98 ns）。
/// 现为 2^21 次访问（游走覆盖更多节点/页，减小页放置对单次测量的影响），11 轮 LP/全维成对交错，逐轮算比值取中位数
/// （成对比值抵消轮间频率/邻居负载漂移，中位数不受单轮尖峰影响）；约 0.5 s，只在多行 LP 码集上跑一次。
/// 只做一次（不逐 ef 计时），所以 LPX 判定在计数模型下确定；κ 记进 PLAN（lpxk=）。
#[cold] #[inline(never)]
pub fn lpx_kappa_bench(p: &Prepared, dim: usize) -> (f64, f64) {
    use rand::RngCore;
    let t0 = Instant::now();
    let f = p.sq4_full.as_ref().unwrap(); let l = &p.sq4;
    let n = p.graph.len(); let base = &p.vectors;
    let q: Vec<f32> = (0..dim).map(|d| 0.5 * (base[d] + base[(n / 2) * dim + d])).collect();
    let (pm, m) = (&l.params.proj, l.dim);
    let qp: Vec<f32> = (0..m).map(|j| dot_f32(&pm[j * dim..(j + 1) * dim], &q)).collect();
    let mut ql = Vec::new(); l.params.encode_adq_into(&qp, l.code_bytes, &mut ql);
    let qpf: Vec<f32> = if p.perm_full.is_empty() { q.clone() } else { p.perm_full.iter().map(|&d| q[d]).collect() };
    let mut qf = Vec::new(); f.params.encode_adq_into(&qpf, f.code_bytes, &mut qf);
    let mut rng = ChaCha8Rng::seed_from(259);
    let mut ids: Vec<u32> = Vec::with_capacity((1 << 21) + 256);
    let mut bounds: Vec<usize> = Vec::new();
    let mut u = (rng.next_u64() % n as u64) as u32; let mut steps = 0usize;
    while ids.len() < (1 << 21) {
        // 每 64 跳重开一条游走（模拟一次查询的局部性），遇孤点也重开
        if steps % 64 == 63 { u = (rng.next_u64() % n as u64) as u32; }
        steps += 1;
        let nb = p.graph.neighbors(u);
        if nb.is_empty() { u = (rng.next_u64() % n as u64) as u32; continue; }
        ids.extend_from_slice(nb); bounds.push(ids.len());
        u = nb[(rng.next_u64() as usize) % nb.len()];
    }
    let run = |ds: &SQ4Dataset, qc: &[u8]| -> f64 {
        let nl = ds.code_bytes.div_ceil(64);
        let t = Instant::now(); let mut acc = 0f32; let mut s0 = 0usize;
        for &e in &bounds {
            let b = &ids[s0..e];
            for &id in b { let ptr = ds.code(id as usize).as_ptr(); for li in 0..nl { unsafe { crate::arch::prefetch_l1(ptr.add(li * 64) as *const i8); } } }
            for &id in b { acc += crate::quant::sq4::adq_dist(qc, ds.code(id as usize)); }
            s0 = e;
        }
        std::hint::black_box(acc);
        t.elapsed().as_secs_f64() * 1e9 / ids.len() as f64
    };
    let (ll, lf) = (l.code_bytes as f64 / 64.0, f.code_bytes as f64 / 64.0);
    let _ = run(l, &ql); let _ = run(f, &qf); // 预热（缺页/TLB）
    let (mut vl, mut vf, mut vr) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..11 {
        let (a, b) = if r % 2 == 0 { let a = run(l, &ql); (a, run(f, &qf)) } else { let b = run(f, &qf); (run(l, &ql), b) };
        vl.push(a); vf.push(b); vr.push((a / ll) / (b / lf));
    }
    let med = |v: &mut Vec<f64>| { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] };
    let (tl, tf, raw) = (med(&mut vl), med(&mut vf), med(&mut vr));
    // 死区：同进程 11 轮比值离散 ±5%（landmark 测试机 1.36–1.49），跨进程中位数仍可能跨 0.05 网格边界。
    // |raw − LPX_PF_KAPPA| ≤ 0.10（测量噪声量级）时取标定常数 1.45，PLAN 在“本机与常数标定机同类”时逐进程确定；
    // 只有明显偏离（Zen4 类需 κ<1.34、Zen5 ccnews 类需 κ>1.71）才用实测值（0.05 网格、钳 [1,3]）。
    let kap = if (raw - LPX_PF_KAPPA).abs() <= 0.10 { LPX_PF_KAPPA } else { ((raw / 0.05).round() * 0.05).clamp(1.0, 3.0) };
    eprintln!("auto LPX kappa bench: LP {}B {tl:.2} ns/acc, full {}B {tf:.2} ns/acc, raw median {raw:.3} (min {:.3} max {:.3} over 11 paired rounds, dead band 1.45±0.10) -> kappa {kap:.2} ({} acc, {:.2}s)", l.code_bytes, f.code_bytes, vr[0], vr[vr.len() - 1], ids.len(), t0.elapsed().as_secs_f64());
    (kap, raw)
}

/// R42 LPX 标定（不碰测试数据）：中点查询（库内点与随机图邻居的中点，精确 top-k），ef 网格 = k×{1,1.2,1.5,2,2.5,3,4,6,8,10}；
/// LP 码与全维码各测召回（一次）与耗时（5 轮交错取最小；1000 查询）。LP 网格点"赢" = 其耗时 ≤ 全维码在同召回处的插值耗时
/// （召回低于全维最小 ef 的召回时与全维最小 ef 的耗时比）。ef_max = 从最小 ef 起连续赢的最大网格 ef（首点即输 → 0，全部走全维；全网格都赢 → 无上限）。
/// RAVEN_LPX_EFMAX 覆盖 ef_max（仍做召回标定以得映射）。
#[cold] #[inline(never)] // R102 coldcal: prepare-time only, keep out of hot .text
pub fn calibrate_lpx(p: &Prepared, dim: usize, o: &PipelineOpts, sd: usize, margin_ovr: Option<f64>) -> LpxPlan {
    use rand::RngCore;
    use rayon::prelude::*;
    let t0 = Instant::now();
    let n = p.graph.len();
    let nc: usize = std::env::var("RAVEN_LPX_CALN").ok().and_then(|v| v.parse().ok()).unwrap_or(if n <= 200_000 { 1000 } else { 500 }).min(n);
    let k = o.k.max(1);
    let base = &p.vectors;
    let mut rng = ChaCha8Rng::seed_from(42);
    // 中点查询（库内点与随机图邻居的中点；与 sd 标定同法）：比留一库内点更接近测试查询难度，避免全维码召回在 1.0 饱和
    let mut qv: Vec<f32> = Vec::with_capacity(nc * dim);
    for _ in 0..nc {
        let qi = (rng.next_u64() % n as u64) as usize;
        let nb = p.graph.neighbors(qi as u32);
        let j = if nb.is_empty() { qi } else { nb[(rng.next_u64() as usize) % nb.len()] as usize };
        qv.extend((0..dim).map(|d| 0.5 * (base[qi * dim + d] + base[j * dim + d])));
    }
    let thr: Vec<f32> = (0..nc).into_par_iter().map(|ci| {
        let q = &qv[ci * dim..(ci + 1) * dim];
        let mut top: Vec<f32> = Vec::with_capacity(k + 2);
        for j in 0..n {
            let d = crate::distance::l2_simd(q, &base[j * dim..(j + 1) * dim]);
            if top.len() < k { top.push(d); if top.len() == k { top.sort_by(|a, b| a.total_cmp(b)); } }
            else if d < top[k - 1] { top[k - 1] = d; top.sort_by(|a, b| a.total_cmp(b)); }
        }
        if top.len() < k { top.sort_by(|a, b| a.total_cmp(b)); }
        top[top.len() - 1] * (1.0 + 1e-5) + 1e-6
    }).collect();
    let mk = |ef: usize, full: bool| { let mut s = if full { p.searcher_full(ef) } else { p.searcher_lp(ef) }; s.with_search_degree(sd); s };
    let feats_of = std::cell::RefCell::new(std::collections::HashMap::<(usize, bool), [f64; COST_FEATS]>::new());
    let recall_of = |ef: usize, full: bool| -> f64 {
        let mut s = mk(ef, full); let mut h = 0usize; let mut fs = [0f64; COST_FEATS];
        for ci in 0..nc {
            let q = &qv[ci * dim..(ci + 1) * dim];
            let r = p.run_auto(&mut s, q, k);
            h += r.iter().take(k)
                .filter(|x| crate::distance::l2_simd(q, &base[x.0 as usize * dim..(x.0 as usize + 1) * dim]) <= thr[ci]).count();
        }
        let nv = crate::graph::vamana::novis_mode(); crate::graph::vamana::set_novis(0);
        let mut s = mk(ef, full);
        for ci in 0..nc { let q = &qv[ci * dim..(ci + 1) * dim]; let _ = p.run_auto(&mut s, q, k);
            let f = CostModel::feats(&s, k, dim, 0); for i in 0..COST_FEATS { fs[i] += f[i] / nc as f64; } }
        crate::graph::vamana::set_novis(nv);
        feats_of.borrow_mut().insert((ef, full), fs);
        h as f64 / (nc * k) as f64
    };
    let time_of = |ef: usize, full: bool| -> f64 {
        let mut s = mk(ef, full); let mut sink = 0usize;
        let t = Instant::now();
        for ci in 0..nc { let q = &qv[ci * dim..(ci + 1) * dim]; sink += p.run_auto(&mut s, q, k).len(); }
        let el = t.elapsed().as_secs_f64(); std::hint::black_box(sink);
        el * 1e6 / nc as f64
    };
    let efs: Vec<usize> = [10usize, 12, 15, 20, 25, 30, 40, 60, 80, 100].iter().map(|&m| (m * k + 9) / 10).collect();
    let mono = |v: Vec<f64>| -> Vec<f64> { let mut m = 0f64; v.into_iter().map(|x| { m = m.max(x); m }).collect() };
    let lr = mono(efs.iter().map(|&e| recall_of(e, false)).collect());
    let fr = mono(efs.iter().map(|&e| recall_of(e, true)).collect());
    let rounds: usize = std::env::var("RAVEN_LPX_CALR").ok().and_then(|v| v.parse().ok()).unwrap_or(5).max(1);
    let (timed0, dump) = cal_mode();
    // R48d：全维码整码预取（≥4 行）后，R43-2 代价模型的"每码行"线性代价对全维码失真（fashion 全维实测 ≈ 模型 0.47×、LP ≈0.8×），
    // 单一 β 无法同时贴合 fashion/mnist/arxiv（β=0.08 mnist −20%，β=0.6 arxiv −30%）。LPX 判定改为默认计时（RAVEN_CAL=model 退回模型）。
    let full_pf = { let cl = (dim / 2).div_ceil(64); let p = crate::graph::vamana::PF_LINES.load(std::sync::atomic::Ordering::Relaxed); cl >= 4 && (p == usize::MAX || p >= cl) };
    let model_forced = std::env::var("RAVEN_CAL").map(|v| v == "model").unwrap_or(false);
    // R102 lpxdet：整码预取下不再默认计时（fashion 中点 ef30 处 LP/全维 计时比 0.91–1.0 随噪声翻转 → ef_max 25 / ∞ 逐进程随机，
    // 测试集上 25 在 @0.99 快 23–25%）。改为确定性"预取校正计数模型"（pf_model）：LP 模型代价 × κ（RAVEN_LPX_PFK，缺省 1.45）
    // 再与全维模型代价比，margin 缺省 0.95。κ 来自 测试机 fashion784 CALDUMP：全维 计时/模型 0.58–0.73、LP 0.77–0.86
    // （比值 ≈1.3–1.5；R48d 的 0.47×/0.8× 同向）。fashion：模型比 ef25 0.628、ef30 0.694 → ×1.45 = 0.91 W / 1.006 L → ef_max 25；
    // mnist（sd-auto 24 / sd0）模型比 ≤0.44 → 判定与计时相同。RAVEN_CAL=time 恢复计时；RAVEN_CAL=model 恢复 R43-2 纯模型（margin 0.85、无 κ）。
    // R102 coldcal/kappa：κ 与机器相关（arxiv-300k 同数据 Zen4 需 κ<1.34、Zen5 需 κ>1.52；ccnews Zen5 >1.71），
    // 只对单行 LP 码（proj_m·4/8 ≤ 64 B，即 m ≤ 128：fashion/mnist）用确定性 pf_model；多行 LP 码（m 192/256：
    // gist/landmark/arxiv/ccnews）退回 lpxdet 之前的缺省（整码预取下计时 + R49d 饱和）。
    let (mut pf_model, mut timed) = lpx_cal_kind(full_pf, timed0, model_forced, p.proj_m);
    // 规则 3：多行 LP 码 → 计数模型 × 构建期 κ（p.lpx_kappa 在 prepare 中按 lpx_multi_model 同一条件测得）
    if p.lpx_k3 { if full_pf && !timed0 && !model_forced { pf_model = true; timed = false; } }
    let cm = CostModel::platform();
    let fo = feats_of.borrow().clone();
    let mut lt: Vec<f64> = efs.iter().map(|&e| cm.cost(&fo[&(e, false)]) * 1e-3).collect();
    let mut ft: Vec<f64> = efs.iter().map(|&e| cm.cost(&fo[&(e, true)]) * 1e-3).collect();
    if timed || dump {
        let mut tl = vec![f64::MAX; efs.len()]; let mut tf = vec![f64::MAX; efs.len()];
        for rd in 0..rounds {
            let order: Vec<usize> = if rd % 2 == 0 { (0..efs.len()).collect() } else { (0..efs.len()).rev().collect() };
            for &i in &order { tl[i] = tl[i].min(time_of(efs[i], false)); tf[i] = tf[i].min(time_of(efs[i], true)); }
        }
        if dump {
            for (i, &e) in efs.iter().enumerate() {
                eprintln!("R43 CALDUMP lpx dim={dim} lp ef={e} us={:.3} model={:.3} feats={}", tl[i], lt[i], fmt_feats(&fo[&(e, false)]));
                eprintln!("R43 CALDUMP lpx dim={dim} full ef={e} us={:.3} model={:.3} feats={}", tf[i], ft[i], fmt_feats(&fo[&(e, true)]));
            }
        }
        if timed { lt = tl; ft = tf; }
    }
    // 全维码同召回耗时（耗时按召回单调化：更高召回的耗时不低于更低召回的）
    let mut ftm = ft.clone(); for i in (0..ftm.len().saturating_sub(1)).rev() { ftm[i] = ftm[i].min(ftm[i + 1]); }
    let full_t_at = |r: f64| -> Option<f64> {
        if r <= fr[0] { return Some(ftm[0]); }
        for i in 1..efs.len() { if r <= fr[i] { let f = if fr[i] > fr[i - 1] { (r - fr[i - 1]) / (fr[i] - fr[i - 1]) } else { 1.0 };
            return Some((ftm[i - 1].ln() + f * (ftm[i].ln() - ftm[i - 1].ln())).exp()); } }
        None
    };
    let fr_max = fr[fr.len() - 1];
    // R43-2：代价模型误差约 ±10%，模型模式下 LP 须便宜 ≥15% 才判赢（fashion ef80–100 处 LP/全维 ≈0.9 的边界点不再随噪声翻转）
    let margin: f64 = match margin_ovr { Some(m) => m, None => std::env::var("RAVEN_LPX_MARGIN").ok().and_then(|v| v.parse().ok()).unwrap_or(if timed { 1.0 } else if pf_model { LPX_PF_MARGIN } else { 0.85 }) };
    // 判定写成 κ 的函数（lt 只在计数模型下乘 κ；计时/κ=1 时与旧代码逐位同）。ef_max 对 κ 单调不增（κ 大 → LP 代价大 →
    // 每点 W 只会变 L，饱和点沿用 streak），所以 κ=1 与 κ=3（微基准钳位区间两端）判定相同 ⇒ 整个区间判定相同 ⇒ 不需测 κ。
    let decide = |pfk: f64| -> (usize, String) {
    let lt: Vec<f64> = if !timed && pfk != 1.0 { lt.iter().map(|x| x * pfk).collect() } else { lt.clone() };
    let mut ef_max = 0usize; let mut msg = String::new();
    let mut streak = true;
    for i in 0..efs.len() {
        // LP 判赢 = 耗时 ≤ 全维码同召回插值耗时 × RAVEN_LPX_MARGIN（默认 1.0，严格）；
        // LP 召回已达全维码网格最高召回且 ≥0.999（饱和、无区分力）时沿用前一判定
        // R49d：整码预取下默认计时判定时，LP 的 LOO 召回 ≥0.99 也视为饱和（LOO 下全维码比 LP 更早饱和，近 1 的召回差
        // 无区分力；测试机 mnist 计时 ef_max 曾在 20/25/30/∞ 间翻转，实测 ∞ 最优；R49b 的 10% 迟滞把 fashion 推到 25–30，弃用）
        let sat = lpx_sat(fr_max, lr[i], full_pf, model_forced);
        let w = if sat { streak } else { match full_t_at(lr[i]) { Some(t) => lt[i] <= margin * t, None => false } };
        msg += &format!(" ef{}: lp {:.4}/{:.0}us full {:.4}/{:.0}us{}", efs[i], lr[i], lt[i], fr[i], ft[i], if w { " W" } else { "" });
        if streak && w { ef_max = efs[i]; } else { streak = false; }
    }
    // 全网格都赢 → 不设上限（网格外不切换；否则 gist/mnist 这类 LP 全程占优的集在 ef>10k 时会被错误切回全维码）
    if streak { ef_max = usize::MAX; }
    (ef_max, msg)
    };
    let pfk_env: Option<f64> = std::env::var("RAVEN_LPX_PFK").ok().and_then(|v| v.parse().ok());
    let (pfk, (mut ef_max, msg)): (f64, (usize, String)) = if !pf_model { (1.0, decide(1.0)) }
        else if let Some(k) = pfk_env { (k, decide(k)) }
        else if p.lpx_k3 {
            let (lo, hi) = (decide(1.0), decide(3.0));
            if lo.0 == hi.0 { eprintln!("auto LPX kappa-robust (sd {sd}): ef_max same for kappa 1.0 and 3.0 -> no bench, no lpxk in PLAN"); (LPX_PF_KAPPA, decide(LPX_PF_KAPPA)) }
            else {
                // κ 敏感：判定默认取标定常数 κ=1.45（与机器计时无关 → 逐进程确定）。实测 κ 只在“明显站在翻转点另一侧”时覆盖：
                // κ_m/1.25 与 κ_m·1.25 两处判定相同（实测 ±25% 内不跨翻转点，远大于中位数跨进程漂移 ~10%）且不同于常数判定。
                // 覆盖时把 κ_m 记进 PLAN lpxk=（判定确实依赖本机计时）；否则 PLAN 不含 κ。
                let dc = decide(LPX_PF_KAPPA);
                // 诊断：判定第一次离开 κ=1 档的翻转点（二分，纯算术，确定）
                let kf = { let (mut x, mut y) = (1.0f64, 3.0f64); for _ in 0..20 { let m = 0.5 * (x + y); if decide(m).0 == lo.0 { x = m } else { y = m } } y };
                // κ 改为本段、本图上的整搜索实测 κ_eff = 中位数_ef[(t_LP/t_full)/(model_LP/model_full)]（同一批中点查询、
                // 同一 sd、LP 与全维交错计时、每点 KR 轮取最小）。它量的正是计数模型在本段漏掉的那个比值（hagnews sd32 段
                // 1.33/1.40、sd0 段 1.09/1.14，两进程差 ≤5%；微基准给 0.90–0.96，量的是内存系统效应而非整搜索代价）。
                // 只在 κ 敏感时测（κ 稳健的段不计时，PLAN 与旧码逐字同）。覆盖规则对称：κ_eff/B 与 κ_eff·B 判定相同且≠常数判定；
                // B = 1.08（> 2× 观测跨进程半幅）。PLAN 记的 lpxk 是确定值 flip/B 或 flip·B（覆盖方向），不含计时数 → 逐进程确定。
                // RAVEN_LPX_KMEAS=micro 退回旧的微基准行为（微基准 + BAND 1.25 + 有效域检查）。
                if std::env::var("RAVEN_LPX_KMEAS").map(|v| v != "micro").unwrap_or(true) {
                    let kr: usize = std::env::var("RAVEN_LPX_KR").ok().and_then(|v| v.parse().ok()).unwrap_or(3).max(1);
                    let tk = Instant::now();
                    let mut tl = vec![f64::MAX; efs.len()]; let mut tf = vec![f64::MAX; efs.len()];
                    for rd in 0..kr {
                        let order: Vec<usize> = if rd % 2 == 0 { (0..efs.len()).collect() } else { (0..efs.len()).rev().collect() };
                        for &i in &order { if rd % 2 == 0 { tl[i] = tl[i].min(time_of(efs[i], false)); tf[i] = tf[i].min(time_of(efs[i], true)); }
                                           else { tf[i] = tf[i].min(time_of(efs[i], true)); tl[i] = tl[i].min(time_of(efs[i], false)); } }
                    }
                    let mut ks: Vec<f64> = (0..efs.len()).filter(|&i| lt[i] > 0.0 && ft[i] > 0.0 && tf[i] > 0.0)
                        .map(|i| (tl[i] / tf[i]) / (lt[i] / ft[i])).collect();
                    ks.sort_by(|a, b| a.total_cmp(b));
                    let ke = if ks.is_empty() { LPX_PF_KAPPA } else { ks[ks.len() / 2].clamp(0.5, 4.0) };
                    let (a, b) = (decide(ke / LPX_KEFF_BAND).0, decide(ke * LPX_KEFF_BAND).0);
                    let ovr = a == b && a != dc.0;
                    eprintln!("auto LPX kappa-sensitive (sd {sd}): ef_max k1.0={} k3.0={} k1.45={} flip@{kf:.3} | whole-search kappa_eff {ke:.3} (per-ef {}; {kr} rounds, {:.1}s): k/{LPX_KEFF_BAND}={a} k*{LPX_KEFF_BAND}={b} -> {}",
                              lo.0, hi.0, dc.0, ks.iter().map(|x| format!("{x:.2}")).collect::<Vec<_>>().join(","), tk.elapsed().as_secs_f64(),
                              if ovr { "override (clearly other side of flip; lpxk = flip/B or flip*B in PLAN)" } else { "keep kappa 1.45 decision (no lpxk)" });
                    if ovr { let rep = if ke < kf { kf / LPX_KEFF_BAND } else { kf * LPX_KEFF_BAND }; let _ = p.lpx_kappa.set((rep * 100.0).round() / 100.0); (ke, decide(ke)) } else { (LPX_PF_KAPPA, dc) }
                } else {
                let (km, raw) = *p.lpx_kappa_meas.get_or_init(|| lpx_kappa_bench(p, dim));
                let (a, b) = (decide(km / LPX_KAPPA_BAND).0, decide(km * LPX_KAPPA_BAND).0);
                // 可信度检查：实测只在其 ±BAND 误差带整个落在微基准有效区间 [1,3] 内时才可用于覆盖（未钳位的 raw 中位数，
                // raw/BAND ≥ 1 且 raw·BAND ≤ 3）。raw 落到钳位下界附近（hagnews-1024 euclidean raw 0.90/0.96、ccnews 0.89–0.98、
                // celeba 0.85–0.91）= 测量出了模型有效域：同图同进程的整搜索计时/计数模型比给出 κ_eff≈1.22–1.38（hagnews sd32），
                // 微基准系统性偏低 ~30%。在常数 1.45、BAND 1.25 下该条件等价于“只允许向上覆盖”（向下覆盖需 raw<flip/1.25<1.16，
                // 与 raw≥1.25 矛盾），即偏低的测量永远不会把判定推向更多 LP 码。判定落回常数 1.45（确定、与计时无关）。
                let valid = raw / LPX_KAPPA_BAND >= 1.0 && raw * LPX_KAPPA_BAND <= 3.0;
                let ovr = valid && a == b && a != dc.0;
                eprintln!("auto LPX kappa-sensitive (sd {sd}): ef_max k1.0={} k3.0={} k1.45={} flip@{kf:.3} | measured kappa {km:.2} (raw {raw:.3}, band-in-range {valid}): k/{LPX_KAPPA_BAND}={a} k*{LPX_KAPPA_BAND}={b} -> {}", lo.0, hi.0, dc.0,
                          if ovr { "override (clearly other side of flip; lpxk in PLAN)" } else if a == b && a != dc.0 { "keep kappa 1.45 decision (no lpxk; measurement outside valid range, override refused)" } else { "keep kappa 1.45 decision (no lpxk)" });
                if ovr { let _ = p.lpx_kappa.set(km); (km, decide(km)) } else { (LPX_PF_KAPPA, dc) }
                }
            }
        } else { (LPX_PF_KAPPA, decide(LPX_PF_KAPPA)) };
    if let Some(v) = std::env::var("RAVEN_LPX_EFMAX").ok().and_then(|v| v.parse().ok()) { ef_max = v; }
    let mode = if timed && !timed0 { format!("timed default, LP m{} multi-line", p.proj_m) } else if timed { "timed".to_string() } else if pf_model { format!("pf count model k{pfk}") } else { "count model".to_string() };
    eprintln!("R42 LPX calib ({mode}, margin {margin}, sd {sd}, {nc} LOO q, k={k}, {:.1}s):{msg} -> ef_max {ef_max}", t0.elapsed().as_secs_f64());
    let mut pl = LpxPlan { ef_max, lp: efs.iter().cloned().zip(lr).collect(), full: efs.iter().cloned().zip(fr).collect(), scale: 1.0 };
    if ef_max > 0 && ef_max < usize::MAX { pl.scale = (pl.match_ef(ef_max, 1) as f64 / ef_max as f64).min(1.0); }
    if let Some(v) = std::env::var("RAVEN_LPX_SCALE").ok().and_then(|v| v.parse().ok()) { pl.scale = v; }
    eprintln!("R42 LPX plan: ef_max {} scale {:.3}", pl.ef_max, pl.scale);
    pl
}

/// R102 coldcal/kappa：LPX 标定方式 → (pf_model, timed)。
/// pf_model（确定性 κ 计数模型）只在整码预取、非 RAVEN_CAL=time/model、且 LP 码只占一行（proj_m·4/8 ≤ 64 B）时用；
/// 整码预取下其余情况（多行 LP 码，或 RAVEN_CAL=time）= 计时（lpxdet 之前的缺省）；RAVEN_CAL=model = 纯 R43-2 模型。
pub(crate) fn lpx_cal_kind(full_pf: bool, timed0: bool, model_forced: bool, proj_m: usize) -> (bool, bool) {
    let pf_model = full_pf && !timed0 && !model_forced && proj_m * 4 / 8 <= 64;
    let timed = timed0 || (full_pf && !model_forced && !pf_model);
    (pf_model, timed)
}
/// R49d 饱和判定（R102 kappa 修正）：全维码网格饱和，或整码预取下（RAVEN_CAL=model 除外）LP LOO 召回 ≥0.99。
/// 旧子句 `full_pf && !timed0` 使 RAVEN_CAL=time 关掉饱和、不等于 lpxdet 之前的缺省（fashion T1=30 即此伪影）。
pub(crate) fn lpx_sat(fr_max: f64, lr: f64, full_pf: bool, model_forced: bool) -> bool {
    (fr_max >= 0.999 && lr >= fr_max - 1e-9) || (full_pf && !model_forced && lr >= 0.99)
}

/// R102 lpxdet：整码预取（≥4 行）下 LPX 计数模型的 LP 代价校正 κ 与判赢 margin（见 calibrate_lpx）
pub const LPX_PF_KAPPA: f64 = 1.45;
/// 规则 3：实测 κ 覆盖常数判定所需的乘性余量（实测 ±25% 内判定不变才算“明显”）
pub const LPX_KAPPA_BAND: f64 = 1.25;
/// 规则 3：整搜索实测 κ_eff 的覆盖余量（hagnews 两进程 κ_eff 差 4–5%，B 取其 ~2 倍）
pub const LPX_KEFF_BAND: f64 = 1.08;
pub const LPX_PF_MARGIN: f64 = 0.95;

/// R43-3 KL 默认门槛（k ≥ 此值启用大 k 计划）：x86_64 50；aarch64 0（未在 ARM 验证，按 CHARTER 逐平台门控）
#[cfg(target_arch = "x86_64")]
pub const KL_DEFAULT: usize = 50;
#[cfg(not(target_arch = "x86_64"))]
pub const KL_DEFAULT: usize = 0;
/// R43 接力-3：KL 只在 dim ≥ RAVEN_HR_KL_MINDIM（默认 128）启用。测试机 GloVe-100 k=100 KL/R42 @0.95 三轮 +3.1/+2.9/+1.9%
/// 未过每轮 ≥+3% 门槛；VIBE glove-200（dim 200）三轮 +30…+233% 过。
pub fn kl_on(k: usize, dim: usize) -> bool {
    let kl: usize = std::env::var("RAVEN_HR_KL").ok().and_then(|v| v.parse().ok()).unwrap_or(KL_DEFAULT);
    let mind: usize = std::env::var("RAVEN_HR_KL_MINDIM").ok().and_then(|v| v.parse().ok()).unwrap_or(128);
    kl > 0 && k >= kl && dim >= mind
}

/// R33：构建 HR 模式索引（k-means 结果可缓存到 o.hr_cache；缓存按内部序保存中心与分配）
#[cold] #[inline(never)] // R102 coldcal: prepare-time only, keep out of hot .text
pub fn build_hr(vectors: &[f32], dim: usize, o: &PipelineOpts) -> crate::graph::cellconfirm::CellConfirm {
    use crate::graph::cellconfirm::*;
    let t = Instant::now();
    let n = vectors.len() / dim;
    let nl = std::env::var("RAVEN_HR_NL").ok().and_then(|v| v.parse().ok()).unwrap_or(if o.hr_nl > 0 { o.hr_nl } else { default_nl(n) });
    let mut params = HrParams::default();
    // R43-3 大 k 计划（KL，原创组合：IVF 主导映射 E=k、P=ef 单元 + 渐进门槛确认 PG + 单元连续 8-bit 幸存者过滤 C8）。
    // 只在 k ≥ RAVEN_HR_KL（默认 50）时启用；k < KL 时参数与 R42 完全相同（未启用档逐位一致）。环境变量仍可逐项覆盖。
    let large_k = kl_on(o.k, dim);
    if large_k { params.er = 0.05; params.pr = 1.0; params.pg = 1; params.c8 = 0.02; }
    let params = params.from_env();
    let cached = o.hr_cache.as_ref().and_then(|path| std::fs::read(path).ok()).filter(|b| b.len() == (nl * dim + n) * 4);
    let (c, a) = if let Some(b) = cached {
        (b[..nl * dim * 4].chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect::<Vec<f32>>(),
         b[nl * dim * 4..].chunks_exact(4).map(|x| u32::from_le_bytes(x.try_into().unwrap())).collect::<Vec<u32>>())
    } else {
        let (c, a) = kmeans(vectors, dim, nl, looks_normalized(vectors, dim));
        if let Some(path) = &o.hr_cache {
            let mut b: Vec<u8> = Vec::with_capacity((nl * dim + n) * 4);
            for x in &c { b.extend_from_slice(&x.to_le_bytes()); } for x in &a { b.extend_from_slice(&x.to_le_bytes()); }
            let _ = std::fs::write(path, &b);
        }
        (c, a)
    };
    let cc = CellConfirm::from_centroids(vectors, dim, &c, &a, params);
    eprintln!("R33 HR built NL={nl} {:?} {:.1} MB in {:.1}s", params, cc.bytes() as f64 / 1e6, t.elapsed().as_secs_f64());
    cc
}

/// H20v2: pick search_degree by timing each candidate at the smallest ef reaching the target
/// recall on midpoint queries (base point + random graph neighbour), never touching test data.
#[cold] #[inline(never)] // R102 coldcal: prepare-time only, keep out of hot .text
pub fn calibrate_sd(p: &Prepared, dim: usize, o: &PipelineOpts) -> usize {
    calibrate_inner(p, dim, o, false).0
}

#[cold] #[inline(never)] // R102 coldcal: prepare-time only, keep out of hot .text
pub fn calibrate_sd_po(p: &Prepared, dim: usize, o: &PipelineOpts) -> (usize, usize) {
    calibrate_inner(p, dim, o, true)
}

#[cold] #[inline(never)] // R102 coldcal: prepare-time only, keep out of hot .text
fn calibrate_inner(p: &Prepared, dim: usize, o: &PipelineOpts, do_po: bool) -> (usize, usize) { calibrate_inner_c(p, dim, o, do_po, None) }

/// sd-auto 中点查询（seed 7）与逐查询第 k 近距离阈值（逐位同于之前的内联代码）
#[cold] #[inline(never)]
fn sdcal_compute(p: &Prepared, dim: usize, nc: usize, k: usize) -> (Vec<f32>, Vec<f64>) {
    use rand::RngCore;
    let n = p.graph.len();
    let base = &p.vectors;
    let mut rng = ChaCha8Rng::seed_from(7);
    let mut qv: Vec<f32> = Vec::with_capacity(nc * dim);
    for _ in 0..nc {
        let qi = (rng.next_u64() % n as u64) as usize;
        let nb = p.graph.neighbors(qi as u32);
        let j = if nb.is_empty() { qi } else { nb[(rng.next_u64() as usize) % nb.len()] as usize };
        qv.extend((0..dim).map(|d| 0.5 * (base[qi * dim + d] + base[j * dim + d])));
    }
    let thr: Vec<f64> = (0..nc).map(|ci| {
        let q = &qv[ci * dim..(ci + 1) * dim];
        let mut top: Vec<f64> = Vec::with_capacity(k + 1);
        for j in 0..n {
            let d = l2(q, &base[j * dim..(j + 1) * dim]);
            if top.len() < k { top.push(d); top.sort_by(|a, b| a.total_cmp(b)); }
            else if d < top[k - 1] { top[k - 1] = d; top.sort_by(|a, b| a.total_cmp(b)); }
        }
        top[k - 1] * (1.0 + 1e-6) + 1e-9
    }).collect();
    (qv, thr)
}

#[cold] #[inline(never)]
fn calibrate_inner_c(p: &Prepared, dim: usize, o: &PipelineOpts, do_po: bool, mut costs: Option<&mut Vec<(usize, usize, f64)>>) -> (usize, usize) {
    use rand::RngCore;
    let t0 = Instant::now();
    let n = p.graph.len();
    let (nc, k) = (o.sd_calib_n.min(n), o.k);
    let base = &p.vectors;
    let cal = p.sdcal.get_or_init(|| { let (a, b) = sdcal_compute(p, dim, nc, k); (nc, k, a, b) });
    // 缓存键（nc, k）须一致（同一 Prepared 上各标定同一 o.sd_calib_n、o.k）；不一致时另算（不用缓存）
    let own;
    let (qv, thr): (&Vec<f32>, &Vec<f64>) = if cal.0 == nc && cal.1 == k { (&cal.2, &cal.3) } else { own = sdcal_compute(p, dim, nc, k); (&own.0, &own.1) };
    let eval_po = |sdv: usize, ef: usize, po: usize| -> (f64, f64) {
        let mut s = p.searcher(ef);
        s.with_search_degree(sdv);
        s.with_prefetch_offset(po);
        let (mut hit, mut best) = (0usize, f64::MAX);
        if !cal_mode().0 {
            // R43-2：确定性代价（召回一次 + novis 关计数遍）；RAVEN_CAL=time 恢复计时
            for ci in 0..nc {
                let q = &qv[ci * dim..(ci + 1) * dim];
                hit += p.run_sq4(&mut s, q, k).iter().take(k)
                    .filter(|x| l2(q, &base[x.0 as usize * dim..(x.0 as usize + 1) * dim]) <= thr[ci]).count();
            }
            let cm = CostModel::platform();
            let nv = crate::graph::vamana::novis_mode(); crate::graph::vamana::set_novis(0);
            let mut c = 0f64;
            for ci in 0..nc { let q = &qv[ci * dim..(ci + 1) * dim]; let _ = p.run_sq4(&mut s, q, k); c += cm.cost(&CostModel::feats(&s, k, dim, 0)); }
            crate::graph::vamana::set_novis(nv);
            return (hit as f64 / (nc * k) as f64, c * 1e-9);
        }
        for rep in 0..3 {
            let t = Instant::now();
            let mut h = 0usize;
            for ci in 0..nc {
                let q = &qv[ci * dim..(ci + 1) * dim];
                h += p.run_sq4(&mut s, q, k).iter().take(k)
                    .filter(|x| l2(q, &base[x.0 as usize * dim..(x.0 as usize + 1) * dim]) <= thr[ci]).count();
            }
            best = best.min(t.elapsed().as_secs_f64());
            if rep == 0 { hit = h; }
        }
        (hit as f64 / (nc * k) as f64, best)
    };
    let eval = |sdv: usize, ef: usize| eval_po(sdv, ef, p.po);
    let mut pick = (o.sd_cands.first().copied().unwrap_or(0), f64::MAX);
    let mut pick_ef = 0usize;
    for &c in &o.sd_cands {
        let (mut lo, mut hi) = (k, 4096usize);
        if eval(c, hi).0 < o.sd_calib_recall { continue; }
        while hi - lo > (lo / 16).max(2) {
            let mid = (lo + hi) / 2;
            if eval(c, mid).0 >= o.sd_calib_recall { hi = mid } else { lo = mid }
        }
        let tm = eval(c, hi).1;
        eprintln!("[pipeline] sd={c} ef={hi} t={tm:.4}s");
        if let Some(v) = costs.as_mut() { v.push((c, hi, tm)); }
        if tm < pick.1 { pick = (c, tm); pick_ef = hi; }
    }
    eprintln!("[pipeline] sd-auto picked {} in {:.1}s", pick.0, t0.elapsed().as_secs_f64());
    let mut po = p.po;
    if do_po && pick_ef > 0 {
        // 候选 po 交替计时 5 轮取各自最小值；仅当比默认快 ≥3% 才换（滞回，防噪声翻转）
        let cands: Vec<usize> = std::env::var("RAVEN_POAUTO_C").ok()
            .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect()).unwrap_or(vec![8, 16]);
        let mut best = vec![f64::MAX; cands.len()];
        let rounds: usize = std::env::var("RAVEN_POAUTO_R").ok().and_then(|v| v.parse().ok()).unwrap_or(5);
        let hyst: f64 = std::env::var("RAVEN_POAUTO_H").ok().and_then(|v| v.parse().ok()).unwrap_or(0.97);
        for _ in 0..rounds { for (i, &c) in cands.iter().enumerate() { best[i] = best[i].min(eval_po(pick.0, pick_ef, c).1); } }
        // H82：校准计时太短（SIFT ~5ms）噪声大；对每个 po 循环查询集直到 ≥100ms，取轮内最小
        let timed = |po: usize| -> f64 {
            let mut s = p.searcher(pick_ef);
            s.with_search_degree(pick.0);
            s.with_prefetch_offset(po);
            let t = Instant::now();
            let mut m = 0usize;
            while m == 0 || t.elapsed().as_secs_f64() < 0.1 {
                for ci in 0..nc { std::hint::black_box(p.run_sq4(&mut s, &qv[ci * dim..(ci + 1) * dim], k)); }
                m += 1;
            }
            t.elapsed().as_secs_f64() / m as f64
        };
        let mode = std::env::var("RAVEN_POAUTO_MODE").unwrap_or_else(|_| "cold".into());
        if mode == "long" {
            best = vec![f64::MAX; cands.len()];
            for _ in 0..rounds { for (i, &c) in cands.iter().enumerate() { best[i] = best[i].min(timed(c)); } }
        } else if mode == "cold" {
            // H85：反复跑同一小批查询会把访问到的节点焐热进缓存，压低预取差距。
            // 改为每轮用全新的中点查询（计时不需要真值），轮内两候选交替先后，取每轮比值中位数。
            let nt = 512usize;
            let mut rng2 = ChaCha8Rng::seed_from(11);
            let mut ratios: Vec<Vec<f64>> = vec![Vec::new(); cands.len()];
            let mut sum = vec![0f64; cands.len()];
            for r in 0..rounds.max(2) * 2 {
                let mut tq: Vec<f32> = Vec::with_capacity(nt * dim);
                for _ in 0..nt {
                    let qi = (rng2.next_u64() % n as u64) as usize;
                    let nb = p.graph.neighbors(qi as u32);
                    let j = if nb.is_empty() { qi } else { nb[(rng2.next_u64() as usize) % nb.len()] as usize };
                    tq.extend((0..dim).map(|d| 0.5 * (base[qi * dim + d] + base[j * dim + d])));
                }
                let half = nt / 2;
                let mut ts = vec![0f64; cands.len()];
                for (oi, i) in (0..cands.len()).enumerate() {
                    let i = if r % 2 == 0 { i } else { cands.len() - 1 - oi };
                    let mut s = p.searcher(pick_ef);
                    s.with_search_degree(pick.0);
                    s.with_prefetch_offset(cands[i]);
                    // 每个候选用各自不相交的一半查询，避免后跑者吃前者焐热的缓存
                    let off = if (i + r) % 2 == 0 { 0 } else { half };
                    let t = Instant::now();
                    for ci in off..off + half { std::hint::black_box(p.run_sq4(&mut s, &tq[ci * dim..(ci + 1) * dim], k)); }
                    ts[i] = t.elapsed().as_secs_f64();
                }
                let b = base_i0(&cands, p.po);
                for i in 0..cands.len() { ratios[i].push(ts[i] / ts[b]); sum[i] += ts[i]; }
            }
            best = ratios.iter_mut().map(|v| { v.sort_by(|a, b| a.total_cmp(b)); v[v.len() / 2] }).collect();
        }
        let base_i = cands.iter().position(|&c| c == p.po);
        let (bi, bt) = best.iter().enumerate().fold((0, f64::MAX), |a, (i, &t)| if t < a.1 { (i, t) } else { a });
        let base_t = base_i.map(|i| best[i]).unwrap_or(f64::MAX);
        if bt < base_t * hyst { po = cands[bi]; }
        eprintln!("[pipeline] po-auto: {:?} -> po={po}", cands.iter().zip(best.iter()).map(|(c, t)| format!("{c}:{t:.4}")).collect::<Vec<_>>());
    }
    (pick.0, po)
}

fn base_i0(c: &[usize], po: usize) -> usize { c.iter().position(|&x| x == po).unwrap_or(0) }

/// R37 LP：点积（编译器自动向量化）
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 16];
    let n = a.len().min(b.len());
    let (ca, cb) = (a[..n].chunks_exact(16), b[..n].chunks_exact(16));
    let (ra, rb) = (ca.remainder(), cb.remainder());
    for (x, y) in ca.zip(cb) { for i in 0..16 { acc[i] += x[i] * y[i]; } }
    let mut s: f32 = acc.iter().sum();
    for (x, y) in ra.iter().zip(rb) { s += x * y; }
    s
}

/// R97 H178：缓存行 LP 档选中时置位，prepare 据此不建 LPX 全维码。
pub static H178_NOLPX: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

fn load_lp(dim: usize) -> (Vec<f32>, usize) { load_lp_v(dim, &[], -1.0, 10) }

/// R37 LP：自动投影。RAVEN_LP=auto（或 =m 指定维数）时在库内由样本协方差的子空间迭代求前 m 主子空间，
/// 再乘随机正交阵均衡各维方差；门控：dim ≥ RAVEN_LP_MINDIM(256) 且前 m 维方差占比 ≥ RAVEN_LP_FRAC(0.90)。
/// R40：RAVEN_LP_GATE=fid 时改用"保真度门控"：构建期 LOO（库内样本作查询、子样本上精确 top-C 候选），
/// 比较 LP-m 码与全维 SQ4 码"真 top-k ∈ 近似 top-4k"的比例，相对保真度 ≥ RAVEN_LP_FIDTHR（默认 0.98；Python 校准：fashion LP128 0.9925、gist LP192 0.986、arxiv LP192 0.9925 开，nytimes ≤0.93 关）取最小 m。
/// 方差占比只是代理（VIBE arxiv-768：varfrac(256)=0.896 被 0.90 门槛误关，而 LP192 保真度 0.9925 与 fashion LP128 同档）。
#[cold] #[inline(never)] // R102 coldcal: prepare-time only, keep out of hot .text
fn load_lp_v(dim: usize, vectors: &[f32], clip: f32, k: usize) -> (Vec<f32>, usize) {
    H178_NOLPX.store(false, std::sync::atomic::Ordering::Relaxed);
    DPC_PROJ.lock().unwrap().clear();
    // 常规阶梯 m=128 的投影与方差占比（未过门时留作 LPCL 档的低 ef 候选码）
    let mut lo128: Option<(Vec<f32>, f64)> = None;
    // R41：x86_64 默认 RAVEN_LP=auto（方差占比门控；测试机 门控 (b)：fashion +35%、mnist +64…+87%、gist ≈3.7× @0.95；
    // dim<256 的集合与 nytimes 不进入，逐位不变）；aarch64 默认仍关。RAVEN_LP=0 可关。
    let lp_env = std::env::var("RAVEN_LP").ok().or_else(|| if cfg!(target_arch = "x86_64") && std::env::var("RAVEN_LP_M").is_err() { Some("auto".to_string()) } else { None });
    if let Some(v) = lp_env {
        if v != "0" && !vectors.is_empty() {
            let mind: usize = std::env::var("RAVEN_LP_MINDIM").ok().and_then(|x| x.parse().ok()).unwrap_or(256);
            // R42：阈值 0.90→0.88（arxiv-768 m=256 varfrac 0.896、码保真 0.991、测试机 实测 LP256 @0.95 ≈1.6× 被 0.90 误关；
            // 已测集合选择不变：fashion 0.928/mnist 0.937（m=128）、gist m=128 0.865 仍关→m=192 0.909；高召回段由 LPX 双码计划兜底）
            // R85-22：NER 开时全维 4 bit 码导航接近真 L2，LP 只在投影高保真时仍划算 → 阈值 0.90
            // （arxiv m=256 0.897 关：LP0+NER 对 GINGER 1.17×/1.07×；landmark m=256 0.917 开：LP0 ≈0.7× LP auto）。余量很窄，待复测。
            let ner_on = ner_enabled(dim);
            let fth: f64 = std::env::var("RAVEN_LP_FRAC").ok().and_then(|x| x.parse().ok()).unwrap_or(if ner_on { 0.90 } else { 0.88 });
            // auto：按 128→192→256 依次试，要求 m ≤ dim/3（导航码字节至少省 3×），取第一个方差占比过阈的
            let cands: Vec<usize> = if v == "auto" { vec![128, 192, 256] } else { vec![v.parse().unwrap_or(128)] };
            if dim >= mind {
                for m in cands {
                    if v == "auto" && m * 3 > dim { break; }
                    if m >= dim { break; }
                    let t = std::time::Instant::now();
                    let fid_gate = v == "auto" && std::env::var("RAVEN_LP_GATE").map(|g| g == "fid").unwrap_or(false);
                    if fid_gate {
                        let floor: f64 = std::env::var("RAVEN_LP_FIDFLOOR").ok().and_then(|x| x.parse().ok()).unwrap_or(0.70);
                        let thr: f64 = std::env::var("RAVEN_LP_FIDTHR").ok().and_then(|x| x.parse().ok()).unwrap_or(0.98);
                        let (p, frac) = lp_auto(vectors, dim, m);
                        if frac < floor { eprintln!("R40 LP fid-gate m={m} varfrac={frac:.3} < floor {floor} -> skip ({:.1}s)", t.elapsed().as_secs_f64()); continue; }
                        let (fl, ff) = lp_fidelity(vectors, dim, &p, m, clip, k);
                        let rel = if ff > 0.0 { fl / ff } else { 0.0 };
                        let on = rel >= thr;
                        eprintln!("R40 LP fid-gate m={m} varfrac={frac:.3} fid_lp={fl:.4} fid_full={ff:.4} rel={rel:.4} thr={thr} -> {} ({:.1}s)", if on { "ON" } else { "off" }, t.elapsed().as_secs_f64());
                        if on { return (p, m); }
                        continue;
                    }
                    let (p, frac) = lp_auto(vectors, dim, m);
                    // R97 H179 边界带：方差占比只是代理，|varfrac − 门| < RAVEN_LP_BAND（缺省 0.03）时不按代理硬切，
                    // 改由 R40 保真度（LOO：真 top-k ∈ 近似 top-4k，LP-m 码 / 全维码之比 ≥ RAVEN_LP_FIDTHR 0.98）裁决。
                    // 依据：celeba-2048 m=256 varfrac 0.902 vs 门 0.90（险过；落 LP=0 路径 @0.95 2901 vs LP256 5143 QPS），
                    // arxiv-768 m=256 0.897（险关）。带外（landmark 0.917@门0.5、gist/fashion/mnist、dim<256 集）判定与旧规则逐位相同。
                    let band: f64 = std::env::var("RAVEN_LP_BAND").ok().and_then(|x| x.parse().ok()).unwrap_or(0.03);
                    let on = if band > 0.0 && (frac - fth).abs() < band {
                        let thr: f64 = std::env::var("RAVEN_LP_FIDTHR").ok().and_then(|x| x.parse().ok()).unwrap_or(0.98);
                        let (fl, ff) = lp_fidelity(vectors, dim, &p, m, clip, k);
                        let rel = if ff > 0.0 { fl / ff } else { 0.0 };
                        eprintln!("R97 LP band m={m} varfrac={frac:.3} thr={fth}±{band} -> fid_lp={fl:.4} fid_full={ff:.4} rel={rel:.4} thr={thr}");
                        rel >= thr
                    } else { frac >= fth };
                    eprintln!("R37 LP auto m={m} varfrac={frac:.3} thr={fth} -> {} ({:.1}s)", if on { "ON" } else { "off" }, t.elapsed().as_secs_f64());
                    if on { return (p, m); }
                    if m == 128 && v == "auto" { lo128 = Some((p, frac)); }
                }
            }
            // R97 H178：缓存行 LP 档（x86 auto 缺省开，RAVEN_LPCL=0 关）。常规阶梯（m ≤ dim/3）全部未开时，
            // 再试 m 为 128 的倍数（导航码 m/2 B 恰为整 64 B 行）、dim/3 < m ≤ 2·dim/3（每跳码行数至少省 1/3）的投影，
            // 同一方差占比门（fth）。H177/H178：@0.99 档 ~60% 时间是冷访存，每跳取码行数是剩余杠杆
            // （yahoo-384 LP256 = 2 行 vs 全维 3 行：q94 同轮 @0.99 见 LOG「R97 结果 H178」）。此档关 LPX 双码（高 ef 切回全维码会抵消省下的行）。
            let lpcl = v == "auto" && cfg!(target_arch = "x86_64") && std::env::var("RAVEN_LPCL").map(|x| x != "0").unwrap_or(true);
            // RAVEN_LPCL_MINDIM（缺省 384）：dim 256–383（如 nytimes-256）未测，不进此档
            let cl_mind: usize = std::env::var("RAVEN_LPCL_MINDIM").ok().and_then(|x| x.parse().ok()).unwrap_or(384);
            if lpcl && dim >= mind && dim >= cl_mind {
                let mut m = 128usize;
                while m * 3 <= dim { m += 128; }
                // 上限 RAVEN_LPCL_MAXM（缺省 256 = 128 B/2 行）：ccnews-768 同轮 LP384（192 B）@0.99 ≈0.86×、LP256 ≈0.97×（varfrac 0.892 本就不过门）→ 只在 ≤2 行档开
                let maxm: usize = std::env::var("RAVEN_LPCL_MAXM").ok().and_then(|x| x.parse().ok()).unwrap_or(256);
                while m * 3 <= dim * 2 && m < dim && m <= maxm {
                    let t = std::time::Instant::now();
                    let (p, frac) = lp_auto(vectors, dim, m);
                    let on = frac >= fth;
                    eprintln!("R97 H178 LPCL m={m} ({} B/node vs {} B) varfrac={frac:.3} thr={fth} -> {} ({:.1}s)", m / 2, dim / 2, if on { "ON (LPX off)" } else { "off" }, t.elapsed().as_secs_f64());
                    if on {
                        H178_NOLPX.store(true, std::sync::atomic::Ordering::Relaxed);
                        // LPCL 档选中、m=128 方差占比 ≥ RAVEN_DPC_FRAC（缺省 0.75）→ 另建 LP128 码供低 ef 段（计数标定后才用）
                        let dfr: f64 = std::env::var("RAVEN_DPC_FRAC").ok().and_then(|x| x.parse().ok()).unwrap_or(0.75);
                        if let Some((p128, f128)) = lo128.take() {
                            let go = dpc_env_on() && m > 128 && f128 >= dfr;
                            eprintln!("auto DPC candidate: LP128 varfrac={f128:.3} thr={dfr} -> {}", if go { "build LP128 low-ef code" } else { "no" });
                            if go { *DPC_PROJ.lock().unwrap() = p128; }
                        }
                        return (p, m);
                    }
                    m += 128;
                }
            }
            return (Vec::new(), 0);
        }
    }
    let m: usize = std::env::var("RAVEN_LP_M").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    if m == 0 { return (Vec::new(), 0); }
    let f = std::env::var("RAVEN_LP_FILE").expect("RAVEN_LP_M needs RAVEN_LP_FILE");
    let b = std::fs::read(&f).expect("read LP file");
    let all: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    assert!(all.len() >= m * dim && all.len() % dim == 0, "LP file must be M×dim with M ≥ m");
    (all[..m * dim].to_vec(), m)
}

/// R40 保真度：返回 (LP-m 码保真度, 全维 SQ4 码保真度)，保真度 = 真 top-k 落入近似 top-4k 的比例（k = 评测 k，R109 起由
/// `PipelineOpts.k` 传入；旧版在此读 RAVEN_K，缺省 10——Python/raven_eval 入口已把 RAVEN_K 解析进 opts.k，结果逐位相同）。
/// 查询 = 200 个库内点（与候选子样本错位，避开自身）；候选 = ≤10 万行等距子样本上精确 top-C（C = max(20k, 2000)）。确定性。
#[cold] #[inline(never)] // R102 coldcal: prepare-time only, keep out of hot .text
pub fn lp_fidelity(v: &[f32], dim: usize, proj: &[f32], m: usize, clip: f32, k: usize) -> (f64, f64) {
    use crate::quant::sq4::SQ4Params;
    let n = v.len() / dim;
    let k = k.max(1);
    let ns = n.min(100_000); let step = (n / ns).max(1);
    let sidx: Vec<usize> = (0..ns).map(|i| i * step).collect();
    let nq = 200usize.min(n / 2);
    let qidx: Vec<usize> = (0..nq).map(|j| (j * (n / nq) + step / 2 + 1) % n).collect();
    let c = (20 * k).max(2000).min(ns.saturating_sub(1));
    let r = (4 * k).min(c);
    let rows = |ix: &[usize]| -> Vec<f32> { let mut o = Vec::with_capacity(ix.len() * dim); for &i in ix { o.extend_from_slice(&v[i * dim..(i + 1) * dim]); } o };
    let xs = rows(&sidx);
    let ps = project_all(&xs, dim, proj, m);
    // 全维 SQ4（与原路径同拟合）与 LP 均匀步长 SQ4（与 build_uniform_clipped 同：步长取最大维）
    let pf = SQ4Params::fit_range(&xs, dim, clip);
    let pl0 = SQ4Params::fit_range(&ps, m, clip);
    let st = pl0.scale.iter().cloned().fold(1e-12f32, f32::max);
    let lmin: Vec<f32> = (0..m).map(|d| 0.5 * (pl0.min[d] + pl0.max[d]) - 7.5 * st).collect();
    let deq = |x: f32, mn: f32, sc: f32| -> f32 { let c = ((x - mn) / sc).round().clamp(0.0, 15.0); mn + c * sc };
    let nt = prep_threads().min(16);
    let per = nq.div_ceil(nt);
    let (hl, hf): (usize, usize) = std::thread::scope(|sc| {
        let hs: Vec<_> = qidx.chunks(per).map(|qs| { let (xs, ps, pf, lmin, sidx) = (&xs, &ps, &pf, &lmin, &sidx); sc.spawn(move || {
            let (mut a, mut b) = (0usize, 0usize);
            for &qi in qs {
                let q = &v[qi * dim..(qi + 1) * dim];
                let mut ex: Vec<(f32, u32)> = (0..ns).filter(|&j| sidx[j] != qi).map(|j| (crate::distance::l2_simd(q, &xs[j * dim..(j + 1) * dim]), j as u32)).collect();
                let cc = c.min(ex.len() - 1);
                ex.select_nth_unstable_by(cc, |x, y| x.0.total_cmp(&y.0)); ex.truncate(cc); ex.sort_by(|x, y| x.0.total_cmp(&y.0));
                let truth: Vec<u32> = ex[..k.min(ex.len())].iter().map(|x| x.1).collect();
                let mut qp = vec![0f32; m]; for (jj, o) in qp.iter_mut().enumerate() { *o = dot_f32(&proj[jj * dim..(jj + 1) * dim], q); }
                let mut af: Vec<(f32, u32)> = ex.iter().map(|&(_, j)| { let x = &xs[j as usize * dim..(j as usize + 1) * dim];
                    let mut s = 0f32; for d in 0..dim { let t = q[d] - deq(x[d], pf.min[d], pf.scale[d].max(1e-12)); s += t * t; } (s, j) }).collect();
                let mut al: Vec<(f32, u32)> = ex.iter().map(|&(_, j)| { let y = &ps[j as usize * m..(j as usize + 1) * m];
                    let mut s = 0f32; for d in 0..m { let t = qp[d] - deq(y[d], lmin[d], st); s += t * t; } (s, j) }).collect();
                let rr = r.min(af.len() - 1);
                af.select_nth_unstable_by(rr, |x, y| x.0.total_cmp(&y.0)); al.select_nth_unstable_by(rr, |x, y| x.0.total_cmp(&y.0));
                let sf: std::collections::HashSet<u32> = af[..rr].iter().map(|x| x.1).collect();
                let sl: std::collections::HashSet<u32> = al[..rr].iter().map(|x| x.1).collect();
                b += truth.iter().filter(|t| sf.contains(t)).count();
                a += truth.iter().filter(|t| sl.contains(t)).count();
            }
            (a, b) }) }).collect();
        hs.into_iter().map(|h| h.join().unwrap()).fold((0, 0), |s, x| (s.0 + x.0, s.1 + x.1))
    });
    let den = (nq * k) as f64;
    (hl as f64 / den, hf as f64 / den)
}

/// 低内存：只投影指定行（`rows` 顺序），每行与 [`project_all`] 同一 `dot_f32` 调用 → 逐位相同。
fn project_rows(v: &[f32], dim: usize, proj: &[f32], m: usize, rows: &[usize]) -> Vec<f32> {
    let mut out = vec![0f32; rows.len() * m];
    if out.is_empty() { return out; }
    let nt = prep_threads();
    let per = rows.len().div_ceil(nt).max(1);
    std::thread::scope(|sc| {
        for (ci, chunk) in out.chunks_mut(per * m).enumerate() {
            sc.spawn(move || {
                for (r, o) in chunk.chunks_mut(m).enumerate() {
                    let i = rows[ci * per + r];
                    let x = &v[i * dim..(i + 1) * dim];
                    for j in 0..m { o[j] = dot_f32(&proj[j * dim..(j + 1) * dim], x); }
                }
            });
        }
    });
    out
}

/// LP 码的低内存构建，与 `build_clipped(&project_all(v))`（`per_dim`）/
/// `build_uniform_clipped(&project_all(v), .., rank)` 逐位相同，但不物化 n×m 投影（imagenet-512 m=256 省 1.31 GB）：
/// - 拟合：`fit_range`（clip≠0 时）只读 `(0..n).step_by(max(1, n/200000))` 抽样行。只投影这些行（同序）得到的
///   n' 行小矩阵上，fit_* 再算 step' = max(1, n'/200000)；n' < 400000 恒成立 → step' = 1 → 抽样行、顺序、值与原路径相同。
///   运行时仍检查 step' == 1，不满足则返回 None 回退。
/// - 编码：每 `LP_BLOCK` 行投影一块、`encode_all` 后写入对齐码缓冲（逐行独立、无归约）。
/// clip == 0（`fit` 读全量 min/max）或 `RAVEN_PREP_LPCHUNK=0` → None（调用方走旧路径）。
const LP_BLOCK: usize = 1 << 16;
fn lp_codes_lowmem(v: &[f32], dim: usize, proj: &[f32], m: usize, clip: f32, per_dim: bool, rank: usize) -> Option<SQ4Dataset> {
    use crate::quant::sq4::SQ4Params;
    if std::env::var("RAVEN_PREP_LPCHUNK").map(|x| x == "0").unwrap_or(false) { return None; }
    if !(clip < 0.0 || clip > 0.0) { return None; } // clip == 0 或 NaN：旧路径
    if dim == 0 || m == 0 || proj.len() < m * dim { return None; }
    let n = v.len() / dim;
    if n == 0 { return None; }
    let step = (n / 200_000).max(1);
    let rows: Vec<usize> = (0..n).step_by(step).collect();
    if (rows.len() / 200_000).max(1) != 1 { return None; }
    let xs = project_rows(v, dim, proj, m, &rows);
    drop(rows);
    let p0 = SQ4Params::fit_range(&xs, m, clip);
    drop(xs);
    let params = if per_dim { p0 } else { SQ4Dataset::uniform_params(&p0, m, rank) };
    let code_bytes = m.div_ceil(2);
    let mut codes = crate::memory::aligned::AlignedBuf::<u8>::zeroed(n * code_bytes);
    let mut s = 0;
    while s < n {
        let e = (s + LP_BLOCK).min(n);
        let pb = project_all(&v[s * dim..e * dim], dim, proj, m);
        let c = params.encode_all(&pb);
        codes[s * code_bytes..e * code_bytes].copy_from_slice(&c);
        s = e;
    }
    Some(SQ4Dataset { codes, params, dim: m, n, code_bytes })
}

fn project_all(v: &[f32], dim: usize, proj: &[f32], m: usize) -> Vec<f32> {
    let n = v.len() / dim;
    let mut out = vec![0f32; n * m];
    let nt = prep_threads();
    let rows = n.div_ceil(nt).max(1);
    std::thread::scope(|sc| {
        for (ci, chunk) in out.chunks_mut(rows * m).enumerate() {
            sc.spawn(move || {
                for (r, o) in chunk.chunks_mut(m).enumerate() {
                    let i = ci * rows + r;
                    let x = &v[i * dim..(i + 1) * dim];
                    for j in 0..m { o[j] = dot_f32(&proj[j * dim..(j + 1) * dim], x); }
                }
            });
        }
    });
    out
}

/// 返回 (m×dim 行主序正交投影, 前 m 子空间方差占比)。确定性（固定种子）。
#[cold] #[inline(never)] // R102 coldcal: prepare-time only, keep out of hot .text
pub fn lp_auto(v: &[f32], dim: usize, m: usize) -> (Vec<f32>, f64) {
    let n = v.len() / dim;
    let ns = n.min(20000);
    let step = (n / ns).max(1);
    let idx: Vec<usize> = (0..ns).map(|i| i * step).collect();
    let mut mu = vec![0f64; dim];
    for &i in &idx { for d in 0..dim { mu[d] += v[i * dim + d] as f64; } }
    for x in mu.iter_mut() { *x /= ns as f64; }
    // 中心化样本（f32）
    let mut x = vec![0f32; ns * dim];
    for (r, &i) in idx.iter().enumerate() { for d in 0..dim { x[r * dim + d] = (v[i * dim + d] as f64 - mu[d]) as f32; } }
    // 协方差 C = XᵀX / ns（按行块并行累加）
    let nt = prep_threads();
    let rows = ns.div_ceil(nt);
    let parts: Vec<Vec<f64>> = std::thread::scope(|sc| {
        let hs: Vec<_> = x.chunks(rows * dim).map(|blk| sc.spawn(move || {
            let mut c = vec![0f64; dim * dim];
            let mut acc = vec![0f32; dim * dim];
            for (k, row) in blk.chunks(dim).enumerate() {
                for a in 0..dim { let ra = row[a]; if ra == 0.0 { continue; }
                    let o = &mut acc[a * dim..(a + 1) * dim];
                    for b in 0..dim { o[b] += ra * row[b]; } }
                if k % 256 == 255 { for (ci, ai) in c.iter_mut().zip(acc.iter_mut()) { *ci += *ai as f64; *ai = 0.0; } }
            }
            for (ci, ai) in c.iter_mut().zip(acc.iter()) { *ci += *ai as f64; }
            c
        })).collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut c = vec![0f64; dim * dim];
    for p in parts { for (a, b) in c.iter_mut().zip(p) { *a += b; } }
    for e in c.iter_mut() { *e /= ns as f64; }
    let tr: f64 = (0..dim).map(|d| c[d * dim + d]).sum();
    // 子空间迭代：Q (m×dim 行 = 基向量)
    let mut rng = 0x9E3779B97F4A7C15u64;
    let mut gauss = || { // Box-Muller
        let mut u = || { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; ((rng >> 11) as f64 + 0.5) / (1u64 << 53) as f64 };
        let (a, b) = (u(), u()); (-2.0 * a.ln()).sqrt() * (2.0 * std::f64::consts::PI * b).cos()
    };
    let mut q: Vec<f64> = (0..m * dim).map(|_| gauss()).collect();
    let mgs = |q: &mut Vec<f64>| {
        for i in 0..m {
            for j in 0..i { let d: f64 = (0..dim).map(|t| q[i * dim + t] * q[j * dim + t]).sum();
                for t in 0..dim { q[i * dim + t] -= d * q[j * dim + t]; } }
            let nr: f64 = (0..dim).map(|t| q[i * dim + t] * q[i * dim + t]).sum::<f64>().sqrt().max(1e-300);
            for t in 0..dim { q[i * dim + t] /= nr; }
        }
    };
    mgs(&mut q);
    let iters: usize = std::env::var("RAVEN_LP_ITERS").ok().and_then(|x| x.parse().ok()).unwrap_or(12);
    for _ in 0..iters {
        let mut z = vec![0f64; m * dim];
        for i in 0..m { let qi = &q[i * dim..(i + 1) * dim]; let zi = &mut z[i * dim..(i + 1) * dim];
            for a in 0..dim { let ca = &c[a * dim..(a + 1) * dim]; zi[a] = ca.iter().zip(qi).map(|(x, y)| x * y).sum(); } }
        q = z; mgs(&mut q);
    }
    let mut var = 0f64;
    for i in 0..m { let qi = &q[i * dim..(i + 1) * dim];
        for a in 0..dim { let ca = &c[a * dim..(a + 1) * dim]; var += qi[a] * ca.iter().zip(qi).map(|(x, y)| x * y).sum::<f64>(); } }
    // 随机正交 m×m（高斯 + MGS），P = R·Q
    let mut r: Vec<f64> = (0..m * m).map(|_| gauss()).collect();
    for i in 0..m {
        for j in 0..i { let d: f64 = (0..m).map(|t| r[i * m + t] * r[j * m + t]).sum(); for t in 0..m { r[i * m + t] -= d * r[j * m + t]; } }
        let nr: f64 = (0..m).map(|t| r[i * m + t] * r[i * m + t]).sum::<f64>().sqrt(); for t in 0..m { r[i * m + t] /= nr; }
    }
    let mut p = vec![0f32; m * dim];
    for i in 0..m { for k in 0..m { let w = r[i * m + k]; for t in 0..dim { p[i * dim + t] += (w * q[k * dim + t]) as f32; } } }
    (p, var / tr.max(1e-300))
}

/// R97 H177 NU 自动关判据：RAVEN_ADQ_NU=1 现为 auto（数据稀疏或全非负时不做 NU 重编码），=2 强开（= R96 的 =1 行为），其它 = 关。
/// 依据（R97 XVI，测试机，celeba-resnet-2048 ReLU 特征，约 60% 精确 0、全非负）：同图 LP=0 ef100 召回 NU 0.484 vs 关 NU 0.774；
/// NU 的 16 个共享 Lloyd–Max 级按全体分量的近高斯分布定，在"零团 + 正半轴长尾"上浪费级数。
/// 判据：等距抽样 ≤20000 行，零值占比 > RAVEN_NU_ZMAX（缺省 0.30）或负值占比 < 0.001 → 关。稠密有符号集（glove/landmark/imagenet/…）不触发 ⇒ 路径不变。
pub(crate) fn nu_wanted(v: &[f32], dim: usize) -> bool {
    match std::env::var("RAVEN_ADQ_NU").as_deref() {
        Ok("2") => true,
        Ok("1") => {
            let n = if dim == 0 { 0 } else { v.len() / dim };
            if n == 0 { return true; }
            let step = (n / 20000).max(1);
            let (mut z, mut neg, mut tot) = (0usize, 0usize, 0usize);
            let mut i = 0;
            while i < n { for &x in &v[i * dim..(i + 1) * dim] { z += (x == 0.0) as usize; neg += (x < 0.0) as usize; } tot += dim; i += step; }
            let zf = z as f64 / tot as f64; let nf = neg as f64 / tot as f64;
            let zmax: f64 = std::env::var("RAVEN_NU_ZMAX").ok().and_then(|x| x.parse().ok()).unwrap_or(0.30);
            let on = !(zf > zmax || nf < 0.001);
            eprintln!("R97 NU auto: zero_frac={zf:.3} neg_frac={nf:.3} (zmax {zmax}) -> {}", if on { "on" } else { "off" });
            on
        }
        _ => false,
    }
}

/// R97 NV-3 低维路由（glove-200 收口）：128 ≤ dim < RAVEN_LOWD_MAXDIM（256）的单位范数、稠密有符号集
/// → 建图 GMD=128、R≥96（H175 r96 配方），搜索度缺省 96（未设 RAVEN_SD 时）。
/// 依据（R97 NV-2，测试机 两轮）：glove-200 r96 SD96 对 G @0.90 ▲1.44–1.50×、@0.95 ▲1.71–1.80×（g0 SD48 缺省 ▼0.91–0.93×），
/// 缺口来源是图的度而非导航量化（oracle：4 bit NU 码 P500 上界 0.9999）。
/// 判据：x86 缺省开（RAVEN_LOWD_ROUTE=0 关，aarch64 缺省关）；等距抽样 ≤20000 行，|‖x‖−1| < 1e-3、零值占比 ≤ 0.30、负值占比 ≥ 0.001。
/// dim < RAVEN_LOWD_MINDIM（128：glove-25/100、deep-96 未测）不进；sift（全非负）、yandex（非单位范数）不触发。
pub fn lowd_route(v: &[f32], dim: usize) -> bool {
    let on = std::env::var("RAVEN_LOWD_ROUTE").map(|x| x != "0").unwrap_or(cfg!(target_arch = "x86_64"));
    let envu = |k: &str, d: usize| std::env::var(k).ok().and_then(|x| x.parse().ok()).unwrap_or(d);
    if !on || dim < envu("RAVEN_LOWD_MINDIM", 128) || dim >= envu("RAVEN_LOWD_MAXDIM", 256) { return false; }
    let n = if dim == 0 { 0 } else { v.len() / dim };
    if n == 0 { return false; }
    let step = (n / 20000).max(1);
    let (mut z, mut neg, mut tot, mut badn) = (0usize, 0usize, 0usize, 0usize);
    let mut i = 0;
    while i < n {
        let r = &v[i * dim..(i + 1) * dim]; let mut s = 0f64;
        for &x in r { z += (x == 0.0) as usize; neg += (x < 0.0) as usize; s += (x as f64) * (x as f64); }
        badn += ((s.sqrt() - 1.0).abs() >= 1e-3) as usize; tot += dim; i += step;
    }
    let zf = z as f64 / tot as f64; let nf = neg as f64 / tot as f64;
    let r = badn == 0 && zf <= 0.30 && nf >= 0.001;
    eprintln!("R97 NV-3 lowd route: dim={dim} zero_frac={zf:.3} neg_frac={nf:.3} non_unit_rows={badn} -> {}", if r { "ON (GMD128 R96 SD96)" } else { "off" });
    r
}

/// R85-36 NER 维数门（OOD 门的第一版）：RAVEN_NER=1 强开、=0 强关；缺省 auto = dim ≥ RAVEN_NER_MINDIM（384）才开。
/// 依据（R85 同机对 GINGER）：imagenet-512 ▲1.29–1.37×、landmark/arxiv-768 ≈/▲；yandex-200（OOD）为负、glove-100 中性。
/// 只在 ADQ（单位范数）时才会被用到；阈值是经验门，样本少，待更多集（ccnews-768、yahoo-384）验证。
pub(crate) fn ner_enabled(dim: usize) -> bool {
    match std::env::var("RAVEN_NER").as_deref() {
        Ok("1") => true,
        Ok("0") => false,
        _ => dim >= std::env::var("RAVEN_NER_MINDIM").ok().and_then(|x| x.parse().ok()).unwrap_or(384),
    }
}

/// R98 H188：抽样 ≤2000 个向量，范数平方都在 1±2e-3 内即视为单位范数数据。
fn unit_norm_sample(vectors: &[f32], dim: usize) -> bool {
    let nn = vectors.len() / dim.max(1);
    if nn == 0 { return false; }
    let st = (nn / 2000).max(1);
    (0..nn).step_by(st).all(|i| { let s: f32 = vectors[i * dim..(i + 1) * dim].iter().map(|x| x * x).sum(); (s - 1.0).abs() < 2e-3 })
}

/// R102：构建期标定确定性。同一图、同一数据两次 prepare → PLAN 逐字相同、各 ef 的结果 id/距离逐位相同。
#[cfg(test)]
mod r102_detcal_tests {
    use super::*;
    use crate::graph::vamana::VamanaBuildConfig;
    use crate::memory::serialize::Serializable;
    use rand::RngCore;
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// 高斯簇合成数据（固定种子）：n 个库点 + nq 个查询
    fn synth(n: usize, nq: usize, dim: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
        let mut rng = ChaCha8Rng::seed_from(seed);
        let mut u = || ((rng.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        let nclu = 32usize;
        let cent: Vec<f32> = (0..nclu * dim).map(|_| (u() * 10.0) as f32).collect();
        let mut gen = |m: usize| -> Vec<f32> {
            let mut v = Vec::with_capacity(m * dim);
            for _ in 0..m {
                let c = ((u() * nclu as f64) as usize).min(nclu - 1);
                for d in 0..dim {
                    let g = (-2.0 * u().ln()).sqrt() * (2.0 * std::f64::consts::PI * u()).cos();
                    v.push(cent[c * dim + d] + g as f32);
                }
            }
            v
        };
        let base = gen(n);
        let q = gen(nq);
        (base, q)
    }

    fn graph_bytes(base: &[f32], dim: usize) -> Vec<u8> {
        let cfg = VamanaBuildConfig { l_build: 64, r_max: 32, r_soft: 40, ..Default::default() };
        let mut rng = ChaCha8Rng::seed_from(42);
        VamanaGraph::build(base, dim, &cfg, &mut rng).serialize()
    }

    /// (PLAN 字符串, 各 ef 结果 [(id, dist bits)])
    fn run(gb: &[u8], base: &[f32], q: &[f32], dim: usize, o: &PipelineOpts, efs: &[usize]) -> (String, u64, Vec<Vec<(u32, u32)>>) {
        let g = VamanaGraph::deserialize(gb).expect("graph");
        let p = prepare(g, base.to_vec(), dim, o);
        let nq = q.len() / dim;
        let mut out = Vec::new();
        for &ef in efs {
            let mut s = p.searcher(ef);
            let mut r = Vec::new();
            for i in 0..nq { for x in p.run_auto(&mut s, &q[i * dim..(i + 1) * dim], o.k) { r.push((p.orig_id(x.0), x.1.to_bits())); } }
            out.push(r);
        }
        (p.plan_string(), p.plan_hash(), out)
    }

    fn check(o: &PipelineOpts, n: usize, dim: usize) -> String {
        let (base, q) = synth(n, 200, dim, 102);
        let gb = graph_bytes(&base, dim);
        let efs = [10usize, 20, 40, 80, 160, 300];
        let a = run(&gb, &base, &q, dim, o, &efs);
        let b = run(&gb, &base, &q, dim, o, &efs);
        assert_eq!(a.0, b.0, "PLAN differs between two prepares");
        assert_eq!(a.1, b.1);
        for (i, ef) in efs.iter().enumerate() { assert!(a.2[i] == b.2[i], "result ids/dists differ at ef {ef}"); assert!(!a.2[i].is_empty()); }
        a.0
    }

    #[test]
    fn prepare_twice_identical_sd_auto() {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let o = PipelineOpts::default();
        let plan = check(&o, 4000, 32);
        eprintln!("sd-auto plan: {plan}");
    }

    #[test]
    fn prepare_twice_identical_sdx() {
        // 强制截断度数 → SDX 标定必走（R54 原计时路径就是 yahoo 非确定性的来源）
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let o = PipelineOpts { search_degree: Some(12), ..Default::default() };
        let plan = check(&o, 4000, 32);
        assert!(plan.contains("sd=12"), "{plan}");
        eprintln!("sdx plan: {plan}");
    }

    #[test]
    fn hr_gate_after_sdx_r104() {
        // R104 hrgate：截断度数 + HR（小 n 强开）→ SDX 先于门槛标定。两次 prepare 计划/结果逐位相同；
        // SDX 计划与旧顺序（RAVEN_HRG_SDX=0）相同（SDX 标定不依赖 HR）；旧顺序 PLAN 记 hrg=sd，缺省不记。
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dim = 32usize;
        let (base, q) = synth(4000, 200, dim, 104);
        let gb = graph_bytes(&base, dim);
        let o = PipelineOpts { search_degree: Some(12), hr_min_n: 0, ..Default::default() };
        let efs = [10usize, 20, 40, 80, 160, 300];
        let a = run(&gb, &base, &q, dim, &o, &efs);
        let b = run(&gb, &base, &q, dim, &o, &efs);
        assert_eq!(a.0, b.0, "PLAN differs between two prepares");
        assert_eq!(a.1, b.1);
        for (i, ef) in efs.iter().enumerate() { assert!(a.2[i] == b.2[i], "result ids/dists differ at ef {ef}"); assert!(!a.2[i].is_empty()); }
        assert!(a.0.contains("sd=12") && !a.0.contains("hrg="), "{}", a.0);
        std::env::set_var("RAVEN_HRG_SDX", "0");
        let l = run(&gb, &base, &q, dim, &o, &efs);
        std::env::remove_var("RAVEN_HRG_SDX");
        eprintln!("hrgate plan new: {}\nhrgate plan old: {}", a.0, l.0);
        assert!(l.0.ends_with(" hrg=sd"), "{}", l.0);
        let field = |s: &str, k: &str| s.split(' ').find(|t| t.starts_with(k)).map(|t| t.to_string());
        for k in ["sd=", "sdx=", "lpx_sdx=", "lpx=", "proj_m="] { assert_eq!(field(&a.0, k), field(&l.0, k), "{k} must not depend on calibration order"); }
        // 门槛判定相同时，两种顺序的搜索结果逐位相同（重排只改门槛基线，不改搜索路径）
        if field(&a.0, "hr_gate=") == field(&l.0, "hr_gate=") && field(&a.0, "h210=") == field(&l.0, "h210=") {
            for (i, ef) in efs.iter().enumerate() { assert!(a.2[i] == l.2[i], "same plan but results differ at ef {ef}"); }
        }
    }

    #[test]
    fn plan_string_hrg_token_r104() {
        // 未建 HR 时不记 hrg（旧顺序也不记）：未触发门槛标定的数据集 PLAN 字符串与 af8e3514 格式相同
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dim = 32usize;
        let (base, q) = synth(3000, 50, dim, 105);
        let gb = graph_bytes(&base, dim);
        let o = PipelineOpts { search_degree: Some(12), ..Default::default() }; // n < hr_min_n → 无 HR
        std::env::set_var("RAVEN_HRG_SDX", "0");
        let l = run(&gb, &base, &q, dim, &o, &[40]);
        std::env::remove_var("RAVEN_HRG_SDX");
        let a = run(&gb, &base, &q, dim, &o, &[40]);
        assert_eq!(a.0, l.0); assert_eq!(a.1, l.1); assert!(a.2 == l.2);
        assert!(a.0.contains("hr_gate=off") && !a.0.contains("hrg="), "{}", a.0);
    }

    /// 低秩合成数据（dim 512，秩 48 + 小噪声）：x86 上 LP auto 开（m=128）、全维码整码预取（512/2/64 = 4 行）→ 走 LPX pf_model 标定
    fn synth_lowrank(n: usize, nq: usize, dim: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
        let mut rng = ChaCha8Rng::seed_from(seed);
        let mut u = || ((rng.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
        let r = 48usize;
        let w: Vec<f32> = (0..r * dim).map(|_| (u() * 2.0 - 1.0) as f32).collect();
        let mut gen = |m: usize| -> Vec<f32> {
            let mut v = Vec::with_capacity(m * dim);
            for _ in 0..m {
                let z: Vec<f32> = (0..r).map(|_| (u() * 2.0 - 1.0) as f32).collect();
                for d in 0..dim { let mut x = 0.05 * (u() as f32 - 0.5); for j in 0..r { x += z[j] * w[j * dim + d]; } v.push(x); }
            }
            v
        };
        let base = gen(n);
        let q = gen(nq);
        (base, q)
    }

    #[test]
    fn lpx_cal_kind_and_sat_r102_kappa() {
        use super::{lpx_cal_kind, lpx_sat};
        // 单行 LP 码（m ≤ 128，fashion/mnist）+ 整码预取 + 缺省 → 确定性 pf_model
        assert_eq!(lpx_cal_kind(true, false, false, 128), (true, false));
        assert_eq!(lpx_cal_kind(true, false, false, 64), (true, false));
        // 多行 LP 码（m 192/256：landmark/arxiv/ccnews/gist）→ 退回旧缺省：计时
        assert_eq!(lpx_cal_kind(true, false, false, 192), (false, true));
        assert_eq!(lpx_cal_kind(true, false, false, 256), (false, true));
        // RAVEN_CAL=time → 计时；RAVEN_CAL=model → 纯模型；无整码预取 → 纯模型
        assert_eq!(lpx_cal_kind(true, true, false, 128), (false, true));
        assert_eq!(lpx_cal_kind(true, false, true, 128), (false, false));
        assert_eq!(lpx_cal_kind(true, false, true, 256), (false, false));
        assert_eq!(lpx_cal_kind(false, false, false, 128), (false, false));
        assert_eq!(lpx_cal_kind(false, true, false, 256), (false, true));
        // R49d 饱和：整码预取下缺省与 RAVEN_CAL=time 相同（都开）；RAVEN_CAL=model 关；全维网格饱和子句不变
        assert!(lpx_sat(0.98, 0.995, true, false));
        assert!(!lpx_sat(0.98, 0.985, true, false));
        assert!(!lpx_sat(0.98, 0.995, true, true));
        assert!(!lpx_sat(0.98, 0.995, false, false));
        assert!(lpx_sat(1.0, 1.0, false, true));
        assert!(!lpx_sat(1.0, 0.995, false, false));
    }

    #[test]
    fn prepare_twice_identical_lpx_pf() {
        // R102 lpxdet：LP + LPX（整码预取）标定两次 prepare 计划与结果逐位相同（旧默认为计时判定）
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dim = 512usize;
        let (base, q) = synth_lowrank(3000, 100, dim, 1021);
        let gb = graph_bytes(&base, dim);
        let o = PipelineOpts::default();
        let efs = [10usize, 20, 40, 80, 160];
        let a = run(&gb, &base, &q, dim, &o, &efs);
        let b = run(&gb, &base, &q, dim, &o, &efs);
        eprintln!("lpx-pf plan: {}", a.0);
        assert_eq!(a.0, b.0, "PLAN differs between two prepares");
        assert_eq!(a.1, b.1);
        for (i, ef) in efs.iter().enumerate() { assert!(a.2[i] == b.2[i], "result ids/dists differ at ef {ef}"); assert!(!a.2[i].is_empty()); }
        if cfg!(target_arch = "x86_64") {
            assert!(!a.0.contains("proj_m=0 "), "LP expected on for low-rank dim 512: {}", a.0);
            assert!(!a.0.contains("lpx=none"), "LPX plan expected: {}", a.0);
        }
    }

    /// 冒烟（ignored）：单进程一次 prepare 并打印 PLAN 哈希 + 结果哈希；图缓存在 RAVEN_DETCAL_G（缺省 temp 目录），
    /// 两个进程分别运行（可配 RAVEN_CAL=time）比较输出。
    #[test]
    #[ignore]
    fn detcal_smoke_print() {
        let (n, dim) = (std::env::var("RAVEN_DETCAL_N").ok().and_then(|v| v.parse().ok()).unwrap_or(20000usize), 64usize);
        let (base, q) = synth(n, 500, dim, 7);
        let gp = std::env::var("RAVEN_DETCAL_G").unwrap_or_else(|_| std::env::temp_dir().join(format!("raven_detcal_{n}.g")).to_string_lossy().into_owned());
        let gb = match std::fs::read(&gp) { Ok(b) => b, Err(_) => { let b = graph_bytes(&base, dim); std::fs::write(&gp, &b).unwrap(); b } };
        let sd = std::env::var("RAVEN_DETCAL_SD").ok().and_then(|v| v.parse().ok());
        let o = PipelineOpts { search_degree: sd, ..Default::default() };
        let (plan, h, res) = run(&gb, &base, &q, dim, &o, &[10, 20, 40, 80, 160, 300]);
        let rh = res.iter().flatten().fold(0xcbf29ce484222325u64, |h, &(i, d)| ((h ^ i as u64).wrapping_mul(0x100000001b3) ^ d as u64).wrapping_mul(0x100000001b3));
        println!("DETCAL PLAN {plan} hash={h:016x} results={rh:016x}");
    }
}

/// 低内存：新内存时序路径与旧路径逐位等价。
#[cfg(test)]
mod lowmem_prep_tests {
    use super::*;
    use crate::graph::vamana::VamanaBuildConfig;

    fn lcg_data(n: usize, dim: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n * dim).map(|_| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5 }).collect()
    }

    fn same_ds(a: &SQ4Dataset, b: &SQ4Dataset) {
        assert_eq!((a.n, a.dim, a.code_bytes), (b.n, b.dim, b.code_bytes));
        assert_eq!(&a.codes[..], &b.codes[..]);
        assert_eq!(a.codes.as_ptr() as usize % 64, 0);
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        for (x, y) in [(&a.params.min, &b.params.min), (&a.params.max, &b.params.max), (&a.params.scale, &b.params.scale),
                       (&a.params.inv_scale, &b.params.inv_scale), (&a.params.neg_min_div, &b.params.neg_min_div)] {
            assert_eq!(bits(x), bits(y));
        }
        assert_eq!(a.params.dim, b.params.dim);
    }

    /// LP 分块构建 == build_*(project_all)。n 跨 400000/600000 两档以覆盖 step = 2、3 的二次抽样口径。
    #[test]
    fn lp_lowmem_bit_identical() {
        for &(n, dim, m) in &[(1000usize, 24usize, 8usize), (130_001, 16, 6), (420_001, 8, 4), (600_007, 8, 3)] {
            let v = lcg_data(n, dim, n as u64);
            let proj = lcg_data(m, dim, 7);
            let pb = project_all(&v, dim, &proj, m);
            for &clip in &[-1.0f32, 0.01] {
                for &(per_dim, rank) in &[(true, 0usize), (false, 0), (false, 1)] {
                    let old = if per_dim { SQ4Dataset::build_clipped(&pb, m, clip) } else { SQ4Dataset::build_uniform_clipped(&pb, m, clip, rank) };
                    let new = lp_codes_lowmem(&v, dim, &proj, m, clip, per_dim, rank).expect("lowmem path");
                    same_ds(&old, &new);
                }
            }
            assert!(lp_codes_lowmem(&v, dim, &proj, m, 0.0, true, 0).is_none());
        }
    }

    /// 消费式重排 == reorder_with（图邻接、入口、导航、码、向量、逆映射）。
    #[test]
    fn reorder_consume_bit_identical() {
        use crate::memory::serialize::Serializable;
        let (n, dim) = (3000usize, 16usize);
        let v = lcg_data(n, dim, 11);
        let cfg = VamanaBuildConfig { r_max: 16, l_build: 32, r_soft: 24, ..VamanaBuildConfig::default() };
        let mut rng = ChaCha8Rng::seed_from(5);
        let gb = VamanaGraph::build(&v, dim, &cfg, &mut rng).serialize();
        let ld = || { let mut g = VamanaGraph::deserialize(&gb).expect("graph");
            if g.layered_nav().is_none() { let nav = LayeredNavigation::build(&v, dim, g.storage(), g.entry_point(), 8, 4); g.set_layered_nav(nav); } g };
        let g = ld();
        let sq4 = SQ4Dataset::build_clipped(&v, dim, -1.0);
        let o2n = bfs_order_pub(&g);
        let old = crate::bench::util::reorder_with(&g, &sq4, &v, dim, &o2n);
        for (nm, src) in [("owned", Cow::Owned(v.clone())), ("borrowed", Cow::Borrowed(&v[..]))] {
            let g3 = VamanaGraph::deserialize(&gb).expect("graph");
            let g3 = if g3.layered_nav().is_none() { let mut g3 = g3; let id: Vec<u32> = (0..n as u32).collect(); g3.set_layered_nav(g.layered_nav().unwrap().remapped(&id)); g3 } else { g3 };
            let sq4b = SQ4Dataset::build_clipped(&v, dim, -1.0);
            let (gn, sn, vn, n2o) = reorder_consume(g3, sq4b, src, dim, &o2n);
            assert_eq!(n2o, old.new_to_old, "{nm}");
            assert_eq!(&vn[..], &old.train[..], "{nm}");
            assert_eq!(vn.as_ptr() as usize % 64, 0);
            same_ds(&sn, &old.sq4);
            assert_eq!(gn.entry_point(), old.graph.entry_point());
            assert_eq!(gn.len(), old.graph.len());
            for i in 0..n as u32 { assert_eq!(gn.neighbors(i), old.graph.neighbors(i), "{nm} node {i}"); }
            match (gn.layered_nav(), old.graph.layered_nav()) {
                (Some(a), Some(b)) => for i in 0..n as u32 { assert_eq!(a.level_of(i), b.level_of(i)); },
                (None, None) => {}
                _ => panic!("nav mismatch"),
            }
        }
    }
}
