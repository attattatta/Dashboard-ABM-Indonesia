"""Model B: versi ringkas model ekonomi berbasis agen (ABM) Poledna et al. (2023)
untuk peramalan ekonomi Indonesia.

Persamaan diberi nomor sesuai Online Appendix A pada
Poledna, Miess, Hommes & Rabitsch (2020/2023), "Economic forecasting with an agent-based model".

Penyederhanaan terhadap model asli (dijelaskan juga di README):
  * 3 sektor (Pertanian, Industri, Jasa), bukan 62 sektor.
  * Agen bersifat representatif (1 agen mewakili banyak orang/perusahaan), bukan skala 1:1.
  * Koefisien input-output dan beberapa tarif pajak bersifat ilustratif (lihat PARAM).
  * Tidak ada kebangkrutan perusahaan; kekurangan kas dibiayai kredit bank (overdraft).
  * Aturan Taylor memakai inflasi dan pertumbuhan domestik (Indonesia punya bank sentral sendiri),
    bukan variabel kawasan euro seperti pada paper.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
SECTORS = ["Pertanian", "Industri", "Jasa"]
S = len(SECTORS)


# --------------------------------------------------------------------------- data
def load_data() -> pd.DataFrame:
    """Data kuartalan Indonesia dari FRED (IMF IFS & OECD MEI)."""
    def q(code):
        s = pd.read_csv(os.path.join(DATA_DIR, f"{code}.csv"), parse_dates=[0], index_col=0).iloc[:, 0]
        return pd.to_numeric(s, errors="coerce").resample("QS").mean()

    df = pd.DataFrame({
        "Y": q("NGDPRSAXDCIDQ"),          # PDB riil (juta Rp, harga konstan 2010, SA)
        "Yn": q("NGDPSAXDCIDQ"),          # PDB nominal (SA)
        "X": q("NXRSAXDCIDQ"),            # ekspor riil
        "M": q("NMRSAXDCIDQ"),            # impor riil
        "G": q("NCGGRSAXDCIDQ"),          # konsumsi pemerintah riil
        "I": q("NFIRSAXDCIDQ"),           # PMTB riil
        "r": q("IR3TIB01IDM156N") / 400,  # suku bunga antarbank 3 bulan, per kuartal
    }).loc["2000":]
    df["P"] = df.Yn / df.Y                    # deflator PDB
    df["pi"] = np.log(df.P).diff()            # inflasi kuartalan (log), pers. (10)
    df["g"] = np.log(df.Y).diff()             # pertumbuhan riil kuartalan (log)
    return df


# --------------------------------------------------------------------------- estimasi
def ar1(x: np.ndarray):
    """OLS x_t = alpha * x_{t-1} + beta + eps. Mengembalikan (alpha, beta, sigma)."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    A = np.column_stack([x[:-1], np.ones(len(x) - 1)])
    (a, b), *_ = np.linalg.lstsq(A, x[1:], rcond=None)
    sig = np.std(x[1:] - A @ np.array([a, b]), ddof=2)
    return a, b, sig


def taylor_estimate(df: pd.DataFrame):
    """Estimasi pers. (69) sebagai AR(1) suku bunga dengan regresor inflasi & pertumbuhan (catatan kaki 29)."""
    d = df[["r", "pi", "g"]].dropna()
    A = np.column_stack([np.ones(len(d) - 1), d.r.values[:-1], d.pi.values[1:], d.g.values[1:]])
    (c, rho, b_pi, b_g), *_ = np.linalg.lstsq(A, d.r.values[1:], rcond=None)
    rho = min(rho, 0.98)
    xi_pi, xi_g = b_pi / (1 - rho), b_g / (1 - rho)
    pi_star = PARAM["pi_star"]
    r_star = c / (1 - rho) - pi_star * (1 - xi_pi)  # r* + pi*(1-xi_pi) = c/(1-rho)
    return dict(rho=rho, r_star=r_star, xi_pi=xi_pi, xi_g=xi_g, pi_star=pi_star)


# --------------------------------------------------------------------------- parameter
PARAM = dict(
    # jumlah agen (representatif)
    firms_per_sector=[15, 20, 25],
    workers=300, inactive=150, gov_entities=5, foreign_buyers=10,
    unemployment_rate=0.049,            # BPS, Sakernas Agustus 2024 (4,91%)
    employment_share=[0.28, 0.22, 0.50],  # BPS 2024, pangsa tenaga kerja per sektor (dibulatkan)
    # teknologi (ilustratif, perlu diganti tabel input-output BPS)
    inter_share=[0.35, 0.60, 0.40],     # 1/beta_s = bahan antara per unit output
    a_sg=[[0.40, 0.20, 0.05],           # baris g = barang input, kolom s = sektor pemakai
          [0.40, 0.55, 0.45],
          [0.20, 0.25, 0.50]],
    kappa=1 / 12, capacity_util=0.85,   # produktivitas modal per kuartal, utilisasi kapasitas awal
    labour_share=0.45,                  # porsi upah dalam nilai tambah
    material_buffer=1 / 0.85,           # M(0) = Y(0)/(omega*beta), Lampiran C.1 paper
    stock_adjust=0.5,                   # kecepatan menutup selisih stok bahan ke target (adaptasi)
    # komposisi permintaan akhir per barang (ilustratif)
    b_HH=[0.20, 0.35, 0.45], b_CF=[0.02, 0.73, 0.25], b_CFH=[0.0, 0.85, 0.15],
    b_G=[0.02, 0.10, 0.88], b_X=[0.12, 0.70, 0.18], b_M=[0.06, 0.80, 0.14],
    hh_invest_share=0.20,               # porsi PMTB yang dilakukan rumah tangga (hunian)
    # pajak dan institusi
    tau_VAT=0.11,                       # UU HPP 2021
    tau_FIRM=0.15, tau_INC=0.05,        # tarif efektif rata-rata (asumsi)
    tau_SIF=0.04, tau_SIW=0.02,         # BPJS pemberi kerja / pekerja (pendekatan)
    tau_Y=0.02, tau_K=0.005, tau_CF=0.02,
    theta_DIV=0.80,                     # termasuk pendapatan campuran usaha perorangan (cat. kaki 28 paper)
    theta_UB=0.15, sb_inact=0.20, sb_other=0.02,  # relatif terhadap upah riil rata-rata
    mu=0.009,                           # premi kredit per kuartal (~3,5%/th di atas antarbank)
    pi_star=0.025 / 4,                  # sasaran inflasi BI 2,5% per tahun
    # adaptasi negara berkembang: pertumbuhan angkatan kerja & produktivitas
    labour_force_growth=0.019 / 4,      # angkatan kerja tumbuh +/-1,9% per tahun (BPS, rata-rata 2015-2024, dibulatkan)
    trend_window=40,                    # produktivitas = rata-rata pertumbuhan PDB 40 kuartal terakhir - pertumbuhan tenaga kerja
    exo_mode="growth",                  # "growth" (AR(1) laju pertumbuhan) atau "level" (seperti paper)
)


# --------------------------------------------------------------------------- model
@dataclass
class Shock:
    """Guncangan skenario: pengali pada propensitas konsumsi & ekspor untuk periode tertentu."""
    consumption: dict = field(default_factory=dict)   # {periode: pengali}
    exports: dict = field(default_factory=dict)


class ABM:
    def __init__(self, df_hist: pd.DataFrame, seed: int = 0, shock: Shock | None = None):
        p = PARAM
        self.rng = np.random.default_rng(seed)
        self.shock = shock or Shock()
        self.h = df_hist.dropna(subset=["Y", "pi"]).copy()
        last = self.h.iloc[-1]

        # ---- proses eksogen AR(1) dalam log level (pers. 51 dan analog untuk ekspor & impor)
        # paper: AR(1) pada log level. Untuk Indonesia (tren kuat) default-nya AR(1) pada laju pertumbuhan.
        self.exo = {}
        for k in ("G", "X", "M"):
            s = np.log(self.h[k].dropna().values)
            if PARAM["exo_mode"] == "growth":
                ds = np.diff(s)
                self.exo[k] = (*ar1(ds), s[-1], ds[-1])
            else:
                self.exo[k] = (*ar1(s), s[-1], None)
        self.taylor = taylor_estimate(self.h)
        self.r_bar = float(last.r) if not np.isnan(last.r) else float(self.h.r.dropna().iloc[-1])

        # ---- kalibrasi permintaan akhir (model dinormalisasi: PDB awal = 100)
        GDP = 100.0
        ratio = lambda k: float(self.h[k].dropna().iloc[-1] / self.h.Y.loc[self.h[k].dropna().index[-1]])
        sx, sm, sg, si = ratio("X"), ratio("M"), ratio("G"), ratio("I")
        sc = 1 - sx + sm - sg - si
        self.shares = dict(C=sc, G=sg, I=si, X=sx, M=sm)
        b = {k: np.array(p[k]) for k in ("b_HH", "b_CF", "b_CFH", "b_G", "b_X", "b_M")}
        I_hh = si * p["hh_invest_share"] * GDP
        I_f = si * (1 - p["hh_invest_share"]) * GDP
        F = sc * GDP * b["b_HH"] + I_hh * b["b_CFH"] + I_f * b["b_CF"] + sg * GDP * b["b_G"] + sx * GDP * b["b_X"]
        Mg = sm * GDP * b["b_M"]
        self.a = np.array(p["a_sg"])                     # a[g, s]
        inv_beta = np.array(p["inter_share"])
        At = self.a * inv_beta[None, :]
        Ys = np.linalg.solve(np.eye(S) - At, F - Mg)       # output sektor (keseimbangan Leontief)
        assert (Ys > 0).all(), Ys
        self.b = b

        # ---- perusahaan
        sec, size = [], []
        for s, n in enumerate(p["firms_per_sector"]):
            w = np.arange(1, n + 1) ** -1.0               # ukuran perusahaan mengikuti hukum pangkat (Zipf)
            sec += [s] * n
            size += list(Ys[s] * w / w.sum())
        self.sec = np.array(sec)
        self.nf = len(sec)
        Y0 = np.array(size)
        self.beta = 1 / inv_beta[self.sec]
        self.kappa = np.full(self.nf, p["kappa"])
        self.delta = np.full(self.nf, p["kappa"] * I_f / Ys.sum())  # investasi perusahaan = delta/kappa * Y
        employed = round(p["workers"] * (1 - p["unemployment_rate"]))
        N0 = np.zeros(self.nf, int)
        for s in range(S):
            idx = np.where(self.sec == s)[0]
            Ns = employed * p["employment_share"][s]
            N0[idx] = np.maximum(1, np.round(Ns * Y0[idx] / Y0[idx].sum())).astype(int)
        self.alpha_bar = Y0 / N0
        VA0 = Y0 * (1 - 1 / self.beta)
        self.w_bar = p["labour_share"] * VA0 / N0               # upah riil rata-rata per pekerja
        self.pi_bar = (1 - (1 + p["tau_SIF"]) * self.w_bar / self.alpha_bar - 1 / self.beta
                       - self.delta / self.kappa - p["tau_Y"] - p["tau_K"])  # margin usaha target
        assert (self.pi_bar > 0).all(), self.pi_bar
        self.P = np.ones(self.nf)
        self.Y = Y0.copy()
        self.Qd = Y0.copy()
        self.Q = Y0.copy()
        self.Sinv = np.zeros(self.nf)
        self.K = Y0 / (self.kappa * p["capacity_util"])
        self.Mst = Y0 / self.beta * p["material_buffer"]
        self.D = np.zeros(self.nf)
        self.Pi = self.pi_bar * Y0                               # laba periode lalu
        self.N = N0.copy()

        # ---- rumah tangga: pekerja, menganggur, tidak aktif, investor (satu per perusahaan)
        HW = p["workers"]
        self.employer = -np.ones(HW, int)
        pos = 0
        for i in range(self.nf):
            self.employer[pos:pos + N0[i]] = i
            pos += N0[i]
        assert pos <= HW, "jumlah pekerja kurang"
        self.HW, self.HI = HW, p["inactive"]
        self.w_h = np.where(self.employer >= 0, self.w_bar[np.maximum(self.employer, 0)], 0.0)
        avg_w = self.w_bar.mean()
        unemp0 = self.employer < 0
        self.w_h[unemp0] = p["theta_UB"] * avg_w
        self.sb_inact = p["sb_inact"] * avg_w
        self.sb_other = p["sb_other"] * avg_w

        # ---- indeks harga
        self.Pg = np.ones(S)
        self.P_HH = self.P_CF = self.P_bar = 1.0
        self.PM = 1.0

        # ---- kalibrasi propensitas konsumsi (psi) & investasi rumah (psi_H) agar sesuai data
        Ye = self._expected_income(0.0, 0.0)
        self.psi = sc * GDP * (1 + p["tau_VAT"]) / Ye.sum()
        self.psi_H = I_hh * (1 + p["tau_CF"]) / Ye.sum()
        self.GDP0 = GDP
        self.real0 = dict(G=sg * GDP, X=sx * GDP, M=sm * GDP)
        self.logexo = {k: self.exo[k][3] for k in self.exo}
        self.lastgrowth = {k: self.exo[k][4] for k in self.exo}
        self.hist_logY = list(np.log(self.h.Y.values))
        self.hist_pi = list(self.h.pi.dropna().values)
        self.gov_debt = 0.0
        self.t = 0
        g_hist = self.h.g.dropna().values[-p["trend_window"]:]
        self.g_A = max(0.0, float(np.mean(g_hist)) - p["labour_force_growth"])  # tren produktivitas per kuartal
        self._new_workers = 0.0

    # ------------------------------------------------------------------ helpers
    def _expected_income(self, pie, gam):
        """Pers. (41): pendapatan disposabel yang diharapkan tiap rumah tangga (nominal)."""
        p = PARAM
        pr = self.P_HH * (1 + pie)
        emp = self.employer >= 0
        w_net = np.where(emp, self.w_h * (1 - p["tau_SIW"] - p["tau_INC"] * (1 - p["tau_SIW"])), self.w_h)
        workers = (w_net + self.sb_other) * pr
        inactive = np.full(self.HI, (self.sb_inact + self.sb_other) * pr)
        Pie = self.Pi * (1 + gam) * (1 + pie)                    # pers. (25)
        investors = p["theta_DIV"] * (1 - p["tau_INC"]) * (1 - p["tau_FIRM"]) * np.maximum(0, Pie) + self.sb_other * pr
        return np.concatenate([workers, inactive, investors])

    def _expectations(self):
        """Pers. (6), (7), (9): ekspektasi AR(1) atas log output dan inflasi, diestimasi ulang tiap periode."""
        aY, bY, sY = ar1(np.array(self.hist_logY))
        logYe = aY * self.hist_logY[-1] + bY + self.rng.normal(0, sY)
        gam = np.exp(logYe - self.hist_logY[-1]) - 1
        ap, bp, sp = ar1(np.array(self.hist_pi))
        pie = np.exp(ap * self.hist_pi[-1] + bp + self.rng.normal(0, sp)) - 1
        return gam, pie

    def _exo_step(self, k):
        a, b, sig, lvl0, _ = self.exo[k]
        if PARAM["exo_mode"] == "growth":
            self.lastgrowth[k] = a * self.lastgrowth[k] + b + self.rng.normal(0, sig)
            self.logexo[k] += self.lastgrowth[k]
        else:
            self.logexo[k] = a * self.logexo[k] + b + self.rng.normal(0, sig)
        return self.real0[k] * np.exp(self.logexo[k] - lvl0)

    # ------------------------------------------------------------------ satu periode (kuartal)
    def step(self):
        p, rng = PARAM, self.rng
        self.t += 1
        t = self.t
        gam, pie = self._expectations()                                   # (i) ekspektasi

        # --- transfer sosial tumbuh mengikuti ekspektasi pertumbuhan, pers. (38)-(39)
        self.sb_inact *= (1 + gam)
        self.sb_other *= (1 + gam)
        # --- adaptasi Indonesia: angkatan kerja baru masuk sebagai penganggur & kemajuan teknologi
        self._new_workers += self.HW * p["labour_force_growth"]
        n_new = int(self._new_workers)
        if n_new > 0:
            self._new_workers -= n_new
            self.employer = np.concatenate([self.employer, -np.ones(n_new, int)])
            self.w_h = np.concatenate([self.w_h, np.full(n_new, p["theta_UB"] * self.w_bar.mean())])
            self.HW += n_new
        for arr in (self.alpha_bar, self.w_bar, self.kappa, self.delta):
            arr *= (1 + self.g_A)

        # --- (ii) keputusan perusahaan
        Qs = self.Qd * (1 + gam)                                          # pers. (5)
        unit_lab = self.w_bar * (1 + p["tau_SIF"]) * self.P_HH * (1 + pie) / self.alpha_bar
        unit_mat = (self.a[:, self.sec] * self.Pg[:, None]).sum(0) * (1 + pie) / self.beta
        unit_cap = self.delta / self.kappa * self.P_CF * (1 + pie)
        markup = (p["tau_Y"] + p["tau_K"] + self.pi_bar) * self.P * (1 + pie)
        self.P = unit_lab + unit_mat + unit_cap + markup                  # pers. (8)

        # --- (iii) pasar tenaga kerja
        Nd = np.maximum(1, np.round(Qs / self.alpha_bar)).astype(int)     # pers. (20)
        for i in range(self.nf):
            workers = np.where(self.employer == i)[0]
            if len(workers) > Nd[i]:
                fire = rng.choice(workers, len(workers) - Nd[i], replace=False)
                self.employer[fire] = -1
                self.w_h[fire] = p["theta_UB"] * self.w_h[fire]           # pers. (37)
        N = np.bincount(self.employer[self.employer >= 0], minlength=self.nf)
        vac = np.repeat(np.arange(self.nf), np.maximum(Nd - N, 0))
        rng.shuffle(vac)
        unemployed = np.where(self.employer < 0)[0]
        rng.shuffle(unemployed)
        for h, i in zip(unemployed, vac):
            self.employer[h] = i
        N = np.bincount(self.employer[self.employer >= 0], minlength=self.nf)

        # --- produksi Leontief
        cap = np.minimum.reduce([Qs, self.beta * self.Mst, self.kappa * self.K])
        effort = np.minimum(1.5, cap / np.maximum(N * self.alpha_bar, 1e-9))
        alpha_t = self.alpha_bar * effort                                  # pers. (22)
        w_t = self.w_bar * effort                                          # pers. (23)
        self.Y = np.minimum(cap, alpha_t * N)                              # pers. (12)
        emp = self.employer >= 0
        self.w_h[emp] = w_t[self.employer[emp]]

        # --- permintaan (anggaran nominal per barang)
        Ye = self._expected_income(pie, gam)
        psi = self.psi * self.shock.consumption.get(t, 1.0)
        Chd = psi * Ye / (1 + p["tau_VAT"])                               # pers. (40)
        Ihd = self.psi_H * Ye / (1 + p["tau_CF"])                          # pers. (45)
        Iid = self.delta / self.kappa * Qs                                 # pers. (13)
        # pers. (17) + penyesuaian stok bahan menuju buffer target Y/(omega*beta) (adaptasi skala kecil, lihat README)
        dMd = Qs / self.beta + p["stock_adjust"] * np.maximum(
            0, Qs / (self.beta * p["capacity_util"]) - self.Mst)
        G_real = self._exo_step("G")
        X_real = self._exo_step("X") * self.shock.exports.get(t, 1.0)
        M_real = self._exo_step("M")
        pg_e = self.Pg * (1 + pie)

        buyers = []  # (jenis, indeks, barang g, anggaran nominal)
        nh = len(Ye)
        for g in range(S):
            hb = Chd * self.b["b_HH"][g] + Ihd * self.b["b_CFH"][g]
            buyers += [("H", h, g, hb[h]) for h in range(nh) if hb[h] > 0]
            fb = (self.a[g, self.sec] * dMd + self.b["b_CF"][g] * Iid) * pg_e[g]
            buyers += [("F", i, g, fb[i]) for i in range(self.nf) if fb[i] > 0]
            gb = G_real * self.b["b_G"][g] * pg_e[g] / p["gov_entities"]
            buyers += [("G", j, g, gb) for j in range(p["gov_entities"]) if gb > 0]
            xb = X_real * self.b["b_X"][g] * pg_e[g] / p["foreign_buyers"]
            buyers += [("X", j, g, xb) for j in range(p["foreign_buyers"]) if xb > 0]
        order = rng.permutation(len(buyers))

        # penjual: perusahaan domestik + satu importir per barang
        self.PM *= (1 + pie)
        stock = np.concatenate([self.Sinv + self.Y, M_real * self.b["b_M"]])
        price = np.concatenate([self.P, np.full(S, self.PM)])
        sizes = np.concatenate([self.Y, M_real * self.b["b_M"]])
        good = np.concatenate([self.sec, np.arange(S)])
        sellers_g, prob_g = [], []
        for g in range(S):                                                 # Lampiran A.1.1
            idx = np.where(good == g)[0]
            pp = np.exp(-price[idx]); pp /= pp.sum()
            ps = sizes[idx] / sizes[idx].sum()
            sellers_g.append(idx)
            prob_g.append((pp + ps) / 2)
        sold = np.zeros(len(stock))
        unmet = np.zeros(len(stock))
        spent = {"H": np.zeros(nh), "F_mat": np.zeros(self.nf), "F_inv": np.zeros(self.nf), "G": 0.0, "X": 0.0}
        real = {"H": np.zeros(nh), "F": np.zeros((self.nf, S)), "G": 0.0, "X": 0.0}
        # urutan kunjungan tiap pembeli: sampel berbobot tanpa pengembalian (trik Gumbel-max).
        # Bila penjual pilihan pertama kehabisan stok, pembeli beralih ke penjual berikutnya (Lampiran A.1.1).
        n_by_g = np.bincount([bb[2] for bb in buyers], minlength=S)
        visit_order = []
        for g in range(S):
            keys = np.log(prob_g[g])[None, :] + rng.gumbel(size=(n_by_g[g], len(sellers_g[g])))
            visit_order.append(sellers_g[g][np.argsort(-keys, axis=1)])
        row_of = np.zeros(len(buyers), int)
        cnt = np.zeros(S, int)
        for n_, bb in enumerate(buyers):
            row_of[n_] = cnt[bb[2]]
            cnt[bb[2]] += 1
        for o in order:
            kind, k, g, budget = buyers[o]
            visit = visit_order[g][row_of[o]]
            first_short = -1
            for s_ in visit:
                if budget <= 1e-12:
                    break
                want = budget / price[s_]
                q = min(want, stock[s_])
                if q < want and first_short < 0:
                    first_short = s_
                stock[s_] -= q
                sold[s_] += q
                budget -= q * price[s_]
                val = q * price[s_]
                if kind == "H":
                    spent["H"][k] += val; real["H"][k] += q
                elif kind == "F":
                    real["F"][k, g] += q
                    spent["F_mat"][k] += val  # dipisah di bawah secara proporsional
                elif kind == "G":
                    spent["G"] += val; real["G"] += q
                else:
                    spent["X"] += val; real["X"] += q
            if budget > 1e-12 and first_short >= 0:
                # permintaan berlebih: sisa anggaran yang tak terpenuhi dicatat pada perusahaan pertama yang kehabisan stok
                unmet[first_short] += budget / price[first_short]

        # --- hasil penjualan perusahaan (pers. 1-4)
        nfm = self.nf
        self.Q = sold[:nfm]
        self.Qd = self.Q + unmet[:nfm]
        self.Sinv = self.Sinv + self.Y - self.Q
        # pembagian pembelian perusahaan menjadi bahan antara vs investasi, proporsional rencana
        plan_mat = (self.a[:, self.sec] * dMd).T                           # (nf, S)
        plan_inv = np.outer(Iid, self.b["b_CF"])
        share_mat = np.divide(plan_mat, plan_mat + plan_inv, out=np.zeros_like(plan_mat), where=(plan_mat + plan_inv) > 0)
        dM = (real["F"] * share_mat).sum(1)
        Ii = (real["F"] * (1 - share_mat)).sum(1)
        self.Mst = self.Mst - self.Y / self.beta + dM                     # pers. (19)
        self.K = self.K - self.delta / self.kappa * self.Y + Ii            # pers. (16)

        # --- indeks harga (pers. 10-11)
        P_bar_old = self.P_bar
        self.P_bar = (self.P * self.Y).sum() / self.Y.sum()
        for g in range(S):
            m = self.sec == g
            self.Pg[g] = (self.P[m] * self.Y[m]).sum() / self.Y[m].sum()
        self.P_HH = float(self.b["b_HH"] @ self.Pg)
        self.P_CF = float(self.b["b_CF"] @ self.Pg)
        pi_t = np.log(self.P_bar / P_bar_old)

        # --- laba, pajak, kas perusahaan (Lampiran A.1.7-A.1.8, disederhanakan)
        r_loan = self.r_bar + p["mu"]
        wage_cost = np.bincount(self.employer[emp], weights=self.w_h[emp], minlength=nfm) * (1 + p["tau_SIF"]) * self.P_HH
        mat_cost = (self.a[:, self.sec] * self.Pg[:, None]).sum(0) * self.Y / self.beta
        dep_cost = self.delta / self.kappa * self.P_CF * self.Y
        tax_prod = (p["tau_Y"] + p["tau_K"]) * self.P * self.Y
        interest = r_loan * np.maximum(0, -self.D) - self.r_bar * np.maximum(0, self.D)
        self.Pi = self.P * self.Q - wage_cost - mat_cost - dep_cost - tax_prod - interest
        ctax = p["tau_FIRM"] * np.maximum(0, self.Pi)
        div = p["theta_DIV"] * (1 - p["tau_FIRM"]) * np.maximum(0, self.Pi)
        self.D += self.Pi + dep_cost + mat_cost - spent["F_mat"] - ctax - div

        # --- bank sentral: aturan Taylor (pers. 69) dengan variabel domestik
        tr = self.taylor
        GDP_real = (self.Y * (1 - 1 / self.beta)).sum()
        gam_t = np.log(GDP_real / self._gdp_prev) if hasattr(self, "_gdp_prev") else np.log(GDP_real / self.GDP0)
        self._gdp_prev = GDP_real
        self.r_bar = max(0.0, tr["rho"] * self.r_bar + (1 - tr["rho"]) * (
            tr["r_star"] + tr["pi_star"] + tr["xi_pi"] * (pi_t - tr["pi_star"]) + tr["xi_g"] * gam_t))

        # --- pemerintah (dicatat agregat, Lampiran A.3)
        taxes = ctax.sum() + tax_prod.sum() + p["tau_VAT"] * spent["H"].sum()
        ub = self.w_h[self.employer < 0].sum()
        transfers = (self.sb_inact * self.HI + self.sb_other * nh + ub) * self.P_HH
        self.gov_debt += spent["G"] + transfers - taxes

        # --- perbarui riwayat untuk pembelajaran AR(1)
        self.hist_logY.append(self.hist_logY[-1] + gam_t)
        self.hist_pi.append(pi_t)
        return dict(t=t, GDP=GDP_real, pi=pi_t, r=self.r_bar, gam_e=gam, pi_e=pie,
                    unemp=float((self.employer < 0).mean()), C=real["H"].sum(), G=real["G"], X=real["X"],
                    M=float(M_real))


def simulate(df_hist: pd.DataFrame, horizon: int = 8, n_mc: int = 50, seed0: int = 0,
             shock: Shock | None = None) -> pd.DataFrame:
    """Jalankan n_mc simulasi Monte Carlo, kembalikan semua lintasan (kolom: mc, t, GDP, pi, r, ...)."""
    out = []
    for m in range(n_mc):
        model = ABM(df_hist, seed=seed0 + m, shock=shock)
        for _ in range(horizon):
            rec = model.step()
            rec["mc"] = m
            out.append(rec)
    res = pd.DataFrame(out)
    res["GDP_idx"] = res.GDP / 100.0  # rasio terhadap PDB periode acuan
    return res
