"""
KRİPTO ALADDİN — akıllı paranın izini süren, risk bütçesiyle düşünen kripto motoru
==================================================================================

Eski stratejilerin hiçbir kuralını kullanmaz. Üç soru sorar:

 A) AKILLI PARA NE YAPIYOR?  (piyasa geneli, BTC + ETH)
    S1  Akıllı para ↔ kalabalık ayrışması: Binance'te en büyük traderların (teminatı en yüksek
        %20) dolar ağırlıklı long/short oranı ile TÜM hesapların oranı arasındaki fark.
        Büyükler long'a, kalabalık short'a dönüyorsa (+), tersi (−).
    S2  Açık pozisyon (OI) ↔ fiyat: fiyat↑ OI↑ yeni para (+) · fiyat↓ OI↑ yeni short (−) ·
        fiyat↑ OI↓ short kapama (zayıf) · fiyat↓ OI↓ long tasfiyesi (temizlik).
    S3  Kaldıraç kalabalığı: vadeli prim endeksi (fonlamanın kaynağı) aşırı yüksekse herkes
        long → tehlike (−); aşırı negatifse short sıkışması potansiyeli (+).
    S4  Coinbase primi: ABD'li kurumların alım yeri Coinbase'de BTC, Binance'ten pahalıysa (+).
    S5  Stablecoin basımı: piyasadaki toplam stablecoin 30 günde büyüyorsa taze para (+).
    S6  BlackRock IBIT/ETHA ETF para akışı göstergesi.
    → Akıllı para skoru (−6…+6): BİRİKİM / NÖTR / DAĞITIM.

 B) AKILLI PARA HANGİ COİNE GİRİYOR?  (vadelisi olan likit coinler)
    Coin başına: büyük trader ↔ kalabalık ayrışması, OI ↔ fiyat, kaldıraç kalabalığı ve
    spot'ta agresif alıcı payındaki artış (piyasa emriyle alım / toplam hacim).

 C) ALADDİN RİSK MOTORU  (kural değil, risk bütçesi)
    Aday coinler → risk paritesi (ağırlık ∝ skor eğimi / oynaklık) → hedef oynaklık (%45) ile
    toplam kripto maruziyeti → akıllı para çarpanı → korelasyon rejimi (her şey aynı yönde
    hareket ediyorsa çeşitlendirme yok sayılır) → kalan USDT. Ardından VaR/CVaR, risk katkısı,
    kriz provası ve tahmini tasfiye mıknatısları (botların stop/tasfiye yığınları).

 KANIT  Her akıllı para işareti geçmiş veride BTC'nin sonraki 7 günüyle sınanır (örtüşmesiz).
        Coin skoru, haftalık kesitsel IC ile sınanır. Sonuç ne çıkarsa raporda yazar.

Veri (hepsi ücretsiz, GitHub Actions'tan erişilebilir):
  data.binance.vision  vadeli günlük metrics (OI, büyük trader/kalabalık oranları) + prim endeksi
  data-api.binance.vision  spot mumlar (agresif alıcı hacmi dahil)
  api.exchange.coinbase.com  Coinbase BTC-USD/ETH-USD · stablecoins.llama.fi  stablecoin arzı
  tvDatafeed  IBIT, ETHA

Kullanım: python kripto_aladdin.py --selftest | --gunluk | --haftalik [--portfoy "BTC:0.01,ETH:0.2"]
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import warnings
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

CIKTI = "sonuc"
PANEL = os.path.join(CIKTI, "panel.json")
VERI = "veri"                      # önbellek (git'e girmez, Actions cache)
PLAN = "portfoy.json"

ARSIV = "https://data.binance.vision/data/futures/um/daily"
SPOT = "https://data-api.binance.vision/api/v3"
CB = "https://api.exchange.coinbase.com/products"
LLAMA = "https://stablecoins.llama.fi/stablecoincharts/all"

GUN = 365
COIN_N = 30                        # akıllı para izlenen coin sayısı (vadelisi olan en likitler)
GECMIS_GUN_ANA = 240               # BTC/ETH metrics geçmişi
GECMIS_GUN_COIN = 120              # diğer coinler
HEDEF_VOL = 0.45                   # yıllık hedef portföy oynaklığı (kripto kısmı + USDT)
MAKS_ALT = 0.15
MAKS_TEK = 0.40
ALT_N = 6
CARPAN = {"BİRİKİM": 1.0, "NÖTR": 0.75, "DAĞITIM": 0.4}
KALDIRAC = (10, 25, 50)
VARSAYILAN_KATKI = 250.0
STABIL = {"USDC", "FDUSD", "TUSD", "BUSD", "DAI", "USDP", "USDS", "PYUSD", "USD1", "EUR", "EURI", "AEUR",
          "TRY", "BRL", "GBP", "PAXG", "XUSD", "USDE", "BFUSD", "RLUSD", "U", "WBTC", "WBETH", "BNSOL"}
SINYAL_AD = {"s1_ayrisma": "Büyük trader ↔ kalabalık", "s2_oi_fiyat": "Açık pozisyon ↔ fiyat",
             "s3_kaldirac": "Kaldıraç kalabalığı", "s4_coinbase": "Coinbase primi (ABD kurumları)",
             "s5_stabil": "Stablecoin basımı", "s6_etf": "BlackRock ETF akışı"}


# ======================================================================= yardımcılar
def _f(x, d=1):
    try:
        if x is None or (isinstance(x, float) and np.isnan(x)):
            return "–"
        return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")
    except Exception:  # noqa: BLE001
        return str(x)


def _r(x, d=3):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), d)


def _get(url, params=None, json_=True, deneme=4, timeout=30):
    import requests  # noqa: PLC0415
    for i in range(deneme):
        try:
            r = requests.get(url, params=params, timeout=timeout, headers={"User-Agent": "kripto-aladdin/1.0"})
            if r.status_code == 200:
                return r.json() if json_ else r.content
            if r.status_code == 404:
                return None
        except Exception:  # noqa: BLE001
            pass
        time.sleep(1.5 * (i + 1))
    return None


def cmf(df, n=20):
    rng = (df["high"] - df["low"]).replace(0, np.nan)
    clv = (((df["close"] - df["low"]) - (df["high"] - df["close"])) / rng).fillna(0)
    return (clv * df["volume"]).rolling(n).sum() / df["volume"].rolling(n).sum().replace(0, np.nan)


def zskor(s, n):
    return (s - s.rolling(n, min_periods=max(10, n // 3)).mean()) / s.rolling(n, min_periods=max(10, n // 3)).std()


# ======================================================================= VERİ: spot
def spot_evren(n):
    t = _get(f"{SPOT}/ticker/24hr") or []
    sat = []
    for x in t:
        s = x.get("symbol", "")
        if s.endswith("USDT") and s[:-4] and s[:-4] not in STABIL and not s[:-4].endswith(("UP", "DOWN", "BULL", "BEAR")):
            try:
                sat.append((s[:-4], float(x.get("quoteVolume", 0))))
            except ValueError:
                pass
    sat.sort(key=lambda z: -z[1])
    return [b for b, _ in sat[:n]]


def spot_kline(baz, aralik="1d", limit=1000):
    k = _get(f"{SPOT}/klines", {"symbol": f"{baz}USDT", "interval": aralik, "limit": limit})
    if not k:
        return None
    d = pd.DataFrame(k, columns=["t", "open", "high", "low", "close", "volume", "ct", "qv", "n", "tb", "tq", "x"])
    d.index = pd.to_datetime(d["t"], unit="ms")
    d = d[["open", "high", "low", "close", "volume", "qv", "tq"]].astype(float)
    simdi = pd.Timestamp.now(tz="UTC").tz_localize(None)
    son_kapanis = d.index[-1] + (pd.Timedelta(days=1) if aralik == "1d" else pd.Timedelta(hours=1))
    return d.iloc[:-1] if son_kapanis > simdi else d


# ======================================================================= VERİ: vadeli arşiv
def _zip_csv(icerik):
    with zipfile.ZipFile(io.BytesIO(icerik)) as z:
        return pd.read_csv(z.open(z.namelist()[0]))


def metrics_gun(sym, gun):
    """Bir günün 5 dk'lık metrics dosyası → saatlik özet (önbellekli)."""
    yol = os.path.join(VERI, "metrics", sym, f"{gun}.csv")
    if os.path.exists(yol):
        try:
            return pd.read_csv(yol, index_col=0, parse_dates=True)
        except Exception:  # noqa: BLE001
            pass
    b = _get(f"{ARSIV}/metrics/{sym}/{sym}-metrics-{gun}.zip", json_=False, deneme=2)
    if b is None:
        return None
    try:
        d = _zip_csv(b)
    except Exception:  # noqa: BLE001
        return None
    d.columns = [c.strip().lower() for c in d.columns]
    if "create_time" not in d:
        return None
    d.index = pd.to_datetime(d["create_time"])
    kol = {"sum_open_interest_value": "oi", "sum_toptrader_long_short_ratio": "buyuk",
           "count_long_short_ratio": "kalabalik", "count_toptrader_long_short_ratio": "buyuk_hesap",
           "sum_taker_long_short_vol_ratio": "taker"}
    d = d[[c for c in kol if c in d]].rename(columns=kol).apply(pd.to_numeric, errors="coerce")
    h = d.resample("1h").last().dropna(how="all")
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    h.to_csv(yol)
    return h


def _prim_oku(b):
    """premiumIndexKlines zip → (open+close)/2 ortalaması; başlıklı ya da başlıksız."""
    z = zipfile.ZipFile(io.BytesIO(b))
    ham = z.read(z.namelist()[0]).decode("utf-8", errors="replace")
    ilk = ham.splitlines()[0] if ham else ""
    alan0 = ilk.split(",")[0].strip()
    try:
        float(alan0)
        baslik = None          # ilk alan sayı → başlıksız dosya (5.5e-05 gibi değerler 'e' içerir!)
    except ValueError:
        baslik = 0
    d = pd.read_csv(io.StringIO(ham), header=baslik)
    d = d.iloc[:, :5]
    d.columns = ["t", "open", "high", "low", "close"]
    return float(((pd.to_numeric(d["open"], errors="coerce") + pd.to_numeric(d["close"], errors="coerce")) / 2).mean())


def prim_gun(sym, gun):
    yol = os.path.join(VERI, "prim", sym, f"{gun}.csv")
    if os.path.exists(yol):
        try:
            return pd.read_csv(yol, index_col=0, parse_dates=True)
        except Exception:  # noqa: BLE001
            pass
    deger = None
    for aralik in ("1d", "1h", "8h"):          # günlük klasörde 1d yoksa saatlikten ortalama
        b = _get(f"{ARSIV}/premiumIndexKlines/{sym}/{aralik}/{sym}-{aralik}-{gun}.zip", json_=False, deneme=2)
        if b is None:
            continue
        try:
            deger = _prim_oku(b)
            break
        except Exception as ex:  # noqa: BLE001
            if not getattr(prim_gun, "_uyari", False):
                prim_gun._uyari = True
                print(f"  prim okuma hatası {sym} {gun} {aralik}: {ex!r} · ilk baytlar {b[:60]!r}")
            continue
    if deger is None or not np.isfinite(deger):
        return None
    out = pd.DataFrame({"prim": [deger]}, index=[pd.Timestamp(gun)])
    os.makedirs(os.path.dirname(yol), exist_ok=True)
    out.to_csv(yol)
    return out


def vadeli_indir(coinler, gunler_ana, gunler_coin, is_parcacigi=24):
    """{coin: {"saatlik": metrics(1h), "gunluk": metrics(1d)+prim}}"""
    bugun = datetime.now(timezone.utc).date()
    isler = []
    for c in coinler:
        n = gunler_ana if c in ("BTC", "ETH") else gunler_coin
        for i in range(1, n + 1):
            isler.append((c, str(bugun - timedelta(days=i))))

    def is_(x):
        c, g = x
        return c, g, metrics_gun(f"{c}USDT", g), prim_gun(f"{c}USDT", g)

    with ThreadPoolExecutor(is_parcacigi) as ex:
        sonuc = list(ex.map(is_, isler))
    out = {}
    for c in coinler:
        m = [r[2] for r in sonuc if r[0] == c and r[2] is not None]
        p = [r[3] for r in sonuc if r[0] == c and r[3] is not None]
        if len(m) < 20:
            continue
        sa = pd.concat(m).sort_index()
        sa = sa[~sa.index.duplicated(keep="last")]
        gu = sa.resample("1D").agg({k: ("last" if k == "oi" else "mean") for k in sa.columns})
        if p:
            pr = pd.concat(p).sort_index()
            gu = gu.join(pr[~pr.index.duplicated(keep="last")], how="left")
        out[c] = {"saatlik": sa, "gunluk": gu}
    return out


# ======================================================================= VERİ: diğer
def coinbase(urun, gun=600):
    parca, son = [], datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    for k in range(0, gun, 290):
        bit = son - timedelta(days=k)
        bas = bit - timedelta(days=290)
        d = _get(f"{CB}/{urun}/candles", {"granularity": 86400, "start": bas.isoformat(), "end": bit.isoformat()})
        if d:
            parca += d
    if not parca:
        return None
    d = pd.DataFrame(parca, columns=["t", "low", "high", "open", "close", "volume"]).drop_duplicates("t")
    d.index = pd.to_datetime(d["t"], unit="s")
    return d.sort_index()["close"].astype(float)


def stablecoin_arz():
    d = _get(LLAMA, timeout=60)
    if not d:
        return None
    s = pd.Series({pd.to_datetime(int(x["date"]), unit="s"): x.get("totalCirculatingUSD", {}).get("peggedUSD", np.nan)
                   for x in d if "date" in x}, dtype=float)
    return s.sort_index().dropna()


def etf_indir():
    out = {}
    try:
        from tvDatafeed import Interval, TvDatafeed  # noqa: PLC0415
        tv = TvDatafeed()
    except Exception:  # noqa: BLE001
        return out
    for ad in ("IBIT", "ETHA"):
        for _ in range(3):
            try:
                d = tv.get_hist(ad, exchange="NASDAQ", interval=Interval.in_daily, n_bars=600)
                if d is not None and len(d):
                    d = d.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
                    d.index = pd.to_datetime(d.index).normalize()
                    out[ad] = d
                    break
            except Exception:  # noqa: BLE001
                pass
    return out


# ======================================================================= A) AKILLI PARA — piyasa
def ayrisma_serisi(gunluk):
    """ln(büyük trader pozisyon oranı) − ln(kalabalık oranı); 7g ort., 60g z-skoru."""
    if gunluk is None or not {"buyuk", "kalabalik"} <= set(gunluk.columns):
        return None
    d = np.log(gunluk["buyuk"].clip(lower=1e-6)) - np.log(gunluk["kalabalik"].clip(lower=1e-6))
    return zskor(d.rolling(7, min_periods=4).mean(), 60)


def oi_fiyat(oi, fiyat, n=7, esik=0.02):
    """Çeyrek: +1 yeni para long, −1 yeni short, 0 diğer; ayrıca etiket."""
    o = oi.pct_change(n)
    f = fiyat.reindex(oi.index).ffill().pct_change(n)
    sk = np.where((f > esik) & (o > esik), 1, np.where((f < -esik) & (o > esik), -1, 0))
    et = np.select([(f > esik) & (o > esik), (f < -esik) & (o > esik), (f > esik) & (o < -esik), (f < -esik) & (o < -esik)],
                   ["yeni para long'a giriyor", "yeni short açılıyor", "short kapama (zayıf yükseliş)",
                    "long tasfiyesi (temizlik)"], "belirgin akış yok")
    return pd.Series(sk, index=oi.index), pd.Series(et, index=oi.index), o, f


def piyasa_sinyalleri(vad, spot, cb, stabil, etf):
    """Günlük sinyal tablosu (−1/0/+1) — her işaret ayrı sınanabilsin diye tarihsel."""
    btc = spot["BTC"]["close"]
    idx = btc.index
    T = pd.DataFrame(index=idx)
    T["btc"] = btc
    # S1: BTC+ETH ayrışması ortalaması
    zs = [ayrisma_serisi(vad[c]["gunluk"]).reindex(idx) for c in ("BTC", "ETH") if c in vad and ayrisma_serisi(vad[c]["gunluk"]) is not None]
    if zs:
        z = pd.concat(zs, axis=1).mean(axis=1)
        T["ayrisma_z"] = z
        T["s1_ayrisma"] = np.where(z > 0.75, 1, np.where(z < -0.75, -1, 0))
    # S2: OI ↔ fiyat (BTC)
    if "BTC" in vad:
        sk, et, o, f = oi_fiyat(vad["BTC"]["gunluk"]["oi"], btc)
        T["s2_oi_fiyat"] = sk.reindex(idx)
        T["oi_7g"] = o.reindex(idx)
        T["oi_etiket"] = et.reindex(idx)
    # S3: kaldıraç kalabalığı (prim endeksi z)
    pz = [zskor(vad[c]["gunluk"]["prim"].rolling(7, min_periods=3).mean(), 120).reindex(idx)
          for c in ("BTC", "ETH") if c in vad and "prim" in vad[c]["gunluk"]]
    if pz:
        z = pd.concat(pz, axis=1).mean(axis=1)
        T["prim_z"] = z
        T["prim_btc"] = vad["BTC"]["gunluk"]["prim"].reindex(idx) if "BTC" in vad and "prim" in vad["BTC"]["gunluk"] else np.nan
        T["s3_kaldirac"] = np.where(z > 1.5, -1, np.where(z < -1.0, 1, 0))
    # S4: Coinbase primi
    if cb is not None:
        pr = (cb.reindex(idx) / btc - 1)
        p7 = pr.rolling(7, min_periods=4).mean()
        T["coinbase_prim"] = p7
        z = zskor(p7, 180)
        T["s4_coinbase"] = np.where((z > 0.5) & (p7 > 0), 1, np.where((z < -0.5) & (p7 < 0), -1, 0))
    # S5: stablecoin arzı 30g
    if stabil is not None:
        st = stabil.reindex(idx).ffill()
        g = st.pct_change(30)
        T["stabil_30g"] = g
        T["stabil_toplam"] = st
        T["s5_stabil"] = np.where(g > 0.02, 1, np.where(g < 0, -1, 0))
    # S6: ETF akışı
    if "IBIT" in etf:
        c = cmf(etf["IBIT"], 20).reindex(idx).ffill()
        T["ibit_cmf"] = c
        T["s6_etf"] = np.where(c > 0.05, 1, np.where(c < -0.05, -1, 0))
    skor_kol = [k for k in SINYAL_AD if k in T]
    T["skor"] = T[skor_kol].fillna(0).sum(axis=1)
    T["durum"] = np.select([T["skor"] >= 2, T["skor"] <= -2], ["BİRİKİM", "DAĞITIM"], "NÖTR")
    return T, skor_kol


def sinyal_kaniti(T, kolonlar, ufuk=7):
    """Her sinyal: +1 iken ve −1 iken BTC'nin sonraki 'ufuk' günü (örtüşmesiz)."""
    fwd = T["btc"].shift(-ufuk) / T["btc"] - 1
    out = []
    for k in kolonlar + ["skor"]:
        if k not in T:
            continue
        d = pd.DataFrame({"s": T[k], "f": fwd}).dropna().iloc[::ufuk]
        if k == "skor":
            d["s"] = np.sign(d["s"])
        pos, neg = d[d["s"] > 0]["f"], d[d["s"] < 0]["f"]
        fark = pos.mean() - neg.mean() if len(pos) and len(neg) else np.nan
        se = np.sqrt(pos.var(ddof=1) / max(len(pos), 1) + neg.var(ddof=1) / max(len(neg), 1)) if len(pos) > 1 and len(neg) > 1 else np.nan
        out.append({"sinyal": SINYAL_AD.get(k, "Toplam akıllı para skoru"), "donem": int(len(d)),
                    "arti_n": int(len(pos)), "arti_ort_%": _r(pos.mean() * 100, 1) if len(pos) else None,
                    "eksi_n": int(len(neg)), "eksi_ort_%": _r(neg.mean() * 100, 1) if len(neg) else None,
                    "fark_%": _r(fark * 100, 1), "t": _r(fark / se, 2) if se and se > 0 else None})
    return out


# ======================================================================= B) AKILLI PARA — coin
def coin_skorlari(vad, spot):
    sat = []
    for c, v in vad.items():
        g = v["gunluk"]
        if c not in spot or len(g) < 30:
            continue
        s = spot[c]
        z1 = ayrisma_serisi(g)
        sk, et, o, f = oi_fiyat(g["oi"], s["close"])
        pz = zskor(g["prim"].rolling(7, min_periods=3).mean(), 90) if "prim" in g else None
        tr = (s["tq"] / s["qv"].replace(0, np.nan))
        agr = tr.rolling(7).mean() - tr.rolling(30).mean()
        sat.append({"coin": c,
                    "ayrisma_z": _r(z1.dropna().iloc[-1] if z1 is not None and z1.notna().any() else np.nan, 2),
                    "oi_fiyat": int(sk.iloc[-1]) if len(sk) else 0, "oi_etiket": str(et.iloc[-1]) if len(et) else "",
                    "oi_7g_%": _r(o.iloc[-1] * 100, 1), "fiyat_7g_%": _r(f.iloc[-1] * 100, 1),
                    "prim_z": _r(pz.dropna().iloc[-1], 2) if pz is not None and pz.notna().any() else None,
                    "agresif_alici_%": _r(agr.iloc[-1] * 100, 2)})
    t = pd.DataFrame(sat).set_index("coin") if sat else pd.DataFrame()
    if t.empty:
        return t
    ag = t["agresif_alici_%"].astype(float)
    ag_z = (ag - ag.mean()) / (ag.std() or 1)
    bil = pd.DataFrame({"a": t["ayrisma_z"].astype(float).clip(-3, 3) / 1.5,
                        "o": t["oi_fiyat"].astype(float),
                        "p": -t["prim_z"].astype(float).clip(-3, 3).fillna(0) / 3,
                        "g": ag_z.clip(-3, 3) / 1.5})
    t["akilli_skor"] = bil.mean(axis=1, skipna=True).round(2)
    return t.sort_values("akilli_skor", ascending=False)


def coin_skor_kaniti(vad, spot, ufuk=7, min_kesit=10):
    """Geçmişte her hafta coin skorunu yeniden hesapla → sonraki 7 gün BTC'ye göre getiriyle IC."""
    btc = spot["BTC"]["close"]
    paneller = {}
    for c, v in vad.items():
        if c not in spot:
            continue
        g = v["gunluk"]
        s = spot[c]
        z1 = ayrisma_serisi(g)
        sk, _, _, _ = oi_fiyat(g["oi"], s["close"])
        pz = zskor(g["prim"].rolling(7, min_periods=3).mean(), 90) if "prim" in g else pd.Series(0, index=g.index)
        tr = s["tq"] / s["qv"].replace(0, np.nan)
        agr = (tr.rolling(7).mean() - tr.rolling(30).mean()).reindex(g.index)
        fwd = (s["close"].shift(-ufuk) / s["close"] - 1).reindex(g.index) - (btc.shift(-ufuk) / btc - 1).reindex(g.index)
        paneller[c] = pd.DataFrame({"a": (z1 if z1 is not None else pd.Series(np.nan, index=g.index)).clip(-3, 3) / 1.5,
                                    "o": sk.astype(float), "p": -pz.clip(-3, 3).fillna(0) / 3, "g_ham": agr, "fwd": fwd})
    if len(paneller) < min_kesit:
        return None
    tarihler = sorted(set().union(*[p.index for p in paneller.values()]))
    ic = []
    for t in tarihler[60::ufuk]:
        rows = {c: p.loc[t] for c, p in paneller.items() if t in p.index and pd.notna(p.loc[t, "fwd"])}
        if len(rows) < min_kesit:
            continue
        d = pd.DataFrame(rows).T
        gz = (d["g_ham"] - d["g_ham"].mean()) / (d["g_ham"].std() or 1)
        sk = pd.concat([d["a"], d["o"], d["p"], gz.clip(-3, 3) / 1.5], axis=1).mean(axis=1, skipna=True)
        if sk.nunique() > 2:
            ic.append(sk.rank().corr(d["fwd"].rank()))
    ic = np.array([x for x in ic if pd.notna(x)])
    if len(ic) < 5:
        return None
    return {"donem": len(ic), "ic_ort": _r(ic.mean(), 3), "t": _r(ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic))), 2),
            "pozitif_%": _r((ic > 0).mean() * 100, 0)}


# ======================================================================= tasfiye mıknatısları
def tasfiye_miknatislari(saatlik, fiyat_1h, gun=30, kova=0.005):
    """Tahmini: saatlik OI artışlarını o saatin fiyatından 10x/25x/50x kaldıraçla açılmış yarı long
    yarı short pozisyon sayar; tasfiye fiyatları kovalara toplanır. Fiyatın sonradan geçtiği
    seviyeler (zaten tasfiye olmuş) çıkarılır. Sonuç: altta long, üstte short tasfiye yığınları."""
    if saatlik is None or fiyat_1h is None or "oi" not in saatlik:
        return None
    oi = saatlik["oi"].dropna()
    oi = oi[oi.index >= oi.index.max() - pd.Timedelta(days=gun)]
    px = fiyat_1h["close"].reindex(oi.index, method="nearest")
    lo = fiyat_1h["low"]
    hi = fiyat_1h["high"]
    d = oi.diff().clip(lower=0).dropna()
    son = float(fiyat_1h["close"].iloc[-1])
    yig = {}
    for t, dv in d.items():
        if dv <= 0:
            continue
        p = px.loc[t]
        sonra = fiyat_1h[fiyat_1h.index > t]
        minp = sonra["low"].min() if len(sonra) else p
        maxp = sonra["high"].max() if len(sonra) else p
        for lev in KALDIRAC:
            l_liq = p * (1 - 1 / lev)
            s_liq = p * (1 + 1 / lev)
            pay = dv / (2 * len(KALDIRAC))
            if minp > l_liq:      # henüz tasfiye olmamış long
                k = round(np.log(l_liq / son) / kova)
                yig[("long", k)] = yig.get(("long", k), 0) + pay
            if maxp < s_liq:      # henüz tasfiye olmamış short
                k = round(np.log(s_liq / son) / kova)
                yig[("short", k)] = yig.get(("short", k), 0) + pay
    if not yig:
        return None
    _ = lo, hi
    sat = [{"yon": y, "fiyat": round(son * np.exp(k * kova), 2), "uzaklik_%": round((np.exp(k * kova) - 1) * 100, 1),
            "tahmini_musd": round(v / 1e6, 1)} for (y, k), v in yig.items()]
    df = pd.DataFrame(sat)
    longs = df[(df["yon"] == "long") & (df["uzaklik_%"] < 0) & (df["uzaklik_%"] > -25)].nlargest(3, "tahmini_musd")
    shorts = df[(df["yon"] == "short") & (df["uzaklik_%"] > 0) & (df["uzaklik_%"] < 25)].nlargest(3, "tahmini_musd")
    return {"fiyat": son, "long_tasfiye_alti": longs.sort_values("uzaklik_%", ascending=False).to_dict("records"),
            "short_tasfiye_ustu": shorts.sort_values("uzaklik_%").to_dict("records")}


# ======================================================================= C) ALADDİN RİSK MOTORU
def getiri_matrisi(spot, coinler, gun=365):
    kap = pd.DataFrame({c: spot[c]["close"] for c in coinler if c in spot}).tail(gun + 1)
    return np.log(kap.ffill(limit=3)).diff().dropna(how="all").fillna(0)


def risk_motoru(spot, coin_tab, durum):
    adaylar = ["BTC", "ETH"]
    if len(coin_tab):
        f7 = pd.to_numeric(coin_tab["fiyat_7g_%"], errors="coerce").fillna(0)
        o7 = pd.to_numeric(coin_tab["oi_7g_%"], errors="coerce").fillna(0)
        isinmis = (f7 > 50) | (o7 > 150)                     # pompa: Aladdin kovalamaz
        gecmis = pd.Series({c: len(spot[c]) >= 180 if c in spot else False for c in coin_tab.index})
        alts = coin_tab[(coin_tab["akilli_skor"] > 0) & ~coin_tab.index.isin(["BTC", "ETH"]) & ~isinmis & gecmis]
        adaylar += list(alts.head(ALT_N).index)
    adaylar = [c for c in adaylar if c in spot]
    R = getiri_matrisi(spot, adaylar, 180)
    # korelasyon rejimi
    C30 = R.tail(30).corr()
    ust = C30.values[np.triu_indices(len(C30), 1)]
    ort_kor = float(np.nanmean(ust)) if len(ust) else np.nan
    cokus = bool(pd.notna(ort_kor) and ort_kor > 0.8)
    if cokus:
        adaylar = adaylar[:4]
        R = R[adaylar]
    vol = R.tail(60).std() * np.sqrt(GUN)
    egim = pd.Series(1.0, index=adaylar)
    if len(coin_tab):
        for c in adaylar:
            if c in coin_tab.index:
                egim[c] = 1 + 0.5 * float(np.clip(coin_tab.loc[c, "akilli_skor"], -1, 1))
    w = egim / vol.clip(lower=0.2)
    w = w / w.sum()
    for _ in range(30):  # tavanlar
        tavan = pd.Series({c: (MAKS_TEK if c in ("BTC", "ETH") else MAKS_ALT) for c in w.index})
        fazla = (w - tavan).clip(lower=0).sum()
        w = np.minimum(w, tavan)
        serbest = w < tavan - 1e-12
        if fazla <= 1e-12 or not serbest.any():
            break
        w[serbest] += fazla * w[serbest] / w[serbest].sum()
    w = w / w.sum()
    S = R.tail(90).cov().values * GUN
    S = 0.8 * S + 0.2 * np.diag(np.diag(S))
    tahmini_vol = float(np.sqrt(w.values @ S @ w.values))
    vol_carpan = min(1.0, HEDEF_VOL / tahmini_vol) if tahmini_vol > 0 else 1.0
    maruziyet = vol_carpan * CARPAN[durum]
    agirlik = (w * maruziyet).round(4)
    gerekce = [f"Hedef oynaklık %{_f(HEDEF_VOL * 100, 0)} / kripto sepetinin tahmini oynaklığı %{_f(tahmini_vol * 100, 0)} → ×{_f(vol_carpan, 2)}",
               f"Akıllı para durumu {durum} → ×{_f(CARPAN[durum], 2)}",
               f"30 günlük ortalama korelasyon {_f(ort_kor, 2)}" + (" → çeşitlendirme çöktü, sepet daraltıldı" if cokus else "")]
    return agirlik, 1 - agirlik.sum(), {"tahmini_vol_%": _r(tahmini_vol * 100, 1), "vol_carpan": _r(vol_carpan, 2),
                                        "durum_carpan": CARPAN[durum], "kripto_maruziyet_%": _r(agirlik.sum() * 100, 1),
                                        "usdt_%": _r((1 - agirlik.sum()) * 100, 1), "ort_korelasyon": _r(ort_kor, 2),
                                        "korelasyon_cokusu": cokus, "gerekce": gerekce}


def risk_raporu(agirlik, usdt_pay, deger, spot):
    R = getiri_matrisi(spot, list(agirlik.index), 365)
    w = agirlik.reindex(R.columns).fillna(0).values      # USDT getirisi 0 → ağırlıklar toplamı < 1
    S = R.cov().values
    S = 0.8 * S + 0.2 * np.diag(np.diag(S))
    v = float(w @ S @ w)
    rc = w * (S @ w) / v if v > 0 else w * 0
    rp = R.values @ w
    r30 = pd.Series(rp).rolling(30).sum().dropna()
    q = np.quantile(r30, 0.05) if len(r30) > 30 else np.nan
    br = np.log(spot["BTC"]["close"]).diff().reindex(R.index).fillna(0)
    yol = np.exp(np.cumsum(rp))
    tablo = sorted([{"coin": c, "agirlik_%": _r(w[i] * 100, 1), "risk_katki_%": _r(rc[i] * 100, 1),
                     "oynaklik_%": _r(R[c].std() * np.sqrt(GUN) * 100, 1)} for i, c in enumerate(R.columns)],
                   key=lambda r: -(r["risk_katki_%"] or 0))
    tablo.append({"coin": "USDT", "agirlik_%": _r(usdt_pay * 100, 1), "risk_katki_%": 0.0, "oynaklik_%": 0.0})
    return {"vol_yil_%": _r(np.sqrt(v * GUN) * 100, 1), "var95_30g_%": _r(-q * 100, 1),
            "cvar95_30g_%": _r(-r30[r30 <= q].mean() * 100, 1) if pd.notna(q) else None,
            "var95_30g_usdt": _r(-q * deger, 2), "beta_btc": _r(np.cov(rp, br)[0, 1] / br.var(), 2) if br.var() > 0 else None,
            "en_kotu_dusus_%": _r((yol / np.maximum.accumulate(yol) - 1).min() * 100, 1),
            "etkin_bahis": _r(1 / np.sum(rc ** 2), 1) if np.sum(rc ** 2) > 0 else None, "tablo": tablo}


def kriz_provasi(agirlik, deger, spot):
    R = getiri_matrisi(spot, list(agirlik.index), 365)
    w = agirlik.reindex(R.columns).fillna(0)
    out = []
    for ad, s, sok in [("BTC −%15 tek gün (kaldıraç tasfiye zinciri)", "BTC", -0.15), ("BTC −%30", "BTC", -0.30),
                       ("Ayı piyasası: BTC −%50", "BTC", -0.50), ("ETH −%40", "ETH", -0.40)]:
        if s not in spot:
            continue
        f = np.log(spot[s]["close"]).diff().reindex(R.index).fillna(0)
        b = R.apply(lambda col, f=f: np.cov(col, f)[0, 1] / f.var())
        etki = b * np.log1p(sok)
        if "tek gün" in ad:
            etki = etki.where(R.columns.isin(["BTC", "ETH"]), etki * 1.3)   # tasfiyede altcoinler daha sert
        p = float(np.expm1((w * etki).sum()))
        en = etki.idxmin()
        out.append({"senaryo": ad, "portfoy_%": _r(p * 100, 1), "usdt": _r(p * deger, 2),
                    "en_cok": f"{en} %{_f(np.expm1(etki[en]) * 100)}"})
    b7 = (spot["BTC"]["close"] / spot["BTC"]["close"].shift(7) - 1).reindex(R.index).dropna()
    if len(b7):
        bit = b7.idxmin()
        i1 = R.index.get_loc(bit)
        p = float(np.expm1((R.iloc[max(0, i1 - 6): i1 + 1] * w).sum(axis=1).sum()))
        out.append({"senaryo": f"Son 1 yılın en kötü haftası ({bit.date()}, BTC %{_f(b7.min() * 100)})",
                    "portfoy_%": _r(p * 100, 1), "usdt": _r(p * deger, 2), "en_cok": ""})
    return out


# ======================================================================= portföy, katkı, uyarı
def portfoy_oku(elle=None):
    if elle:
        p = {}
        for parca in str(elle).replace(";", ",").split(","):
            if ":" in parca:
                c, a = parca.split(":", 1)
                p[c.strip().upper()] = p.get(c.strip().upper(), 0) + float(a)
        return {c: a for c, a in p.items() if a > 0}, "elle", {}
    try:
        with open(PLAN, encoding="utf-8") as f:
            plan = json.load(f)
    except Exception:  # noqa: BLE001
        return {}, None, {}
    p = {}
    for i in plan.get("islemler", []):
        sgn = -1 if str(i.get("tip", "alis")).lower().startswith("sat") else 1
        p[i["coin"].upper()] = p.get(i["coin"].upper(), 0) + sgn * float(i["adet"])
    p = {c: a for c, a in p.items() if a > 0}
    return p, ("plan" if p else None), plan


def katki_dagit(hedef, usdt_pay, katki, fiyat):
    liste = [{"coin": c, "usdt": _r(katki * w, 2), "fiyat": fiyat.get(c),
              "adet": _r(katki * w / fiyat[c], 6) if fiyat.get(c) else None}
             for c, w in hedef.sort_values(ascending=False).items() if katki * w >= 5]
    return {"toplam_usdt": katki, "usdt_bekleyen": _r(katki * usdt_pay, 2), "liste": liste}


def uyarilar(T, risk, senaryo, motor, coin_tab):
    u = []
    s = T.iloc[-1]
    if s["durum"] == "DAĞITIM":
        u.append("🔴 Akıllı para DAĞITIM'da: büyük oyuncular risk azaltıyor, maruziyet %40'a indirildi.")
    if pd.notna(s.get("prim_z")) and s["prim_z"] > 1.5:
        u.append("🔴 Vadelide aşırı long kalabalığı (prim z > 1,5): ani tasfiye riski yüksek.")
    if pd.notna(s.get("ayrisma_z")) and s["ayrisma_z"] < -0.75:
        u.append("🟠 Büyük traderlar kalabalığa göre short'a kayıyor.")
    if motor["korelasyon_cokusu"]:
        u.append("🟠 Coinler neredeyse aynı yönde hareket ediyor (korelasyon > 0,8): altcoin çeşitlendirmesi işe yaramıyor.")
    if len(coin_tab):
        for c, r in coin_tab.iterrows():
            if r.get("prim_z") is not None and pd.notna(r["prim_z"]) and r["prim_z"] > 2:
                u.append(f"🟡 {c}: vadelide aşırı long (prim z {_f(r['prim_z'], 1)}) — tasfiye mıknatısı aşağıda.")
    if len(coin_tab):
        for c, r in coin_tab.iterrows():
            if (r.get("fiyat_7g_%") or 0) > 50 or (r.get("oi_7g_%") or 0) > 150:
                u.append(f"🟠 {c}: aşırı ısınmış (fiyat 7g %{_f(r.get('fiyat_7g_%'))}, OI 7g %{_f(r.get('oi_7g_%'))}) — skor yüksek olsa da portföye alınmadı.")
    kotu = min(senaryo, key=lambda x: x["portfoy_%"] or 0) if senaryo else None
    if kotu and (kotu["portfoy_%"] or 0) < -35:
        u.append(f"🔴 En kötü senaryoda ({kotu['senaryo']}) kayıp %{_f(-kotu['portfoy_%'])}.")
    for r in risk["tablo"]:
        if r["coin"] not in ("BTC", "ETH", "USDT") and (r["risk_katki_%"] or 0) > 25:
            u.append(f"🟠 {r['coin']} riskin %{_f(r['risk_katki_%'])}'ini taşıyor.")
    return u[:10]


# ======================================================================= ÇALIŞTIR
def calistir(haftalik=False, rapor_yolu="aladdin.md", elle=None):
    os.makedirs(CIKTI, exist_ok=True)
    print("Spot evren…")
    portfoy, kaynak, plan = portfoy_oku(elle)
    evren = list(dict.fromkeys(["BTC", "ETH", *spot_evren(COIN_N + 15), *portfoy]))
    spot = {}
    for c in evren:
        d = spot_kline(c)
        if d is not None and len(d) >= 120:
            spot[c] = d
    print(f"  spot: {len(spot)} coin")
    vad_coin = [c for c in evren if c in spot][: COIN_N + 10]
    try:
        dun = str(datetime.now(timezone.utc).date() - timedelta(days=2))
        b = _get(f"{ARSIV}/premiumIndexKlines/BTCUSDT/1d/BTCUSDT-1d-{dun}.zip", json_=False, deneme=2)
        z = zipfile.ZipFile(io.BytesIO(b))
        print(f"  tanı prim ham: {z.read(z.namelist()[0])[:300]!r}")
        print(f"  tanı prim oku: {_prim_oku(b)!r} · prim_gun: {prim_gun('BTCUSDT', dun)}")
    except Exception as ex:  # noqa: BLE001
        print(f"  tanı prim hata: {ex!r}")
    print(f"Vadeli arşiv (metrics + prim) {len(vad_coin)} coin…")
    vad = vadeli_indir(vad_coin, GECMIS_GUN_ANA, GECMIS_GUN_COIN)
    vad = {c: v for c, v in list(vad.items())[:COIN_N + 2]}
    print(f"  vadeli verisi olan: {len(vad)}")
    for c in ("BTC", "ETH"):
        if c in vad:
            g = vad[c]["gunluk"]
            print(f"  {c}: metrics {len(g)} gün, prim {int(g['prim'].notna().sum()) if 'prim' in g else 0} gün")
    print("Coinbase, stablecoin, ETF…")
    cb = coinbase("BTC-USD")
    stabil = stablecoin_arz()
    etf = etf_indir()
    print(f"  coinbase={'ok' if cb is not None else 'yok'} stabil={'ok' if stabil is not None else 'yok'} etf={list(etf)}")

    T, kol = piyasa_sinyalleri(vad, spot, cb, stabil, etf)
    T = T[T.index <= spot["BTC"].index[-1]]
    son = T.iloc[-1]
    durum = str(son["durum"])
    coin_tab = coin_skorlari(vad, spot)
    hedef, usdt_pay, motor = risk_motoru(spot, coin_tab, durum)

    fiyat = {c: float(d["close"].iloc[-1]) for c, d in spot.items()}
    if portfoy:
        deger = {c: a * fiyat[c] for c, a in portfoy.items() if c in fiyat}
        toplam = sum(deger.values())
        analiz_w, analiz_usdt = pd.Series(deger) / toplam, 0.0
        analiz_adi = "Senin portföyün"
    else:
        toplam = 1000.0
        analiz_w, analiz_usdt = hedef, usdt_pay
        analiz_adi = "Aladdin'in önerdiği portföy (1.000 USDT varsayımı)"
    risk = risk_raporu(analiz_w, analiz_usdt, toplam, spot)
    senaryo = kriz_provasi(analiz_w, toplam, spot)
    katki_tutar = float(plan.get("aylik_katki_usdt", VARSAYILAN_KATKI))
    katki = katki_dagit(hedef, usdt_pay, katki_tutar, fiyat)
    katki["varsayim"] = "aylik_katki_usdt" not in plan

    miknatis = {}
    for c in ("BTC", "ETH"):
        if c in vad:
            h1 = spot_kline(c, "1h", 1000)
            m = tasfiye_miknatislari(vad[c]["saatlik"], h1)
            if m:
                miknatis[c] = m

    onceki = {}
    try:
        with open(PANEL, encoding="utf-8") as f:
            onceki = json.load(f)
    except Exception:  # noqa: BLE001
        pass
    kanit = sinyal_kaniti(T, kol) if haftalik else onceki.get("kanit_sinyal")
    kanit_coin = coin_skor_kaniti(vad, spot) if haftalik else onceki.get("kanit_coin")

    def _s(k, d=3):
        return _r(son[k], d) if k in son and pd.notna(son[k]) else None

    sinyaller = [{"kod": k, "ad": SINYAL_AD[k], "puan": int(son[k]) if pd.notna(son[k]) else 0} for k in kol]
    panel = {
        "guncelleme": datetime.now(timezone.utc).isoformat(timespec="minutes"),
        "tarih": str(spot["BTC"].index[-1].date()),
        "durum": durum, "skor": int(son["skor"]), "skor_max": len(kol),
        "sinyaller": sinyaller,
        "olcumler": {"ayrisma_z": _s("ayrisma_z", 2), "oi_7g_%": _r(son["oi_7g"] * 100, 1) if pd.notna(son.get("oi_7g")) else None,
                     "oi_etiket": str(son.get("oi_etiket", "")), "prim_z": _s("prim_z", 2),
                     "prim_btc_bps": _r(son["prim_btc"] * 1e4, 1) if pd.notna(son.get("prim_btc")) else None,
                     "coinbase_prim_%": _r(son["coinbase_prim"] * 100, 3) if pd.notna(son.get("coinbase_prim")) else None,
                     "stabil_30g_%": _r(son["stabil_30g"] * 100, 2) if pd.notna(son.get("stabil_30g")) else None,
                     "stabil_toplam_milyar": _r(son["stabil_toplam"] / 1e9, 1) if pd.notna(son.get("stabil_toplam")) else None,
                     "ibit_cmf": _s("ibit_cmf", 3)},
        "gecmis": [{"tarih": str(i.date()), "btc": _r(r["btc"], 2), "skor": int(r["skor"]),
                    "ayrisma_z": _r(r.get("ayrisma_z"), 2), "coinbase_prim_%": _r(r.get("coinbase_prim", np.nan) * 100, 3)}
                   for i, r in T.tail(180).iterrows()],
        "coinler": [{"coin": c, **{k: (None if (isinstance(v, float) and not np.isfinite(v)) else v) for k, v in r.items()}}
                    for c, r in coin_tab.iterrows()] if len(coin_tab) else [],
        "motor": motor,
        "hedef": [{"coin": c, "agirlik_%": _r(w * 100, 1)} for c, w in hedef.sort_values(ascending=False).items()]
                 + [{"coin": "USDT", "agirlik_%": _r(usdt_pay * 100, 1)}],
        "analiz_adi": analiz_adi, "portfoy_kaynak": kaynak, "deger_usdt": _r(toplam, 2),
        "risk": risk, "senaryo": senaryo, "katki": katki, "miknatis": miknatis,
        "uyarilar": uyarilar(T, risk, senaryo, motor, coin_tab),
        "kanit_sinyal": kanit, "kanit_coin": kanit_coin,
        "veri": {"vadeli_coin": len(vad), "spot_coin": len(spot), "coinbase": cb is not None,
                 "stablecoin": stabil is not None, "etf": list(etf)},
    }
    with open(PANEL, "w", encoding="utf-8") as f:
        json.dump(panel, f, ensure_ascii=False, indent=1, default=lambda o: None)
    md = rapor_md(panel, haftalik)
    with open(rapor_yolu, "w", encoding="utf-8") as f:
        f.write(md)
    gh = os.environ.get("GITHUB_OUTPUT")
    if gh:
        with open(gh, "a", encoding="utf-8") as f:
            onceki_durum = onceki.get("durum")
            f.write(f"durum={durum}\ndegisti={'true' if onceki_durum and onceki_durum != durum else 'false'}\n")
    print(md)
    return panel


# ======================================================================= RAPOR
DURUM_ACIK = {"BİRİKİM": "🟢 Akıllı para topluyor.", "NÖTR": "🟡 Akıllı para kararsız.",
              "DAĞITIM": "🔴 Akıllı para dağıtıyor / riskten çıkıyor."}


def rapor_md(p, haftalik):
    L = [f"# 🧠 Kripto Aladdin — {p['tarih']}", "",
         f"## A · Akıllı para: **{p['durum']}** ({p['skor']:+d}/{p['skor_max']}) — {DURUM_ACIK[p['durum']]}", "",
         "| İşaret | Puan |", "|---|---|"]
    for s in p["sinyaller"]:
        L.append(f"| {s['ad']} | {s['puan']:+d} |")
    o = p["olcumler"]
    L += ["", f"- Büyük trader ↔ kalabalık ayrışması z: **{_f(o['ayrisma_z'], 2)}**",
          f"- Açık pozisyon 7g: **%{_f(o['oi_7g_%'])}** → {o['oi_etiket']}",
          f"- Vadeli prim (BTC): **{_f(o['prim_btc_bps'])} bps**, kalabalık z **{_f(o['prim_z'], 2)}**",
          f"- Coinbase primi (7g ort.): **%{_f(o['coinbase_prim_%'], 3)}**",
          f"- Stablecoin arzı: **{_f(o['stabil_toplam_milyar'])} milyar $**, 30g **%{_f(o['stabil_30g_%'], 2)}**",
          f"- BlackRock IBIT akış göstergesi (CMF20): **{_f(o['ibit_cmf'], 3)}**", ""]
    if p["coinler"]:
        L += ["## B · Akıllı para hangi coinlerde?", "| Coin | Skor | Büyük↔kalabalık z | OI 7g | Fiyat 7g | Durum | Prim z | Agresif alıcı Δ |",
              "|---|---|---|---|---|---|---|---|"]
        cs = p["coinler"]
        for x in cs[:8] + ([{"coin": "…"}] if len(cs) > 13 else []) + (cs[-5:] if len(cs) > 13 else []):
            if x["coin"] == "…":
                L.append("| … | | | | | | | |")
                continue
            L.append(f"| **{x['coin']}** | {_f(x['akilli_skor'], 2)} | {_f(x['ayrisma_z'], 2)} | %{_f(x['oi_7g_%'])} | %{_f(x['fiyat_7g_%'])} | "
                     f"{x['oi_etiket']} | {_f(x['prim_z'], 2)} | {_f(x['agresif_alici_%'], 2)} |")
        L.append("")
    m = p["motor"]
    L += [f"## C · Aladdin risk motoru — kripto %{_f(m['kripto_maruziyet_%'])}, USDT %{_f(m['usdt_%'])}"]
    L += [f"- {g}" for g in m["gerekce"]]
    L += ["", "| Varlık | Ağırlık |", "|---|---|"] + [f"| {x['coin']} | %{_f(x['agirlik_%'])} |" for x in p["hedef"]]
    r = p["risk"]
    L += ["", f"### Risk röntgeni — {p['analiz_adi']}",
          f"Yıllık oynaklık **%{_f(r['vol_yil_%'])}** · 30g %95 VaR **%{_f(r['var95_30g_%'])}** (≈{_f(r['var95_30g_usdt'], 2)} USDT) · "
          f"CVaR **%{_f(r['cvar95_30g_%'])}** · BTC betası **{_f(r['beta_btc'], 2)}** · en kötü düşüş **%{_f(-(r['en_kotu_dusus_%'] or 0))}** · "
          f"etkin bahis **{_f(r['etkin_bahis'])}**", "", "| Varlık | Ağırlık | Risk katkısı | Oynaklık |", "|---|---|---|---|"]
    L += [f"| {x['coin']} | %{_f(x['agirlik_%'])} | **%{_f(x['risk_katki_%'])}** | %{_f(x['oynaklik_%'])} |" for x in r["tablo"]]
    L += ["", "### Kriz provası", "| Senaryo | Portföy | USDT | En çok etkilenen |", "|---|---|---|---|"]
    L += [f"| {s['senaryo']} | **%{_f(s['portfoy_%'])}** | {_f(s['usdt'], 2)} | {s['en_cok']} |" for s in p["senaryo"]]
    if p["miknatis"]:
        L += ["", "### 🧲 Tasfiye mıknatısları (tahmini — botların stop/tasfiye yığınları)"]
        for c, mk in p["miknatis"].items():
            alt = ", ".join(f"{_f(x['fiyat'], 0)} (%{_f(x['uzaklik_%'])}, ~{_f(x['tahmini_musd'], 0)}M$)" for x in mk["long_tasfiye_alti"])
            ust = ", ".join(f"{_f(x['fiyat'], 0)} (%{_f(x['uzaklik_%'])}, ~{_f(x['tahmini_musd'], 0)}M$)" for x in mk["short_tasfiye_ustu"])
            L.append(f"- **{c}** {_f(mk['fiyat'], 0)}: altta long tasfiyeleri → {alt or '–'} · üstte short tasfiyeleri → {ust or '–'}")
    k = p["katki"]
    L += ["", f"### Bu ayın katkısı ({_f(k['toplam_usdt'], 0)} USDT) — {_f(k['usdt_bekleyen'], 2)} USDT bekler"]
    if k.get("varsayim"):
        L.append("_Aylık katkı tanımlı değil, 250 USDT varsayıldı (`portfoy.json` → `aylik_katki_usdt`)._")
    L += ["| Coin | USDT | Fiyat | ≈ Adet |", "|---|---|---|---|"]
    L += [f"| {x['coin']} | {_f(x['usdt'], 2)} | {_f(x['fiyat'], 4)} | {_f(x['adet'], 6)} |" for x in k["liste"]]
    if p["uyarilar"]:
        L += ["", "## ⚠️ Uyarılar"] + [f"- {u}" for u in p["uyarilar"]]
    if haftalik:
        L += ["", "## Kanıt — akıllı para işaretleri gerçekten öngörüyor mu? (BTC, sonraki 7 gün, örtüşmesiz)"]
        if p.get("kanit_sinyal"):
            L += ["| İşaret | Dönem | (+) iken | (−) iken | Fark | t |", "|---|---|---|---|---|---|"]
            for x in p["kanit_sinyal"]:
                L.append(f"| {x['sinyal']} | {x['donem']} | %{_f(x['arti_ort_%'])} (n={x['arti_n']}) | %{_f(x['eksi_ort_%'])} (n={x['eksi_n']}) | "
                         f"**%{_f(x['fark_%'])}** | {_f(x['t'], 2)} |")
            L.append("_|t| ≥ 2 kanıt sayılır. Vadeli arşiv ~8 ay olduğu için örnekler küçük; her hafta büyüyor._")
        kc = p.get("kanit_coin")
        L.append("\nCoin skoru (haftalık kesitsel IC, BTC'ye göre 7g): " + (
            f"{kc['donem']} dönem, IC **{_f(kc['ic_ort'], 3)}**, t **{_f(kc['t'], 2)}**, IC>0 %{_f(kc['pozitif_%'], 0)}" if kc else "yetersiz veri"))
    L += ["", "_Spot, kaldıraçsız. Vadeli veriler yalnızca akıllı paranın izini okumak için kullanılır. Bilgi amaçlıdır, yatırım tavsiyesi değildir._"]
    return "\n".join(L)


# ======================================================================= SELFTEST
def _sent(n, rng, idx, drift=0.0005, vol=0.03, base=100.0, hacim=1e7):
    c = base * np.exp(np.cumsum(rng.normal(drift, vol, n)))
    o = np.r_[base, c[:-1]]
    v = rng.lognormal(np.log(hacim / base), 0.3, n)
    qv = v * c
    return pd.DataFrame({"open": o, "high": np.maximum(o, c) * 1.01, "low": np.minimum(o, c) * 0.99, "close": c,
                         "volume": v, "qv": qv, "tq": qv * rng.uniform(0.4, 0.6, n)}, index=idx)


def selftest():
    rng = np.random.default_rng(5)
    idx = pd.date_range("2025-06-01", periods=400, freq="D")
    spot = {"BTC": _sent(400, rng, idx, 0.001, 0.025, 60000, 1e9), "ETH": _sent(400, rng, idx, 0.0008, 0.035, 3000, 5e8)}
    bz = np.log(spot["BTC"]["close"]).diff().fillna(0).values
    for i in range(25):
        d = _sent(400, rng, idx)
        c = 5 * np.exp(np.cumsum((0.8 + rng.random()) * bz + rng.normal(0, 0.03, 400)))
        d["close"], d["open"] = c, np.r_[5, c[:-1]]
        d["high"], d["low"] = np.maximum(d["open"], c) * 1.01, np.minimum(d["open"], c) * 0.99
        spot[f"C{i:02d}"] = d
    vad = {}
    for c in list(spot)[:20]:
        g = pd.DataFrame({"oi": 1e9 * np.exp(np.cumsum(rng.normal(0, 0.02, 400))),
                          "buyuk": np.exp(rng.normal(0.2, 0.2, 400)), "kalabalik": np.exp(rng.normal(0.3, 0.2, 400)),
                          "taker": np.exp(rng.normal(0, 0.1, 400)), "prim": rng.normal(1e-4, 2e-4, 400)}, index=idx)
        h_idx = pd.date_range(idx[-31], idx[-1], freq="h")
        sa = pd.DataFrame({"oi": 1e9 * np.exp(np.cumsum(rng.normal(0, 0.003, len(h_idx))))}, index=h_idx)
        vad[c] = {"gunluk": g, "saatlik": sa}
    cb = spot["BTC"]["close"] * (1 + rng.normal(0.0003, 0.0005, 400))
    st = pd.Series(1.6e11 * np.exp(np.cumsum(rng.normal(0.0005, 0.002, 400))), index=idx)
    etf = {"IBIT": _sent(400, rng, idx, base=50)}
    T, kol = piyasa_sinyalleri(vad, spot, cb, st, etf)
    assert set(kol) == set(SINYAL_AD), kol
    assert T["skor"].between(-6, 6).all() and set(T["durum"]) <= {"BİRİKİM", "NÖTR", "DAĞITIM"}
    # ileri bakma: son 30 günü bozmak önceki sinyalleri değiştirmemeli
    spot2 = {k: v.copy() for k, v in spot.items()}
    spot2["BTC"].iloc[-30:] *= 3
    T2, _ = piyasa_sinyalleri(vad, spot2, cb, st, etf)
    a, b = T[kol].iloc[:-60], T2[kol].iloc[:-60]
    assert a.equals(b), "ileri bakma hatası"
    ct = coin_skorlari(vad, spot)
    assert len(ct) == 20 and ct["akilli_skor"].notna().all()
    for durum in ("BİRİKİM", "NÖTR", "DAĞITIM"):
        h, u, m = risk_motoru(spot, ct, durum)
        assert abs(h.sum() + u - 1) < 1e-3 and 0 <= u < 1, (durum, h.sum(), u)
        assert (h[~h.index.isin(["BTC", "ETH"])] <= MAKS_ALT * 1.0001).all()
    h_on, u_on, _ = risk_motoru(spot, ct, "BİRİKİM")
    h_off, u_off, _ = risk_motoru(spot, ct, "DAĞITIM")
    assert u_off > u_on
    r = risk_raporu(h_on, u_on, 1000, spot)
    assert abs(sum(x["risk_katki_%"] for x in r["tablo"]) - 100) < 1.5
    sn = kriz_provasi(h_on, 1000, spot)
    assert all(x["portfoy_%"] < 0 for x in sn[:4])
    # gerçek akıllı para kenarını yakalama: ayrışma geleceği taşırsa kanıt t > 2
    g = vad["BTC"]["gunluk"].copy()
    z = ayrisma_serisi(g).fillna(0).values
    c = spot["BTC"]["close"].values * np.exp(np.cumsum(np.r_[0, z[:-1]] * 0.02))
    spot3 = {**spot, "BTC": spot["BTC"].assign(close=c)}
    T3, kol3 = piyasa_sinyalleri(vad, spot3, None, None, {})
    ks = sinyal_kaniti(T3, kol3)
    s1 = next(x for x in ks if x["sinyal"] == SINYAL_AD["s1_ayrisma"])
    assert s1["t"] is not None and s1["t"] > 2, s1
    ksr = sinyal_kaniti(T, kol)
    assert all(abs(x["t"] or 0) < 4 for x in ksr), ksr
    # tasfiye mıknatısları
    h1 = _sent(800, rng, pd.date_range(idx[-34], periods=800, freq="h"), 0, 0.005, 60000)
    mk = tasfiye_miknatislari(vad["BTC"]["saatlik"], h1)
    assert mk and all(x["uzaklik_%"] < 0 for x in mk["long_tasfiye_alti"]) and all(x["uzaklik_%"] > 0 for x in mk["short_tasfiye_ustu"])
    assert portfoy_oku("btc:0.1,sol:2")[0] == {"BTC": 0.1, "SOL": 2}
    print("kanıt (rastgele):", [(x["sinyal"][:12], x["t"]) for x in ksr])
    print("kanıt (gömülü kenar) S1 t =", s1["t"])
    print("SELFTEST OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--gunluk", action="store_true")
    ap.add_argument("--haftalik", action="store_true")
    ap.add_argument("--portfoy", default=os.environ.get("PORTFOY") or None)
    ap.add_argument("--rapor", default="aladdin.md")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.gunluk or a.haftalik:
        calistir(a.haftalik, a.rapor, a.portfoy)
    else:
        ap.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
