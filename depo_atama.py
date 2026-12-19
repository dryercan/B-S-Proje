# END 411 – Ürünler için Depo Yeri Atama Yapay Zekâ Asistanı
# Ortak hesaplama dosyası: notebook ve Streamlit arayüzü (app.py) bu fonksiyonları kullanır.
# "# %% [ad]" satırları notebook'taki kod hücrelerinin sınırlarını gösterir.

# %% [ayarlar]
import io, re, json, itertools, warnings
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linear_sum_assignment

warnings.filterwarnings("ignore")
TOHUM = 42                    # rastgelelik tohumu: aynı tohum = aynı veri ve aynı sonuç

# ---------------- Sentetik depo düzeni (Rapor Bölüm 3.3, Tablo 2 ve 3) ----------------
KORIDOR_SAYISI, SUTUN_SAYISI, SEVIYE_SAYISI = 10, 10, 4
KORIDOR_ARALIGI = 4.0         # m, koridor merkezleri arası
SUTUN_GENISLIGI = 1.2         # m
ILK_KORIDOR_X = 2.0           # m, ilk koridorun I/O'ya uzaklığı
SOGUK_KORIDOR = 10            # 10. koridor soğuk oda (gözlerin %10'u)
SEVIYE_KAPASITE = {1: (500, 1.5), 2: (300, 1.2), 3: (150, 1.0), 4: (80, 0.8)}   # (maks kg, maks m3)
SEVIYE_ADI = {1: "L1 (yer)", 2: "L2 (bel)", 3: "L3 (göğüs)", 4: "L4 (omuz üstü)"}

# ---------------- Ergonomi cezaları (Rapor Tablo 5) ----------------
ERISIM_CEZASI = {1: 0.6, 2: 0.0, 3: 0.2, 4: 1.0}     # e_L
KALDIRMA_CEZASI = {1: 0.3, 2: 0.0, 3: 0.6, 4: 1.0}   # h_L

# ---------------- Sentetik ürün kategorileri (Rapor Tablo 4) ----------------
KATEGORILER = {
    "Gıda":          dict(adet=100, agirlik=(0.2, 5), hacim=(0.001, 0.010),  kirilgan=0.10, soguk=0.30),
    "İçecek":        dict(adet=80,  agirlik=(6, 15),  hacim=(0.010, 0.030),  kirilgan=0.40, soguk=0.00),
    "Temizlik":      dict(adet=80,  agirlik=(1, 12),  hacim=(0.003, 0.025),  kirilgan=0.00, soguk=0.00),
    "Kişisel bakım": dict(adet=90,  agirlik=(0.1, 2), hacim=(0.0005, 0.005), kirilgan=0.10, soguk=0.00),
    "Elektronik":    dict(adet=70,  agirlik=(0.3, 8), hacim=(0.002, 0.040),  kirilgan=0.50, soguk=0.00),
    "Hırdavat":      dict(adet=80,  agirlik=(2, 25),  hacim=(0.002, 0.030),  kirilgan=0.00, soguk=0.00),
}

# ---------------- Sentetik sipariş geçmişi (Rapor Bölüm 3.5) ----------------
GUN_SAYISI = 365
GUNLUK_ORT_SIPARIS = 35
POPULER_ORAN, POPULER_PAY = 0.20, 0.85    # ürünlerin %20'si seçilme olasılığının %85'ini alır
GRUP_SAYISI = 30                          # bilinen birliktelik grubu sayısı
GRUP_EKLEME_OLASILIGI = 0.5

# ---------------- Analiz ve model ayarları ----------------
OGRENME_ORANI = 0.80          # siparişlerin ilk %80'i öğrenme, son %20'si test
MIN_ORTAK_SIPARIS = 5         # birliktelik için en az ortak sipariş sayısı
MIN_JACCARD = 0.10            # bundan zayıf (tesadüfi) ilişkiler dikkate alınmaz
AGIR_ESIK_KG = 10             # güvenlik tabanı: bu ağırlığın üstü yalnızca L1-L2
AGIR_IZINLI_SEVIYE = [1, 2]
KIRILGAN_YASAK_SEVIYE = [1, 4]
RASTGELE_TEKRAR = 10          # rastgele taban yerleşim sayısı
M = 1e6                       # uygun olmayan çiftlerin maliyeti


# %% [veri_uretimi]
def depo_olustur():
    """Sentetik depo: 10 koridor x 2 taraf x 10 sütun x 4 seviye = 800 raf gözü."""
    satirlar = []
    for k in range(1, KORIDOR_SAYISI + 1):
        x = ILK_KORIDOR_X + KORIDOR_ARALIGI * (k - 1)          # koridorun I/O'ya yatay uzaklığı
        for taraf in ("Sol", "Sag"):
            for s in range(1, SUTUN_SAYISI + 1):
                y = SUTUN_GENISLIGI * s - SUTUN_GENISLIGI / 2   # sütunun ortası (koridor içi derinlik)
                for L in range(1, SEVIYE_SAYISI + 1):
                    maks_ag, maks_hc = SEVIYE_KAPASITE[L]
                    satirlar.append(dict(
                        Location_ID=f"K{k:02d}-{taraf.upper()}-S{s:02d}-L{L}", Koridor=k, Taraf=taraf,
                        Sutun=s, Seviye=L, x=x, y=round(y, 2), Maks_Agirlik=maks_ag,
                        Maks_Hacim=maks_hc, Soguk_Uygun=int(k == SOGUK_KORIDOR)))
    return pd.DataFrame(satirlar)


def urun_olustur(rng):
    """Kategori aralıklarından (düzgün dağılım) 500 ürün üretir."""
    satirlar, no = [], 1
    for kat, p in KATEGORILER.items():
        for _ in range(p["adet"]):
            ag = rng.uniform(*p["agirlik"])
            hc = rng.uniform(*p["hacim"])
            # Stok: toplam hacim yaklaşık 0,1–0,9 m3; toplam ağırlık en fazla 240 kg (bir göze sığsın)
            stok = int(rng.uniform(0.1, 0.9) / hc)
            stok = max(1, min(stok, int(240 / ag)))
            satirlar.append(dict(
                SKU_ID=f"SKU{no:03d}", Kategori=kat, Birim_Agirlik=round(ag, 2), Birim_Hacim=round(hc, 4),
                Stok_Miktari=stok, Kirilgan=int(rng.random() < p["kirilgan"]),
                Saklama_Kosulu="soğuk" if rng.random() < p["soguk"] else "normal"))
            no += 1
    return pd.DataFrame(satirlar)


def siparis_olustur(urun, rng):
    """12 aylık sipariş geçmişi: Poisson günlük sipariş, Pareto popülerlik, bilinen birliktelik grupları."""
    n = len(urun)
    # 1) Popülerlik: ürünlerin %20'si seçilme olasılığının büyük bölümünü alır
    populer = np.zeros(n, bool)
    populer[rng.choice(n, size=int(n * POPULER_ORAN), replace=False)] = True
    w = rng.uniform(0.5, 1.5, size=n)
    w[populer] *= POPULER_PAY / w[populer].sum()
    w[~populer] *= (1 - POPULER_PAY) / w[~populer].sum()

    # 2) Bilinen birliktelik grupları: aynı kategoriden 2-3 ürün
    kat_index = {k: np.array(v) for k, v in urun.groupby("Kategori").indices.items()}
    gruplar, kullanilan = [], set()
    while len(gruplar) < GRUP_SAYISI:
        kat = rng.choice(list(kat_index))
        uyeler = set(rng.choice(kat_index[kat], size=rng.integers(2, 4), replace=False).tolist())
        if uyeler & kullanilan:
            continue
        kullanilan |= uyeler
        gruplar.append(sorted(uyeler))
    grubu = {u: g for g in gruplar for u in g}

    # 3) Siparişler
    satirlar, oid = [], 1
    for tarih in pd.date_range("2025-01-01", periods=GUN_SAYISI):
        for _ in range(rng.poisson(GUNLUK_ORT_SIPARIS)):
            secilen = set(rng.choice(n, size=rng.integers(1, 7), replace=False, p=w).tolist())
            for u in list(secilen):                       # grup üyelerini 0,5 olasılıkla ekle
                for diger in grubu.get(u, []):
                    if diger not in secilen and rng.random() < GRUP_EKLEME_OLASILIGI:
                        secilen.add(diger)
            for u in sorted(secilen):
                satirlar.append((f"ORD{oid:05d}", urun.SKU_ID.iat[u], int(rng.integers(1, 6)), tarih))
            oid += 1
    siparis = pd.DataFrame(satirlar, columns=["Order_ID", "SKU_ID", "Miktar", "Tarih"])
    gruplar_sku = [[urun.SKU_ID.iat[u] for u in g] for g in gruplar]
    return siparis, gruplar_sku


def sentetik_veri(tohum=TOHUM):
    """Depo, ürün ve sipariş tablolarını ve bilinen birliktelik gruplarını üretir."""
    rng = np.random.default_rng(tohum)
    depo = depo_olustur()
    urun = urun_olustur(rng)
    siparis, gruplar = siparis_olustur(urun, rng)
    return depo, urun, siparis, gruplar


# %% [veri_okuma]
ZORUNLU_SUTUNLAR = {
    "urun": ["SKU_ID", "Kategori", "Birim_Agirlik", "Birim_Hacim", "Stok_Miktari", "Kirilgan", "Saklama_Kosulu"],
    "siparis": ["Order_ID", "SKU_ID", "Miktar", "Tarih"],
    "depo": ["Location_ID", "Koridor", "Taraf", "Sutun", "Seviye", "x", "y", "Maks_Agirlik", "Maks_Hacim", "Soguk_Uygun"],
    "mevcut": ["SKU_ID", "Location_ID"],
}
TABLO_ADI = {"urun": "Ürün", "siparis": "Sipariş", "depo": "Depo", "mevcut": "Mevcut atama"}


def tablo_oku(kaynak, ad):
    """CSV veya Excel dosyasını okur ve zorunlu sütunları kontrol eder.
    kaynak: dosya yolu ya da arayüzden yüklenen dosya nesnesi."""
    isim = str(getattr(kaynak, "name", kaynak)).lower()
    if isim.endswith((".xlsx", ".xls")):
        df = pd.read_excel(kaynak)
    else:
        df = pd.read_csv(kaynak, sep=None, engine="python")     # virgül / noktalı virgül otomatik
    df.columns = [str(s).strip() for s in df.columns]
    eksik = [s for s in ZORUNLU_SUTUNLAR[ad] if s not in df.columns]
    if eksik:
        raise ValueError(f"{TABLO_ADI[ad]} tablosunda eksik sütun(lar): {', '.join(eksik)}. "
                         f"Gerekli sütunlar: {', '.join(ZORUNLU_SUTUNLAR[ad])}")
    return df


def sayiya_cevir(seri):
    """'1,5' gibi virgüllü ondalıkları da okuyarak sayıya çevirir (okunamayan değer = NaN)."""
    if not pd.api.types.is_numeric_dtype(seri):
        seri = seri.astype(str).str.strip().str.replace(",", ".", regex=False)
    return pd.to_numeric(seri, errors="coerce")


def tarihe_cevir(seri):
    """Tarihleri okur: önce ISO biçimi (2025-01-31), olmazsa gün önce biçimi (31.01.2025, 31/01/2025)."""
    if pd.api.types.is_datetime64_any_dtype(seri):
        return seri
    metin = seri.astype(str).str.strip()
    iso = pd.to_datetime(metin, errors="coerce", format="ISO8601")
    if iso.notna().all():
        return iso
    gun_once = pd.to_datetime(metin, errors="coerce", dayfirst=True, format="mixed")
    return iso if iso.notna().sum() >= gun_once.notna().sum() else gun_once


def veri_duzenle(urun, siparis, depo):
    """Veri tiplerini düzeltir ve her ürünün toplam hacim / toplam ağırlığını hesaplar."""
    urun, siparis, depo = urun.copy(), siparis.copy(), depo.copy()
    for df, sutunlar in [(urun, ["SKU_ID", "Kategori"]), (siparis, ["Order_ID", "SKU_ID"]), (depo, ["Location_ID", "Taraf"])]:
        for s in sutunlar:
            df[s] = df[s].astype(str).str.strip()
    for s in ["Birim_Agirlik", "Birim_Hacim", "Stok_Miktari", "Kirilgan"]:
        urun[s] = sayiya_cevir(urun[s])
    for s in ["Koridor", "Sutun", "Seviye", "x", "y", "Maks_Agirlik", "Maks_Hacim", "Soguk_Uygun"]:
        depo[s] = sayiya_cevir(depo[s])
    siparis["Miktar"] = sayiya_cevir(siparis["Miktar"])
    siparis["Tarih"] = tarihe_cevir(siparis["Tarih"])
    urun["Saklama_Kosulu"] = (urun.Saklama_Kosulu.astype(str).str.strip().str.lower()
                              .replace({"soguk": "soğuk", "cold": "soğuk"}))
    urun["Toplam_Hacim"] = urun.Birim_Hacim * urun.Stok_Miktari
    urun["Toplam_Agirlik"] = urun.Birim_Agirlik * urun.Stok_Miktari
    return urun.reset_index(drop=True), siparis.reset_index(drop=True), depo.reset_index(drop=True)


def veri_dogrula(urun, siparis, depo):
    """Tutarlılık kontrolleri. Tüm satırlar 'Geçti' olmalıdır; aksi hâlde veri düzeltilmelidir."""
    k = []
    def ekle(ad, sonuc, aciklama=""):
        k.append({"Kontrol": ad, "Sonuç": "Geçti" if sonuc else "HATA", "Açıklama": "" if sonuc else aciklama})

    sayisal_urun = urun[["Birim_Agirlik", "Birim_Hacim", "Stok_Miktari", "Kirilgan"]]
    ekle("Ürün tablosunda eksik/okunamayan değer yok", not sayisal_urun.isna().any().any(),
         f"{int(sayisal_urun.isna().any(axis=1).sum())} üründe eksik veya sayı olmayan değer var.")
    sayisal_depo = depo[["Koridor", "Sutun", "Seviye", "x", "y", "Maks_Agirlik", "Maks_Hacim", "Soguk_Uygun"]]
    ekle("Depo tablosunda eksik/okunamayan değer yok", not sayisal_depo.isna().any().any(),
         f"{int(sayisal_depo.isna().any(axis=1).sum())} gözde eksik veya sayı olmayan değer var.")
    ekle("Ağırlık, hacim ve stok pozitif", bool((sayisal_urun[["Birim_Agirlik", "Birim_Hacim", "Stok_Miktari"]] > 0).all().all()),
         "Sıfır veya negatif değer içeren ürünler var.")
    ekle("Kirilgan sütunu 0/1", bool(urun.Kirilgan.isin([0, 1]).all()), "Kirilgan yalnızca 0 veya 1 olmalı.")
    ekle("Saklama_Kosulu 'normal' veya 'soğuk'", bool(urun.Saklama_Kosulu.isin(["normal", "soğuk"]).all()),
         f"Tanınmayan değerler: {sorted(set(urun.Saklama_Kosulu) - {'normal', 'soğuk'})[:5]}")
    ekle("Seviye 1–4 arasında", bool(depo.Seviye.isin([1, 2, 3, 4]).all()), "Seviye 1 (yer) – 4 (omuz üstü) olmalı.")
    ekle("SKU_ID'ler benzersiz", urun.SKU_ID.is_unique, "Aynı SKU_ID birden fazla satırda var.")
    ekle("Location_ID'ler benzersiz", depo.Location_ID.is_unique, "Aynı Location_ID birden fazla satırda var.")
    bilinmeyen = sorted(set(siparis.SKU_ID) - set(urun.SKU_ID))
    ekle("Siparişlerdeki tüm SKU'lar ürün tablosunda var", not bilinmeyen,
         f"{len(bilinmeyen)} SKU ürün tablosunda yok (ör. {bilinmeyen[:3]}).")
    ekle("Sipariş tarihleri okunabildi", not siparis.Tarih.isna().any(), f"{int(siparis.Tarih.isna().sum())} tarih okunamadı.")
    ekle("Göz sayısı ≥ ürün sayısı", len(depo) >= len(urun), f"{len(urun)} ürün için yalnızca {len(depo)} göz var.")
    n_soguk_urun = int((urun.Saklama_Kosulu == "soğuk").sum())
    n_soguk_goz = int((depo.Soguk_Uygun == 1).sum())
    ekle("Soğuk göz sayısı ≥ soğuk ürün sayısı", n_soguk_goz >= n_soguk_urun,
         f"{n_soguk_urun} soğuk ürün için {n_soguk_goz} soğuk göz var.")
    return pd.DataFrame(k)


# %% [siklik_abc]
def ogrenme_test_ayir(siparis, oran=OGRENME_ORANI):
    """Siparişleri tarihe göre sıralar: ilk %80 öğrenme, son %20 test."""
    siparis_tarihi = siparis.groupby("Order_ID").Tarih.min().sort_values(kind="stable")
    ogrenme_id = set(siparis_tarihi.index[: int(len(siparis_tarihi) * oran)])
    secim = siparis.Order_ID.isin(ogrenme_id)
    return siparis[secim], siparis[~secim]


def siklik_hesapla(urun, siparisler):
    """Her ürünün sipariş satırı sayısı (toplayıcının ürüne yaptığı ziyaret sayısı)."""
    return siparisler.groupby("SKU_ID").size().reindex(urun.SKU_ID, fill_value=0).to_numpy()


def abc_siniflandir(n):
    """Kümülatif satır payının ilk %80'i A, sonraki %15'i B, kalan %5'i C."""
    sira = np.argsort(-n, kind="stable")
    pay = n[sira] / max(n.sum(), 1)
    onceki_kumulatif = np.concatenate([[0], np.cumsum(pay)[:-1]])
    sinif = np.where(onceki_kumulatif < 0.80, "A", np.where(onceki_kumulatif < 0.95, "B", "C"))
    sonuc = np.empty(len(n), dtype=object)
    sonuc[sira] = sinif
    return sonuc


# %% [birliktelik]
def birliktelik_hesapla(urun, siparisler):
    """Jaccard benzerliği: A_ik = o_ik / (o_i + o_k - o_ik). Zayıf/tesadüfi ilişkiler elenir."""
    idx = {s: i for i, s in enumerate(urun.SKU_ID)}
    sepetler = siparisler.groupby("Order_ID").SKU_ID.apply(lambda s: sorted({idx[x] for x in s if x in idx}))
    o = np.zeros(len(urun), int)                       # o_i: ürünü içeren sipariş sayısı
    ortak = Counter()                                  # o_ik: birlikte bulundukları sipariş sayısı
    for sepet in sepetler:
        o[sepet] += 1
        ortak.update(itertools.combinations(sepet, 2))
    ciftler = [(i, k, c / (o[i] + o[k] - c), c) for (i, k), c in ortak.items() if c >= MIN_ORTAK_SIPARIS]
    ciftler = [cf for cf in ciftler if cf[2] >= MIN_JACCARD]
    df = pd.DataFrame(ciftler, columns=["i", "k", "A", "ortak"]).astype({"i": int, "k": int})
    df = df.sort_values("A", ascending=False, ignore_index=True)
    df["SKU_i"] = urun.SKU_ID.to_numpy()[df.i]
    df["SKU_k"] = urun.SKU_ID.to_numpy()[df.k]
    return df


def grup_kontrol(cift, gruplar):
    """Sentetik veride: bilinen grupların ne kadarı bulundu, en güçlü çiftlerin ne kadarı gerçek?"""
    gercek = {tuple(sorted(p)) for g in gruplar for p in itertools.combinations(g, 2)}
    bulunan = {tuple(sorted(p)) for p in zip(cift.SKU_i, cift.SKU_k)}
    en_guclu = {tuple(sorted(p)) for p in zip(cift.SKU_i.head(len(gercek)), cift.SKU_k.head(len(gercek)))}
    return len(gercek), len(gercek & bulunan) / len(gercek), len(gercek & en_guclu) / len(gercek)


# %% [mesafe_ergonomi]
def mesafe_hesapla(depo):
    """I/O mesafesi d_j = x_j + y_j ve gözler arası Manhattan mesafesi DD."""
    x, y = depo.x.to_numpy(float), depo.y.to_numpy(float)
    d = x + y
    DD = np.abs(x[:, None] - x[None, :]) + np.abs(y[:, None] - y[None, :])
    return d, DD


def ergonomi_matrisi(f, g, seviye):
    """E_ij = f_i * e_L(j) + g_i * h_L(j)  (sık alınan ürün zor seviyede, ağır ürün yüksekte cezalandırılır)."""
    e_L = np.array([ERISIM_CEZASI[int(L)] for L in seviye])
    h_L = np.array([KALDIRMA_CEZASI[int(L)] for L in seviye])
    return f[:, None] * e_L[None, :] + g[:, None] * h_L[None, :], e_L, h_L


# %% [on_isleme]
def on_isle(urun, siparis, depo):
    """Bölüm 2'deki tüm analizleri yapar ve sonraki adımların kullanacağı bilgileri tek sözlükte toplar."""
    ogr, tst = ogrenme_test_ayir(siparis)
    n_ogr, n_test = siklik_hesapla(urun, ogr), siklik_hesapla(urun, tst)
    f = n_ogr / max(n_ogr.max(), 1)
    urun = urun.copy()
    urun["Siklik_Ogrenme"] = n_ogr
    urun["f"] = f.round(4)
    urun["ABC"] = abc_siniflandir(n_ogr)

    cift = birliktelik_hesapla(urun, ogr)
    komsular = defaultdict(list)
    for i, k, a in zip(cift.i, cift.k, cift.A):
        komsular[i].append((k, a))
        komsular[k].append((i, a))

    d, DD = mesafe_hesapla(depo)
    seviye = depo.Seviye.to_numpy(int)
    g = (urun.Birim_Agirlik / urun.Birim_Agirlik.max()).to_numpy()
    E_mat, e_L, h_L = ergonomi_matrisi(f, g, seviye)
    return dict(
        urun=urun, depo=depo, ogrenme=ogr, test=tst, n_ogr=n_ogr, n_test=n_test, f=f, g=g,
        cift=cift, p_i=cift.i.to_numpy(), p_k=cift.k.to_numpy(), p_A=cift.A.to_numpy(), komsular=dict(komsular),
        d=d, DD=DD, seviye=seviye, e_L=e_L, h_L=h_L, D_mat=f[:, None] * d[None, :], E_mat=E_mat,
        yakin_gozler=np.argsort(DD, axis=1, kind="stable")[:, 1:9])     # her göze en yakın 8 göz


# %% [uygunluk]
def varsayilan_kural():
    """Güvenlik tabanı: kullanıcı kuralları bunu yalnızca sıkılaştırabilir."""
    return {"agir_esik": AGIR_ESIK_KG, "agir_seviyeler": list(AGIR_IZINLI_SEVIYE),
            "kirilgan_yasak": list(KIRILGAN_YASAK_SEVIYE), "a_yakin_oran": None, "sabit": []}


def uygunluk_matrisi(H, kural):
    """uygun[i, j] = True ise i ürünü j gözüne konabilir (kapasite + saklama + güvenlik + kullanıcı kuralları)."""
    urun, depo, seviye, d = H["urun"], H["depo"], H["seviye"], H["d"]
    soguk = (urun.Saklama_Kosulu == "soğuk").to_numpy()
    kapasite = ((urun.Toplam_Hacim.to_numpy()[:, None] <= depo.Maks_Hacim.to_numpy()[None, :]) &
                (urun.Toplam_Agirlik.to_numpy()[:, None] <= depo.Maks_Agirlik.to_numpy()[None, :]))
    saklama = soguk[:, None] == (depo.Soguk_Uygun.to_numpy() == 1)[None, :]   # soğuk oda yalnız soğuk ürünlere
    agir = urun.Birim_Agirlik.to_numpy() > kural["agir_esik"]
    agir_kural = ~agir[:, None] | np.isin(seviye, kural["agir_seviyeler"])[None, :]
    kirilgan = urun.Kirilgan.to_numpy() == 1
    kirilgan_kural = ~kirilgan[:, None] | ~np.isin(seviye, kural["kirilgan_yasak"])[None, :]
    uygun = kapasite & saklama & agir_kural & kirilgan_kural

    uyarilar = []
    if kural.get("a_yakin_oran"):                       # class_a_near_io
        yakin = d <= np.quantile(d, kural["a_yakin_oran"])
        a_urun = (urun.ABC == "A").to_numpy()
        yeni = uygun.copy()
        yeni[a_urun] &= yakin[None, :]
        bos_kalan = a_urun & (yeni.sum(1) == 0)
        yeni[bos_kalan] = uygun[bos_kalan]               # kuralı sağlayamayan ürünlerde kural uygulanmaz
        if bos_kalan.any():
            uyarilar.append(f"class_a_near_io: {int(bos_kalan.sum())} A ürünü (ör. soğuk ürünler) için uygulanamadı.")
        uygun = yeni
    for sku, konum in kural.get("sabit", []):           # pin_sku
        i = int(np.flatnonzero(urun.SKU_ID.to_numpy() == sku)[0])
        j = int(np.flatnonzero(depo.Location_ID.to_numpy() == konum)[0])
        if uygun[i, j]:
            uygun[i, :] = False; uygun[:, j] = False; uygun[i, j] = True
        else:
            uyarilar.append(f"pin_sku: {sku} ürünü {konum} gözüne fiziksel olarak uygun değil, sabitlenmedi.")
    return uygun, uyarilar


def fizibilite_kontrol(H, uygun):
    """Hiç uygun gözü olmayan ürünlerin listesini döndürür (boş liste = sorun yok)."""
    return H["urun"].SKU_ID[uygun.sum(1) == 0].tolist()


# %% [llm_cevirici]
LLM_MODELI = "claude-opus-5-5"
KURAL_KODLARI = ["heavy_lower_levels", "fragile_exclusion", "class_a_near_io", "pin_sku"]
ONEM_OLCEGI = [0, 1, 1.5, 2, 3]

SISTEM_MESAJI = """Sen bir depo yeri atama aracının kısıt çeviricisisin. Görevin, depo yöneticisinin Türkçe
yazdığı öncelikleri optimizasyon modelinin anlayacağı biçime çevirmek. Ürünlere yer ATAMAZSIN.

Üç amaç vardır: mesafe (toplama mesafesi), ergonomi (çalışanın fiziksel yükü), birliktelik (birlikte sipariş
edilen ürünlerin yakınlığı). Her amaca şu sabit ölçekten bir önem puanı ver:
- belirtilmemiş veya eşit önemde: 1
- biraz daha önemli: 1.5
- daha önemli: 2
- çok daha önemli: 3
- önemsiz / dikkate alınmasın: 0
Karşılaştırmada daha az önemli tarafta kalan amaç 1 olur. Kullanıcının hiç bahsetmediği amaç 1 olur.

Yalnızca şu kuralları kullanabilirsin (kod: anlamı; parametreler):
- heavy_lower_levels: birim ağırlığı eşiğin üstündeki ürünler yalnızca izinli seviyelere konur; esik_kg, seviyeler
- fragile_exclusion: kırılgan ürünler belirtilen seviyelere konmaz; seviyeler (yasak seviyeler)
- class_a_near_io: A sınıfı (çok satan) ürünler I/O'ya en yakın gözlerin belirli oranına konur; oran (0-1)
- pin_sku: belirli bir ürün belirli bir göze sabitlenir; sku_id, konum
Seviyeler: 1 = yer, 2 = bel, 3 = göğüs, 4 = omuz üstü.
Kullanılmayan parametreler için sayılarda 0, listelerde [], metinlerde "" yaz.
Katalogda karşılığı olmayan istekleri kurallara ekleme, 'reddedilen_istekler' listesine yaz.
İstek belirsizse veya çelişkiliyse tahmin yürütme: netlestirme_gerekli = true yap ve kısa bir soru yaz."""

SEMA = {
    "type": "object",
    "properties": {
        "onem_puanlari": {
            "type": "object",
            "properties": {h: {"type": "number", "enum": ONEM_OLCEGI} for h in ["mesafe", "ergonomi", "birliktelik"]},
            "required": ["mesafe", "ergonomi", "birliktelik"],
            "additionalProperties": False,
        },
        "kurallar": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "kod": {"type": "string", "enum": KURAL_KODLARI},
                    "esik_kg": {"type": "number"},
                    "seviyeler": {"type": "array", "items": {"type": "integer", "enum": [1, 2, 3, 4]}},
                    "oran": {"type": "number"},
                    "sku_id": {"type": "string"},
                    "konum": {"type": "string"},
                },
                "required": ["kod", "esik_kg", "seviyeler", "oran", "sku_id", "konum"],
                "additionalProperties": False,
            },
        },
        "reddedilen_istekler": {"type": "array", "items": {"type": "string"}},
        "netlestirme_gerekli": {"type": "boolean"},
        "netlestirme_sorusu": {"type": "string"},
    },
    "required": ["onem_puanlari", "kurallar", "reddedilen_istekler", "netlestirme_gerekli", "netlestirme_sorusu"],
    "additionalProperties": False,
}


def claude_istemcisi(api_anahtari=None):
    import anthropic
    # Arayüz donmasın diye: en fazla 90 sn bekle, 1 kez yeniden dene
    if api_anahtari:
        return anthropic.Anthropic(api_key=api_anahtari, timeout=90, max_retries=1)
    return anthropic.Anthropic(timeout=90, max_retries=1)


def llm_cevir(metin, api_anahtari=None):
    """İsteği Claude ile JSON'a çevirir. Hata olursa istisna fırlatır (yedek yola geçilir)."""
    yanit = claude_istemcisi(api_anahtari).beta.messages.create(
        model=LLM_MODELI,
        max_tokens=4000,
        system=SISTEM_MESAJI,
        messages=[{"role": "user", "content": metin}],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": SEMA}},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",                # model isteği reddederse sunucu yedek modele yönlendirir
    )
    if yanit.stop_reason == "refusal":
        raise RuntimeError("Model isteği yanıtlamadı (refusal).")
    return json.loads(next(b.text for b in yanit.content if b.type == "text"))


HEDEF_KELIMELERI = {"mesafe": ["mesafe", "yürüme", "toplama yolu"],
                    "ergonomi": ["ergonomi", "çalışan", "eğilme"],
                    "birliktelik": ["birliktelik", "birlikte"]}


def yedek_cevir(metin):
    """LLM'e ulaşılamazsa kullanılan basit, anahtar kelime tabanlı ayrıştırıcı (aynı JSON biçimini üretir)."""
    onem = {"mesafe": 1, "ergonomi": 1, "birliktelik": 1}
    kurallar = []
    for cumle in re.split(r"[.!?;\n]+", metin.lower()):
        if not cumle.strip():
            continue
        gecen = sorted((min(cumle.find(k) for k in kel if k in cumle), h)
                       for h, kel in HEDEF_KELIMELERI.items() if any(k in cumle for k in kel))
        if gecen and ("önemsiz" in cumle or "dikkate alma" in cumle):
            onem[gecen[0][1]] = 0
        elif gecen and "daha" in cumle:
            onem[gecen[0][1]] = 3 if "çok daha" in cumle else 1.5 if "biraz daha" in cumle else 2
        kg = re.search(r"(\d+(?:[.,]\d+)?)\s*kg", cumle)
        bos = dict(esik_kg=0, seviyeler=[], oran=0, sku_id="", konum="")
        if "ağır" in cumle and any(k in cumle for k in ["alt", "aşağı", "yer"]):
            kurallar.append({**bos, "kod": "heavy_lower_levels",
                             "esik_kg": float(kg.group(1).replace(",", ".")) if kg else 0, "seviyeler": [1, 2]})
        if "kırılgan" in cumle:
            kurallar.append({**bos, "kod": "fragile_exclusion", "seviyeler": [1, 4]})
        if any(k in cumle for k in ["a sınıfı", "çok satan"]) and any(k in cumle for k in ["çıkış", "yakın"]):
            kurallar.append({**bos, "kod": "class_a_near_io", "oran": 0.25})
    return {"onem_puanlari": onem, "kurallar": kurallar, "reddedilen_istekler": [],
            "netlestirme_gerekli": False, "netlestirme_sorusu": ""}


def istegi_cevir(metin, api_anahtari=None):
    """Önce Claude'u dener; olmazsa yedek ayrıştırıcıyı kullanır. (çıktı, kaynak, bilgi notu) döndürür."""
    try:
        return llm_cevir(metin, api_anahtari), f"LLM ({LLM_MODELI})", ""
    except Exception as hata:
        return yedek_cevir(metin), "yedek ayrıştırıcı", f"LLM kullanılamadı: {hata_aciklamasi(hata)}"


def hata_aciklamasi(hata):
    """LLM hatasını kullanıcının anlayacağı kısa bir cümleye çevirir."""
    metin = str(hata)
    if "authentication" in metin.lower() or type(hata).__name__ == "AuthenticationError":
        return "API anahtarı bulunamadı veya geçersiz."
    if type(hata).__name__ in ("APIConnectionError", "APITimeoutError"):
        return "Claude API'ye bağlanılamadı (internet bağlantısı)."
    return f"{type(hata).__name__}: {metin[:120]}"


# %% [llm_dogrulama]
def llm_ciktisini_dogrula(cikti, H):
    """LLM çıktısını kontrol eder; ağırlıkları (w) ve güvenlik tabanıyla birleştirilmiş kuralları döndürür."""
    urun, depo = H["urun"], H["depo"]
    uyarilar = []
    if cikti.get("netlestirme_gerekli"):
        raise ValueError("Açıklama gerekli: " + cikti.get("netlestirme_sorusu", ""))
    onem = dict(cikti["onem_puanlari"])
    for h in ["mesafe", "ergonomi", "birliktelik"]:
        if onem.get(h) not in ONEM_OLCEGI:
            uyarilar.append(f"{h} için geçersiz önem puanı ({onem.get(h)}); 1 kullanıldı.")
            onem[h] = 1
    toplam = sum(onem[h] for h in ["mesafe", "ergonomi", "birliktelik"])
    if toplam == 0:
        raise ValueError("Tüm amaçlar önemsiz seçilmiş; en az bir amaç gerekli.")
    w = np.array([onem["mesafe"], onem["ergonomi"], onem["birliktelik"]], float) / toplam

    kural = varsayilan_kural()
    for k in cikti["kurallar"]:
        if k["kod"] not in KURAL_KODLARI:
            uyarilar.append(f"Katalogda olmayan kural reddedildi: {k['kod']}")
        elif k["kod"] == "heavy_lower_levels":
            esik = k["esik_kg"] or AGIR_ESIK_KG
            if esik > AGIR_ESIK_KG:
                uyarilar.append(f"Ağırlık eşiği {esik} kg istendi; güvenlik tabanı gevşetilemez, {AGIR_ESIK_KG} kg kullanıldı.")
                esik = AGIR_ESIK_KG
            kural["agir_esik"] = min(kural["agir_esik"], esik)
            sev = [s for s in (k["seviyeler"] or AGIR_IZINLI_SEVIYE) if s in AGIR_IZINLI_SEVIYE]
            if not sev:
                uyarilar.append("Ağır ürün seviyeleri geçersiz; L1-L2 kullanıldı.")
                sev = list(AGIR_IZINLI_SEVIYE)
            kural["agir_seviyeler"] = sorted(set(kural["agir_seviyeler"]) & set(sev))
        elif k["kod"] == "fragile_exclusion":
            kural["kirilgan_yasak"] = sorted(set(kural["kirilgan_yasak"]) | set(k["seviyeler"]))
        elif k["kod"] == "class_a_near_io":
            kural["a_yakin_oran"] = k["oran"] if 0 < k["oran"] <= 1 else 0.25
        elif k["kod"] == "pin_sku":
            if k["sku_id"] in set(urun.SKU_ID) and k["konum"] in set(depo.Location_ID):
                kural["sabit"].append((k["sku_id"], k["konum"]))
            else:
                uyarilar.append(f"pin_sku reddedildi: {k['sku_id']} veya {k['konum']} bulunamadı.")
    for r in cikti.get("reddedilen_istekler", []):
        uyarilar.append(f"Katalogda karşılığı olmayan istek: {r}")
    return w, kural, uyarilar


def kural_ozeti(w, kural):
    """Kullanıcı onayı için ağırlık ve kuralları tablo olarak gösterir."""
    return pd.DataFrame({
        "Parametre": ["w1 (mesafe)", "w2 (ergonomi)", "w3 (birliktelik)", "Ağır ürün eşiği (kg)",
                      "Ağır ürün izinli seviyeler", "Kırılgan yasak seviyeler", "A sınıfı I/O'ya yakın (oran)",
                      "Sabitlenen ürünler"],
        "Değer": [f"{w[0]:.3f}", f"{w[1]:.3f}", f"{w[2]:.3f}", str(kural["agir_esik"]), str(kural["agir_seviyeler"]),
                  str(kural["kirilgan_yasak"]), str(kural["a_yakin_oran"] or "yok"), str(kural["sabit"] or "yok")]})


# %% [maliyet_olcek]
def maliyetler(atama, H):
    """Bir yerleşimin (atama[i] = ürün i'nin göz indeksi) D, E ve P maliyetleri."""
    D = (H["f"] * H["d"][atama]).sum()
    E = H["E_mat"][np.arange(len(atama)), atama].sum()
    P = (H["p_A"] * H["DD"][atama[H["p_i"]], atama[H["p_k"]]]).sum()
    return D, E, P


def rastgele_yerlesim(uygun, rng):
    """Seçeneği az olan ürünlerden başlayarak her ürünü rastgele boş ve uygun bir göze koyar."""
    n, m = uygun.shape
    atama, dolu = np.full(n, -1), np.zeros(m, bool)
    for i in np.argsort(uygun.sum(1) + rng.random(n)):
        adaylar = np.flatnonzero(uygun[i] & ~dolu)
        if len(adaylar) == 0:
            return None
        atama[i] = rng.choice(adaylar)
        dolu[atama[i]] = True
    return atama


def olcek_hesapla(H, uygun, rng, tekrar=RASTGELE_TEKRAR):
    """D_rast, E_rast, P_rast: kısıtlara uygun rastgele yerleşimlerin ortalaması."""
    atamalar = []
    for _ in range(tekrar * 5):
        a = rastgele_yerlesim(uygun, rng)
        if a is not None:
            atamalar.append(a)
        if len(atamalar) == tekrar:
            break
    if not atamalar:
        raise ValueError("Kısıtlara uygun rastgele bir yerleşim üretilemedi; kapasite veya kurallar çok sıkı.")
    D, E, P = np.mean([maliyetler(a, H) for a in atamalar], axis=0)
    return {"D": D, "E": E, "P": max(P, 1e-9)}, atamalar


def Z_hesapla(atama, w, H, olcek):
    """Z = w1*D/D_rast + w2*E/E_rast + w3*P/P_rast"""
    D, E, P = maliyetler(atama, H)
    return w[0] * D / olcek["D"] + w[1] * E / olcek["E"] + w[2] * P / olcek["P"]


# %% [macar]
def macar_atama(H, uygun, w, olcek):
    """Aşama 1: c_ij = w1*D_ij/D_rast + w2*E_ij/E_rast; uygun olmayan çiftlere M. Macar yöntemiyle çözülür."""
    C = w[0] * H["D_mat"] / olcek["D"] + w[1] * H["E_mat"] / olcek["E"]
    C_cezali = np.where(uygun, C, M)
    satir, sutun = linear_sum_assignment(C_cezali)
    if (C_cezali[satir, sutun] >= M).any():
        raise ValueError("Uygun bir yerleşim bulunamadı (M maliyetli atama var): kapasite/kurallar çok sıkı.")
    atama = np.full(uygun.shape[0], -1)
    atama[satir] = sutun
    return atama, C


# %% [iyilestirme]
def iyilestir(atama, uygun, C, w, H, olcek, rng, maks_tur=50, rastgele_deneme=2000, durma_orani=0.001):
    """Aşama 2: ikili yer değiştirme. Bir hamle uygunsa ve Z'yi düşürüyorsa kabul edilir."""
    DD, komsular = H["DD"], H["komsular"]
    atama = atama.copy()
    n = len(atama)
    goz_urun = np.full(uygun.shape[1], -1)
    goz_urun[atama] = np.arange(n)
    k3 = w[2] / olcek["P"]

    def p_farki(i, eski, yeni, haric):
        """i ürünü eski gözden yeni göze geçerse birliktelik maliyetindeki değişim."""
        return sum(a * (DD[yeni, atama[k]] - DD[eski, atama[k]]) for k, a in komsular.get(i, []) if k != haric)

    def dene(i, j):
        ji = atama[i]
        if j == ji or not uygun[i, j]:
            return False
        b = goz_urun[j]
        if b == -1:                                            # boş göze taşıma
            fark = C[i, j] - C[i, ji] + k3 * p_farki(i, ji, j, -1)
        else:                                                  # iki ürünün yer değiştirmesi
            if not uygun[b, ji]:
                return False
            fark = (C[i, j] + C[b, ji] - C[i, ji] - C[b, j]
                    + k3 * (p_farki(i, ji, j, b) + p_farki(b, j, ji, i)))
        if fark < -1e-12:
            atama[i], goz_urun[j], goz_urun[ji] = j, i, b
            if b != -1:
                atama[b] = ji
            return True
        return False

    gecmis = [Z_hesapla(atama, w, H, olcek)]
    for _ in range(maks_tur):
        iyilesme = 0
        if w[2] > 0:                                           # birliktelik çiftlerini yakınlaştır
            for i, k in zip(H["p_i"], H["p_k"]):
                for a, b in ((i, k), (k, i)):
                    for j in H["yakin_gozler"][atama[b]]:
                        iyilesme += dene(a, j)
        for _ in range(rastgele_deneme):                       # rastgele hamleler
            i = rng.integers(n)
            iyilesme += dene(i, rng.choice(np.flatnonzero(uygun[i])))
        gecmis.append(Z_hesapla(atama, w, H, olcek))
        if iyilesme == 0 or gecmis[-2] - gecmis[-1] < durma_orani * gecmis[-2]:
            break
    return atama, gecmis


# %% [kiyaslama]
def son_kontrol(atama, uygun, H):
    """Optimizasyon sonrası tüm kısıtların sağlandığını kontrol eder."""
    urun, depo = H["urun"], H["depo"]
    kontroller = {
        "Her ürün tam olarak bir göze atandı": bool((atama >= 0).all()),
        "Her göze en fazla bir ürün atandı": len(set(atama)) == len(atama),
        "Hacim kapasitesi aşılmadı": bool((urun.Toplam_Hacim.to_numpy() <= depo.Maks_Hacim.to_numpy()[atama]).all()),
        "Ağırlık kapasitesi aşılmadı": bool((urun.Toplam_Agirlik.to_numpy() <= depo.Maks_Agirlik.to_numpy()[atama]).all()),
        "Saklama koşulu uyumlu": bool(((urun.Saklama_Kosulu == "soğuk").to_numpy() == (depo.Soguk_Uygun.to_numpy()[atama] == 1)).all()),
        "Tüm kurallar (uygunluk matrisi) sağlandı": bool(uygun[np.arange(len(atama)), atama].all()),
    }
    return pd.DataFrame(kontroller.items(), columns=["Kontrol", "Sonuç"])


def siklik_yerlesim(H, uygun):
    """B2: ürünler sıklığa göre sıralanır, her biri I/O'ya en yakın uygun boş göze konur (eşitlikte bel seviyesi)."""
    atama, dolu = np.full(uygun.shape[0], -1), np.zeros(uygun.shape[1], bool)
    oncelik = H["d"] + 0.01 * H["e_L"]
    for i in np.argsort(-H["n_ogr"], kind="stable"):
        adaylar = np.flatnonzero(uygun[i] & ~dolu)
        if len(adaylar) == 0:
            return None
        atama[i] = adaylar[np.argmin(oncelik[adaylar])]
        dolu[atama[i]] = True
    return atama


def mevcut_yerlesim_uret(H, uygun, rng):
    """B3 (mevcut atama yüklenmediyse): her kategori kendi koridor bölgesine, sıklığa bakılmadan yerleştirilir.
    Koridorlar, kategorilerin ürün sayısına orantılı bloklar hâlinde paylaştırılır."""
    urun, depo = H["urun"], H["depo"]
    normal_koridor = sorted(depo.loc[depo.Soguk_Uygun == 0, "Koridor"].unique())
    sayilar = urun.Kategori.value_counts().sort_index()
    paylar = np.maximum(1, np.round(sayilar / sayilar.sum() * len(normal_koridor))).astype(int)
    bolge, bas = {}, 0
    for kat, pay in paylar.items():
        bolge[kat] = [normal_koridor[(bas + t) % len(normal_koridor)] for t in range(pay)]
        bas += pay
    koridor = depo.Koridor.to_numpy()
    atama, dolu = np.full(len(urun), -1), np.zeros(len(depo), bool)
    for i in np.argsort(uygun.sum(1) + rng.random(len(urun))):
        adaylar = np.flatnonzero(uygun[i] & ~dolu & np.isin(koridor, bolge[urun.Kategori.iat[i]]))
        if len(adaylar) == 0:
            adaylar = np.flatnonzero(uygun[i] & ~dolu)
        if len(adaylar) == 0:
            return None
        atama[i] = rng.choice(adaylar)
        dolu[atama[i]] = True
    return atama


def mevcut_atamayi_esle(mevcut, H):
    """Yüklenen mevcut atama tablosunu göz indekslerine çevirir. Eksik/hatalı ise (None, açıklama) döner."""
    konum_no = {l: j for j, l in enumerate(H["depo"].Location_ID)}
    m = mevcut.copy()
    m["SKU_ID"], m["Location_ID"] = m.SKU_ID.astype(str).str.strip(), m.Location_ID.astype(str).str.strip()
    atama = m.drop_duplicates("SKU_ID").set_index("SKU_ID").Location_ID.reindex(H["urun"].SKU_ID).map(konum_no)
    if atama.isna().any():
        return None, f"Mevcut atamada {int(atama.isna().sum())} ürünün gözü eksik veya tanınmıyor; B3 kıyası yapılmadı."
    return atama.to_numpy(int), ""


def kpi(atama, H, w, olcek):
    """Performans göstergeleri (Rapor Tablo 8). Düşük değer daha iyidir."""
    D, E, P = maliyetler(atama, H)
    d = H["d"]
    a_maske = (H["urun"].ABC == "A").to_numpy()
    return {"K1 Test satır başına mesafe (m)": (H["n_test"] * d[atama]).sum() / max(H["n_test"].sum(), 1),
            "K2 Ergonomi maliyeti": E,
            "K3 Birliktelik mesafesi (m)": P / H["p_A"].sum() if len(H["p_A"]) else 0.0,
            "K4 A sınıfı ort. I/O mesafesi (m)": d[atama][a_maske].mean(),
            "Z (toplam maliyet)": Z_hesapla(atama, w, H, olcek)}


# %% [tam_cozum]
def tam_cozum(H, w, kural, tohum=TOHUM, mevcut=None):
    """Bölüm 4-5'teki tüm adımları sırayla çalıştırır ve sonuçları sözlük olarak döndürür."""
    uygun, uyarilar = uygunluk_matrisi(H, kural)
    sorunlu = fizibilite_kontrol(H, uygun)
    if sorunlu:
        raise ValueError(f"{len(sorunlu)} ürün için uygun göz yok (ör. {sorunlu[:5]}): veri veya kurallar değiştirilmeli.")
    rng = np.random.default_rng(tohum)
    olcek, rastgeleler = olcek_hesapla(H, uygun, rng)
    baslangic, C = macar_atama(H, uygun, w, olcek)
    oneri, gecmis = iyilestir(baslangic, uygun, C, w, H, olcek, np.random.default_rng(tohum))

    tabanlar = {"B1 Rastgele": pd.DataFrame([kpi(a, H, w, olcek) for a in rastgeleler]).mean()}
    b2 = siklik_yerlesim(H, uygun)
    if b2 is not None:
        tabanlar["B2 Sıklığa dayalı"] = pd.Series(kpi(b2, H, w, olcek))
    if mevcut is not None:
        b3, not_ = mevcut_atamayi_esle(mevcut, H)
        mevcut_kaynak = "yüklenen dosya"
    else:
        taban_uygun, _ = uygunluk_matrisi(H, varsayilan_kural())
        b3, not_ = mevcut_yerlesim_uret(H, taban_uygun, np.random.default_rng(tohum + 1)), ""
        mevcut_kaynak = "üretilen (kategori bölgeli)"
    if not_:
        uyarilar.append(not_)
    if b3 is not None:
        tabanlar["B3 Mevcut"] = pd.Series(kpi(b3, H, w, olcek))
    kpi_tablosu = pd.DataFrame({**tabanlar, "Başlangıç (Macar)": pd.Series(kpi(baslangic, H, w, olcek)),
                                "Öneri (Macar + swap)": pd.Series(kpi(oneri, H, w, olcek))})
    iyilesme = pd.DataFrame({f"İyileşme % ({t.split()[0]})": 100 * (kpi_tablosu[t] - kpi_tablosu["Öneri (Macar + swap)"]) / kpi_tablosu[t]
                             for t in tabanlar})
    return dict(w=w, kural=kural, uygun=uygun, uyarilar=uyarilar, olcek=olcek, baslangic=baslangic,
                oneri=oneri, gecmis=gecmis, mevcut_atama=b3, mevcut_kaynak=mevcut_kaynak,
                kontrol=son_kontrol(oneri, uygun, H), kpi_tablosu=kpi_tablosu, iyilesme=iyilesme)


# %% [ciktilar]
def atama_tablosu(atama, H):
    """Her ürünün önerilen gözünü gösteren tablo (Excel'e aktarılır)."""
    urun, depo = H["urun"], H["depo"]
    t = urun[["SKU_ID", "Kategori", "ABC", "Siklik_Ogrenme", "Birim_Agirlik", "Kirilgan", "Saklama_Kosulu"]].copy()
    g = depo.iloc[atama].reset_index(drop=True)
    for s in ["Location_ID", "Koridor", "Taraf", "Sutun", "Seviye"]:
        t[s] = g[s].to_numpy()
    t["IO_Mesafesi_m"] = H["d"][atama].round(1)
    return t.sort_values(["Koridor", "Taraf", "Sutun", "Seviye"]).reset_index(drop=True)


def pareto_grafigi(H):
    n = np.sort(H["n_ogr"])[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.plot(np.arange(1, len(n) + 1) / len(n) * 100, np.cumsum(n) / max(n.sum(), 1) * 100, color="#2e4a7d")
    for e, et in [(80, "A | B"), (95, "B | C")]:
        ax.axhline(e, ls="--", color="gray", lw=0.8)
        ax.text(101, e, et, va="center", fontsize=8)
    ax.set_xlabel("Ürünlerin yüzdesi (sıklığa göre sıralı)")
    ax.set_ylabel("Kümülatif satır payı (%)")
    ax.set_title("ABC (Pareto) eğrisi – öğrenme dönemi")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def z_grafigi(gecmis):
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(range(len(gecmis)), gecmis, marker="o", color="#5b3a8c")
    ax.set_xlabel("Tur"); ax.set_ylabel("Z")
    ax.set_title("İyileştirme adımında toplam maliyet (Z)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def kpi_grafigi(kpi_tablosu):
    renk = {"B1": "#9e9e9e", "B2": "#6c8ebf", "B3": "#c9a227", "Başlangıç": "#b39ddb", "Öneri": "#5b3a8c"}
    kisalt = [s.split()[0] for s in kpi_tablosu.columns]
    fig, eksenler = plt.subplots(1, 4, figsize=(14, 3.6))
    for ax, gosterge in zip(eksenler, kpi_tablosu.index[:4]):
        ax.bar(range(len(kisalt)), kpi_tablosu.loc[gosterge].values, color=[renk[k] for k in kisalt])
        ax.set_xticks(range(len(kisalt)))
        ax.set_xticklabels([k.replace("Başlangıç", "Başl.") for k in kisalt], fontsize=8)
        ax.set_title(gosterge, fontsize=9)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Taban yerleşimler ile önerilen yerleşimin karşılaştırılması (düşük değer daha iyi)", fontsize=11)
    fig.tight_layout()
    return fig


def isi_haritasi(atama, H, baslik):
    """Her raf seviyesi için 2B harita: renk = gözdeki ürünün sipariş sıklığı, gri = boş göz."""
    depo, f = H["depo"], H["f"]
    yuzler = depo[["Koridor", "Taraf"]].drop_duplicates().sort_values(["Koridor", "Taraf"]).reset_index(drop=True)
    yuz_no = {(k, t): i for i, (k, t) in enumerate(zip(yuzler.Koridor, yuzler.Taraf))}
    sutunlar = sorted(depo.Sutun.unique())
    sutun_no = {s: i for i, s in enumerate(sutunlar)}
    seviyeler = sorted(depo.Seviye.unique())
    fig, eksenler = plt.subplots(1, len(seviyeler), figsize=(3.7 * len(seviyeler) + 1, 3.8), sharey=True, squeeze=False)
    eksenler = eksenler[0]
    for L, ax in zip(seviyeler, eksenler):
        izgara = np.full((len(sutunlar), len(yuzler)), np.nan)
        for i, j in enumerate(atama):
            if depo.Seviye.iat[j] == L:
                izgara[sutun_no[depo.Sutun.iat[j]], yuz_no[(depo.Koridor.iat[j], depo.Taraf.iat[j])]] = f[i]
        ax.set_facecolor("#d9d9d9")
        im = ax.imshow(izgara, origin="lower", cmap="YlOrRd", vmin=0, vmax=1, aspect="auto")
        ax.set_title(SEVIYE_ADI.get(int(L), f"L{L}"), fontsize=10)
        koridorlar = yuzler.Koridor.to_numpy()
        ilk = [np.flatnonzero(koridorlar == k).mean() for k in sorted(set(koridorlar))]
        ax.set_xticks(ilk)
        ax.set_xticklabels([f"K{int(k)}" for k in sorted(set(koridorlar))], fontsize=7)
        ax.set_xlabel("Koridor (sol ve sağ raflar)", fontsize=8)
    eksenler[0].set_ylabel("Sütun (I/O'dan uzaklaştıkça ↑)", fontsize=8)
    eksenler[0].set_yticks(range(len(sutunlar)))
    eksenler[0].set_yticklabels([int(s) for s in sutunlar], fontsize=7)
    fig.colorbar(im, ax=eksenler, shrink=0.8, label="Sipariş sıklığı f (gri = boş göz)")
    fig.suptitle(baslik + "  –  I/O noktası sol alt köşededir", fontsize=11)
    return fig


def excel_olustur(R, H, ek_tablolar=None):
    """Sonuçları çok sayfalı bir Excel dosyası olarak (bayt) döndürür."""
    tampon = io.BytesIO()
    with pd.ExcelWriter(tampon, engine="openpyxl") as yazici:
        atama_tablosu(R["oneri"], H).to_excel(yazici, sheet_name="Atama", index=False)
        R["kpi_tablosu"].round(4).to_excel(yazici, sheet_name="KPI")
        R["iyilesme"].round(2).to_excel(yazici, sheet_name="Iyilesme_%")
        kural_ozeti(R["w"], R["kural"]).to_excel(yazici, sheet_name="Agirlik_Kurallar", index=False)
        for ad, tablo in (ek_tablolar or {}).items():
            tablo.to_excel(yazici, sheet_name=ad[:31])
    return tampon.getvalue()


# %% [gerekce]
def ozet_bilgileri(R, H):
    """Gerekçe raporu için yalnızca sayısal sonuçları toplar."""
    s = atama_tablosu(R["oneri"], H)
    return {
        "agirliklar": {"mesafe": round(float(R["w"][0]), 2), "ergonomi": round(float(R["w"][1]), 2),
                       "birliktelik": round(float(R["w"][2]), 2)},
        "kurallar": {k: v for k, v in R["kural"].items() if v},
        "kpi": R["kpi_tablosu"].drop(columns=["Başlangıç (Macar)"]).round(2).to_dict(),
        "en_sik_urunler": s.sort_values("Siklik_Ogrenme", ascending=False).head(5)[
            ["SKU_ID", "Kategori", "Siklik_Ogrenme", "Location_ID", "Seviye", "IO_Mesafesi_m"]].to_dict("records"),
        "en_agir_urunler": s.sort_values("Birim_Agirlik", ascending=False).head(3)[
            ["SKU_ID", "Kategori", "Birim_Agirlik", "Location_ID", "Seviye"]].to_dict("records"),
    }


def llm_gerekce(bilgi, api_anahtari=None):
    yanit = claude_istemcisi(api_anahtari).beta.messages.create(
        model=LLM_MODELI, max_tokens=4000,
        system=("Bir depo yöneticisine, optimizasyon modelinin önerdiği ürün yerleşimini açıklayan kısa bir "
                "Türkçe yönetici özeti yaz (en fazla 200 kelime). Yalnızca verilen sayıları kullan; yeni "
                "sayı veya karar uydurma. Önce ana kazanımları, sonra örnek ürünlerin neden o konumda olduğunu açıkla."),
        messages=[{"role": "user", "content": json.dumps(bilgi, ensure_ascii=False, default=str)}],
        output_config={"effort": "low"},
        betas=["server-side-fallback-2026-07-01"], fallbacks="default",
    )
    if yanit.stop_reason == "refusal":
        raise RuntimeError("refusal")
    return "".join(b.text for b in yanit.content if b.type == "text")


def sablon_gerekce(bilgi, R):
    """LLM kullanılamazsa aynı bilgileri şablon bir metinle özetler."""
    k = R["kpi_tablosu"]
    w = R["w"]

    def t(gosterge, taban):
        eski, yeni = k.loc[gosterge, taban], k.loc[gosterge, "Öneri (Macar + swap)"]
        if eski == 0:
            return "aynı kalmıştır" if yeni == 0 else "kötüleşmiştir"
        oran = 100 * (eski - yeni) / eski
        return f"%{abs(oran):.1f} " + ("iyileşmiştir" if oran >= 0 else "kötüleşmiştir")

    satirlar = [f"Ağırlıklar: mesafe {w[0]:.2f}, ergonomi {w[1]:.2f}, birliktelik {w[2]:.2f}."]
    for taban, ad in [("B3 Mevcut", "mevcut yerleşime"), ("B2 Sıklığa dayalı", "sıklığa dayalı yerleşime (B2)")]:
        if taban in k.columns:
            satirlar.append(f"{ad[0].upper() + ad[1:]} göre: yürüme mesafesi {t('K1 Test satır başına mesafe (m)', taban)}, "
                            f"ergonomi maliyeti {t('K2 Ergonomi maliyeti', taban)}, birlikte sipariş edilen ürünler "
                            f"arası mesafe {t('K3 Birliktelik mesafesi (m)', taban)}.")
    for u in bilgi["en_sik_urunler"][:3]:
        satirlar.append(f"{u['SKU_ID']} ({u['Kategori']}) en sık sipariş edilen ürünlerden biri olduğu için "
                        f"I/O'ya {u['IO_Mesafesi_m']} m uzaklıktaki {u['Location_ID']} gözüne, "
                        f"{SEVIYE_ADI.get(int(u['Seviye']))} seviyesine konmuştur.")
    for u in bilgi["en_agir_urunler"][:2]:
        satirlar.append(f"{u['SKU_ID']} ({u['Birim_Agirlik']} kg) ağır olduğu için {SEVIYE_ADI.get(int(u['Seviye']))} seviyesindedir.")
    return "\n".join(satirlar)


def gerekce_olustur(R, H, api_anahtari=None):
    bilgi = ozet_bilgileri(R, H)
    try:
        return llm_gerekce(bilgi, api_anahtari), f"LLM ({LLM_MODELI})"
    except Exception as hata:
        return sablon_gerekce(bilgi, R), f"şablon metin (LLM kullanılamadı: {hata_aciklamasi(hata)})"
