# END 411 – Ürünler için Depo Yeri Atama Yapay Zekâ Asistanı: Streamlit arayüzü
# Çalıştırma:  streamlit run app.py
# Tüm hesaplamalar depo_atama.py dosyasındadır; bu dosya yalnızca ekranları oluşturur.

import hashlib, io, zipfile

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st

import depo_atama as da

st.set_page_config(page_title="Depo Yeri Atama YZ Asistanı", layout="wide")

ONEM_ETIKETI = {0: "0 – önemsiz", 1: "1 – normal", 1.5: "1,5 – biraz daha önemli",
                2: "2 – daha önemli", 3: "3 – çok daha önemli"}
ORNEK_ISTEK = ("Toplama mesafesini ergonomiden daha fazla önemseyelim. "
               "8 kg üstündeki ağır ürünler alt raflarda olsun. "
               "Birlikte sipariş edilen ürünler de birbirine yakın dursun.")
SUTUN_ACIKLAMALARI = {
    "urun": {"SKU_ID": "Ürün kodu (benzersiz)", "Kategori": "Ürün grubu (serbest metin)",
             "Birim_Agirlik": "Bir birimin ağırlığı (kg)", "Birim_Hacim": "Bir birimin hacmi (m³)",
             "Stok_Miktari": "Gözde tutulacak birim sayısı", "Kirilgan": "1 = kırılgan, 0 = değil",
             "Saklama_Kosulu": "normal veya soğuk"},
    "siparis": {"Order_ID": "Sipariş numarası (aynı siparişin satırları aynı numarayı taşır)",
                "SKU_ID": "Sipariş edilen ürün", "Miktar": "Adet",
                "Tarih": "Sipariş tarihi (2025-01-31 veya 31.01.2025)"},
    "depo": {"Location_ID": "Göz kodu (benzersiz)", "Koridor": "Koridor numarası", "Taraf": "Sol veya Sag",
             "Sutun": "Koridor içindeki sütun numarası (1 = girişe en yakın)",
             "Seviye": "1 = yer, 2 = bel, 3 = göğüs, 4 = omuz üstü",
             "x": "Koridorun I/O noktasına yatay uzaklığı (m)", "y": "Gözün koridor içindeki derinliği (m)",
             "Maks_Agirlik": "Gözün taşıyabileceği en fazla ağırlık (kg)", "Maks_Hacim": "Göz hacmi (m³)",
             "Soguk_Uygun": "1 = soğuk oda gözü, 0 = normal göz"},
    "mevcut": {"SKU_ID": "Ürün kodu", "Location_ID": "Ürünün bugün bulunduğu göz"},
}


# --------------------------------------------------------------------------------------------
# Veri hazırlama (önbellekli: aynı veri için analizler bir kez yapılır)
# --------------------------------------------------------------------------------------------
@st.cache_data(show_spinner="Örnek veri üretiliyor ve analiz ediliyor…")
def ornek_veri_hazirla(tohum):
    depo, urun, siparis, gruplar = da.sentetik_veri(tohum)
    urun, siparis, depo = da.veri_duzenle(urun, siparis, depo)
    return urun, siparis, depo, gruplar


@st.cache_data(show_spinner="Dosyalar okunuyor…")
def dosyalari_oku(dosyalar):
    """dosyalar: {ad: (dosya_adi, bayt)}. (urun, siparis, depo, mevcut, hata) döndürür."""
    tablolar = {}
    for ad, (dosya_adi, bayt) in dosyalar.items():
        kaynak = io.BytesIO(bayt)
        kaynak.name = dosya_adi
        try:
            tablolar[ad] = da.tablo_oku(kaynak, ad)
        except Exception as hata:
            return None, None, None, None, f"{da.TABLO_ADI[ad]} dosyası ({dosya_adi}) okunamadı: {hata}"
    urun, siparis, depo = da.veri_duzenle(tablolar["urun"], tablolar["siparis"], tablolar["depo"])
    return urun, siparis, depo, tablolar.get("mevcut"), ""


@st.cache_data(show_spinner="Sıklık, ABC, birliktelik, mesafe ve ergonomi hesaplanıyor…")
def analiz_et(urun, siparis, depo):
    return da.on_isle(urun, siparis, depo)


@st.cache_data
def ornek_dosyalar_zip():
    """Kullanıcının biçimi görmesi için örnek veriyi CSV dosyaları olarak paketler."""
    depo, urun, siparis, _ = da.sentetik_veri(da.TOHUM)
    tampon = io.BytesIO()
    with zipfile.ZipFile(tampon, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("urun.csv", urun.to_csv(index=False))
        z.writestr("siparis.csv", siparis.assign(Tarih=siparis.Tarih.dt.strftime("%Y-%m-%d")).to_csv(index=False))
        z.writestr("depo.csv", depo.to_csv(index=False))
    return tampon.getvalue()


def figur_goster(fig):
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def basari_tablosu(df):
    """Geçti / HATA ve True / False hücrelerini renklendirir."""
    def renk(v):
        if v in ("Geçti", True):
            return "background-color: #e3f1e3"
        if v in ("HATA", False):
            return "background-color: #f8dcdc"
        return ""
    return df.style.map(renk, subset=["Sonuç"])


# --------------------------------------------------------------------------------------------
# Kenar çubuğu
# --------------------------------------------------------------------------------------------
st.sidebar.title("Depo Yeri Atama")
st.sidebar.caption("END 411 · Ürünler için Depo Yeri Atama Yapay Zekâ Asistanı")

veri_secimi = st.sidebar.radio("Veri kaynağı", ["Örnek (sentetik) veri", "Kendi verimi yükleyeceğim"])
tohum = int(st.sidebar.number_input("Rastgelelik tohumu", min_value=0, value=da.TOHUM, step=1,
                                    help="Aynı tohum aynı örnek veriyi ve aynı sonucu verir."))

yuklenen = {}
if veri_secimi == "Kendi verimi yükleyeceğim":
    st.sidebar.markdown("**Dosyalar** (CSV veya Excel)")
    for ad, etiket in [("urun", "Ürün tablosu"), ("siparis", "Sipariş geçmişi"), ("depo", "Depo (raf gözleri)"),
                       ("mevcut", "Mevcut yerleşim (isteğe bağlı)")]:
        dosya = st.sidebar.file_uploader(etiket, type=["csv", "xlsx", "xls"], key=f"dosya_{ad}")
        if dosya is not None:
            yuklenen[ad] = (dosya.name, dosya.getvalue())
    st.sidebar.download_button("Örnek dosyaları indir (.zip)", ornek_dosyalar_zip(), "ornek_veri.zip",
                               help="Sütun adlarını ve biçimi görmek için örnek veriyi indirin.")

st.sidebar.divider()
api_anahtari = st.sidebar.text_input(
    "Claude API anahtarı (isteğe bağlı)", type="password",
    help="Girilmezse ANTHROPIC_API_KEY ortam değişkeni denenir; o da yoksa basit yedek ayrıştırıcı kullanılır.")
api_anahtari = api_anahtari.strip() or None


# --------------------------------------------------------------------------------------------
# Veriyi yükle
# --------------------------------------------------------------------------------------------
st.title("Ürünler için Depo Yeri Atama Yapay Zekâ Asistanı")

mevcut, gruplar = None, None
if veri_secimi == "Örnek (sentetik) veri":
    urun, siparis, depo, gruplar = ornek_veri_hazirla(tohum)
    imza = f"sentetik-{tohum}"
else:
    eksik = [da.TABLO_ADI[a] for a in ("urun", "siparis", "depo") if a not in yuklenen]
    if eksik:
        st.info("Başlamak için soldaki menüden **ürün**, **sipariş** ve **depo** dosyalarını yükleyin. "
                f"Eksik: {', '.join(eksik)}. Dosya biçimi için **Dosya biçimi** sekmesine bakın.")
        urun = None
    else:
        urun, siparis, depo, mevcut, hata = dosyalari_oku(yuklenen)
        if hata:
            st.error(hata)
            urun = None
    imza = "yukleme-" + hashlib.md5(b"".join(b for _, b in yuklenen.values())).hexdigest()

# Veri değiştiyse eski sonuçları temizle
if st.session_state.get("imza") != imza:
    for anahtar in ("R", "cikti", "cikti_kaynak", "cikti_bilgi", "gerekce"):
        st.session_state.pop(anahtar, None)
    st.session_state["imza"] = imza
    st.session_state["surum"] = st.session_state.get("surum", 0) + 1

sekme_veri, sekme_oncelik, sekme_sonuc, sekme_bicim = st.tabs(
    ["1 · Veri", "2 · Öncelikler (YZ)", "3 · Sonuçlar", "Dosya biçimi"])

# --------------------------------------------------------------------------------------------
# Dosya biçimi sekmesi (veri olmasa da görünür)
# --------------------------------------------------------------------------------------------
with sekme_bicim:
    st.markdown("Dosyalar **CSV** (virgül veya noktalı virgül ayraçlı; ondalıkta virgül de olur) ya da **Excel** "
                "olabilir. Sütun adları aşağıdaki gibi olmalıdır; fazladan sütunlar dikkate alınmaz.")
    for ad, aciklama in SUTUN_ACIKLAMALARI.items():
        st.subheader(da.TABLO_ADI[ad] + (" (isteğe bağlı)" if ad == "mevcut" else ""))
        st.table(pd.DataFrame(aciklama.items(), columns=["Sütun", "Açıklama"]))
    st.markdown("""
**Notlar**
- Mesafe I/O noktasından Manhattan mesafesi olarak hesaplanır: göz mesafesi = x + y.
- Siparişler tarihe göre sıralanır; ilk %80'i öğrenme (sıklık, ABC, birliktelik), son %20'si test (K1) içindir.
- Mevcut yerleşim yüklenmezse, kıyas için her kategorinin kendi koridor bölgesine konduğu bir yerleşim üretilir.
- Güvenlik tabanı: 10 kg üstü ürünler yalnızca L1–L2'ye, kırılgan ürünler L1 ve L4'e konmaz. Kurallar bu tabanı
  yalnızca sıkılaştırabilir.""")
    st.download_button("Örnek dosyaları indir (.zip)", ornek_dosyalar_zip(), "ornek_veri.zip", key="zip2")

if urun is None:
    st.stop()

dogrulama = da.veri_dogrula(urun, siparis, depo)
veri_gecerli = bool((dogrulama["Sonuç"] == "Geçti").all())
H = analiz_et(urun, siparis, depo) if veri_gecerli else None

# --------------------------------------------------------------------------------------------
# 1 · Veri
# --------------------------------------------------------------------------------------------
with sekme_veri:
    k = st.columns(5)
    k[0].metric("Ürün (SKU)", f"{len(urun):,}".replace(",", "."))
    k[1].metric("Raf gözü", f"{len(depo):,}".replace(",", "."))
    k[2].metric("Sipariş", f"{siparis.Order_ID.nunique():,}".replace(",", "."))
    k[3].metric("Sipariş satırı", f"{len(siparis):,}".replace(",", "."))
    k[4].metric("Soğuk ürün / soğuk göz",
                f"{int((urun.Saklama_Kosulu == 'soğuk').sum())} / {int((depo.Soguk_Uygun == 1).sum())}")

    st.subheader("Veri kontrolleri")
    st.dataframe(basari_tablosu(dogrulama), hide_index=True, width="stretch")
    if not veri_gecerli:
        st.error("Verideki hatalar düzeltilmeden optimizasyon yapılamaz. Açıklama sütunundaki sorunları giderip "
                 "dosyaları yeniden yükleyin.")
    else:
        st.success("Tüm kontroller geçti.")
        ogr, tst = H["ogrenme"].Tarih, H["test"].Tarih
        st.caption(f"Öğrenme dönemi: {ogr.min():%d.%m.%Y} – {ogr.max():%d.%m.%Y} ({H['ogrenme'].Order_ID.nunique()} sipariş) · "
                   f"Test dönemi: {tst.min():%d.%m.%Y} – {tst.max():%d.%m.%Y} ({H['test'].Order_ID.nunique()} sipariş)")

        sol, sag = st.columns([1.15, 1])
        with sol:
            st.subheader("ABC sınıflandırması")
            u = H["urun"]
            abc = (u.groupby("ABC").agg(Urun=("SKU_ID", "size"), Satir=("Siklik_Ogrenme", "sum"))
                   .reindex(["A", "B", "C"]).fillna(0))
            abc["Ürün payı %"] = (100 * abc.Urun / abc.Urun.sum()).round(1)
            abc["Satır payı %"] = (100 * abc.Satir / max(abc.Satir.sum(), 1)).round(1)
            st.dataframe(abc.rename(columns={"Urun": "Ürün sayısı", "Satir": "Sipariş satırı"}),
                         width="stretch")
            figur_goster(da.pareto_grafigi(H))
        with sag:
            st.subheader("Birlikte sipariş edilen ürünler")
            cift = H["cift"]
            st.caption(f"En az {da.MIN_ORTAK_SIPARIS} ortak sipariş ve Jaccard ≥ {da.MIN_JACCARD:.2f} koşulunu "
                       f"sağlayan {len(cift)} ürün çifti bulundu.")
            if gruplar is not None:
                n, bulunan, dogru = da.grup_kontrol(cift, gruplar)
                st.caption(f"Örnek veride gizlenen {n} gerçek çiftin %{100 * bulunan:.0f}'ı bulundu; "
                           f"en güçlü {n} çiftin %{100 * dogru:.0f}'ı gerçek.")
            st.dataframe(cift[["SKU_i", "SKU_k", "ortak", "A"]].rename(
                columns={"SKU_i": "Ürün 1", "SKU_k": "Ürün 2", "ortak": "Ortak sipariş", "A": "Jaccard"})
                .round({"Jaccard": 3}), hide_index=True, width="stretch", height=420)

        with st.expander("Tabloları incele"):
            t1, t2, t3 = st.tabs(["Ürün", "Sipariş", "Depo"])
            t1.dataframe(H["urun"], width="stretch", hide_index=True)
            t2.dataframe(siparis.head(2000), width="stretch", hide_index=True)
            t2.caption("İlk 2000 satır gösteriliyor.")
            t3.dataframe(depo, width="stretch", hide_index=True)

if not veri_gecerli:
    with sekme_oncelik:
        st.warning("Önce **Veri** sekmesindeki hataları düzeltin.")
    with sekme_sonuc:
        st.warning("Önce **Veri** sekmesindeki hataları düzeltin.")
    st.stop()

# --------------------------------------------------------------------------------------------
# 2 · Öncelikler (YZ)
# --------------------------------------------------------------------------------------------
with sekme_oncelik:
    st.markdown("Önceliklerinizi günlük dille yazın. Yapay zekâ isteği **ağırlıklara ve kurallara** çevirir; "
                "ürünlere yer atamaz. Çeviriyi aşağıda kontrol edip değiştirebilir, sonra onaylayabilirsiniz.")
    metin = st.text_area("Depo yöneticisinin isteği", value=ORNEK_ISTEK, height=110)
    if st.button("İsteği çevir", type="primary"):
        with st.spinner("İstek çevriliyor…"):
            cikti, kaynak, bilgi = da.istegi_cevir(metin, api_anahtari)
        st.session_state.update(cikti=cikti, cikti_kaynak=kaynak, cikti_bilgi=bilgi,
                                surum=st.session_state.get("surum", 0) + 1)

    cikti = st.session_state.get("cikti")
    if cikti is None:
        cikti = da.yedek_cevir("")          # henüz çeviri yoksa: tüm amaçlar eşit, ek kural yok
        st.caption("Henüz çeviri yapılmadı; aşağıdaki değerler varsayılandır (tüm amaçlar eşit önemde).")
    else:
        st.caption(f"Çeviriyi yapan: **{st.session_state['cikti_kaynak']}**")
        if st.session_state.get("cikti_bilgi"):
            st.info(st.session_state["cikti_bilgi"] + " — Basit yedek ayrıştırıcı kullanıldı; sonucu kontrol edin.")
        if cikti.get("netlestirme_gerekli"):
            st.warning("YZ isteğinizi netleştirmenizi istiyor: " + cikti.get("netlestirme_sorusu", ""))
        with st.expander("YZ çıktısı (JSON)"):
            st.json(cikti)

    # ---- Kontrol ve düzeltme alanı (insan onayı) ----
    s = st.session_state.get("surum", 0)
    st.subheader("Kontrol et ve gerekirse düzelt")
    onem, kurallar = cikti["onem_puanlari"], {k["kod"]: k for k in cikti["kurallar"]}
    c = st.columns(3)
    yeni_onem = {}
    for sutun, (h, ad) in zip(c, [("mesafe", "Toplama mesafesi"), ("ergonomi", "Ergonomi"),
                                  ("birliktelik", "Birliktelik")]):
        deger = onem.get(h, 1) if onem.get(h, 1) in da.ONEM_OLCEGI else 1
        yeni_onem[h] = sutun.select_slider(ad, options=da.ONEM_OLCEGI, value=deger,
                                           format_func=ONEM_ETIKETI.get, key=f"onem_{h}_{s}")

    c1, c2 = st.columns(2)
    with c1:
        agir = kurallar.get("heavy_lower_levels")
        agir_ac = st.checkbox("Ağır ürünler için daha sıkı eşik", value=agir is not None, key=f"agir_{s}",
                              help=f"Güvenlik tabanı zaten {da.AGIR_ESIK_KG} kg üstünü L1–L2'ye sınırlar.")
        agir_esik = st.number_input("Ağırlık eşiği (kg)", min_value=0.5, max_value=float(da.AGIR_ESIK_KG),
                                    value=float(min(agir["esik_kg"] or da.AGIR_ESIK_KG, da.AGIR_ESIK_KG)) if agir else 8.0,
                                    step=0.5, key=f"agir_esik_{s}", disabled=not agir_ac)
        kir = kurallar.get("fragile_exclusion")
        ek_yasak = st.multiselect("Kırılgan ürünler için ek yasak seviyeler (L1 ve L4 zaten yasak)", [2, 3],
                                  default=[v for v in (kir["seviyeler"] if kir else []) if v in (2, 3)],
                                  format_func=lambda L: da.SEVIYE_ADI[L], key=f"kir_{s}")
    with c2:
        a_kural = kurallar.get("class_a_near_io")
        a_ac = st.checkbox("A sınıfı ürünler I/O'ya yakın gözlerde olsun", value=a_kural is not None, key=f"a_{s}")
        a_oran = st.slider("En yakın gözlerin oranı", 0.05, 1.0,
                           value=float(a_kural["oran"]) if a_kural and 0 < a_kural["oran"] <= 1 else 0.25,
                           step=0.05, key=f"a_oran_{s}", disabled=not a_ac)
        sabit_metin = st.text_area(
            "Sabitlenecek ürünler (her satıra: SKU_ID, Location_ID)",
            value="\n".join(f"{k['sku_id']}, {k['konum']}" for k in cikti["kurallar"] if k["kod"] == "pin_sku"),
            height=80, key=f"sabit_{s}")

    # Düzeltilmiş değerler aynı JSON biçimine dönüştürülür ve aynı doğrulamadan geçer
    bos = dict(esik_kg=0, seviyeler=[], oran=0, sku_id="", konum="")
    son_kurallar = []
    if agir_ac:
        son_kurallar.append({**bos, "kod": "heavy_lower_levels", "esik_kg": agir_esik, "seviyeler": [1, 2]})
    if ek_yasak:
        son_kurallar.append({**bos, "kod": "fragile_exclusion", "seviyeler": ek_yasak})
    if a_ac:
        son_kurallar.append({**bos, "kod": "class_a_near_io", "oran": a_oran})
    for satir in sabit_metin.splitlines():
        parca = [p.strip() for p in satir.replace(";", ",").split(",")]
        if len(parca) == 2 and all(parca):
            son_kurallar.append({**bos, "kod": "pin_sku", "sku_id": parca[0], "konum": parca[1]})
    son_cikti = {"onem_puanlari": yeni_onem, "kurallar": son_kurallar,
                 "reddedilen_istekler": cikti.get("reddedilen_istekler", []),
                 "netlestirme_gerekli": False, "netlestirme_sorusu": ""}
    try:
        w, kural, uyarilar = da.llm_ciktisini_dogrula(son_cikti, H)
        gecerli = True
    except ValueError as hata:
        st.error(str(hata))
        gecerli = False

    if gecerli:
        st.subheader("Modele gidecek ağırlıklar ve kurallar")
        ozet = da.kural_ozeti(w, kural)
        o1, o2 = st.columns([1, 1.3])
        o1.dataframe(ozet, hide_index=True, width="stretch")
        with o2:
            st.caption("w = önem puanı / önem puanlarının toplamı. Güvenlik tabanı her zaman uygulanır.")
            for u in uyarilar:
                st.warning(u)
            uygun, uygun_uyari = da.uygunluk_matrisi(H, kural)
            sorunlu = da.fizibilite_kontrol(H, uygun)
            for u in uygun_uyari:
                st.warning(u)
            if sorunlu:
                st.error(f"{len(sorunlu)} ürün için kurallara uygun göz yok (ör. {', '.join(sorunlu[:5])}). "
                         "Kuralları gevşetin veya veriyi kontrol edin.")
            else:
                st.success(f"Fizibilite kontrolü geçti: her ürün için en az bir uygun göz var "
                           f"(ürün başına ortalama {uygun.sum(1).mean():.0f} uygun göz).")

        etiket = f"Onayla ve optimize et (w = {w[0]:.2f} / {w[1]:.2f} / {w[2]:.2f})"
        if st.button(etiket, type="primary", disabled=bool(sorunlu)):
            with st.spinner("Macar yöntemi ve yer değiştirme iyileştirmesi çalışıyor…"):
                try:
                    st.session_state["R"] = da.tam_cozum(H, w, kural, tohum=tohum, mevcut=mevcut)
                    st.session_state.pop("gerekce", None)
                except ValueError as hata:
                    st.error(str(hata))
            if "R" in st.session_state:
                st.success("Optimizasyon tamamlandı. Sonuçlar için **3 · Sonuçlar** sekmesine geçin.")

# --------------------------------------------------------------------------------------------
# 3 · Sonuçlar
# --------------------------------------------------------------------------------------------
with sekme_sonuc:
    R = st.session_state.get("R")
    if R is None:
        st.info("Henüz optimizasyon yapılmadı. **2 · Öncelikler** sekmesinde ağırlıkları onaylayıp "
                "**Onayla ve optimize et** düğmesine basın.")
        st.stop()

    kpi_t, iyi_t = R["kpi_tablosu"], R["iyilesme"]
    if R["kontrol"]["Sonuç"].all():
        st.success("Önerilen yerleşim tüm kısıtları sağlıyor (kapasite, saklama koşulu, güvenlik ve kullanıcı kuralları).")
    else:
        st.error("Bazı kısıtlar sağlanmadı; aşağıdaki tabloya bakın.")
    for u in R["uyarilar"]:
        st.warning(u)

    taban = "B3 Mevcut" if "B3 Mevcut" in kpi_t.columns else "B2 Sıklığa dayalı"
    st.subheader(f"Özet – önerilen yerleşim, {taban.split(' ', 1)[1].lower()} yerleşime göre")
    st.caption(f"Mevcut yerleşim kaynağı: {R['mevcut_kaynak']}. Tüm göstergelerde düşük değer daha iyidir.")
    m = st.columns(4)
    for sutun, gosterge in zip(m, kpi_t.index[:4]):
        oneri, eski = kpi_t.loc[gosterge, "Öneri (Macar + swap)"], kpi_t.loc[gosterge, taban]
        degisim = 100 * (oneri - eski) / eski if eski else 0.0
        sutun.metric(gosterge, f"{oneri:.2f}", f"{degisim:+.1f}%", delta_color="inverse")

    r1, r2, r3, r4, r5 = st.tabs(["Karşılaştırma", "Isı haritaları", "Atama listesi", "Yönetici özeti", "Kontroller"])
    with r1:
        st.markdown("**Performans göstergeleri** (düşük değer daha iyi)")
        st.dataframe(kpi_t.round(3), width="stretch")
        st.markdown("**Önerinin iyileşme oranı (%)** – pozitif = öneri daha iyi, negatif = taban daha iyi")
        st.dataframe(iyi_t.map(lambda v: "–" if pd.isna(v) else f"{v:.1f}"), width="stretch")
        figur_goster(da.kpi_grafigi(kpi_t))
        a2, b2 = st.columns([1, 1])
        with a2:
            figur_goster(da.z_grafigi(R["gecmis"]))
        b2.markdown(f"""
- **B1 Rastgele:** kısıtlara uyan {da.RASTGELE_TEKRAR} rastgele yerleşimin ortalaması (ölçekleme tabanı, Z = 1).
- **B2 Sıklığa dayalı:** en sık ürün I/O'ya en yakın uygun göze (klasik yöntem).
- **B3 Mevcut:** {R['mevcut_kaynak']}.
- **Başlangıç (Macar):** birliktelik hariç en iyi atama.
- **Öneri:** Macar + ikili yer değiştirme; Z {R['gecmis'][0]:.3f} → {R['gecmis'][-1]:.3f} ({len(R['gecmis']) - 1} tur).""")

    with r2:
        st.caption("Renk, gözdeki ürünün sipariş sıklığını gösterir. İyi bir yerleşimde koyu renkler I/O'ya yakın "
                   "(sol alt) ve bel seviyesinde (L2) toplanır.")
        figur_goster(da.isi_haritasi(R["oneri"], H, "Önerilen yerleşim"))
        if R["mevcut_atama"] is not None:
            figur_goster(da.isi_haritasi(R["mevcut_atama"], H, "Mevcut yerleşim"))

    with r3:
        tablo = da.atama_tablosu(R["oneri"], H)
        if R["mevcut_atama"] is not None:
            tablo = tablo.merge(da.atama_tablosu(R["mevcut_atama"], H)[["SKU_ID", "Location_ID"]]
                                .rename(columns={"Location_ID": "Mevcut_Location_ID"}), on="SKU_ID")
            tablo["Yer_Degisti"] = tablo.Location_ID != tablo.Mevcut_Location_ID
        f1, f2, f3, f4 = st.columns(4)
        kat = f1.multiselect("Kategori", sorted(tablo.Kategori.unique()))
        abc_sec = f2.multiselect("ABC", ["A", "B", "C"])
        kor = f3.multiselect("Koridor", sorted(tablo.Koridor.unique()))
        ara = f4.text_input("SKU ara")
        g = tablo
        if kat: g = g[g.Kategori.isin(kat)]
        if abc_sec: g = g[g.ABC.isin(abc_sec)]
        if kor: g = g[g.Koridor.isin(kor)]
        if ara: g = g[g.SKU_ID.str.contains(ara.strip(), case=False, regex=False)]
        st.caption(f"{len(g)} / {len(tablo)} ürün gösteriliyor."
                   + (f" Mevcut yerleşime göre {int(tablo.Yer_Degisti.sum())} ürünün yeri değişiyor."
                      if "Yer_Degisti" in tablo else ""))
        st.dataframe(g, hide_index=True, width="stretch", height=460)
        d1, d2 = st.columns(2)
        d1.download_button("Sonuçları Excel olarak indir", da.excel_olustur(R, H, {"Veri_Kontrol": dogrulama}),
                           "depo_yerlesim_sonuclari.xlsx", type="primary",
                           mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        d2.download_button("Atama listesini CSV olarak indir", tablo.to_csv(index=False).encode("utf-8-sig"),
                           "onerilen_atama.csv", mime="text/csv")

    with r4:
        st.markdown("Yapay zekâ, optimizasyonun **sayısal sonuçlarını** yöneticiye açıklayan kısa bir metin yazar. "
                    "Yeni sayı üretmez; anahtar yoksa aynı bilgiler şablon bir metinle özetlenir.")
        if st.button("Yönetici özeti oluştur"):
            with st.spinner("Özet yazılıyor…"):
                st.session_state["gerekce"] = da.gerekce_olustur(R, H, api_anahtari)
        if "gerekce" in st.session_state:
            metin_g, kaynak_g = st.session_state["gerekce"]
            st.caption(f"Kaynak: {kaynak_g}")
            st.markdown(metin_g.replace("\n", "  \n"))

    with r5:
        st.dataframe(basari_tablosu(R["kontrol"]), hide_index=True, width="stretch")
        st.dataframe(da.kural_ozeti(R["w"], R["kural"]), hide_index=True, width="stretch")
