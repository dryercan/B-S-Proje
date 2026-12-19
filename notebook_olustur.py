# END411 proje notebook'unu üretir. Fonksiyon kodları ../kod/depo_atama.py dosyasından
# ("# %% [ad]" bölümleri) alınır; böylece notebook ile Streamlit arayüzü (app.py) aynı kodu kullanır.
# Kullanım: python3 notebook_olustur.py  ->  ../kod/END411_Depo_Yeri_Atama.ipynb
import pathlib, re, nbformat as nbf

KOD = pathlib.Path(__file__).resolve().parent.parent / "kod"
kaynak = (KOD / "depo_atama.py").read_text(encoding="utf-8")
parcalar = re.split(r"^# %% \[(\w+)\]\n", kaynak, flags=re.M)
BOLUM = {ad: govde.strip() for ad, govde in zip(parcalar[1::2], parcalar[2::2])}

hucreler = []
md = lambda s: hucreler.append(nbf.v4.new_markdown_cell(s.strip()))
py = lambda s: hucreler.append(nbf.v4.new_code_cell(s.strip()))
fonk = lambda ad: py(BOLUM.pop(ad))     # depo_atama.py'deki bölümü hücre olarak ekler

# =====================================================================
md(r"""
# END 411 – Ürünler için Depo Yeri Atama Yapay Zekâ Asistanı

Bu notebook, raporda anlatılan aracın tüm Python kodlarını içerir. Adımlar raporun akış şemasıyla (Şekil 2) aynı sıradadır:

1. **Veri toplama ve girdi** – sentetik veri üretimi (veya CSV/Excel yükleme) ve veri doğrulama
2. **Veri ön işleme ve analiz** – öğrenme/test ayrımı, sipariş sıklığı, ABC, birliktelik (Jaccard), mesafe, ergonomi
3. **LLM kısıt çevirici** – kullanıcının doğal dildeki isteğini ağırlık ve kurallara çevirme + doğrulama + onay
4. **Optimizasyon** – uygunluk matrisi, Macar yöntemi (başlangıç), ikili yer değiştirme (iyileştirme)
5. **Doğrulama ve kıyaslama** – kısıt kontrolü, taban yerleşimler, KPI'lar
6. **Çıktılar** – atama tablosu (Excel), ısı haritası, KPI grafiği, senaryo analizi, gerekçe raporu

> **Not 1:** LLM adımı için bir Anthropic API anahtarı gerekir (`ANTHROPIC_API_KEY`). Anahtar yoksa notebook
> otomatik olarak **yedek kural tabanlı ayrıştırıcıyı** kullanır; böylece kod her durumda baştan sona çalışır.
>
> **Not 2:** Aynı fonksiyonlar `depo_atama.py` dosyasında da bulunur. Bu dosyayı kullanan **Streamlit arayüzü**
> (`app.py`) ile kendi verinizi yükleyip aynı analizi düğmelerle yapabilirsiniz: `streamlit run app.py`
""")

md("## 0. Kurulum ve ayarlar")
fonk("ayarlar")
py(r'''
# Notebook ayarları (Colab'da eksik kütüphaneler için: !pip install anthropic openpyxl)
import os
from IPython.display import display
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)
plt.rcParams["figure.dpi"] = 110

VERI_KAYNAGI = "sentetik"      # "sentetik" = veriyi üret, "dosya" = veri/ klasöründeki CSV'leri oku
VERI_KLASORU = "veri"
CIKTI_KLASORU = "ciktilar"
ETKILESIMLI = False            # True: istek ve onay input() ile sorulur; False: otomatik devam eder
os.makedirs(VERI_KLASORU, exist_ok=True)
os.makedirs(CIKTI_KLASORU, exist_ok=True)
''')

# ---------------------------------------------------------------------
md(r"""
## 1. Veri toplama ve girdi

Gerçek veri yoksa veri üç tablo hâlinde sentetik olarak üretilir: **depo (raf gözleri)**, **ürün (SKU)** ve **sipariş geçmişi**.
Sentetik veride birlikte sipariş edilen 30 ürün grubu bilinçli olarak gizlenir; böylece birliktelik analizinin bu grupları bulup bulmadığı kontrol edilebilir.
""")
fonk("veri_uretimi")
md(r"""
### 1.1 Kendi verinizi okuma
`VERI_KAYNAGI = "dosya"` seçilirse `veri/` klasöründeki `urun.csv`, `siparis.csv`, `depo.csv` (ve varsa `mevcut_atama.csv`) okunur.
CSV dosyaları virgül veya noktalı virgül ayraçlı olabilir, ondalıkta virgül kullanılabilir; Excel dosyaları da okunur.
""")
fonk("veri_okuma")
py(r'''
mevcut_dosya, gruplar = None, None
if VERI_KAYNAGI == "sentetik":
    depo, urun, siparis, gruplar = sentetik_veri(TOHUM)
    depo.to_csv(f"{VERI_KLASORU}/depo.csv", index=False)
    urun.to_csv(f"{VERI_KLASORU}/urun.csv", index=False)
    siparis.to_csv(f"{VERI_KLASORU}/siparis.csv", index=False)
    pd.DataFrame({"Grup": [", ".join(g) for g in gruplar]}).to_csv(
        f"{VERI_KLASORU}/bilinen_birliktelik_gruplari.csv", index=False)
else:
    urun, siparis, depo = (tablo_oku(f"{VERI_KLASORU}/{ad}.csv", ad) for ad in ["urun", "siparis", "depo"])
    if os.path.exists(f"{VERI_KLASORU}/mevcut_atama.csv"):
        mevcut_dosya = tablo_oku(f"{VERI_KLASORU}/mevcut_atama.csv", "mevcut")

urun, siparis, depo = veri_duzenle(urun, siparis, depo)
print(f"Raf gözü: {len(depo)} | Ürün: {len(urun)} | Sipariş: {siparis.Order_ID.nunique()} | "
      f"Sipariş satırı: {len(siparis)}")
display(urun.head())
display(siparis.head())
display(depo.head())
''')

md(r"""
### 1.2 Veri doğrulama (Rapor Bölüm 3.6)
Her ürünün gözde kaplayacağı **toplam hacim = birim hacim × stok** ve **toplam ağırlık = birim ağırlık × stok** hesaplanmıştır
(`veri_duzenle`). Aşağıdaki tutarlılık kontrollerinin hepsi "Geçti" olmalıdır.
""")
py(r'''
dogrulama_tablosu = veri_dogrula(urun, siparis, depo)
display(dogrulama_tablosu)
assert (dogrulama_tablosu["Sonuç"] == "Geçti").all(), "Veride hata var, yukarıdaki tabloya bakın."
print(f"Birim ağırlığı > {AGIR_ESIK_KG} kg olan ürün oranı: %{100 * (urun.Birim_Agirlik > AGIR_ESIK_KG).mean():.1f}")
print(f"Kırılgan ürün oranı: %{100 * urun.Kirilgan.mean():.1f} | Soğuk ürün: {(urun.Saklama_Kosulu == 'soğuk').sum()}")
''')

# ---------------------------------------------------------------------
md(r"""
## 2. Veri ön işleme ve analiz (Rapor Bölüm 4.2)
### 2.1 Öğrenme / test ayrımı, sipariş sıklığı ve ABC
Siparişler tarihe göre sıralanır: ilk %80 **öğrenme**, son %20 **test** dönemidir. Sıklık, ABC ve birliktelik yalnızca öğrenme döneminden hesaplanır.

$f_i = n_i / n_{max}$  ( $n_i$: ürünün öğrenme dönemindeki sipariş satırı sayısı )

ABC: ürünler sipariş satırı sayısına göre azalan sırada dizilir. Kümülatif payın ilk %80'i **A**, sonraki %15'i **B**, kalan %5'i **C** sınıfıdır.
""")
fonk("siklik_abc")
py(r'''
ogrenme, test = ogrenme_test_ayir(siparis)
print(f"Öğrenme: {ogrenme.Order_ID.nunique()} sipariş ({ogrenme.Tarih.min().date()} – {ogrenme.Tarih.max().date()})")
print(f"Test   : {test.Order_ID.nunique()} sipariş ({test.Tarih.min().date()} – {test.Tarih.max().date()})")
n_ogr = siklik_hesapla(urun, ogrenme)
abc = abc_siniflandir(n_ogr)
abc_ozet = pd.DataFrame({"ABC": abc, "n": n_ogr}).groupby("ABC").agg(Urun_Sayisi=("n", "size"), Satir_Sayisi=("n", "sum"))
abc_ozet["Urun_Payi_%"] = (100 * abc_ozet.Urun_Sayisi / len(urun)).round(1)
abc_ozet["Satir_Payi_%"] = (100 * abc_ozet.Satir_Sayisi / abc_ozet.Satir_Sayisi.sum()).round(1)
display(abc_ozet)
''')

md(r"""
### 2.2 Birliktelik analizi (Jaccard benzerliği)
$A_{ik} = \dfrac{o_{ik}}{o_i + o_k - o_{ik}}$ — iki üründen en az birini içeren siparişlerin ne kadarında ikisinin birlikte bulunduğu.
Yalnızca en az 5 siparişte birlikte görülen **ve** Jaccard değeri en az 0,10 olan çiftler dikkate alınır (çok satan ürünlerin tesadüfen aynı siparişe düşmesi elenir).
""")
fonk("birliktelik")
py(r'''
cift = birliktelik_hesapla(urun, ogrenme)
print(f"Dikkate alınan ürün çifti sayısı (ortak sipariş ≥ {MIN_ORTAK_SIPARIS}, Jaccard ≥ {MIN_JACCARD}): {len(cift)}")
display(cift[["SKU_i", "SKU_k", "ortak", "A"]].head(10))
if gruplar is not None:
    n_gercek, bulunan, dogru = grup_kontrol(cift, gruplar)
    print(f"Gizlenen {n_gercek} gerçek çiftin %{100 * bulunan:.0f}'ı bulundu; "
          f"en güçlü {n_gercek} çiftin %{100 * dogru:.0f}'ı gerçek.")
''')

md(r"""
### 2.3 Mesafe ve ergonomi
* I/O mesafesi (Manhattan): $d_j = x_j + y_j$; iki göz arası: $d(a,b) = |x_a - x_b| + |y_a - y_b|$
* Ergonomi maliyeti: $E_{ij} = f_i \cdot e_{L(j)} + g_i \cdot h_{L(j)}$, $g_i$ = birim ağırlık / en büyük birim ağırlık
""")
fonk("mesafe_ergonomi")
py(r'''
d, DD = mesafe_hesapla(depo)
print(f"I/O mesafesi: en yakın göz {d.min():.1f} m, en uzak göz {d.max():.1f} m, ortalama {d.mean():.1f} m")
''')

md(r"""
### 2.4 Tüm analizlerin bir arada yapılması
`on_isle` fonksiyonu yukarıdaki adımları sırayla çalıştırır ve sonraki adımların kullanacağı her şeyi tek bir sözlükte (`H`) toplar
(ürün tablosu + sıklık + ABC, birliktelik çiftleri, mesafeler, ergonomi matrisi).
""")
fonk("on_isleme")
py(r'''
H = on_isle(urun, siparis, depo)
print("H sözlüğündeki bilgiler:", ", ".join(H))
''')

md(r"""
### 2.5 Ürün–göz uygunluk matrisi
Bir ürün bir göze ancak şu koşullarla konabilir: kapasite (hacim ve ağırlık), saklama koşulu (soğuk ürün yalnızca soğuk odaya,
normal ürün soğuk odaya konmaz) ve **güvenlik tabanı** (10 kg üstü ürün yalnızca L1–L2; kırılgan ürün L1 ve L4'e konmaz).
Kullanıcı kuralları (Bölüm 3) bu tabanı yalnızca sıkılaştırabilir.
""")
fonk("uygunluk")
py(r'''
uygun_taban, _ = uygunluk_matrisi(H, varsayilan_kural())
print(f"Güvenlik tabanıyla ürün başına ortalama uygun göz: {uygun_taban.sum(1).mean():.0f}")
print("Uygun gözü olmayan ürün:", fizibilite_kontrol(H, uygun_taban) or "yok")
''')

# ---------------------------------------------------------------------
md(r"""
## 3. Üretken yapay zekâ: LLM kısıt çevirici (Rapor Bölüm 4.3)

Kullanıcı önceliklerini doğal dille yazar. LLM bu metni **önem puanlarına** (Tablo 6'daki sabit ölçek: 0, 1, 1,5, 2, 3) ve
**katalogdaki kurallara** (Tablo 7) çevirir. LLM ürünlere yer atamaz.
Çıktı sabit bir JSON şemasına uymak zorundadır (*structured outputs*), ardından kod tarafından doğrulanır ve kullanıcı onayına sunulur.
""")
py(r'''
# Kullanıcının doğal dildeki isteği (istediğiniz gibi değiştirebilirsiniz)
KULLANICI_ISTEGI = (
    "Toplama mesafesini ergonomiden daha fazla önemseyelim. "
    "8 kg üstündeki ağır ürünler alt raflarda olsun. "
    "Birlikte sipariş edilen ürünler de birbirine yakın dursun."
)
if ETKILESIMLI:
    girdi = input("Önceliklerinizi yazın (boş bırakırsanız örnek istek kullanılır): ").strip()
    KULLANICI_ISTEGI = girdi or KULLANICI_ISTEGI
print("Kullanıcı isteği:", KULLANICI_ISTEGI)
''')
fonk("llm_cevirici")
py(r'''
ham_cikti, cevirici, not_ = istegi_cevir(KULLANICI_ISTEGI)
print("Çevirici:", cevirici, ("– " + not_) if not_ else "")
print(json.dumps(ham_cikti, ensure_ascii=False, indent=2))
''')

md(r"""
### 3.1 Doğrulama ve kullanıcı onayı
LLM çıktısı doğrudan kullanılmaz: ağırlıklar ölçekte mi, kurallar katalogda mı, parametreler geçerli mi kontrol edilir.
Kullanıcı kuralları güvenlik tabanını **yalnızca sıkılaştırabilir** (ör. ağırlık eşiği 10 kg'dan 8 kg'a inebilir, 15 kg'a çıkamaz).
Ağırlıklar önem puanlarının toplama bölünmesiyle bulunur: $w_h = puan_h / \sum puan$.
""")
fonk("llm_dogrulama")
py(r'''
w, kural, uyarilar = llm_ciktisini_dogrula(ham_cikti, H)
ozet = kural_ozeti(w, kural)
display(ozet)
for u in uyarilar:
    print("Uyarı:", u)
onay = input("Bu ağırlık ve kurallarla optimizasyon çalıştırılsın mı? (E/H): ").strip().upper() if ETKILESIMLI else "E"
if onay != "E":
    raise SystemExit("Kullanıcı onay vermedi; isteği değiştirip hücreleri yeniden çalıştırın.")
print("Kullanıcı onayı alındı.")
''')

# ---------------------------------------------------------------------
md(r"""
## 4. Optimizasyon (Rapor Bölüm 4.4 – 4.5)
### 4.1 Kurallarla uygunluk matrisi ve fizibilite kontrolü
""")
py(r'''
uygun, kural_uyarilari = uygunluk_matrisi(H, kural)
for u in kural_uyarilari:
    print("Uyarı:", u)
sorunlu = fizibilite_kontrol(H, uygun)
assert not sorunlu, f"Uygun gözü olmayan ürünler: {sorunlu[:10]}"
print(f"Fizibilite kontrolü geçti. Ürün başına ortalama uygun göz: {uygun.sum(1).mean():.0f}")
''')

md(r"""
### 4.2 Maliyetler ve rastgele yerleşimle ölçekleme
$Z = w_1 \dfrac{D}{D_{rast}} + w_2 \dfrac{E}{E_{rast}} + w_3 \dfrac{P}{P_{rast}}$, burada $D = \sum f_i d_{j(i)}$, $E = \sum E_{ij}$, $P = \sum A_{ik}\, d(konum_i, konum_k)$.
$D_{rast}, E_{rast}, P_{rast}$: kısıtlara uygun 10 rastgele yerleşimin ortalaması. Böylece üç bileşen aynı ölçeğe gelir (rastgele yerleşim Z = 1).
""")
fonk("maliyet_olcek")
py(r'''
olcek, rastgele_atamalar = olcek_hesapla(H, uygun, np.random.default_rng(TOHUM))
print(f"Rastgele yerleşim ortalamaları: D_rast={olcek['D']:.1f}, E_rast={olcek['E']:.1f}, P_rast={olcek['P']:.1f}")
''')

md(r"""
### 4.3 Aşama 1 – Başlangıç ataması (Macar yöntemi)
$c_{ij} = w_1 D_{ij}/D_{rast} + w_2 E_{ij}/E_{rast}$, uygun olmayan çiftler için $c_{ij} = M$. Ürün × göz matrisi `linear_sum_assignment` ile çözülür.
""")
fonk("macar")
py(r'''
baslangic, C = macar_atama(H, uygun, w, olcek)
print(f"Başlangıç çözümü Z = {Z_hesapla(baslangic, w, H, olcek):.4f}  (rastgele yerleşim = 1,0000)")
''')

md(r"""
### 4.4 Aşama 2 – İyileştirme (ikili yer değiştirme / swap)
Birlikte sipariş edilen bir ürün, eşinin yakınındaki 8 göze taşınmaya (boş göz) veya oradaki ürünle yer değiştirmeye çalışılır;
ayrıca rastgele ürün–göz hamleleri denenir. Hamle uygunsa ve **toplam Z'yi düşürüyorsa** kabul edilir. Bir turdaki iyileşme %0,1'in altına düşünce (veya 50 turda) durulur.
""")
fonk("iyilestirme")
py(r'''
oneri, z_gecmis = iyilestir(baslangic, uygun, C, w, H, olcek, np.random.default_rng(TOHUM))
print(f"İyileştirme {len(z_gecmis) - 1} turda tamamlandı: Z {z_gecmis[0]:.4f} → {z_gecmis[-1]:.4f}")
''')

# ---------------------------------------------------------------------
md(r"""
## 5. Doğrulama ve kıyaslama (Rapor Bölüm 4.6)
### 5.1 Son kontrol ve taban yerleşimler
* **B1 – Rastgele:** kısıtlara uygun 10 rastgele yerleşimin ortalaması
* **B2 – Sıklığa dayalı:** ürünler sıklığa göre sıralanır, her biri I/O'ya en yakın uygun boş göze konur (aynı mesafede bel seviyesi tercih edilir)
* **B3 – Mevcut yerleşim:** yüklenen dosya; yoksa her kategorinin kendi koridor bölgesine (sıklığa bakılmadan) yerleştirildiği bir yerleşim üretilir

**Performans göstergeleri (Tablo 8)**
* **K1** – Test dönemi satır başına ortalama I/O mesafesi (m) = $\sum n_i^{test} d_{j(i)} / \sum n_i^{test}$
* **K2** – Ergonomi maliyeti = $\sum E_{ij} x_{ij}$
* **K3** – Birliktelik mesafesi (m) = $\sum A_{ik}\, d(i,k) / \sum A_{ik}$
* **K4** – A sınıfı ürünlerin ortalama I/O mesafesi (m)
* **K5** – İyileşme (%) = (Taban − Öneri) / Taban × 100
""")
fonk("kiyaslama")
py(r'''
display(son_kontrol(oneri, uygun, H))
''')

md(r"""
### 5.2 Tüm akış tek fonksiyonda ve KPI tablosu
`tam_cozum` 4. ve 5. bölümdeki adımların hepsini sırayla çalıştırır (arayüz de bu fonksiyonu kullanır).
Sonucun yukarıda adım adım bulunan öneriyle aynı olduğu kontrol edilir.
""")
fonk("tam_cozum")
py(r'''
R = tam_cozum(H, w, kural, tohum=TOHUM, mevcut=mevcut_dosya)
assert (R["oneri"] == oneri).all(), "Adım adım çözüm ile tam_cozum farklı!"
kpi_tablosu, iyilesme = R["kpi_tablosu"], R["iyilesme"]
print("Mevcut yerleşim:", R["mevcut_kaynak"])
display(kpi_tablosu.round(3))
display(iyilesme.round(1))
''')

# ---------------------------------------------------------------------
md("## 6. Çıktılar\n### 6.1 Grafikler ve atama tablosu")
fonk("ciktilar")
py(r'''
for ad, fig in [("abc_pareto", pareto_grafigi(H)), ("iyilestirme_Z", z_grafigi(R["gecmis"])),
                ("kpi_karsilastirma", kpi_grafigi(kpi_tablosu))]:
    fig.savefig(f"{CIKTI_KLASORU}/{ad}.png", dpi=150, bbox_inches="tight")
    plt.show()

if VERI_KAYNAGI == "sentetik" and R["mevcut_atama"] is not None:   # kıyas için üretilen mevcut yerleşimi de kaydet
    atama_tablosu(R["mevcut_atama"], H)[["SKU_ID", "Location_ID"]].to_csv(f"{VERI_KLASORU}/mevcut_atama.csv", index=False)

sonuc = atama_tablosu(R["oneri"], H)
display(sonuc.sort_values("Siklik_Ogrenme", ascending=False).head(10))
agir_esik = R["kural"]["agir_esik"]
print(f"Seviyelere göre ağır (> {agir_esik} kg) ürün sayısı:",
      sonuc[sonuc.Birim_Agirlik > agir_esik].Seviye.value_counts().sort_index().to_dict())
print("ABC sınıfına göre ortalama I/O mesafesi:", sonuc.groupby("ABC").IO_Mesafesi_m.mean().round(1).to_dict())
''')

md(r"""
### 6.2 Depo ısı haritası (toplama sıklığına göre)
Renk, gözdeki ürünün sipariş sıklığını gösterir. İyi bir yerleşimde koyu renkler I/O'ya yakın (sol alt) ve bel seviyesinde (L2) toplanır.
""")
py(r'''
for atama, baslik, dosya in [(R["oneri"], "Önerilen yerleşim", "isi_haritasi_oneri"),
                             (R["mevcut_atama"], "Mevcut yerleşim", "isi_haritasi_mevcut")]:
    if atama is not None:
        fig = isi_haritasi(atama, H, baslik)
        fig.savefig(f"{CIKTI_KLASORU}/{dosya}.png", dpi=150, bbox_inches="tight")
        plt.show()
''')

md(r"""
### 6.3 Senaryo (duyarlılık) analizi
Farklı ağırlık senaryolarında önerilen yerleşimin KPI'ları karşılaştırılır. Böylece kullanıcının önceliğini değiştirmesinin sonuca etkisi görülür.
""")
py(r'''
SENARYOLAR = {
    "Yalnız mesafe (1, 0, 0)": [1, 0, 0],
    "Yalnız ergonomi (0, 1, 0)": [0, 1, 0],
    "Eşit (1/3, 1/3, 1/3)": [1 / 3, 1 / 3, 1 / 3],
    "Mesafe öncelikli (0,50, 0,25, 0,25)": [0.5, 0.25, 0.25],
    "Birliktelik öncelikli (0,25, 0,25, 0,50)": [0.25, 0.25, 0.5],
}
senaryo_satirlari = []
for ad, ws in SENARYOLAR.items():
    Rs = tam_cozum(H, np.array(ws, float), kural, tohum=TOHUM, mevcut=mevcut_dosya)
    k = Rs["kpi_tablosu"]["Öneri (Macar + swap)"].drop("Z (toplam maliyet)")
    senaryo_satirlari.append({"Senaryo": ad, **k.to_dict()})
senaryo_tablosu = pd.DataFrame(senaryo_satirlari).set_index("Senaryo")
display(senaryo_tablosu.round(2))
''')

md(r"""
### 6.4 Kararlılık: farklı rastgelelik tohumları
Veri 5 farklı tohumla yeniden üretilir ve tüm akış aynı ağırlık ve kurallarla tekrarlanır. İyileşme yüzdelerinin ortalaması ve standart sapması raporlanır.
(Yalnızca sentetik veride çalışır; birkaç dakika sürebilir.)
""")
py(r'''
kararlilik_tablosu = pd.DataFrame()
if VERI_KAYNAGI == "sentetik":
    kararlilik = []
    for t in [1, 2, 3, 4, 5]:
        d_t, u_t, s_t, _ = sentetik_veri(t)
        u_t, s_t, d_t = veri_duzenle(u_t, s_t, d_t)
        R_t = tam_cozum(on_isle(u_t, s_t, d_t), w, kural, tohum=t)
        for taban, sutun in R_t["iyilesme"].items():
            for gosterge, deger in sutun.drop("Z (toplam maliyet)").items():
                kararlilik.append({"Tohum": t, "Taban": taban.split("(")[1].rstrip(")"),
                                   "Gösterge": gosterge, "İyileşme %": deger})
        print(f"Tohum {t} tamamlandı.")
    kararlilik_tablosu = (pd.DataFrame(kararlilik).groupby(["Gösterge", "Taban"])["İyileşme %"]
                          .agg(["mean", "std"]).round(1).unstack("Taban"))
    kararlilik_tablosu.columns = [f"{t} {'ort.' if m == 'mean' else 'std'}" for m, t in kararlilik_tablosu.columns]
    display(kararlilik_tablosu)
''')

md(r"""
### 6.5 Yönetici özeti ve gerekçe raporu (LLM)
LLM, optimizasyonun ürettiği **sayısal sonuçları** kullanarak önerinin gerekçesini doğal dille açıklar; yeni bir karar vermez.
API kullanılamazsa aynı bilgiler şablon bir metinle özetlenir.
""")
fonk("gerekce")
py(r'''
gerekce, kaynak = gerekce_olustur(R, H)
print(f"Gerekçe raporu – kaynak: {kaynak}\n")
print(gerekce)
''')

md("### 6.6 Sonuçların Excel'e aktarılması")
py(r'''
ek = {"Senaryolar": senaryo_tablosu.round(4), "Veri_Kontrol": dogrulama_tablosu,
      "Gerekce": pd.DataFrame({"Gerekce": gerekce.split("\n")})}
if len(kararlilik_tablosu):
    ek["Kararlilik"] = kararlilik_tablosu
with open(f"{CIKTI_KLASORU}/depo_yerlesim_sonuclari.xlsx", "wb") as dosya:
    dosya.write(excel_olustur(R, H, ek))
print("Kaydedildi:", sorted(os.listdir(CIKTI_KLASORU)))
''')

assert not BOLUM, f"Notebook'a eklenmeyen bölümler: {list(BOLUM)}"
nb = nbf.v4.new_notebook()
nb.cells = hucreler
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["language_info"] = {"name": "python"}
yol = KOD / "END411_Depo_Yeri_Atama.ipynb"
nbf.write(nb, yol)
print("yazıldı:", yol, len(hucreler), "hücre")
