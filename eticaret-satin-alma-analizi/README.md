# 🛒 E-Ticaret Ziyaretçi Satın Alma Niyeti Tahmini & Davranış Segmentasyonu

![Python](https://img.shields.io/badge/Python-3.12-312E81?style=flat-square&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.10-6366F1?style=flat-square&logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Panel-059669?style=flat-square&logo=streamlit&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-6%2F6%20Passed-059669?style=flat-square&logo=pytest&logoColor=white)
![Dataset](https://img.shields.io/badge/UCI-Online%20Shoppers%20Intention-D97706?style=flat-square)

**Veri Madenciliği Dersi Dönem Projesi** — UCI **Online Shoppers Purchasing Intention** gerçek dünya veri seti (**12.330 oturum**, 18 değişken) üzerinde veri temizleme, keşifsel veri analizi, **dengesiz veri sınıflandırması & karar eşiği optimizasyonu**, **gözetimsiz davranış segmentasyonu** ve **Apriori birliktelik kuralları** tekniklerinin veri sızıntısız (leakage-safe) ve tekrar üretilebilir şekilde uygulanması.

> **Referans Kitap:** Caner Erden — *Python ile Veri Madenciliği* (Kodlab Yayınları)  
> **Öne Çıkan Özellikler:** Sıfırdan NumPy ile kodlanmış **İkili Lojistik Regresyon (BCE + L2)** ve **Apriori** algoritmaları, eğitim içi **OOF CV karar eşiği optimizasyonu**, sol menülü etkileşimli **Streamlit** karar destek paneli, çalıştırılmış **Jupyter Notebook** ve otomatik **pytest** test paketi.

---

## 📚 Kitap Bölümleriyle Eşleştirme Tablosu

| Kitap Bölümü | Konu | Projede Karşılık Gelen Modül / Çıktı |
|---|---|---|
| **Bölüm 3** | Veri Hazırlama ve Ön İşleme | `eticaret/veri.py` (`125` birebir tekrar kaydının temizlenmesi, mantıksal dönüşüm, ID sütunlarının kategorikleştirilmesi) |
| **Bölüm 4–5** | NumPy & Pandas ile Öznitelik Mühendisliği | `toplam_sayfa`, `toplam_sure`, `sayfa_basi_sure`, `cikis_hemen_cikma_farki`, `sayfa_degeri_var`, `log_page_values` |
| **Bölüm 6** | Veri Görselleştirme (EDA) | `eticaret/analiz.py` ve `ciktilar/grafikler/01–04_*.png` |
| **Bölüm 7** | Scikit-Learn İş Hattı (Pipeline) | `ColumnTransformer` (`StandardScaler` + `OneHotEncoder(min_frequency=0.01)`) ve tabakalı 80/20 ayrım |
| **Bölüm 9** | Lojistik Regresyon & KNN | `eticaret/sifirdan_algoritmalar.py` (`SifirdanLojistikRegresyon`) ve `eticaret/siniflandirma.py` |
| **Bölüm 10** | Karar Ağaçları & Topluluk Modelleri | Gini vs Entropi derinlik deneyi, fiziksel birimli `IF-THEN` kuralları, Rastgele Orman & Gradyan Artırma |
| **Bölüm 11** | Kümeleme Analizi | `eticaret/segmentasyon.py` (`k = 4` K-Means, Elbow + Silhouette, Ward Hiyerarşik Dendrogram ve ARI) |
| **Bölüm 12** | Birliktelik Kuralları (Apriori) | `eticaret/birliktelik.py` (saf Python seviye-tabanlı Apriori, `Support`, `Confidence`, `Lift`) |

---

## 📊 Doğrulanan Temel Bulgular

### 1. Veri Kalitesi & Keşifsel Veri Analizi (EDA)
- **Ham / Temiz Veri:** `12.330` ham oturum → `0` eksik değer → **`125` birebir tekrar silinerek `12.205` tekil oturum** analiz edildi.
- **Sınıf Dengesizliği:** **`1.908` satın alma (%15,63)** vs **`10.297` satın almama (%84,37)**. Dengesiz veride yalnızca Accuracy yanıltıcı olacağı için birincil metrik olarak **PR-AUC** ve **F1** kullanıldı.
- **`PageValues` Gücü:** `PageValues = 0` olan `9.475` oturumda dönüşüm sadece **%3,91** iken, `PageValues > 0` olan `2.730` oturumda dönüşüm **%56,34**'tür.
- **Zaman & Ziyaretçi Etkisi:** En yüksek dönüşüm ayı **Kasım (%25,49)**. **Yeni Ziyaretçiler (%24,93)**, geri dönen ziyaretçilere (**%14,09**) göre belirgin şekilde daha yüksek dönüşüm göstermektedir. Hafta sonu dönüşümü **%17,45**, hafta içi **%15,08**.
- **Çoklu Doğrusal Bağlantı:** `BounceRates` ve `ExitRates` arasında güçlü korelasyon (**r = 0,9021**) saptandı.

![Sınıf Dengesi ve Aylık Dönüşüm](ciktilar/grafikler/01_sinif_dengesi_ve_aylik_donusum.png)

![Korelasyon Haritası](ciktilar/grafikler/04_korelasyon_haritasi.png)

---

### 2. Dengesiz Veri Sınıflandırma & Karar Eşiği Optimizasyonu (Bölüm 9–10)

7 sınıflandırıcı, `5-kat tabakalı çapraz doğrulama (StratifiedKFold)` ve ayrılmış %20 test kümesinde karşılaştırıldı:

| Model | CV PR-AUC | CV ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1 (0.50) | Test ROC-AUC | Test PR-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Rastgele Orman (Dengeli)** | **0,7523** | **0,9324** | 0,8746 | 0,5693 | 0,8168 | **0,6710** | 0,9337 | **0,7469** |
| Gradyan Artırma | 0,7434 | 0,9301 | 0,9005 | 0,7087 | 0,6178 | 0,6601 | **0,9365** | 0,7380 |
| Lojistik Regresyon (Standart) | 0,6951 | 0,9128 | 0,8968 | 0,6879 | 0,6230 | 0,6538 | 0,9247 | 0,7112 |
| K-En Yakın Komşu (KNN) | 0,6874 | 0,8970 | 0,8927 | 0,6875 | 0,5759 | 0,6268 | 0,9045 | 0,6954 |
| Lojistik Regresyon (Dengeli) | 0,6698 | 0,9169 | 0,8673 | 0,5507 | 0,8246 | 0,6604 | 0,9260 | 0,6837 |
| Karar Ağacı (Entropi - Dengeli) | 0,6907 | 0,9084 | 0,8378 | 0,4892 | 0,8298 | 0,6155 | 0,9020 | 0,6736 |
| Karar Ağacı (Gini - Dengeli) | 0,6822 | 0,9016 | 0,8353 | 0,4845 | 0,8168 | 0,6082 | 0,9045 | 0,6665 |

- **Sızıntısız Eşik Optimizasyonu:** En iyi model (**Rastgele Orman - Dengeli**) için yalnızca eğitim kümesi `OOF CV` olasılıkları taranarak optimum eşik **`0,68`** bulundu. Test kümesinde F1 skoru `0,6710` → **`0,6835`** seviyesine yükselirken Accuracy **`0,8972`**, Precision **`0,6594`** ve Recall **`0,7094`** oldu.
- **Sıfırdan NumPy Doğrulaması:** `SifirdanLojistikRegresyon` (BCE + L2) test kümesinde **ROC-AUC = `0,9245`**, **PR-AUC = `0,7173`**, **F1 = `0,6546`** elde ederek `scikit-learn` `LogisticRegression` (**ROC-AUC = `0,9247`**) ile **`0,00021`** farkla örtüştü. İkili çapraz entropi kaybı `0,69315` → `0,25395` değerine yakınsadı.

![PR ve ROC Eğrileri](ciktilar/grafikler/05_pr_ve_roc_egrileri.png)

![Eşik Optimizasyonu ve Karmaşıklık Matrisi](ciktilar/grafikler/06_esik_ve_karisiklik_matrisi.png)

![Öznitelik Önemi ve Gini vs Entropi](ciktilar/grafikler/07_ozellik_onemi_ve_gini_entropi.png)

![Sıfırdan Lojistik Regresyon Yakınsama](ciktilar/grafikler/08_sifirdan_lojistik_yakinsama.png)

---

### 3. Gözetimsiz Ziyaretçi Davranış Segmentasyonu (Bölüm 11)

`Revenue` etiketi **hiç kullanılmadan** 6 davranışsal özellik (`log1p` + `StandardScaler`) üzerinde **K-Means (`k = 4`)** uygulandı (**Silhouette = `0,4457`**, Ward Hiyerarşik ile uyum **ARI = `0,8857`**):

| Küme ID | Segment Adı | Oturum | Pay (%) | Gerçek Dönüşüm (%) | Ort. Ürün Sayfası | Ort. Hemen Çıkma | Ort. PageValues |
|---:|---|---:|---:|---:|---:|---:|---:|
| 3 | **Yüksek Değerli Alıcı Adayları** | 1.825 | %14,95 | **%63,62** | 42,5 | 0,0049 | 33,27 |
| 2 | **Derin Ürün Araştırmacıları** | 2.020 | %16,55 | %21,53 | 69,2 | 0,0076 | 5,83 |
| 0 | **Standart Gezinenler** | 7.551 | %61,87 | %4,07 | 22,7 | 0,0112 | 0,02 |
| 1 | **Hemen Çıkan Ziyaretçiler** | 809 | %6,63 | **%0,62** | 2,3 | 0,1728 | 0,00 |

> Etiket kümelemeye girmediği halde en yüksek ve en düşük segmentler arasında **63,0 yüzde puanlık** net dönüşüm ayrımı ortaya çıktı.

![Ziyaretçi Segmentleri ve Dönüşüm](ciktilar/grafikler/10_ziyaretci_segmentleri_ve_donusum.png)

---

### 4. Apriori Birliktelik Kuralları (Bölüm 12)

Saf Python ile geliştirilen Apriori algoritması `1.253` sık öğe kümesi ve **`154` kural** (`12` satın aldı, `142` satın almadı) üretti:

- **En güçlü satın alma kuralı (Lift = `5,41`):**  
  `CikisOrani=Dusuk + HemenCikma=Sifir + SayfaDegeri=Yuksek → Sonuc=SatinAldi` *(Destek: 0,0482 | Güven: **%84,6**)*
- **Hafta içi yüksek niyet kuralı (Lift = `5,25`):**  
  `Gun=HaftaIci + HemenCikma=Sifir + SayfaDegeri=Yuksek → Sonuc=SatinAldi` *(Destek: 0,0370 | Güven: **%82,2**)*
- **En güçlü vazgeçme kuralı (Lift = `1,19`):**  
  `Donem=Ilkbahar + SayfaDegeri=Sifir → Sonuc=SatinAlmadi` *(Destek: 0,3402 | Güven: **%100,0**)*

![Apriori Birliktelik Kuralları](ciktilar/grafikler/11_apriori_kurallari.png)

---

## 🚀 Kurulum ve Çalıştırma

### macOS / Linux
```bash
git clone <REPO_URLINIZ>
cd eticaret-satin-alma-analizi
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 1. Tüm analiz, model, grafik ve raporları üret (~40 sn)
python pipeline_calistir.py

# 2. Etkileşimli Streamlit panelini başlat
streamlit run panel.py

# 3. Otomatik test paketini çalıştır
pytest -v
```

### Windows (PowerShell)
```powershell
git clone <REPO_URLINIZ>
cd eticaret-satin-alma-analizi
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python pipeline_calistir.py
streamlit run panel.py
pytest -v
```

### GitHub'a Yüklemek İçin (Kendi Reponuza)
```bash
git remote add origin https://github.com/<KULLANICI_ADINIZ>/<REPO_ADINIZ>.git
git branch -M main
git push -u origin main
```

---

## 🗂️ Proje Dizin Yapısı

```text
eticaret-satin-alma-analizi/
├── veri/
│   └── online_shoppers_intention.csv     # Resmi UCI veri seti (12.330 oturum)
├── eticaret/
│   ├── ayarlar.py                        # Yollar, sabitler ve editoryal renk teması
│   ├── veri.py                           # Temizleme, tekrar silme ve öznitelik türetme
│   ├── analiz.py                         # EDA istatistikleri ve 4 görselleştirme
│   ├── sifirdan_algoritmalar.py          # NumPy ile sıfırdan Lojistik Regresyon
│   ├── siniflandirma.py                  # 7 model, eşik optimizasyonu, Gini/Entropi
│   ├── segmentasyon.py                   # K-Means (k=4), Ward hiyerarşik ve dendrogram
│   └── birliktelik.py                    # Saf Python Apriori kural madenciliği
├── defter/
│   └── eticaret_oturum_analizi.ipynb     # Tüm çıktıları gömülü çalıştırılmış notebook
├── ciktilar/
│   ├── grafikler/                        # 12 yüksek çözünürlüklü PNG grafik
│   └── tablolar/                         # CSV, JSON metrikleri ve IF-THEN kuralları
├── kayitli_modeller/                     # Eğitilmiş sınıflandırıcı ve segmenter (.joblib)
├── tests/
│   └── test_eticaret.py                  # 6 pytest testi (AppTest dahil)
├── pipeline_calistir.py                  # Tek komutla uçtan uca pipeline
├── panel.py                              # Sol menülü 4 sayfalı Streamlit arayüzü
├── pytest.ini
├── requirements.txt
└── README.md
```
