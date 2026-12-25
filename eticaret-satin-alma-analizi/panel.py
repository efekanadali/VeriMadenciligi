"""E-Ticaret Ziyaretçi Satın Alma Niyeti Analizi — Etkileşimli Streamlit Paneli."""

import json

import joblib
import pandas as pd
import streamlit as st

from eticaret.ayarlar import (
    AY_SIRASI,
    AY_TR_HARITA,
    GRAFIK_DIZINI,
    MODEL_DIZINI,
    RENKLER,
    TABLO_DIZINI,
    ZIYARETCI_TR_HARITA,
)
from eticaret.veri import tekil_oturum_hazirla

st.set_page_config(
    page_title="E-Ticaret Satın Alma Niyeti Paneli",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Editoryal Indigo / Amber / Emerald vurgu stilleri
st.markdown(
    f"""
    <style>
        .panel-baslik {{
            font-size: 1.85rem;
            font-weight: 800;
            color: {RENKLER['koyu']};
            margin-bottom: 0.2rem;
        }}
        .panel-alt {{
            color: {RENKLER['gri']};
            font-size: 0.96rem;
            margin-bottom: 1.1rem;
        }}
        .rozet-alir {{
            background-color: #ECFDF5;
            border: 1px solid #059669;
            color: #065F46;
            padding: 0.9rem 1.2rem;
            border-radius: 10px;
            font-weight: 700;
            font-size: 1.08rem;
        }}
        .rozet-almaz {{
            background-color: #FFF1F2;
            border: 1px solid #E11D48;
            color: #9F1239;
            padding: 0.9rem 1.2rem;
            border-radius: 10px;
            font-weight: 700;
            font-size: 1.08rem;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def modelleri_yukle():
    sinif_paket = joblib.load(MODEL_DIZINI / "en_iyi_siniflandirici.joblib")
    seg_paket = joblib.load(MODEL_DIZINI / "segmentasyon_modeli.joblib")
    return sinif_paket, seg_paket


@st.cache_data
def tablolari_yukle():
    with (TABLO_DIZINI / "proje_ozeti.json").open("r", encoding="utf-8") as f:
        ozet = json.load(f)
    aylik = pd.read_csv(TABLO_DIZINI / "aylik_donusum.csv")
    sinif = pd.read_csv(TABLO_DIZINI / "siniflandirma_sonuclari.csv")
    esik = pd.read_csv(TABLO_DIZINI / "esik_optimizasyonu.csv")
    seg = pd.read_csv(TABLO_DIZINI / "segment_profilleri.csv")
    apriori = pd.read_csv(TABLO_DIZINI / "birliktelik_kurallari.csv")
    with (TABLO_DIZINI / "sifirdan_lojistik_karsilastirma.json").open("r", encoding="utf-8") as f:
        sifirdan = json.load(f)
    kurallar_txt = (TABLO_DIZINI / "karar_agaci_kurallari.txt").read_text(encoding="utf-8")
    return ozet, aylik, sinif, esik, seg, apriori, sifirdan, kurallar_txt


def _grafik_goster(dosya_adi: str, aciklama: str) -> None:
    yol = GRAFIK_DIZINI / dosya_adi
    if yol.exists():
        st.image(str(yol), caption=aciklama, use_container_width=True)
    else:
        st.warning(f"Grafik bulunamadı: {dosya_adi}. Önce `python pipeline_calistir.py` çalıştırın.")


sinif_paket, seg_paket = modelleri_yukle()
ozet, aylik_df, sinif_df, esik_df, seg_df, apriori_df, sifirdan_ozet, kurallar_txt = tablolari_yukle()

# Sol kenar çubuğu gezintisi (sidebar navigation)
st.sidebar.markdown("## 🛒 Oturum Analitik Paneli")
st.sidebar.caption("UCI Online Shoppers Purchasing Intention · 12.330 oturum")
sayfa = st.sidebar.radio(
    "Analiz Bölümü Seçin",
    options=[
        "1. Genel Bakış & Keşif",
        "2. Canlı Oturum Tahmincisi",
        "3. Sınıflandırma & Eşik Analizi",
        "4. Segmentler & Apriori Kuralları",
    ],
    index=0,
)
st.sidebar.divider()
opt_met = ozet["siniflandirma"]["test_metrikleri_optimal"]
st.sidebar.markdown(
    f"""
    **Aktif Model:** `{ozet['siniflandirma']['en_iyi_model']}`  
    **Optimum Eşik:** `{opt_met['esik']:.2f}`  
    **Test PR-AUC:** `{opt_met['pr_auc']:.4f}`  
    **Test ROC-AUC:** `{opt_met['roc_auc']:.4f}`  
    **Test F1 (Optimal):** `{opt_met['f1']:.4f}`
    """
)
st.sidebar.caption("Referans: Caner Erden — *Python ile Veri Madenciliği*")


if sayfa == "1. Genel Bakış & Keşif":
    st.markdown('<div class="panel-baslik">E-Ticaret Ziyaretçi Satın Alma Niyeti Analizi</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-alt">Dengesiz veri sınıflandırması, gözetimsiz davranış segmentasyonu ve Apriori birliktelik kuralları ile uçtan uca veri madenciliği raporu.</div>',
        unsafe_allow_html=True,
    )

    eda = ozet["eda"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ham / Temiz Oturum", f"{eda['ham_satir']:,} / {eda['temiz_satir']:,}".replace(",", "."), f"-{eda['tekrar_satir']} tekrar")
    c2.metric("Satın Alma Oranı", f"%{eda['satin_alma_orani']*100:.2f}", f"{eda['satin_alma_sayisi']:,} oturum".replace(",", "."))
    c3.metric("En Yüksek Dönüşüm Ayı", eda["en_yuksek_donusum_ayi"], f"%{eda['en_yuksek_donusum_yuzde']:.1f}")
    c4.metric("PageValues > 0 Dönüşümü", f"%{eda['pv_pozitif_donusum_orani']*100:.1f}", f"PV=0 iken %{eda['pv_sifir_donusum_orani']*100:.1f}")

    st.divider()
    _grafik_goster("01_sinif_dengesi_ve_aylik_donusum.png", "Hedef sınıf dengesizliği (%15,6 satın alma) ve aylara göre dönüşüm oranları")
    col_a, col_b = st.columns(2)
    with col_a:
        _grafik_goster("02_davranis_dagilimlari.png", "Satın alan vs almayan oturumların temel davranış dağılımları")
    with col_b:
        _grafik_goster("04_korelasyon_haritasi.png", "Sayısal değişkenler Pearson korelasyon ısı haritası")
    _grafik_goster("03_ziyaretci_ve_haftasonu_etkisi.png", "Ziyaretçi tipi, hafta sonu ve özel gün yakınlığına göre dönüşüm oranları")

    with st.expander("Aylık Oturum ve Dönüşüm Tablosu"):
        st.dataframe(aylik_df[["ay_tr", "oturum_sayisi", "satin_alma_sayisi", "donusum_yuzde"]], use_container_width=True, hide_index=True)


elif sayfa == "2. Canlı Oturum Tahmincisi":
    st.markdown('<div class="panel-baslik">Canlı Oturum Satın Alma Tahmincisi</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-alt">Ziyaretçi oturum özelliklerini girin; optimize edilmiş sınıflandırma modeli ve K-Means segmenter anında tahmin üretsin.</div>',
        unsafe_allow_html=True,
    )

    col_g1, col_g2, col_g3 = st.columns(3)
    with col_g1:
        st.subheader("Sayfa Etkileşimi")
        product_related = st.slider("Ürün Sayfası Sayısı", 0, 120, 24)
        product_duration = st.slider("Ürün Sayfası Süresi (sn)", 0, 4000, 880, step=20)
        administrative = st.slider("Yönetimsel Sayfa Sayısı", 0, 20, 2)
        admin_duration = st.slider("Yönetimsel Süre (sn)", 0, 600, 45, step=5)
        informational = st.slider("Bilgi Sayfası Sayısı", 0, 10, 0)
        info_duration = st.slider("Bilgi Sayfası Süresi (sn)", 0, 400, 0, step=10)

    with col_g2:
        st.subheader("Huni & Değer Metrikleri")
        page_values = st.slider("Sayfa Değeri (PageValues)", 0.0, 100.0, 14.0, step=0.5)
        bounce_rates = st.slider("Hemen Çıkma Oranı (BounceRates)", 0.0, 0.20, 0.008, step=0.002, format="%.3f")
        exit_rates = st.slider("Çıkış Oranı (ExitRates)", 0.0, 0.20, 0.022, step=0.002, format="%.3f")
        special_day = st.select_slider("Özel Gün Yakınlığı", options=[0.0, 0.2, 0.4, 0.6, 0.8, 1.0], value=0.0)

    with col_g3:
        st.subheader("Bağlam Bilgileri")
        ay_secim = st.selectbox(
            "Ay",
            options=AY_SIRASI,
            index=AY_SIRASI.index("Nov"),
            format_func=lambda m: AY_TR_HARITA[m],
        )
        ziyaretci_secim = st.selectbox(
            "Ziyaretçi Tipi",
            options=["Returning_Visitor", "New_Visitor", "Other"],
            format_func=lambda z: ZIYARETCI_TR_HARITA[z],
        )
        weekend = st.checkbox("Hafta Sonu Oturumu", value=False)
        traffic_type = st.selectbox("Trafik Tipi (ID)", options=[str(i) for i in range(1, 21)], index=1)
        region = st.selectbox("Bölge (ID)", options=[str(i) for i in range(1, 10)], index=0)

    oturum_df = tekil_oturum_hazirla(
        administrative=administrative,
        administrative_duration=admin_duration,
        informational=informational,
        informational_duration=info_duration,
        product_related=product_related,
        product_related_duration=product_duration,
        bounce_rates=bounce_rates,
        exit_rates=exit_rates,
        page_values=page_values,
        special_day=special_day,
        month=ay_secim,
        operating_systems="2",
        browser="2",
        region=region,
        traffic_type=traffic_type,
        visitor_type=ziyaretci_secim,
        weekend=weekend,
    )

    model = sinif_paket["model"]
    esik = float(sinif_paket["optimal_esik"])
    olasilik = float(model.predict_proba(oturum_df)[0, 1])
    tahmin_alir = olasilik >= esik

    seg_ozellikler = seg_paket["segment_ozellikleri"]
    seg_id = int(seg_paket["pipeline"].predict(oturum_df[seg_ozellikler].to_numpy(dtype=float))[0])
    seg_adi = seg_paket["segment_isimleri"][seg_id]
    seg_tablo = seg_paket["profil_tablosu"]
    seg_donusum = float(seg_tablo.loc[seg_tablo["kume_id"] == seg_id, "donusum_orani_yuzde"].iloc[0])

    st.divider()
    r1, r2, r3 = st.columns([1.2, 1.0, 1.2])
    r1.metric("Tahmini Satın Alma Olasılığı", f"%{olasilik*100:.1f}", f"Karar Eşiği: %{esik*100:.0f}")
    r2.metric("Davranış Segmenti", seg_adi)
    r3.metric("Segment Tarihsel Dönüşümü", f"%{seg_donusum:.1f}")

    if tahmin_alir:
        st.markdown(
            f'<div class="rozet-alir">✅ Yüksek Satın Alma Niyeti — Tahmini olasılık (%{olasilik*100:.1f}), optimize eşik (%{esik*100:.0f}) üzerinde.</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="rozet-almaz">ℹ️ Düşük Satın Alma Niyeti — Tahmini olasılık (%{olasilik*100:.1f}), optimize eşik (%{esik*100:.0f}) altında.</div>',
            unsafe_allow_html=True,
        )

    st.progress(min(max(olasilik, 0.0), 1.0))


elif sayfa == "3. Sınıflandırma & Eşik Analizi":
    st.markdown('<div class="panel-baslik">Dengesiz Veri Sınıflandırma & Eşik Analizi</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-alt">7 sınıflandırıcının 5-kat tabakalı CV ve test karşılaştırması, PR-AUC değerlendirmesi, karar eşiği optimizasyonu ve sıfırdan NumPy doğrulaması.</div>',
        unsafe_allow_html=True,
    )

    st.subheader("Model Karşılaştırma Tablosu (Test PR-AUC Sıralı)")
    st.dataframe(sinif_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        _grafik_goster("05_pr_ve_roc_egrileri.png", "Precision–Recall ve ROC eğrileri")
    with c2:
        _grafik_goster("06_esik_ve_karisiklik_matrisi.png", "OOF CV karar eşiği taraması ve test karmaşıklık matrisi")

    st.divider()
    _grafik_goster("07_ozellik_onemi_ve_gini_entropi.png", "En önemli 12 öznitelik ve Gini vs Entropi derinlik analizi")

    st.divider()
    st.subheader("Sıfırdan NumPy Lojistik Regresyon Doğrulaması (Bölüm 9)")
    k1, k2, k3 = st.columns(3)
    k1.metric("NumPy ROC-AUC", f"{sifirdan_ozet['sifirdan_numpy']['roc_auc']:.4f}", f"Fark: {sifirdan_ozet['roc_auc_farki']:.5f}")
    k2.metric("Scikit-Learn ROC-AUC", f"{sifirdan_ozet['scikit_learn']['roc_auc']:.4f}")
    k3.metric("Kayıp Düşüşü (BCE)", f"{sifirdan_ozet['sifirdan_numpy']['son_kayip']:.4f}", f"Başlangıç: {sifirdan_ozet['sifirdan_numpy']['ilk_kayip']:.4f}")
    _grafik_goster("08_sifirdan_lojistik_yakinsama.png", "İkili çapraz entropi yakınsama eğrisi ve scikit-learn karşılaştırması")

    with st.expander("Karar Ağacı IF-THEN Kuralları (Derinlik = 3, Gerçek Birimler)"):
        st.code(kurallar_txt, language="text")


elif sayfa == "4. Segmentler & Apriori Kuralları":
    st.markdown('<div class="panel-baslik">Davranış Segmentasyonu & Apriori Birliktelik Kuralları</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="panel-alt">Satın alma etiketi (Revenue) kullanılmadan bulunan 4 davranış segmenti ve saf Python Apriori ile çıkarılan dönüşüm kuralları.</div>',
        unsafe_allow_html=True,
    )

    seg_oz = ozet["segmentasyon"]
    s1, s2, s3 = st.columns(3)
    s1.metric("Seçilen Küme (k)", f"{seg_oz['secilen_k']}", f"Silhouette: {seg_oz['silhouette_skoru']:.4f}")
    s2.metric("En Yüksek Dönüşüm", seg_oz["en_yuksek_donusum_segmenti"], f"%{seg_oz['en_yuksek_donusum_yuzde']:.1f}")
    s3.metric("K-Means vs Ward ARI", f"{seg_oz['ward_ari_orneklem_4000']:.4f}", f"Ayrım Farkı: {seg_oz['donusum_ayrim_farki_puan']:.1f} puan")

    st.subheader("Segment Profilleri ve Gerçek Dönüşüm Oranları")
    st.dataframe(seg_df, use_container_width=True, hide_index=True)

    _grafik_goster("10_ziyaretci_segmentleri_ve_donusum.png", "2B PCA izdüşümü, segment dönüşüm oranları ve Z-skoru ısı haritası")
    col_d1, col_d2 = st.columns(2)
    with col_d1:
        _grafik_goster("09_segmentasyon_elbow_silhouette.png", "Elbow (WCSS) ve Silhouette skoru")
    with col_d2:
        _grafik_goster("10b_hiyerarsik_dendrogram.png", "Ward bağlantılı hiyerarşik dendrogram")

    st.divider()
    st.subheader("Etkileşimli Apriori Kural Gezgini (Bölüm 12)")
    _grafik_goster("11_apriori_kurallari.png", "Support–Confidence dağılımı ve en yüksek Lift değerine sahip kurallar")

    f1, f2, f3 = st.columns(3)
    sonuc_filtresi = f1.selectbox("Hedef Sonuç", ["Tümü", "Sonuc=SatinAldi", "Sonuc=SatinAlmadi"])
    min_lift_filtre = f2.slider("Minimum Lift", 1.0, float(max(1.5, apriori_df["lift"].max())), 1.15, step=0.05)
    min_conf_filtre = f3.slider("Minimum Confidence", 0.40, 0.98, 0.50, step=0.02)

    filtreli = apriori_df[(apriori_df["lift"] >= min_lift_filtre) & (apriori_df["confidence"] >= min_conf_filtre)]
    if sonuc_filtresi != "Tümü":
        filtreli = filtreli[filtreli["sonuc"] == sonuc_filtresi]

    st.caption(f"Gösterilen kural sayısı: **{len(filtreli)}** / {len(apriori_df)}")
    st.dataframe(filtreli, use_container_width=True, hide_index=True)
