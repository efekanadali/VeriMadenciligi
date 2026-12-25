"""E-Ticaret Ziyaretçi Satın Alma Niyeti Analizi — Uçtan Uca Pipeline Çalıştırıcısı."""

import time

from eticaret.analiz import eda_calistir
from eticaret.ayarlar import TABLO_DIZINI, json_kaydet
from eticaret.birliktelik import birliktelik_calistir
from eticaret.segmentasyon import segmentasyon_calistir
from eticaret.siniflandirma import siniflandirma_calistir


def main() -> None:
    baslangic = time.perf_counter()
    print("=" * 72)
    print("E-TİCARET SATIN ALMA NİYETİ TAHMİNİ — UÇTAN UCA PİPELINE")
    print("=" * 72)

    print("\n[1/4] Keşifsel Veri Analizi (EDA) ve Veri Denetimi çalıştırılıyor...")
    eda_ozet = eda_calistir()
    print(
        f"  ✓ Ham: {eda_ozet['ham_satir']} | Tekrar silindi: {eda_ozet['tekrar_satir']} | "
        f"Temiz: {eda_ozet['temiz_satir']} | Satın alma: %{eda_ozet['satin_alma_orani']*100:.2f}"
    )

    print("\n[2/4] Dengesiz Veri Sınıflandırma + Eşik Optimizasyonu + Sıfırdan LR...")
    sinif_ozet = siniflandirma_calistir()
    opt = sinif_ozet["test_metrikleri_optimal"]
    print(
        f"  ✓ En iyi model: {sinif_ozet['en_iyi_model']} | PR-AUC = {opt['pr_auc']:.4f} | "
        f"ROC-AUC = {opt['roc_auc']:.4f} | F1 (Eşik={opt['esik']:.2f}) = {opt['f1']:.4f}"
    )
    print(
        f"  ✓ Sıfırdan NumPy LR ROC-AUC farkı = {sinif_ozet['sifirdan_karsilastirma']['roc_auc_farki']:.5f}"
    )

    print("\n[3/4] Ziyaretçi Davranış Segmentasyonu (K-Means + Ward Hiyerarşik)...")
    seg_ozet = segmentasyon_calistir(secilen_k=4)
    print(
        f"  ✓ k = {seg_ozet['secilen_k']} | Silhouette = {seg_ozet['silhouette_skoru']:.4f} | "
        f"En yüksek dönüşüm: {seg_ozet['en_yuksek_donusum_segmenti']} (%{seg_ozet['en_yuksek_donusum_yuzde']:.1f}) | "
        f"En düşük: {seg_ozet['en_dusuk_donusum_segmenti']} (%{seg_ozet['en_dusuk_donusum_yuzde']:.1f})"
    )

    print("\n[4/4] Apriori Birliktelik Kuralları Analizi...")
    birl_ozet = birliktelik_calistir()
    print(
        f"  ✓ Toplam kural: {birl_ozet['toplam_kural']} "
        f"({birl_ozet['satin_aldi_kural_sayisi']} satın aldı, {birl_ozet['satin_almadi_kural_sayisi']} satın almadı) | "
        f"Maks Lift = {birl_ozet['en_yuksek_lift']:.2f}"
    )

    sure = round(time.perf_counter() - baslangic, 2)
    proje_ozeti = {
        "calisma_suresi_sn": sure,
        "eda": eda_ozet,
        "siniflandirma": sinif_ozet,
        "segmentasyon": seg_ozet,
        "birliktelik": birl_ozet,
    }
    json_kaydet(proje_ozeti, "proje_ozeti.json")

    print("\n" + "=" * 72)
    print(f"TÜM ADIMLAR TAMAMLANDI ({sure:.1f} sn) → {TABLO_DIZINI / 'proje_ozeti.json'}")
    print("=" * 72)


if __name__ == "__main__":
    main()
