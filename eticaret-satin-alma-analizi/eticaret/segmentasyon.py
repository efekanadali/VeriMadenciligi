"""Gözetimsiz ziyaretçi davranış segmentasyonu (K-Means + Ward Hiyerarşik Kümeleme, Bölüm 11)."""

from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from eticaret.ayarlar import (
    HEDEF_SUTUN,
    MODEL_DIZINI,
    RASTGELELIK_TOHUMU,
    RENKLER,
    SEGMENTASYON_OZELLIKLERI,
    csv_kaydet,
    grafik_kaydet,
    json_kaydet,
    tema_ayarla,
)
from eticaret.veri import ham_veriyi_yukle, ozellik_turet


def _log_donustur(X: np.ndarray) -> np.ndarray:
    """Çarpık sayfa sayısı, süre ve sayfa değeri sütunlarını log1p ile yumuşatır (joblib uyumlu üst düzey fonksiyon)."""
    arr = np.asarray(X, dtype=np.float64).copy()
    arr = np.clip(arr, 0.0, None)
    # SEGMENTASYON_OZELLIKLERI: ProductRelated(0), ProductRelated_Duration(1), Informational_Duration(2),
    # BounceRates(3), ExitRates(4), PageValues(5)
    for idx in (0, 1, 2, 5):
        arr[:, idx] = np.log1p(arr[:, idx])
    return arr


def _segment_adi_ata(profil_df: pd.DataFrame) -> dict[int, str]:
    """Küme merkezlerinin gerçek istatistiklerine göre dinamik Türkçe segment adı atar."""
    isimler: dict[int, str] = {}
    kalan = set(profil_df["kume_id"].astype(int).tolist())

    # 1. En yüksek BounceRates -> Hemen Çıkan Ziyaretçiler
    bounce_id = int(
        profil_df.loc[profil_df["kume_id"].isin(kalan)]
        .sort_values("BounceRates", ascending=False)
        .iloc[0]["kume_id"]
    )
    isimler[bounce_id] = "Hemen Çıkan Ziyaretçiler"
    kalan.remove(bounce_id)

    # 2. En yüksek PageValues -> Yüksek Değerli Alıcı Adayları
    pv_id = int(
        profil_df.loc[profil_df["kume_id"].isin(kalan)]
        .sort_values("PageValues", ascending=False)
        .iloc[0]["kume_id"]
    )
    isimler[pv_id] = "Yüksek Değerli Alıcı Adayları"
    kalan.remove(pv_id)

    # 3. Kalanlardan en yüksek ProductRelated -> Derin Ürün Araştırmacıları
    if kalan:
        urun_id = int(
            profil_df.loc[profil_df["kume_id"].isin(kalan)]
            .sort_values("ProductRelated", ascending=False)
            .iloc[0]["kume_id"]
        )
        isimler[urun_id] = "Derin Ürün Araştırmacıları"
        kalan.remove(urun_id)

    # 4. Kalan -> Standart Gezinenler
    for kid in sorted(kalan):
        isimler[kid] = "Standart Gezinenler"

    return isimler


def _grafik_elbow_silhouette(k_df: pd.DataFrame, secilen_k: int) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))

    axes[0].plot(k_df["k"], k_df["wcss"], color=RENKLER["ana"], marker="o", linewidth=2.4, markersize=7)
    secilen_satir = k_df.loc[k_df["k"] == secilen_k].iloc[0]
    axes[0].axvline(secilen_k, color=RENKLER["mercan"], linestyle="--", linewidth=1.6, label=f"Seçilen k = {secilen_k}")
    axes[0].scatter([secilen_k], [secilen_satir["wcss"]], color=RENKLER["mercan"], s=80, zorder=5)
    axes[0].set_title("Dirsek Yöntemi (Elbow / WCSS)")
    axes[0].set_xlabel("Küme Sayısı (k)")
    axes[0].set_ylabel("Küme İçi Kareler Toplamı (Inertia)")
    axes[0].set_xticks(k_df["k"].tolist())
    axes[0].legend(loc="upper right", fontsize=9)

    axes[1].plot(k_df["k"], k_df["silhouette"], color=RENKLER["zumrut"], marker="s", linewidth=2.4, markersize=7)
    axes[1].axvline(secilen_k, color=RENKLER["mercan"], linestyle="--", linewidth=1.6, label=f"Seçilen k = {secilen_k} ({secilen_satir['silhouette']:.3f})")
    axes[1].scatter([secilen_k], [secilen_satir["silhouette"]], color=RENKLER["mercan"], s=80, zorder=5)
    axes[1].set_title("Silhouette Skoru (Örneklem n=4.000)")
    axes[1].set_xlabel("Küme Sayısı (k)")
    axes[1].set_ylabel("Ortalama Silhouette Skoru")
    axes[1].set_xticks(k_df["k"].tolist())
    axes[1].legend(loc="upper right", fontsize=9)

    fig.tight_layout(w_pad=2.4)
    grafik_kaydet(fig, "09_segmentasyon_elbow_silhouette.png")


def _grafik_segmentler_ve_donusum(
    X_olcekli: np.ndarray,
    etiketler: np.ndarray,
    profil_df: pd.DataFrame,
    isimler: dict[int, str],
) -> None:
    pca = PCA(n_components=2, random_state=RASTGELELIK_TOHUMU)
    bilesenler = pca.fit_transform(X_olcekli)
    varyans = pca.explained_variance_ratio_ * 100

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.3), gridspec_kw={"width_ratios": [1.25, 1.0, 1.15]})
    kume_renkler = [RENKLER["ana"], RENKLER["zumrut"], RENKLER["altin"], RENKLER["mercan"]]

    # 1. PCA saçılım (okunabilirlik için en fazla 3.500 nokta örneklenir)
    rng = np.random.default_rng(RASTGELELIK_TOHUMU)
    ornek_idx = rng.choice(len(bilesenler), size=min(3500, len(bilesenler)), replace=False)
    for sira, row in profil_df.iterrows():
        kid = int(row["kume_id"])
        maske = etiketler[ornek_idx] == kid
        axes[0].scatter(
            bilesenler[ornek_idx[maske], 0],
            bilesenler[ornek_idx[maske], 1],
            s=14,
            alpha=0.52,
            color=kume_renkler[sira % len(kume_renkler)],
            label=isimler[kid],
            edgecolors="none",
        )
    axes[0].set_title("2B PCA Ziyaretçi Segment İzdüşümü")
    axes[0].set_xlabel(f"1. Temel Bileşen (%{varyans[0]:.1f})")
    axes[0].set_ylabel(f"2. Temel Bileşen (%{varyans[1]:.1f})")
    axes[0].legend(loc="best", fontsize=7.6, markerscale=1.7)

    # 2. Segmentlere göre gerçek satın alma dönüşüm oranı (hedef etiketi kümelemeye hiç girmedi!)
    sirali = profil_df.sort_values("donusum_orani_yuzde", ascending=True)
    bar_renk = [kume_renkler[int(profil_df.index[profil_df["kume_id"] == kid][0]) % len(kume_renkler)] for kid in sirali["kume_id"]]
    barlar = axes[1].barh(sirali["segment_adi"], sirali["donusum_orani_yuzde"], color=bar_renk, edgecolor="white")
    for rect, val in zip(barlar, sirali["donusum_orani_yuzde"]):
        axes[1].text(
            rect.get_width() + 0.8,
            rect.get_y() + rect.get_height() / 2,
            f"%{val:.1f}",
            va="center",
            fontsize=9,
            fontweight="bold",
        )
    axes[1].set_xlim(0, max(sirali["donusum_orani_yuzde"]) * 1.24)
    axes[1].set_title("Segmentlere Göre Gerçek Dönüşüm\n(Etiket Kümelemeye Girmedi)")
    axes[1].set_xlabel("Satın Alma Oranı (%)")

    # 3. Standartlaştırılmış Z-skoru ısı haritası
    kisa_adlar = {
        "ProductRelated": "Ürün\nSayfası",
        "ProductRelated_Duration": "Ürün\nSüresi",
        "Informational_Duration": "Bilgi\nSüresi",
        "BounceRates": "Hemen\nÇıkma",
        "ExitRates": "Çıkış\nOranı",
        "PageValues": "Page\nValues",
    }
    z_df = pd.DataFrame(X_olcekli, columns=SEGMENTASYON_OZELLIKLERI)
    z_df["segment_adi"] = [isimler[int(k)] for k in etiketler]
    z_merkez = z_df.groupby("segment_adi")[SEGMENTASYON_OZELLIKLERI].mean()
    z_merkez = z_merkez.reindex(sirali["segment_adi"].tolist()[::-1])
    z_merkez.columns = [kisa_adlar[c] for c in z_merkez.columns]

    sns.heatmap(
        z_merkez,
        annot=True,
        fmt=".2f",
        cmap="PuOr_r",
        center=0,
        linewidths=0.8,
        linecolor="white",
        annot_kws={"size": 8.4},
        cbar_kws={"shrink": 0.8, "label": "Z-Skoru"},
        ax=axes[2],
    )
    axes[2].grid(False)
    axes[2].set_title("Segment Özellik Profili (Z-Skoru)")
    axes[2].set_ylabel("")
    axes[2].tick_params(axis="x", labelsize=8.4)
    axes[2].tick_params(axis="y", labelsize=8.2)

    fig.tight_layout(w_pad=2.2)
    grafik_kaydet(fig, "10_ziyaretci_segmentleri_ve_donusum.png")


def _grafik_dendrogram(X_olcekli: np.ndarray) -> None:
    rng = np.random.default_rng(RASTGELELIK_TOHUMU)
    idx = rng.choice(len(X_olcekli), size=min(120, len(X_olcekli)), replace=False)
    Z = linkage(X_olcekli[idx], method="ward")

    fig, ax = plt.subplots(figsize=(12.2, 4.9))
    dendrogram(
        Z,
        truncate_mode="lastp",
        p=24,
        leaf_rotation=45.0,
        leaf_font_size=8.5,
        color_threshold=11.0,
        above_threshold_color=RENKLER["gri"],
        ax=ax,
    )
    ax.set_title("Ward Bağlantılı Hiyerarşik Kümeleme Dendrogramı (Örneklem n=120, Son 24 Birleşme)")
    ax.set_xlabel("Küme / Örnek Sayısı")
    ax.set_ylabel("Ward Uzaklığı")
    grafik_kaydet(fig, "10b_hiyerarsik_dendrogram.png")


def segmentasyon_calistir(secilen_k: int = 4) -> dict[str, Any]:
    """K-Means ve Ward Hiyerarşik kümelemeyi Revenue etiketi olmadan çalıştırır ve profil çıkarır."""
    tema_ayarla()
    df = ozellik_turet(ham_veriyi_yukle(), tekrarlari_sil=True)
    X_ham = df[SEGMENTASYON_OZELLIKLERI].to_numpy(dtype=np.float64)

    on_donusum = Pipeline(
        [
            ("log", FunctionTransformer(_log_donustur, validate=False)),
            ("olcek", StandardScaler()),
        ]
    )
    X_olcekli = on_donusum.fit_transform(X_ham)

    # Elbow (WCSS) ve Silhouette analizi (k=2..9)
    k_satirlari: list[dict[str, float]] = []
    for k in range(2, 10):
        km = KMeans(n_clusters=k, init="k-means++", n_init=15, random_state=RASTGELELIK_TOHUMU)
        etiket = km.fit_predict(X_olcekli)
        sil = float(silhouette_score(X_olcekli, etiket, sample_size=4000, random_state=RASTGELELIK_TOHUMU))
        k_satirlari.append(
            {
                "k": int(k),
                "wcss": round(float(km.inertia_), 2),
                "silhouette": round(sil, 4),
            }
        )
    k_df = pd.DataFrame(k_satirlari)
    csv_kaydet(k_df, "kumeleme_k_degerlendirme.csv", index=False)

    # Nihai K-Means pipeline (panel.py ve testlerde doğrudan joblib.load ile kullanılır)
    seg_pipeline = Pipeline(
        [
            ("log", FunctionTransformer(_log_donustur, validate=False)),
            ("olcek", StandardScaler()),
            ("kmeans", KMeans(n_clusters=secilen_k, init="k-means++", n_init=20, random_state=RASTGELELIK_TOHUMU)),
        ]
    )
    kume_etiketleri = seg_pipeline.fit_predict(X_ham)
    secilen_sil = float(
        silhouette_score(X_olcekli, kume_etiketleri, sample_size=4000, random_state=RASTGELELIK_TOHUMU)
    )

    # Ward Hiyerarşik Kümeleme karşılaştırması (deterministik n=4000 alt örneklem)
    rng = np.random.default_rng(RASTGELELIK_TOHUMU)
    ward_idx = rng.choice(len(X_olcekli), size=min(4000, len(X_olcekli)), replace=False)
    ward = AgglomerativeClustering(n_clusters=secilen_k, linkage="ward")
    ward_etiketleri = ward.fit_predict(X_olcekli[ward_idx])
    ward_ari = float(adjusted_rand_score(kume_etiketleri[ward_idx], ward_etiketleri))

    # Küme profilleri + sonradan eklenen gerçek dönüşüm oranı
    analiz_df = df[SEGMENTASYON_OZELLIKLERI + [HEDEF_SUTUN]].copy()
    analiz_df["kume_id"] = kume_etiketleri

    profil_df = (
        analiz_df.groupby("kume_id", as_index=False)
        .agg(
            oturum_sayisi=("kume_id", "count"),
            donusum_orani=(HEDEF_SUTUN, "mean"),
            ProductRelated=("ProductRelated", "mean"),
            ProductRelated_Duration=("ProductRelated_Duration", "mean"),
            Informational_Duration=("Informational_Duration", "mean"),
            BounceRates=("BounceRates", "mean"),
            ExitRates=("ExitRates", "mean"),
            PageValues=("PageValues", "mean"),
        )
    )
    profil_df["pay_yuzde"] = (profil_df["oturum_sayisi"] / len(analiz_df) * 100).round(2)
    profil_df["donusum_orani_yuzde"] = (profil_df["donusum_orani"] * 100).round(2)
    profil_df = profil_df.drop(columns=["donusum_orani"])

    isimler = _segment_adi_ata(profil_df)
    profil_df["segment_adi"] = profil_df["kume_id"].map(isimler)

    sutun_sirasi = [
        "kume_id",
        "segment_adi",
        "oturum_sayisi",
        "pay_yuzde",
        "donusum_orani_yuzde",
        "ProductRelated",
        "ProductRelated_Duration",
        "Informational_Duration",
        "BounceRates",
        "ExitRates",
        "PageValues",
    ]
    profil_df = profil_df[sutun_sirasi].round(4).sort_values("donusum_orani_yuzde", ascending=False).reset_index(drop=True)
    csv_kaydet(profil_df, "segment_profilleri.csv", index=False)

    # Grafikler
    _grafik_elbow_silhouette(k_df, secilen_k)
    _grafik_segmentler_ve_donusum(X_olcekli, kume_etiketleri, profil_df, isimler)
    _grafik_dendrogram(X_olcekli)

    # Kaydet
    MODEL_DIZINI.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": seg_pipeline,
            "segment_isimleri": isimler,
            "segment_ozellikleri": list(SEGMENTASYON_OZELLIKLERI),
            "profil_tablosu": profil_df,
        },
        MODEL_DIZINI / "segmentasyon_modeli.joblib",
    )

    ozet = {
        "secilen_k": int(secilen_k),
        "silhouette_skoru": round(secilen_sil, 4),
        "ward_ari_orneklem_4000": round(ward_ari, 4),
        "en_yuksek_donusum_segmenti": str(profil_df.iloc[0]["segment_adi"]),
        "en_yuksek_donusum_yuzde": float(profil_df.iloc[0]["donusum_orani_yuzde"]),
        "en_dusuk_donusum_segmenti": str(profil_df.iloc[-1]["segment_adi"]),
        "en_dusuk_donusum_yuzde": float(profil_df.iloc[-1]["donusum_orani_yuzde"]),
        "donusum_ayrim_farki_puan": round(
            float(profil_df.iloc[0]["donusum_orani_yuzde"] - profil_df.iloc[-1]["donusum_orani_yuzde"]), 2
        ),
    }
    json_kaydet(ozet, "kumeleme_ozeti.json")
    return ozet


if __name__ == "__main__":
    print(segmentasyon_calistir())
