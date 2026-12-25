"""Keşifsel veri analizi (EDA): sınıf dengesizliği, mevsimsel dönüşüm ve davranış grafikleri (Bölüm 3 & 6)."""

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from eticaret.ayarlar import (
    AY_SIRASI,
    AY_TR_HARITA,
    ETIKETLER_TR,
    HEDEF_SUTUN,
    RENKLER,
    csv_kaydet,
    grafik_kaydet,
    json_kaydet,
    tema_ayarla,
)
from eticaret.veri import ham_veriyi_yukle, ozellik_turet, veri_denetimi


def _grafik_sinif_ve_aylar(df: pd.DataFrame) -> pd.DataFrame:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.1), gridspec_kw={"width_ratios": [1.0, 1.55]})

    # Sol: Sınıf dengesizliği halka grafiği
    sayilar = df[HEDEF_SUTUN].value_counts().sort_index()
    oran_poz = sayilar[1] / len(df) * 100
    etiketler = [
        f"Satın Almadı\n({sayilar[0]:,})".replace(",", "."),
        f"Satın Aldı\n({sayilar[1]:,})".replace(",", "."),
    ]
    axes[0].pie(
        sayilar.values,
        labels=etiketler,
        colors=[RENKLER["mercan"], RENKLER["zumrut"]],
        autopct="%1.1f%%",
        startangle=140,
        pctdistance=0.74,
        wedgeprops={"width": 0.46, "edgecolor": "white", "linewidth": 2.5},
        textprops={"fontsize": 10.2, "fontweight": "bold", "color": RENKLER["koyu"]},
    )
    axes[0].set_title(f"Hedef Değişken Dengesizliği\n(Satın Alma Oranı = %{oran_poz:.1f})".replace(".", ","))

    # Sağ: Aylık oturum hacmi ve dönüşüm oranı
    aylik = (
        df.groupby("Month", as_index=False)
        .agg(
            oturum_sayisi=(HEDEF_SUTUN, "count"),
            satin_alma_sayisi=(HEDEF_SUTUN, "sum"),
            donusum_orani=(HEDEF_SUTUN, "mean"),
        )
    )
    aylik["sira"] = aylik["Month"].apply(lambda m: AY_SIRASI.index(m) if m in AY_SIRASI else 99)
    aylik = aylik.sort_values("sira").drop(columns=["sira"]).reset_index(drop=True)
    aylik["ay_tr"] = aylik["Month"].map(AY_TR_HARITA)
    aylik["donusum_yuzde"] = (aylik["donusum_orani"] * 100).round(2)

    x = np.arange(len(aylik))
    ax1 = axes[1]
    ax2 = ax1.twinx()
    ax2.spines["top"].set_visible(False)

    cubuklar = ax1.bar(
        x,
        aylik["oturum_sayisi"],
        color=RENKLER["vurgu"],
        alpha=0.78,
        width=0.62,
        edgecolor="white",
        label="Oturum Sayısı",
    )
    cizgi = ax2.plot(
        x,
        aylik["donusum_yuzde"],
        color=RENKLER["altin"],
        marker="o",
        markersize=7,
        linewidth=2.4,
        label="Dönüşüm Oranı (%)",
    )
    for i, val in enumerate(aylik["donusum_yuzde"]):
        ax2.annotate(
            f"%{val:.1f}",
            (x[i], val),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.2,
            fontweight="bold",
            color="#92400E",
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels(aylik["ay_tr"], rotation=28, ha="right")
    ax1.set_ylabel("Oturum Sayısı", color=RENKLER["ana"], fontweight="bold")
    ax1.set_ylim(0, aylik["oturum_sayisi"].max() * 1.22)
    ax2.set_ylabel("Dönüşüm Oranı (%)", color="#92400E", fontweight="bold")
    ax2.set_ylim(0, max(aylik["donusum_yuzde"]) * 1.32)
    ax2.grid(False)
    ax1.set_title("Aylık Oturum Hacmi ve Satın Alma Dönüşüm Oranı")

    kollar = [cubuklar] + cizgi
    leg_etiketler = [k.get_label() for k in kollar]
    ax1.legend(kollar, leg_etiketler, loc="upper left", ncol=2, fontsize=8.8)

    fig.tight_layout(w_pad=2.5)
    grafik_kaydet(fig, "01_sinif_dengesi_ve_aylik_donusum.png")
    return aylik


def _grafik_davranis_dagilimlari(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8))
    gecici = df.copy()
    gecici["Durum"] = gecici[HEDEF_SUTUN].map({0: "Satın Almadı", 1: "Satın Aldı"})
    palet = {"Satın Almadı": RENKLER["mercan"], "Satın Aldı": RENKLER["zumrut"]}

    degiskenler = [
        ("log_page_values", "Sayfa Değeri — log1p(PageValues)"),
        ("BounceRates", "Hemen Çıkma Oranı (BounceRates)"),
        ("ExitRates", "Çıkış Oranı (ExitRates)"),
        ("ProductRelated_Duration", "Ürün Sayfası Süresi (sn, P99 kırpılmış)"),
    ]

    for ax, (sutun, baslik) in zip(axes.ravel(), degiskenler):
        plot_df = gecici[[sutun, "Durum"]].copy()
        if sutun == "ProductRelated_Duration":
            ust_sinir = float(plot_df[sutun].quantile(0.99))
            plot_df[sutun] = plot_df[sutun].clip(upper=ust_sinir)

        sns.boxplot(
            data=plot_df,
            x="Durum",
            y=sutun,
            hue="Durum",
            order=["Satın Almadı", "Satın Aldı"],
            palette=palet,
            width=0.52,
            fliersize=2,
            legend=False,
            ax=ax,
        )
        medyan_0 = plot_df.loc[plot_df["Durum"] == "Satın Almadı", sutun].median()
        medyan_1 = plot_df.loc[plot_df["Durum"] == "Satın Aldı", sutun].median()
        ax.set_title(baslik)
        ax.set_xlabel(f"Medyan → Almadı: {medyan_0:.3f} | Aldı: {medyan_1:.3f}")
        ax.set_ylabel(ETIKETLER_TR.get(sutun, sutun))

    fig.suptitle("Satın Alma Durumuna Göre Temel Oturum Davranışı Dağılımları", fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    grafik_kaydet(fig, "02_davranis_dagilimlari.png")


def _grafik_ziyaretci_ve_haftasonu(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.9))

    # 1. Ziyaretçi tipi
    zt = (
        df.groupby("ziyaretci_tr", as_index=False)
        .agg(oran=(HEDEF_SUTUN, "mean"), sayi=(HEDEF_SUTUN, "count"))
        .sort_values("oran", ascending=False)
    )
    zt["yuzde"] = zt["oran"] * 100
    bar1 = axes[0].bar(
        zt["ziyaretci_tr"],
        zt["yuzde"],
        color=[RENKLER["ana"], RENKLER["vurgu"], RENKLER["gri"]][: len(zt)],
        width=0.58,
    )
    for rect, (_, row) in zip(bar1, zt.iterrows()):
        axes[0].text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height() + 0.6,
            f"%{row['yuzde']:.1f}\n(n={int(row['sayi'])})",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
        )
    axes[0].set_ylim(0, max(zt["yuzde"]) * 1.30)
    axes[0].set_title("Ziyaretçi Tipine Göre Dönüşüm")
    axes[0].set_ylabel("Satın Alma Oranı (%)")
    axes[0].set_xlabel("")

    # 2. Hafta içi vs hafta sonu
    hs = df.groupby("Weekend", as_index=False).agg(oran=(HEDEF_SUTUN, "mean"), sayi=(HEDEF_SUTUN, "count"))
    hs["etiket"] = hs["Weekend"].map({0: "Hafta İçi", 1: "Hafta Sonu"})
    hs["yuzde"] = hs["oran"] * 100
    bar2 = axes[1].bar(
        hs["etiket"],
        hs["yuzde"],
        color=[RENKLER["vurgu"], RENKLER["zumrut"]],
        width=0.52,
    )
    for rect, (_, row) in zip(bar2, hs.iterrows()):
        axes[1].text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height() + 0.45,
            f"%{row['yuzde']:.1f}\n(n={int(row['sayi'])})",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    axes[1].set_ylim(0, max(hs["yuzde"]) * 1.32)
    axes[1].set_title("Hafta İçi / Hafta Sonu Etkisi")
    axes[1].set_ylabel("Satın Alma Oranı (%)")
    axes[1].set_xlabel("")

    # 3. Özel gün yakınlığı
    og_df = df.copy()
    og_df["ozel_gun_grup"] = np.where(og_df["SpecialDay"] > 0, "Özel Gün Yakını\n(SpecialDay > 0)", "Normal Gün\n(SpecialDay = 0)")
    og = og_df.groupby("ozel_gun_grup", as_index=False).agg(oran=(HEDEF_SUTUN, "mean"), sayi=(HEDEF_SUTUN, "count"))
    og["yuzde"] = og["oran"] * 100
    bar3 = axes[2].bar(
        og["ozel_gun_grup"],
        og["yuzde"],
        color=[RENKLER["ana"], RENKLER["altin"]],
        width=0.52,
    )
    for rect, (_, row) in zip(bar3, og.iterrows()):
        axes[2].text(
            rect.get_x() + rect.get_width() / 2,
            rect.get_height() + 0.45,
            f"%{row['yuzde']:.1f}\n(n={int(row['sayi'])})",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    axes[2].set_ylim(0, max(og["yuzde"]) * 1.32)
    axes[2].set_title("Özel Gün Yakınlığına Göre Dönüşüm")
    axes[2].set_ylabel("Satın Alma Oranı (%)")
    axes[2].set_xlabel("")

    fig.tight_layout(w_pad=2.2)
    grafik_kaydet(fig, "03_ziyaretci_ve_haftasonu_etkisi.png")


def _grafik_korelasyon(df: pd.DataFrame) -> None:
    sutunlar = [
        "Administrative",
        "Informational",
        "ProductRelated",
        "ProductRelated_Duration",
        "BounceRates",
        "ExitRates",
        "PageValues",
        "log_page_values",
        "SpecialDay",
        "Weekend",
        "toplam_sayfa",
        "sayfa_basi_sure",
        HEDEF_SUTUN,
    ]
    kisa_etiket = {
        "Administrative": "Yönetimsel Sayfa",
        "Informational": "Bilgi Sayfası",
        "ProductRelated": "Ürün Sayfası",
        "ProductRelated_Duration": "Ürün Süresi",
        "BounceRates": "Hemen Çıkma",
        "ExitRates": "Çıkış Oranı",
        "PageValues": "PageValues",
        "log_page_values": "log(PageValues)",
        "SpecialDay": "Özel Gün",
        "Weekend": "Hafta Sonu",
        "toplam_sayfa": "Toplam Sayfa",
        "sayfa_basi_sure": "Sayfa Başı Süre",
        "Revenue": "Satın Alma (Hedef)",
    }
    kor = df[sutunlar].corr()
    kor.index = [kisa_etiket[c] for c in kor.index]
    kor.columns = [kisa_etiket[c] for c in kor.columns]

    maske = np.triu(np.ones_like(kor, dtype=bool))
    fig, ax = plt.subplots(figsize=(11.2, 8.8))
    sns.heatmap(
        kor,
        mask=maske,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1,
        vmax=1,
        center=0,
        linewidths=0.6,
        linecolor="white",
        annot_kws={"size": 8.4},
        cbar_kws={"shrink": 0.82, "label": "Pearson Korelasyonu (r)"},
        ax=ax,
    )
    ax.grid(False)
    ax.set_title("Sayısal Davranış Değişkenleri Korelasyon Haritası\n(Hemen Çıkma–Çıkış Oranı Çoklu Bağlantısı ve PageValues–Hedef İlişkisi)", pad=12)
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    grafik_kaydet(fig, "04_korelasyon_haritasi.png")


def eda_calistir() -> dict[str, Any]:
    """Tam keşifsel veri analizi sürecini çalıştırır, tabloları ve 4 grafiği kaydeder."""
    tema_ayarla()
    ham_df = ham_veriyi_yukle()
    denetim = veri_denetimi(ham_df)
    df = ozellik_turet(ham_df, tekrarlari_sil=True)

    aylik_df = _grafik_sinif_ve_aylar(df)
    _grafik_davranis_dagilimlari(df)
    _grafik_ziyaretci_ve_haftasonu(df)
    _grafik_korelasyon(df)

    # Betimsel istatistikler
    sayisal_ozet = df[
        [
            "Administrative",
            "Administrative_Duration",
            "Informational",
            "Informational_Duration",
            "ProductRelated",
            "ProductRelated_Duration",
            "BounceRates",
            "ExitRates",
            "PageValues",
            "SpecialDay",
            "toplam_sayfa",
            "toplam_sure",
            "sayfa_basi_sure",
            HEDEF_SUTUN,
        ]
    ].describe().T
    sayisal_ozet = sayisal_ozet.round(4)
    sayisal_ozet.index.name = "degisken"
    csv_kaydet(sayisal_ozet, "betimsel_istatistikler.csv", index=True)
    csv_kaydet(aylik_df, "aylik_donusum.csv", index=False)

    ziyaretci_donusum = (
        df.groupby("ziyaretci_tr")[HEDEF_SUTUN].mean().mul(100).round(2).to_dict()
    )
    en_yuksek_ay = aylik_df.sort_values("donusum_yuzde", ascending=False).iloc[0]

    ozet = {
        **denetim,
        "en_yuksek_donusum_ayi": str(en_yuksek_ay["ay_tr"]),
        "en_yuksek_donusum_yuzde": float(en_yuksek_ay["donusum_yuzde"]),
        "ziyaretci_donusum_yuzde": ziyaretci_donusum,
        "hafta_ici_donusum_yuzde": round(float(df.loc[df["Weekend"] == 0, HEDEF_SUTUN].mean() * 100), 2),
        "hafta_sonu_donusum_yuzde": round(float(df.loc[df["Weekend"] == 1, HEDEF_SUTUN].mean() * 100), 2),
    }
    json_kaydet(ozet, "eda_ozeti.json")
    return ozet


if __name__ == "__main__":
    print(eda_calistir())
