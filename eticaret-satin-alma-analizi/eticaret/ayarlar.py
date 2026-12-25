"""Proje yolları, sabitler, Türkçe etiketler ve editoryal görsel tema ayarları."""

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

KOK_DIZIN = Path(__file__).resolve().parent.parent
VERI_YOLU = KOK_DIZIN / "veri" / "online_shoppers_intention.csv"
CIKTILAR_DIZINI = KOK_DIZIN / "ciktilar"
GRAFIK_DIZINI = CIKTILAR_DIZINI / "grafikler"
TABLO_DIZINI = CIKTILAR_DIZINI / "tablolar"
MODEL_DIZINI = KOK_DIZIN / "kayitli_modeller"

RASTGELELIK_TOHUMU = 42
TEST_ORANI = 0.20
CV_KAT_SAYISI = 5
HEDEF_SUTUN = "Revenue"

# Editoryal Indigo / Amber / Emerald / Rose renk paleti
RENKLER = {
    "ana": "#312E81",       # Koyu İndigo
    "vurgu": "#6366F1",     # Parlak İndigo
    "altin": "#D97706",     # Amber
    "zumrut": "#059669",    # Zümrüt (Satın aldı)
    "mercan": "#E11D48",    # Gül/Kırmızı (Satın almadı / risk)
    "gri": "#64748B",       # Orta Gri
    "koyu": "#0F172A",      # Antrasit
    "arka": "#FAF9F7",      # Sıcak kağıt tonu
}

AY_TR_HARITA = {
    "Feb": "Şubat",
    "Mar": "Mart",
    "May": "Mayıs",
    "June": "Haziran",
    "Jul": "Temmuz",
    "Aug": "Ağustos",
    "Sep": "Eylül",
    "Oct": "Ekim",
    "Nov": "Kasım",
    "Dec": "Aralık",
}

AY_SIRASI = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
AY_SIRASI_TR = [AY_TR_HARITA[a] for a in AY_SIRASI]

ZIYARETCI_TR_HARITA = {
    "Returning_Visitor": "Geri Dönen",
    "New_Visitor": "Yeni Ziyaretçi",
    "Other": "Diğer",
}

ETIKETLER_TR = {
    "Administrative": "Yönetimsel Sayfa Sayısı",
    "Administrative_Duration": "Yönetimsel Süre (sn)",
    "Informational": "Bilgi Sayfası Sayısı",
    "Informational_Duration": "Bilgi Sayfası Süresi (sn)",
    "ProductRelated": "Ürün Sayfası Sayısı",
    "ProductRelated_Duration": "Ürün Sayfası Süresi (sn)",
    "BounceRates": "Hemen Çıkma Oranı",
    "ExitRates": "Çıkış Oranı",
    "PageValues": "Sayfa Değeri (PageValues)",
    "SpecialDay": "Özel Gün Yakınlığı",
    "Weekend": "Hafta Sonu",
    "Revenue": "Satın Alma (Revenue)",
    "toplam_sayfa": "Toplam Gezilen Sayfa",
    "toplam_sure": "Toplam Oturum Süresi (sn)",
    "sayfa_basi_sure": "Sayfa Başına Süre (sn)",
    "cikis_hemen_cikma_farki": "Çıkış − Hemen Çıkma Farkı",
    "sayfa_degeri_var": "Sayfa Değeri > 0 mı?",
    "log_page_values": "Sayfa Değeri (log1p)",
}

SAYISAL_OZELLIKLER = [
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
    "Weekend",
    "toplam_sayfa",
    "toplam_sure",
    "sayfa_basi_sure",
    "cikis_hemen_cikma_farki",
    "sayfa_degeri_var",
    "log_page_values",
]

KATEGORIK_OZELLIKLER = [
    "Month",
    "VisitorType",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
]

SEGMENTASYON_OZELLIKLERI = [
    "ProductRelated",
    "ProductRelated_Duration",
    "Informational_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
]


def dizinleri_hazirla() -> None:
    for d in (GRAFIK_DIZINI, TABLO_DIZINI, MODEL_DIZINI):
        d.mkdir(parents=True, exist_ok=True)


def tema_ayarla() -> None:
    sns.set_theme(style="ticks", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": RENKLER["arka"],
            "axes.edgecolor": "#CBD5E1",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlesize": 12.5,
            "axes.titlecolor": RENKLER["koyu"],
            "axes.labelsize": 10.5,
            "axes.grid": True,
            "grid.color": "#E2E8F0",
            "grid.linestyle": ":",
            "grid.alpha": 0.9,
            "font.family": "DejaVu Sans",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
            "savefig.dpi": 160,
            "savefig.bbox": "tight",
        }
    )


def grafik_kaydet(fig: plt.Figure, dosya_adi: str) -> Path:
    dizinleri_hazirla()
    hedef = GRAFIK_DIZINI / dosya_adi
    fig.savefig(hedef, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return hedef


def json_kaydet(veri: dict[str, Any], dosya_adi: str) -> Path:
    dizinleri_hazirla()
    hedef = TABLO_DIZINI / dosya_adi
    with hedef.open("w", encoding="utf-8") as f:
        json.dump(veri, f, ensure_ascii=False, indent=2)
    return hedef


def csv_kaydet(df: pd.DataFrame, dosya_adi: str, index: bool = False) -> Path:
    dizinleri_hazirla()
    hedef = TABLO_DIZINI / dosya_adi
    df.to_csv(hedef, index=index, encoding="utf-8")
    return hedef
