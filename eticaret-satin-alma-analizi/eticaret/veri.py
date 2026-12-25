"""Veri yükleme, kalite denetimi, tekrar temizliği ve davranışsal öznitelik mühendisliği (Bölüm 3–5 & 7)."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from eticaret.ayarlar import (
    AY_TR_HARITA,
    HEDEF_SUTUN,
    KATEGORIK_OZELLIKLER,
    RASTGELELIK_TOHUMU,
    SAYISAL_OZELLIKLER,
    TEST_ORANI,
    VERI_YOLU,
    ZIYARETCI_TR_HARITA,
)

ID_KATEGORIK_SUTUNLAR = ("OperatingSystems", "Browser", "Region", "TrafficType")


def ham_veriyi_yukle(yol: Path = VERI_YOLU) -> pd.DataFrame:
    """UCI Online Shoppers CSV dosyasını yükler, mantıksal sütunları 0/1 yapar ve ID'leri kategorikleştirir."""
    df = pd.read_csv(yol)
    for col in ("Weekend", HEDEF_SUTUN):
        if df[col].dtype == bool:
            df[col] = df[col].astype(int)
        else:
            donusum = df[col].astype(str).str.strip().str.upper().map({"TRUE": 1, "FALSE": 0})
            if donusum.isna().any():
                raise ValueError(f"Beklenmeyen mantıksal değer bulundu: {col}")
            df[col] = donusum.astype(int)

    for col in ID_KATEGORIK_SUTUNLAR:
        df[col] = df[col].astype(str)

    return df


def veri_denetimi(df: pd.DataFrame) -> dict[str, Any]:
    """Eksik değer, birebir tekrar, sınıf dengesizliği ve PageValues davranış özeti üretir."""
    tekrar_sayisi = int(df.duplicated().sum())
    temiz_df = df.drop_duplicates()

    pv_sifir = temiz_df[temiz_df["PageValues"] == 0]
    pv_pozitif = temiz_df[temiz_df["PageValues"] > 0]
    bounce_exit_kor = float(temiz_df["BounceRates"].corr(temiz_df["ExitRates"]))

    return {
        "ham_satir": int(len(df)),
        "sutun_sayisi": int(df.shape[1]),
        "eksik_deger": int(df.isna().sum().sum()),
        "tekrar_satir": tekrar_sayisi,
        "temiz_satir": int(len(temiz_df)),
        "satin_alma_sayisi": int(temiz_df[HEDEF_SUTUN].sum()),
        "satin_almama_sayisi": int((temiz_df[HEDEF_SUTUN] == 0).sum()),
        "satin_alma_orani": round(float(temiz_df[HEDEF_SUTUN].mean()), 4),
        "satin_almama_orani": round(float(1.0 - temiz_df[HEDEF_SUTUN].mean()), 4),
        "page_values_medyan": round(float(temiz_df["PageValues"].median()), 4),
        "page_values_p95": round(float(temiz_df["PageValues"].quantile(0.95)), 4),
        "product_duration_medyan": round(float(temiz_df["ProductRelated_Duration"].median()), 2),
        "product_duration_p95": round(float(temiz_df["ProductRelated_Duration"].quantile(0.95)), 2),
        "pv_sifir_sayisi": int(len(pv_sifir)),
        "pv_sifir_donusum_orani": round(float(pv_sifir[HEDEF_SUTUN].mean()), 4) if len(pv_sifir) else 0.0,
        "pv_pozitif_sayisi": int(len(pv_pozitif)),
        "pv_pozitif_donusum_orani": round(float(pv_pozitif[HEDEF_SUTUN].mean()), 4) if len(pv_pozitif) else 0.0,
        "bounce_exit_korelasyonu": round(bounce_exit_kor, 4),
    }


def ozellik_turet(df: pd.DataFrame, tekrarlari_sil: bool = True) -> pd.DataFrame:
    """Hedef sızıntısı olmadan tekrarları temizler ve davranışsal öznitelikler türetir."""
    sonuc = df.copy()
    if tekrarlari_sil:
        sonuc = sonuc.drop_duplicates().reset_index(drop=True)

    for col in ID_KATEGORIK_SUTUNLAR:
        sonuc[col] = sonuc[col].astype(str)

    if sonuc["Weekend"].dtype == bool:
        sonuc["Weekend"] = sonuc["Weekend"].astype(int)
    else:
        sonuc["Weekend"] = sonuc["Weekend"].astype(int)

    sonuc["toplam_sayfa"] = (
        sonuc["Administrative"] + sonuc["Informational"] + sonuc["ProductRelated"]
    ).astype(float)
    sonuc["toplam_sure"] = (
        sonuc["Administrative_Duration"]
        + sonuc["Informational_Duration"]
        + sonuc["ProductRelated_Duration"]
    ).astype(float)
    sonuc["sayfa_basi_sure"] = sonuc["toplam_sure"] / (sonuc["toplam_sayfa"] + 1.0)
    sonuc["cikis_hemen_cikma_farki"] = sonuc["ExitRates"] - sonuc["BounceRates"]
    sonuc["sayfa_degeri_var"] = (sonuc["PageValues"] > 0).astype(int)
    sonuc["log_page_values"] = np.log1p(np.clip(sonuc["PageValues"].astype(float), 0.0, None))
    sonuc["ay_tr"] = sonuc["Month"].map(AY_TR_HARITA).fillna(sonuc["Month"])
    sonuc["ziyaretci_tr"] = sonuc["VisitorType"].map(ZIYARETCI_TR_HARITA).fillna(sonuc["VisitorType"])

    return sonuc


def ozellik_listeleri() -> tuple[list[str], list[str]]:
    """Modellemede kullanılacak sayısal ve kategorik öznitelik listelerini döndürür (Revenue hariç)."""
    return list(SAYISAL_OZELLIKLER), list(KATEGORIK_OZELLIKLER)


def on_isleyici_olustur() -> ColumnTransformer:
    """Eğitim verisine fit edilmek üzere veri sızıntısız ön işleme hattı oluşturur."""
    sayisal, kategorik = ozellik_listeleri()
    return ColumnTransformer(
        transformers=[
            ("sayisal", StandardScaler(), sayisal),
            (
                "kategorik",
                OneHotEncoder(handle_unknown="ignore", min_frequency=0.01, sparse_output=False),
                kategorik,
            ),
        ],
        remainder="drop",
    )


def donusturulmus_sutun_adlari(on_isleyici: ColumnTransformer) -> list[str]:
    """Fit edilmiş ColumnTransformer çıktısındaki sütun adlarını temizleyerek döndürür."""
    ham_adlar = on_isleyici.get_feature_names_out()
    return [ad.replace("sayisal__", "").replace("kategorik__", "") for ad in ham_adlar]


def egitim_test_bol(
    df: pd.DataFrame,
    test_orani: float = TEST_ORANI,
    tohum: int = RASTGELELIK_TOHUMU,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Tabakalı (stratified) eğitim/test ayrımı yapar."""
    sayisal, kategorik = ozellik_listeleri()
    ozellikler = sayisal + kategorik
    X = df[ozellikler].copy()
    y = df[HEDEF_SUTUN].astype(int).copy()
    return train_test_split(X, y, test_size=test_orani, random_state=tohum, stratify=y)


def tekil_oturum_hazirla(
    administrative: int = 2,
    administrative_duration: float = 45.0,
    informational: int = 0,
    informational_duration: float = 0.0,
    product_related: int = 22,
    product_related_duration: float = 820.0,
    bounce_rates: float = 0.01,
    exit_rates: float = 0.025,
    page_values: float = 12.0,
    special_day: float = 0.0,
    month: str = "Nov",
    operating_systems: str = "2",
    browser: str = "2",
    region: str = "1",
    traffic_type: str = "2",
    visitor_type: str = "Returning_Visitor",
    weekend: bool = False,
) -> pd.DataFrame:
    """Streamlit canlı tahmincisi için eğitimle birebir aynı öznitelikleri içeren tek satırlık DataFrame üretir."""
    satir = pd.DataFrame(
        [
            {
                "Administrative": int(administrative),
                "Administrative_Duration": float(administrative_duration),
                "Informational": int(informational),
                "Informational_Duration": float(informational_duration),
                "ProductRelated": int(product_related),
                "ProductRelated_Duration": float(product_related_duration),
                "BounceRates": float(bounce_rates),
                "ExitRates": float(exit_rates),
                "PageValues": float(page_values),
                "SpecialDay": float(special_day),
                "Month": str(month),
                "OperatingSystems": str(operating_systems),
                "Browser": str(browser),
                "Region": str(region),
                "TrafficType": str(traffic_type),
                "VisitorType": str(visitor_type),
                "Weekend": int(bool(weekend)),
            }
        ]
    )
    return ozellik_turet(satir, tekrarlari_sil=False)
