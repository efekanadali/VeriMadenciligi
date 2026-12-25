"""Saf Python Apriori algoritması ile satın alma birliktelik kuralları (Bölüm 12)."""

from itertools import combinations
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eticaret.ayarlar import (
    HEDEF_SUTUN,
    RENKLER,
    csv_kaydet,
    grafik_kaydet,
    tema_ayarla,
)
from eticaret.veri import ham_veriyi_yukle, ozellik_turet


def islemlere_ayristir(df: pd.DataFrame) -> list[frozenset[str]]:
    """Sayısal ve kategorik oturum kayıtlarını okunabilir Apriori öğe kümelerine dönüştürür."""
    islemler: list[frozenset[str]] = []

    donem_harita = {
        "Nov": "Donem=Kasim_Aralik",
        "Dec": "Donem=Kasim_Aralik",
        "May": "Donem=Ilkbahar",
        "Mar": "Donem=Ilkbahar",
        "June": "Donem=Yaz",
        "Jul": "Donem=Yaz",
        "Aug": "Donem=Yaz",
        "Feb": "Donem=Diger",
        "Sep": "Donem=Diger",
        "Oct": "Donem=Diger",
    }

    for row in df.itertuples(index=False):
        ogeler = set()

        pv = float(row.PageValues)
        if pv == 0.0:
            ogeler.add("SayfaDegeri=Sifir")
        elif pv < 20.0:
            ogeler.add("SayfaDegeri=Orta")
        else:
            ogeler.add("SayfaDegeri=Yuksek")

        br = float(row.BounceRates)
        if br == 0.0:
            ogeler.add("HemenCikma=Sifir")
        elif br < 0.04:
            ogeler.add("HemenCikma=Dusuk")
        else:
            ogeler.add("HemenCikma=Yuksek")

        er = float(row.ExitRates)
        ogeler.add("CikisOrani=Dusuk" if er < 0.035 else "CikisOrani=Yuksek")

        pr = float(row.ProductRelated)
        if pr < 12:
            ogeler.add("UrunSayfasi=Az")
        elif pr < 35:
            ogeler.add("UrunSayfasi=Orta")
        else:
            ogeler.add("UrunSayfasi=Cok")

        vt = str(row.VisitorType)
        if vt == "New_Visitor":
            ogeler.add("Ziyaretci=Yeni")
        elif vt == "Returning_Visitor":
            ogeler.add("Ziyaretci=GeriDonen")
        else:
            ogeler.add("Ziyaretci=Diger")

        ogeler.add(donem_harita.get(str(row.Month), "Donem=Diger"))
        ogeler.add("Gun=HaftaSonu" if int(row.Weekend) == 1 else "Gun=HaftaIci")
        ogeler.add("Sonuc=SatinAldi" if int(getattr(row, HEDEF_SUTUN)) == 1 else "Sonuc=SatinAlmadi")

        islemler.append(frozenset(ogeler))

    return islemler


def sik_oge_kumeleri_bul(
    islemler: list[frozenset[str]],
    min_support: float = 0.03,
    maks_uzunluk: int = 4,
) -> dict[frozenset[str], float]:
    """Saf Python seviye-tabanlı Apriori ile sık öğe kümelerini ve destek değerlerini bulur."""
    n = len(islemler)
    if n == 0:
        return {}
    min_adet = max(1, int(np.ceil(min_support * n)))

    # 1-öğe kümeleri
    sayac: dict[str, int] = {}
    for islem in islemler:
        for oge in islem:
            sayac[oge] = sayac.get(oge, 0) + 1

    sik_kumeler: dict[frozenset[str], float] = {
        frozenset([oge]): adet / n for oge, adet in sayac.items() if adet >= min_adet
    }
    onceki_seviye = list(sik_kumeler.keys())

    # k >= 2 seviyesi
    for k in range(2, maks_uzunluk + 1):
        if not onceki_seviye:
            break
        adaylar: set[frozenset[str]] = set()
        onceki_set = set(onceki_seviye)
        m = len(onceki_seviye)
        for i in range(m):
            for j in range(i + 1, m):
                birlesim = onceki_seviye[i] | onceki_seviye[j]
                if len(birlesim) == k:
                    # Apriori budama: tüm (k-1) alt kümeler sık olmalı
                    if all(frozenset(alt) in onceki_set for alt in combinations(birlesim, k - 1)):
                        adaylar.add(birlesim)

        if not adaylar:
            break

        aday_sayac: dict[frozenset[str], int] = {a: 0 for a in adaylar}
        for islem in islemler:
            for aday in adaylar:
                if aday.issubset(islem):
                    aday_sayac[aday] += 1

        yeni_seviye: list[frozenset[str]] = []
        for aday, adet in aday_sayac.items():
            if adet >= min_adet:
                sik_kumeler[aday] = adet / n
                yeni_seviye.append(aday)
        onceki_seviye = yeni_seviye

    return sik_kumeler


def birliktelik_kurallari_uret(
    sik_kumeler: dict[frozenset[str], float],
    min_confidence: float = 0.50,
    min_lift: float = 1.15,
    hedef_ogeler: tuple[str, ...] = ("Sonuc=SatinAldi", "Sonuc=SatinAlmadi"),
) -> pd.DataFrame:
    """Sık öğe kümelerinden hedef sonuç odaklı birliktelik kuralları üretir."""
    satirlar: list[dict[str, Any]] = []
    hedef_set = set(hedef_ogeler)

    for kume, sup_ab in sik_kumeler.items():
        if len(kume) < 2:
            continue
        for sonuc in hedef_set:
            if sonuc not in kume:
                continue
            oncul = kume - frozenset([sonuc])
            if oncul not in sik_kumeler:
                continue
            sonuc_set = frozenset([sonuc])
            if sonuc_set not in sik_kumeler:
                continue

            sup_a = sik_kumeler[oncul]
            sup_b = sik_kumeler[sonuc_set]
            conf = sup_ab / sup_a
            lift = conf / sup_b

            if conf >= min_confidence and lift >= min_lift:
                satirlar.append(
                    {
                        "oncul": " + ".join(sorted(oncul)),
                        "sonuc": sonuc,
                        "support": round(float(sup_ab), 4),
                        "confidence": round(float(conf), 4),
                        "lift": round(float(lift), 4),
                    }
                )

    kolonlar = ["oncul", "sonuc", "support", "confidence", "lift"]
    if not satirlar:
        return pd.DataFrame(columns=kolonlar)
    return (
        pd.DataFrame(satirlar)
        .sort_values(["lift", "confidence", "support"], ascending=[False, False, False])
        .reset_index(drop=True)
    )


def _grafik_apriori(kurallar_df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.6), gridspec_kw={"width_ratios": [1.0, 1.35]})

    if len(kurallar_df) > 0:
        for sonuc, renk, etiket in (
            ("Sonuc=SatinAldi", RENKLER["zumrut"], "Satın Aldı"),
            ("Sonuc=SatinAlmadi", RENKLER["mercan"], "Satın Almadı"),
        ):
            alt = kurallar_df[kurallar_df["sonuc"] == sonuc]
            if len(alt) == 0:
                continue
            axes[0].scatter(
                alt["support"],
                alt["confidence"],
                s=np.clip(alt["lift"] * 55, 35, 320),
                color=renk,
                alpha=0.72,
                edgecolors="white",
                linewidth=0.7,
                label=f"{etiket} (n={len(alt)})",
            )
        axes[0].set_title("Apriori Kuralları: Support vs Confidence\n(Balon Boyutu = Lift)")
        axes[0].set_xlabel("Destek (Support)")
        axes[0].set_ylabel("Güven (Confidence)")
        axes[0].legend(loc="best", fontsize=8.8)

        # Sağ: Satın Alma + Satın Almama en yüksek Lift kuralları
        ust = pd.concat(
            [
                kurallar_df[kurallar_df["sonuc"] == "Sonuc=SatinAldi"].head(6),
                kurallar_df[kurallar_df["sonuc"] == "Sonuc=SatinAlmadi"].head(5),
            ]
        ).sort_values("lift", ascending=True)
        fig.set_size_inches(16.2, 6.2)
        etiketler = []
        for r in ust.itertuples(index=False):
            parcalar = r.oncul.split(" + ")
            if len(parcalar) >= 3:
                oncul_metin = " + ".join(parcalar[:2]) + "\n+ " + " + ".join(parcalar[2:])
            else:
                oncul_metin = r.oncul
            etiketler.append(f"{oncul_metin} → {'Aldı' if 'Aldi' in r.sonuc else 'Almadı'}")
        renkler = [RENKLER["zumrut"] if "Aldi" in r.sonuc else RENKLER["mercan"] for r in ust.itertuples(index=False)]
        barlar = axes[1].barh(etiketler, ust["lift"], color=renkler, edgecolor="white", height=0.72)
        for rect, r in zip(barlar, ust.itertuples(index=False)):
            axes[1].text(
                rect.get_width() + 0.06,
                rect.get_y() + rect.get_height() / 2,
                f"{r.lift:.2f} (%{r.confidence*100:.0f})",
                va="center",
                fontsize=7.8,
                fontweight="bold",
            )
        axes[1].axvline(1.0, color=RENKLER["gri"], linestyle="--", linewidth=1.1)
        axes[1].set_xlim(0, max(ust["lift"]) * 1.28)
        axes[1].set_title("En Güçlü Birliktelik Kuralları (Lift & Güven %)")
        axes[1].set_xlabel("Lift Katsayısı")
        axes[1].tick_params(axis="y", labelsize=7.5)

    fig.tight_layout(w_pad=2.5)
    grafik_kaydet(fig, "11_apriori_kurallari.png")


def birliktelik_calistir(
    min_support: float = 0.03,
    min_confidence: float = 0.50,
    min_lift: float = 1.40,
) -> dict[str, Any]:
    """Apriori birliktelik kurallarını keşfeder, CSV ve grafik üretir."""
    tema_ayarla()
    df = ozellik_turet(ham_veriyi_yukle(), tekrarlari_sil=True)
    islemler = islemlere_ayristir(df)
    sik_kumeler = sik_oge_kumeleri_bul(islemler, min_support=min_support, maks_uzunluk=4)

    # Satın Aldı nadir sınıf olduğu için lift>=1.40 çok güçlü kurallar çıkarır;
    # Satın Almadi (%84.4 baskın sınıf) için lift üst sınırı ~1.18'dir, bu yüzden ayrı eşikle dahil edilir.
    alindi_kurallar = birliktelik_kurallari_uret(
        sik_kumeler,
        min_confidence=min_confidence,
        min_lift=min_lift,
        hedef_ogeler=("Sonuc=SatinAldi",),
    )
    almadik_kurallar = birliktelik_kurallari_uret(
        sik_kumeler,
        min_confidence=0.90,
        min_lift=1.10,
        hedef_ogeler=("Sonuc=SatinAlmadi",),
    )

    tum_kurallar = pd.concat([alindi_kurallar, almadik_kurallar], ignore_index=True)
    if len(tum_kurallar) > 0:
        tum_kurallar = tum_kurallar.sort_values(
            ["lift", "confidence", "support"], ascending=[False, False, False]
        ).reset_index(drop=True)

    csv_kaydet(tum_kurallar, "birliktelik_kurallari.csv", index=False)
    _grafik_apriori(tum_kurallar)

    return {
        "sik_oge_kumesi_sayisi": len(sik_kumeler),
        "toplam_kural": int(len(tum_kurallar)),
        "satin_aldi_kural_sayisi": int(len(alindi_kurallar)),
        "satin_almadi_kural_sayisi": int(len(almadik_kurallar)),
        "en_yuksek_lift": float(tum_kurallar["lift"].max()) if len(tum_kurallar) else 0.0,
        "en_yuksek_guven_alindi": float(alindi_kurallar["confidence"].max()) if len(alindi_kurallar) else 0.0,
    }


if __name__ == "__main__":
    print(birliktelik_calistir())
