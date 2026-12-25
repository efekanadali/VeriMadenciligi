"""Dengesiz veri sınıflandırması, karar eşiği optimizasyonu ve Gini/Entropi analizi (Bölüm 7, 9, 10)."""

from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, export_text

from eticaret.ayarlar import (
    CV_KAT_SAYISI,
    ETIKETLER_TR,
    MODEL_DIZINI,
    RASTGELELIK_TOHUMU,
    RENKLER,
    TABLO_DIZINI,
    csv_kaydet,
    grafik_kaydet,
    json_kaydet,
    tema_ayarla,
)
from eticaret.sifirdan_algoritmalar import SifirdanLojistikRegresyon
from eticaret.veri import (
    donusturulmus_sutun_adlari,
    egitim_test_bol,
    ham_veriyi_yukle,
    on_isleyici_olustur,
    ozellik_listeleri,
    ozellik_turet,
)


def _modelleri_olustur() -> dict[str, Any]:
    return {
        "Lojistik Regresyon (Standart)": LogisticRegression(max_iter=1000, random_state=RASTGELELIK_TOHUMU),
        "Lojistik Regresyon (Dengeli)": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=RASTGELELIK_TOHUMU
        ),
        "Karar Ağacı (Gini - Dengeli)": DecisionTreeClassifier(
            criterion="gini",
            max_depth=7,
            min_samples_leaf=15,
            class_weight="balanced",
            random_state=RASTGELELIK_TOHUMU,
        ),
        "Karar Ağacı (Entropi - Dengeli)": DecisionTreeClassifier(
            criterion="entropy",
            max_depth=7,
            min_samples_leaf=15,
            class_weight="balanced",
            random_state=RASTGELELIK_TOHUMU,
        ),
        "K-En Yakın Komşu (KNN)": KNeighborsClassifier(n_neighbors=15, weights="distance"),
        "Rastgele Orman (Dengeli)": RandomForestClassifier(
            n_estimators=140,
            max_depth=14,
            min_samples_leaf=4,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RASTGELELIK_TOHUMU,
        ),
        "Gradyan Artırma": GradientBoostingClassifier(
            n_estimators=180,
            learning_rate=0.06,
            max_depth=4,
            random_state=RASTGELELIK_TOHUMU,
        ),
    }


def _guzel_ozellik_adi(ham: str) -> str:
    if ham in ETIKETLER_TR:
        return ETIKETLER_TR[ham]
    onek_harita = {
        "Month_": "Ay: ",
        "VisitorType_": "Ziyaretçi: ",
        "OperatingSystems_": "İşletim Sistemi: ",
        "Browser_": "Tarayıcı: ",
        "Region_": "Bölge: ",
        "TrafficType_": "Trafik Tipi: ",
    }
    for onek, tr_onek in onek_harita.items():
        if ham.startswith(onek):
            return tr_onek + ham.replace(onek, "").replace("_", " ")
    return ham


def _grafik_pr_ve_roc(
    y_test: pd.Series,
    olasiliklar: dict[str, np.ndarray],
    en_iyi_ad: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.6))
    renk_listesi = [
        "#94A3B8",
        "#6366F1",
        "#F59E0B",
        "#D97706",
        "#8B5CF6",
        "#0EA5E9",
        "#059669",
    ]
    poz_oran = float(np.mean(y_test))

    for (ad, p1), renk in zip(olasiliklar.items(), renk_listesi):
        kalinlik = 2.8 if ad == en_iyi_ad else 1.5
        alfa = 1.0 if ad == en_iyi_ad else 0.78

        prec, rec, _ = precision_recall_curve(y_test, p1)
        pr_auc = average_precision_score(y_test, p1)
        axes[0].plot(rec, prec, color=renk, linewidth=kalinlik, alpha=alfa, label=f"{ad} (AP={pr_auc:.3f})")

        fpr, tpr, _ = roc_curve(y_test, p1)
        roc_auc = roc_auc_score(y_test, p1)
        axes[1].plot(fpr, tpr, color=renk, linewidth=kalinlik, alpha=alfa, label=f"{ad} (AUC={roc_auc:.3f})")

    axes[0].axhline(poz_oran, color=RENKLER["mercan"], linestyle="--", linewidth=1.3, label=f"Rastgele Taban ({poz_oran:.3f})")
    axes[0].set_title("Precision–Recall (PR) Eğrileri\n(Dengesiz Veri İçin Temel Başarım Ölçütü)")
    axes[0].set_xlabel("Duyarlılık (Recall)")
    axes[0].set_ylabel("Kesinlik (Precision)")
    axes[0].set_xlim(0, 1.0)
    axes[0].set_ylim(0, 1.03)
    axes[0].legend(loc="lower left", fontsize=7.6)

    axes[1].plot([0, 1], [0, 1], color="#64748B", linestyle="--", linewidth=1.2, label="Rastgele (AUC=0.500)")
    axes[1].set_title("ROC Eğrileri (Test Kümesi)")
    axes[1].set_xlabel("Yanlış Pozitif Oranı (FPR)")
    axes[1].set_ylabel("Doğru Pozitif Oranı (TPR)")
    axes[1].set_xlim(0, 1.0)
    axes[1].set_ylim(0, 1.02)
    axes[1].legend(loc="lower right", fontsize=7.6)

    fig.tight_layout(w_pad=2.4)
    grafik_kaydet(fig, "05_pr_ve_roc_egrileri.png")


def _grafik_esik_ve_matris(
    esik_df: pd.DataFrame,
    optimal_esik: float,
    y_test: pd.Series,
    y_pred_opt: np.ndarray,
    en_iyi_ad: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.2))

    axes[0].plot(esik_df["esik"], esik_df["f1"], color=RENKLER["ana"], linewidth=2.5, label="F1 Skoru (OOF CV)")
    axes[0].plot(esik_df["esik"], esik_df["precision"], color=RENKLER["zumrut"], linewidth=2.0, linestyle="--", label="Precision (Kesinlik)")
    axes[0].plot(esik_df["esik"], esik_df["recall"], color=RENKLER["altin"], linewidth=2.0, linestyle="-.", label="Recall (Duyarlılık)")
    opt_satir = esik_df.loc[esik_df["esik"].sub(optimal_esik).abs().idxmin()]
    axes[0].axvline(optimal_esik, color=RENKLER["mercan"], linestyle=":", linewidth=2.0, label=f"Optimum Eşik = {optimal_esik:.2f}")
    axes[0].scatter([optimal_esik], [opt_satir["f1"]], color=RENKLER["mercan"], s=65, zorder=5)
    axes[0].set_title(f"Karar Eşiği Optimizasyonu ({en_iyi_ad})\n(Sadece Eğitim CV Olasılıklarıyla)")
    axes[0].set_xlabel("Karar Eşiği (Olasılık)")
    axes[0].set_ylabel("Metrik Değeri")
    axes[0].set_ylim(0.35, 1.02)
    axes[0].legend(loc="lower center", fontsize=8.4)

    cm = confusion_matrix(y_test, y_pred_opt)
    im = axes[1].imshow(cm, cmap="Purples")
    axes[1].grid(False)
    axes[1].set_xticks([0, 1])
    axes[1].set_yticks([0, 1])
    axes[1].set_xticklabels(["Satın Almadı (0)", "Satın Aldı (1)"])
    axes[1].set_yticklabels(["Satın Almadı (0)", "Satın Aldı (1)"])
    axes[1].set_xlabel("Tahmin Edilen Sınıf")
    axes[1].set_ylabel("Gerçek Sınıf")
    axes[1].set_title(f"Karmaşıklık Matrisi (Test, Eşik = {optimal_esik:.2f})")

    esik_renk = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            renk = "white" if cm[i, j] > esik_renk else RENKLER["koyu"]
            yuzde = cm[i, j] / cm[i].sum() * 100
            axes[1].text(
                j,
                i,
                f"{cm[i, j]:,}\n(%{yuzde:.1f})".replace(",", "."),
                ha="center",
                va="center",
                fontsize=12,
                fontweight="bold",
                color=renk,
            )
    fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    fig.tight_layout(w_pad=2.6)
    grafik_kaydet(fig, "06_esik_ve_karisiklik_matrisi.png")


def _grafik_onem_ve_gini_entropi(
    en_iyi_pipe: Pipeline,
    en_iyi_ad: str,
    derinlik_df: pd.DataFrame,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.5), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Sol: En önemli 12 öznitelik
    model = en_iyi_pipe.named_steps["model"]
    sutun_adlari = donusturulmus_sutun_adlari(en_iyi_pipe.named_steps["on_isleme"])
    if hasattr(model, "feature_importances_"):
        onem = np.asarray(model.feature_importances_, dtype=float)
        baslik_sol = f"En Önemli 12 Öznitelik ({en_iyi_ad})"
    elif hasattr(model, "coef_"):
        onem = np.abs(np.asarray(model.coef_, dtype=float).ravel())
        baslik_sol = f"En Yüksek |Katsayılı| 12 Öznitelik ({en_iyi_ad})"
    else:
        onem = np.zeros(len(sutun_adlari))
        baslik_sol = "Öznitelik Önemi"

    onem_df = (
        pd.DataFrame({"ozellik": [_guzel_ozellik_adi(s) for s in sutun_adlari], "onem": onem})
        .sort_values("onem", ascending=False)
        .head(12)
        .iloc[::-1]
    )
    axes[0].barh(onem_df["ozellik"], onem_df["onem"], color=RENKLER["vurgu"], edgecolor="white")
    axes[0].set_title(baslik_sol)
    axes[0].set_xlabel("Öznitelik Önem Skoru")

    # Sağ: Gini vs Entropi derinlik deneyi
    for kriter, renk in (("gini", RENKLER["ana"]), ("entropy", RENKLER["altin"])):
        alt = derinlik_df[derinlik_df["kriter"] == kriter]
        etiket = "Gini" if kriter == "gini" else "Entropi"
        axes[1].plot(alt["max_depth"], alt["egitim_f1"], color=renk, linestyle="--", linewidth=1.6, alpha=0.8, label=f"{etiket} (Eğitim F1)")
        axes[1].plot(alt["max_depth"], alt["cv_f1"], color=renk, marker="o", markersize=4.5, linewidth=2.3, label=f"{etiket} (5-Kat CV F1)")

    axes[1].set_title("Karar Ağacı: Gini vs Entropi Derinlik Analizi\n(Aşırı Öğrenme Eşiği)")
    axes[1].set_xlabel("Maksimum Ağaç Derinliği (max_depth)")
    axes[1].set_ylabel("F1 Skoru")
    axes[1].set_xticks(list(range(2, 19, 2)))
    axes[1].legend(loc="upper left", fontsize=8.4)

    fig.tight_layout(w_pad=2.4)
    grafik_kaydet(fig, "07_ozellik_onemi_ve_gini_entropi.png")


def _grafik_sifirdan_lojistik(
    kayip_gecmisi: list[float],
    karsilastirma: dict[str, Any],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))

    iterasyonlar = np.arange(1, len(kayip_gecmisi) + 1)
    axes[0].plot(iterasyonlar, kayip_gecmisi, color=RENKLER["ana"], linewidth=2.4)
    axes[0].fill_between(iterasyonlar, kayip_gecmisi, min(kayip_gecmisi) * 0.96, color=RENKLER["vurgu"], alpha=0.14)
    axes[0].set_title("Sıfırdan NumPy Lojistik Regresyon\nİkili Çapraz Entropi (BCE) Yakınsaması")
    axes[0].set_xlabel("İterasyon")
    axes[0].set_ylabel("Kayıp (BCE + L2)")

    metrikler = ["ROC-AUC", "PR-AUC", "F1 Skoru"]
    numpy_deger = [
        karsilastirma["sifirdan_numpy"]["roc_auc"],
        karsilastirma["sifirdan_numpy"]["pr_auc"],
        karsilastirma["sifirdan_numpy"]["f1"],
    ]
    sk_deger = [
        karsilastirma["scikit_learn"]["roc_auc"],
        karsilastirma["scikit_learn"]["pr_auc"],
        karsilastirma["scikit_learn"]["f1"],
    ]
    x = np.arange(len(metrikler))
    w = 0.34
    b1 = axes[1].bar(x - w / 2, numpy_deger, width=w, color=RENKLER["vurgu"], label="Sıfırdan NumPy")
    b2 = axes[1].bar(x + w / 2, sk_deger, width=w, color=RENKLER["zumrut"], label="Scikit-Learn")
    for bars in (b1, b2):
        for rect in bars:
            axes[1].text(
                rect.get_x() + rect.get_width() / 2,
                rect.get_height() + 0.012,
                f"{rect.get_height():.3f}",
                ha="center",
                va="bottom",
                fontsize=8.6,
                fontweight="bold",
            )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(metrikler)
    axes[1].set_ylim(0, 1.16)
    axes[1].set_title(
        f"NumPy vs Scikit-Learn Doğrulaması\n(ROC-AUC farkı = {karsilastirma['roc_auc_farki']:.5f})"
    )
    axes[1].set_ylabel("Test Skoru")
    axes[1].legend(loc="upper center", ncol=2, fontsize=9)

    fig.tight_layout(w_pad=2.4)
    grafik_kaydet(fig, "08_sifirdan_lojistik_yakinsama.png")


def siniflandirma_calistir() -> dict[str, Any]:
    """7 sınıflandırıcıyı, eşik optimizasyonunu, Gini/Entropi ve sıfırdan lojistik regresyonu çalıştırır."""
    tema_ayarla()
    df = ozellik_turet(ham_veriyi_yukle(), tekrarlari_sil=True)
    X_egitim, X_test, y_egitim, y_test = egitim_test_bol(df)

    cv = StratifiedKFold(n_splits=CV_KAT_SAYISI, shuffle=True, random_state=RASTGELELIK_TOHUMU)
    modeller = _modelleri_olustur()

    sonuc_satirlari: list[dict[str, Any]] = []
    olasiliklar: dict[str, np.ndarray] = {}
    egitilmis_pipelinelar: dict[str, Pipeline] = {}

    for ad, model in modeller.items():
        pipe = Pipeline([("on_isleme", on_isleyici_olustur()), ("model", model)])
        cv_skor = cross_validate(
            pipe,
            X_egitim,
            y_egitim,
            cv=cv,
            scoring={
                "pr_auc": "average_precision",
                "roc_auc": "roc_auc",
                "f1": "f1",
            },
            n_jobs=1,
        )
        pipe.fit(X_egitim, y_egitim)
        p1 = pipe.predict_proba(X_test)[:, 1]
        y_pred = (p1 >= 0.5).astype(int)

        olasiliklar[ad] = p1
        egitilmis_pipelinelar[ad] = pipe

        sonuc_satirlari.append(
            {
                "model": ad,
                "cv_pr_auc": round(float(np.mean(cv_skor["test_pr_auc"])), 4),
                "cv_roc_auc": round(float(np.mean(cv_skor["test_roc_auc"])), 4),
                "cv_f1": round(float(np.mean(cv_skor["test_f1"])), 4),
                "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "test_precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "test_recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                "test_f1": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
                "test_roc_auc": round(float(roc_auc_score(y_test, p1)), 4),
                "test_pr_auc": round(float(average_precision_score(y_test, p1)), 4),
            }
        )

    sonuc_df = pd.DataFrame(sonuc_satirlari).sort_values("test_pr_auc", ascending=False).reset_index(drop=True)
    csv_kaydet(sonuc_df, "siniflandirma_sonuclari.csv", index=False)

    en_iyi_ad = str(sonuc_df.iloc[0]["model"])
    en_iyi_pipe = egitilmis_pipelinelar[en_iyi_ad]
    en_iyi_test_p1 = olasiliklar[en_iyi_ad]

    # Sızıntısız karar eşiği optimizasyonu (sadece eğitim seti OOF CV olasılıkları ile)
    oof_p1 = cross_val_predict(
        Pipeline([("on_isleme", on_isleyici_olustur()), ("model", _modelleri_olustur()[en_iyi_ad])]),
        X_egitim,
        y_egitim,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    esikler = np.round(np.arange(0.10, 0.86, 0.02), 2)
    esik_satirlari: list[dict[str, float]] = []
    for esik in esikler:
        pred_cv = (oof_p1 >= esik).astype(int)
        esik_satirlari.append(
            {
                "esik": float(esik),
                "precision": round(float(precision_score(y_egitim, pred_cv, zero_division=0)), 4),
                "recall": round(float(recall_score(y_egitim, pred_cv, zero_division=0)), 4),
                "f1": round(float(f1_score(y_egitim, pred_cv, zero_division=0)), 4),
            }
        )
    esik_df = pd.DataFrame(esik_satirlari)
    csv_kaydet(esik_df, "esik_optimizasyonu.csv", index=False)

    optimal_esik = float(esik_df.sort_values("f1", ascending=False).iloc[0]["esik"])
    y_pred_opt = (en_iyi_test_p1 >= optimal_esik).astype(int)
    y_pred_05 = (en_iyi_test_p1 >= 0.50).astype(int)

    test_metrikleri_optimal = {
        "esik": optimal_esik,
        "accuracy": round(float(accuracy_score(y_test, y_pred_opt)), 4),
        "precision": round(float(precision_score(y_test, y_pred_opt, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred_opt, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, y_pred_opt, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, en_iyi_test_p1)), 4),
        "pr_auc": round(float(average_precision_score(y_test, en_iyi_test_p1)), 4),
        "f1_varsayilan_05": round(float(f1_score(y_test, y_pred_05, zero_division=0)), 4),
    }

    # Gini vs Entropi derinlik deneyi
    derinlik_satirlari: list[dict[str, Any]] = []
    for kriter in ("gini", "entropy"):
        for d in range(2, 19):
            agac_pipe = Pipeline(
                [
                    ("on_isleme", on_isleyici_olustur()),
                    (
                        "model",
                        DecisionTreeClassifier(
                            criterion=kriter,
                            max_depth=d,
                            min_samples_leaf=5,
                            class_weight="balanced",
                            random_state=RASTGELELIK_TOHUMU,
                        ),
                    ),
                ]
            )
            cv_f1 = float(np.mean(cross_val_score(agac_pipe, X_egitim, y_egitim, cv=cv, scoring="f1")))
            agac_pipe.fit(X_egitim, y_egitim)
            egitim_f1 = float(f1_score(y_egitim, agac_pipe.predict(X_egitim)))
            derinlik_satirlari.append(
                {
                    "kriter": kriter,
                    "max_depth": d,
                    "egitim_f1": round(egitim_f1, 4),
                    "cv_f1": round(cv_f1, 4),
                }
            )
    derinlik_df = pd.DataFrame(derinlik_satirlari)
    csv_kaydet(derinlik_df, "karar_agaci_derinlik.csv", index=False)

    # Okunabilir IF-THEN karar ağacı kuralları (gerçek fiziksel birimler, derinlik=3)
    sayisal, kategorik = ozellik_listeleri()
    X_kural = pd.get_dummies(X_egitim[sayisal + kategorik], columns=kategorik, dtype=float)
    kural_agaci = DecisionTreeClassifier(
        criterion="gini",
        max_depth=3,
        min_samples_leaf=25,
        class_weight="balanced",
        random_state=RASTGELELIK_TOHUMU,
    )
    kural_agaci.fit(X_kural, y_egitim)
    kural_isimleri = [_guzel_ozellik_adi(s) for s in X_kural.columns]
    kural_metni = export_text(kural_agaci, feature_names=kural_isimleri, decimals=2)
    TABLO_DIZINI.mkdir(parents=True, exist_ok=True)
    (TABLO_DIZINI / "karar_agaci_kurallari.txt").write_text(kural_metni, encoding="utf-8")

    # Sıfırdan NumPy Lojistik Regresyon vs Scikit-Learn doğrulaması
    on_isleyici = on_isleyici_olustur()
    X_egitim_tr = on_isleyici.fit_transform(X_egitim)
    X_test_tr = on_isleyici.transform(X_test)

    sifirdan_lr = SifirdanLojistikRegresyon(
        ogrenme_orani=0.25,
        iterasyon=800,
        l2_katsayisi=0.005,
        sinif_dengeli=False,
    )
    sifirdan_lr.fit(X_egitim_tr, y_egitim.to_numpy())
    p1_np = sifirdan_lr.predict_proba(X_test_tr)[:, 1]

    sk_lr = LogisticRegression(max_iter=1000, random_state=RASTGELELIK_TOHUMU)
    sk_lr.fit(X_egitim_tr, y_egitim.to_numpy())
    p1_sk = sk_lr.predict_proba(X_test_tr)[:, 1]

    sifirdan_karsilastirma = {
        "sifirdan_numpy": {
            "roc_auc": round(float(roc_auc_score(y_test, p1_np)), 4),
            "pr_auc": round(float(average_precision_score(y_test, p1_np)), 4),
            "f1": round(float(f1_score(y_test, (p1_np >= 0.5).astype(int))), 4),
            "ilk_kayip": round(float(sifirdan_lr.kayip_gecmisi_[0]), 5),
            "son_kayip": round(float(sifirdan_lr.kayip_gecmisi_[-1]), 5),
        },
        "scikit_learn": {
            "roc_auc": round(float(roc_auc_score(y_test, p1_sk)), 4),
            "pr_auc": round(float(average_precision_score(y_test, p1_sk)), 4),
            "f1": round(float(f1_score(y_test, (p1_sk >= 0.5).astype(int))), 4),
        },
        "roc_auc_farki": round(float(abs(roc_auc_score(y_test, p1_np) - roc_auc_score(y_test, p1_sk))), 5),
        "pr_auc_farki": round(float(abs(average_precision_score(y_test, p1_np) - average_precision_score(y_test, p1_sk))), 5),
    }
    json_kaydet(sifirdan_karsilastirma, "sifirdan_lojistik_karsilastirma.json")

    # Grafikler
    _grafik_pr_ve_roc(y_test, olasiliklar, en_iyi_ad)
    _grafik_esik_ve_matris(esik_df, optimal_esik, y_test, y_pred_opt, en_iyi_ad)
    _grafik_onem_ve_gini_entropi(en_iyi_pipe, en_iyi_ad, derinlik_df)
    _grafik_sifirdan_lojistik(sifirdan_lr.kayip_gecmisi_, sifirdan_karsilastirma)

    # En iyi modeli kaydet
    MODEL_DIZINI.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": en_iyi_pipe,
            "model_adi": en_iyi_ad,
            "optimal_esik": optimal_esik,
            "test_metrikleri_optimal": test_metrikleri_optimal,
        },
        MODEL_DIZINI / "en_iyi_siniflandirici.joblib",
    )

    return {
        "en_iyi_model": en_iyi_ad,
        "test_metrikleri_optimal": test_metrikleri_optimal,
        "sifirdan_karsilastirma": sifirdan_karsilastirma,
        "model_sayisi": len(modeller),
    }


if __name__ == "__main__":
    print(siniflandirma_calistir())
