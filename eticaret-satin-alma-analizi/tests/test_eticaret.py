"""E-Ticaret Satın Alma Niyeti Analizi — otomatik pytest doğrulama paketi."""

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from streamlit.testing.v1 import AppTest

from eticaret.ayarlar import HEDEF_SUTUN, KOK_DIZIN, MODEL_DIZINI
from eticaret.birliktelik import birliktelik_kurallari_uret, islemlere_ayristir, sik_oge_kumeleri_bul
from eticaret.sifirdan_algoritmalar import SifirdanLojistikRegresyon
from eticaret.veri import (
    egitim_test_bol,
    ham_veriyi_yukle,
    on_isleyici_olustur,
    ozellik_listeleri,
    ozellik_turet,
    tekil_oturum_hazirla,
    veri_denetimi,
)


def test_ham_veri_ve_tekrar_temizligi():
    df = ham_veriyi_yukle()
    assert df.shape == (12330, 18)
    assert set(df[HEDEF_SUTUN].unique()) == {0, 1}
    assert set(df["Weekend"].unique()) == {0, 1}

    denetim = veri_denetimi(df)
    assert denetim["eksik_deger"] == 0
    assert denetim["tekrar_satir"] > 0
    assert denetim["temiz_satir"] == denetim["ham_satir"] - denetim["tekrar_satir"]


def test_ozellik_muhendisligi_ve_sizinti_yok():
    df = ozellik_turet(ham_veriyi_yukle(), tekrarlari_sil=True)
    sayisal, kategorik = ozellik_listeleri()
    assert HEDEF_SUTUN not in sayisal
    assert HEDEF_SUTUN not in kategorik
    assert not df[sayisal + kategorik].isna().any().any()

    # Eğitim/test bölme hedef sütunu içermez
    X_egitim, X_test, y_egitim, y_test = egitim_test_bol(df)
    assert HEDEF_SUTUN not in X_egitim.columns
    assert HEDEF_SUTUN not in X_test.columns
    assert abs(float(y_egitim.mean()) - float(y_test.mean())) < 0.005


def test_sifirdan_lojistik_sklearn_uyumu():
    df = ozellik_turet(ham_veriyi_yukle(), tekrarlari_sil=True)
    X_egitim, X_test, y_egitim, y_test = egitim_test_bol(df)
    on_isleyici = on_isleyici_olustur()
    X_e = on_isleyici.fit_transform(X_egitim)
    X_t = on_isleyici.transform(X_test)

    np_lr = SifirdanLojistikRegresyon(ogrenme_orani=0.25, iterasyon=800, l2_katsayisi=0.005)
    np_lr.fit(X_e, y_egitim.to_numpy())
    assert len(np_lr.kayip_gecmisi_) == 800
    assert np_lr.kayip_gecmisi_[-1] < np_lr.kayip_gecmisi_[0]

    sk_lr = LogisticRegression(max_iter=1000, random_state=42)
    sk_lr.fit(X_e, y_egitim.to_numpy())

    auc_np = roc_auc_score(y_test, np_lr.predict_proba(X_t)[:, 1])
    auc_sk = roc_auc_score(y_test, sk_lr.predict_proba(X_t)[:, 1])
    assert abs(auc_np - auc_sk) < 0.02


def test_apriori_kurallari_gecerli():
    df = ozellik_turet(ham_veriyi_yukle(), tekrarlari_sil=True)
    islemler = islemlere_ayristir(df)
    sik = sik_oge_kumeleri_bul(islemler, min_support=0.03, maks_uzunluk=4)
    alindi = birliktelik_kurallari_uret(
        sik, min_confidence=0.50, min_lift=1.40, hedef_ogeler=("Sonuc=SatinAldi",)
    )
    almadi = birliktelik_kurallari_uret(
        sik, min_confidence=0.90, min_lift=1.10, hedef_ogeler=("Sonuc=SatinAlmadi",)
    )
    assert len(alindi) > 0
    assert len(almadi) > 0
    assert (alindi["lift"] >= 1.40).all()
    assert (alindi["confidence"].between(0.50, 1.0)).all()
    assert (almadi["support"].between(0.03, 1.0)).all()


def test_kayitli_modeller_ve_segment_ayrimi():
    sinif_paket = joblib.load(MODEL_DIZINI / "en_iyi_siniflandirici.joblib")
    seg_paket = joblib.load(MODEL_DIZINI / "segmentasyon_modeli.joblib")

    ornek = tekil_oturum_hazirla(product_related=30, product_related_duration=1100, page_values=25.0, bounce_rates=0.0, exit_rates=0.01)
    p = float(sinif_paket["model"].predict_proba(ornek)[0, 1])
    assert 0.0 <= p <= 1.0
    assert 0.10 <= float(sinif_paket["optimal_esik"]) <= 0.85

    seg_id = int(seg_paket["pipeline"].predict(ornek[seg_paket["segment_ozellikleri"]].to_numpy(dtype=float))[0])
    assert seg_id in seg_paket["segment_isimleri"]

    profil = seg_paket["profil_tablosu"]
    fark = float(profil["donusum_orani_yuzde"].max() - profil["donusum_orani_yuzde"].min())
    assert fark >= 20.0


def test_streamlit_panel_hatasiz_calisir():
    app_yolu = KOK_DIZIN / "panel.py"
    at = AppTest.from_file(str(app_yolu)).run(timeout=30)
    assert not at.exception

    # Sidebar radio ile diğer sekmeleri de doğrula
    for secim in (
        "2. Canlı Oturum Tahmincisi",
        "3. Sınıflandırma & Eşik Analizi",
        "4. Segmentler & Apriori Kuralları",
    ):
        at.sidebar.radio[0].set_value(secim).run(timeout=30)
        assert not at.exception
