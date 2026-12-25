"""NumPy ile sıfırdan Lojistik Regresyon (İkili Çapraz Entropi + L2 + Sınıf Ağırlığı, Bölüm 9)."""

import numpy as np


class SifirdanLojistikRegresyon:
    """Sigmoid ve toplu gradyan azalma tabanlı sıfırdan ikili lojistik regresyon."""

    def __init__(
        self,
        ogrenme_orani: float = 0.25,
        iterasyon: int = 800,
        l2_katsayisi: float = 0.01,
        sinif_dengeli: bool = False,
    ) -> None:
        self.ogrenme_orani = ogrenme_orani
        self.iterasyon = iterasyon
        self.l2_katsayisi = l2_katsayisi
        self.sinif_dengeli = sinif_dengeli
        self.agirliklar_: np.ndarray | None = None
        self.bias_: float = 0.0
        self.kayip_gecmisi_: list[float] = []

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        z_kirpilmis = np.clip(z, -500.0, 500.0)
        return 1.0 / (1.0 + np.exp(-z_kirpilmis))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SifirdanLojistikRegresyon":
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64).ravel()
        n, p = X_arr.shape

        self.agirliklar_ = np.zeros(p, dtype=np.float64)
        self.bias_ = 0.0
        self.kayip_gecmisi_ = []

        if self.sinif_dengeli:
            poz_oran = float(np.mean(y_arr))
            w_poz = 0.5 / max(poz_oran, 1e-6)
            w_neg = 0.5 / max(1.0 - poz_oran, 1e-6)
            ornek_agirlik = np.where(y_arr == 1.0, w_poz, w_neg)
        else:
            ornek_agirlik = np.ones(n, dtype=np.float64)

        agirlik_toplam = float(np.sum(ornek_agirlik))
        eps = 1e-12

        for _ in range(self.iterasyon):
            z = X_arr @ self.agirliklar_ + self.bias_
            olasilik = self._sigmoid(z)

            bce = -np.sum(
                ornek_agirlik
                * (y_arr * np.log(olasilik + eps) + (1.0 - y_arr) * np.log(1.0 - olasilik + eps))
            ) / agirlik_toplam
            reg = 0.5 * self.l2_katsayisi * float(np.sum(self.agirliklar_ ** 2))
            self.kayip_gecmisi_.append(float(bce + reg))

            hata = ornek_agirlik * (olasilik - y_arr)
            grad_w = (X_arr.T @ hata) / agirlik_toplam + self.l2_katsayisi * self.agirliklar_
            grad_b = float(np.sum(hata) / agirlik_toplam)

            self.agirliklar_ -= self.ogrenme_orani * grad_w
            self.bias_ -= self.ogrenme_orani * grad_b

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.agirliklar_ is None:
            raise RuntimeError("Model önce fit() ile eğitilmelidir.")
        X_arr = np.asarray(X, dtype=np.float64)
        p1 = self._sigmoid(X_arr @ self.agirliklar_ + self.bias_)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray, esik: float = 0.5) -> np.ndarray:
        p1 = self.predict_proba(X)[:, 1]
        return (p1 >= esik).astype(int)
