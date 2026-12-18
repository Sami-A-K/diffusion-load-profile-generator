"""
Metriken für Haushaltslastprofile, ergänzend zum Zeitkontext-Fehler (evaluation_metrics.py), der
die zeitliche Abfolge innerhalb eines Kontexts nicht bewertet.

Je Sensor (profile_metrics_per_sensor):
  acf_error_<lag>h   |Autokorrelation generiert - real| bei 1 h, 24 h und 168 h
  ramp_error         Dauerlinienfehler der Lastrampen |y(h+1) - y(h)|
  peak_error         Dauerlinienfehler der Tagesspitzen
  peak_ratio         mittlere Tagesspitze generiert / real (1.0 = gleich hoch)
  peak_hour_error    Abstand der Verteilungen der Spitzenstunde (0 = gleich, 1 = disjunkt)
  daily_energy_error Dauerlinienfehler der Tagesmittellast
  daily_energy_std_ratio  Streuung der Tagesmittellast generiert / real
Je Modell:
  simultaneity           Gleichzeitigkeit der Tagesspitzen über alle Sensoren
  nearest_train_distance Abstand zum ähnlichsten Trainingstag (Auswendiglernen)

Alle Lasten in der normierten Skala (1.0 = Jahresmittellast).
"""
import numpy as np
import pandas as pd

ACF_LAGS = (1, 24, 168)


def _wasserstein(a: np.ndarray, b: np.ndarray) -> float:
    """Dauerlinienfehler zweier gleich langer Stichproben."""
    return float(np.mean(np.abs(np.sort(a) - np.sort(b))))


def _ratio(a: float, b: float) -> float:
    return float(a / b) if b > 0 else np.nan


def _hourly_series(y: np.ndarray, days: np.ndarray) -> np.ndarray:
    """Stundenreihe auf lückenlosem Kalender; fehlende Tage sind NaN."""
    offset = (days - days.min()).astype("timedelta64[D]").astype(int)
    grid = np.full((offset.max() + 1, 24), np.nan)
    grid[offset] = y
    return grid.reshape(-1)


def _autocorrelation(series: np.ndarray, lag: int) -> float:
    a, b = series[:-lag], series[lag:]
    valid = ~(np.isnan(a) | np.isnan(b))
    if valid.sum() < 24 or a[valid].std() == 0 or b[valid].std() == 0:
        return np.nan
    return float(np.corrcoef(a[valid], b[valid])[0, 1])


def profile_metrics_per_sensor(y_real, y_gen, sensor_ids, days) -> pd.DataFrame:
    """Eine Zeile je Sensor, Spalten siehe Modul-Docstring."""
    days = np.asarray(days).astype("datetime64[D]")
    rows = []
    for sid in np.unique(sensor_ids):
        m = sensor_ids == sid
        yr, yg = y_real[m].astype(np.float64), y_gen[m].astype(np.float64)
        sr, sg = _hourly_series(yr, days[m]), _hourly_series(yg, days[m])
        row = {"sensor_id": sid}
        for lag in ACF_LAGS:
            row[f"acf_error_{lag}h"] = abs(_autocorrelation(sg, lag) - _autocorrelation(sr, lag))

        # Lücken liegen in beiden Reihen an denselben Stellen
        ramps_real, ramps_gen = np.abs(np.diff(sr)), np.abs(np.diff(sg))
        row["ramp_error"] = _wasserstein(ramps_real[~np.isnan(ramps_real)], ramps_gen[~np.isnan(ramps_gen)])

        peak_real, peak_gen = yr.max(axis=1), yg.max(axis=1)
        row["peak_error"] = _wasserstein(peak_real, peak_gen)
        row["peak_ratio"] = _ratio(peak_gen.mean(), peak_real.mean())
        hist_real = np.bincount(yr.argmax(axis=1), minlength=24) / len(yr)
        hist_gen = np.bincount(yg.argmax(axis=1), minlength=24) / len(yg)
        row["peak_hour_error"] = float(np.abs(hist_real - hist_gen).sum() / 2)

        energy_real, energy_gen = yr.mean(axis=1), yg.mean(axis=1)
        row["daily_energy_error"] = _wasserstein(energy_real, energy_gen)
        row["daily_energy_std_ratio"] = _ratio(energy_gen.std(), energy_real.std())
        rows.append(row)
    return pd.DataFrame(rows)


def simultaneity(y: np.ndarray, days: np.ndarray, min_sensors: int = 20) -> float:
    """
    Gleichzeitigkeitsfaktor: Spitze der Summenlast / Summe der Einzelspitzen, je Kalendertag und
    über die Tage gemittelt. Nur Tage mit mindestens min_sensors Sensoren. NaN, wenn es keine gibt.
    Der Wert hängt von der Sensorzahl ab, daher nur real und generiert derselben Tage vergleichen.
    """
    frame = pd.DataFrame(y.astype(np.float64))
    by_day = frame.groupby(np.asarray(days))
    enough = by_day.size() >= min_sensors
    peak_of_sum = by_day.sum().max(axis=1)
    sum_of_peaks = frame.max(axis=1).groupby(np.asarray(days)).sum()
    return float((peak_of_sum / sum_of_peaks)[enough].mean())


def nearest_train_distance(y: np.ndarray, y_train: np.ndarray, n_samples: int = 2000, seed: int = 0,
                           chunk: int = 50_000) -> float:
    """
    Median des RMSE zum ähnlichsten Tagesprofil im Trainings-Split, über n_samples zufällige Tage.
    Liegt der Wert für generierte Tage deutlich unter dem realer Testtage, kann das Modell
    Trainingstage wiedergeben; zu glatte Profile senken den Wert aber ebenfalls.
    """
    rng = np.random.default_rng(seed)
    q = y[rng.choice(len(y), size=min(n_samples, len(y)), replace=False)].astype(np.float32)
    q_sq = (q ** 2).sum(axis=1)[:, None]
    best = np.full(len(q), np.inf, dtype=np.float32)
    for start in range(0, len(y_train), chunk):
        t = y_train[start:start + chunk].astype(np.float32)
        dist = q_sq + (t ** 2).sum(axis=1)[None, :] - 2 * q @ t.T
        best = np.minimum(best, dist.min(axis=1))
    return float(np.median(np.sqrt(np.maximum(best, 0) / y.shape[1])))
