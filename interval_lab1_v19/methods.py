"""Оценки периода. Время в мкс, частота в МГц, напряжение в мВ."""
import numpy as np
from functools import lru_cache

METHODS = ('fft', 'acf', 'cross', 'chi2')
NAMES = dict(fft='Фурье', acf='АКФ', cross='Переходы через ноль', chi2='Хи-квадрат')
BAND = (0.75, 2.50)


def load(path):
    a = np.loadtxt(path, delimiter=',', skiprows=1)
    if a.ndim != 2 or a.shape[1] != 2 or not np.isfinite(a).all():
        raise ValueError('Ожидаются два числовых столбца без пропусков.')
    t, y = a.T
    dt = t[1] - t[0]
    if dt <= 0 or not np.allclose(np.diff(t), dt, rtol=1e-6):
        raise ValueError('Нужна равномерная возрастающая сетка времени.')
    return t.copy(), y.copy(), float(dt)


def split_level(y):
    """Один разрыв, минимизирующий сумму квадратов внутри двух отрезков."""
    n = len(y)
    i = np.arange(n // 10, n - n // 10)
    s = np.cumsum(y - np.mean(y))[i - 1]
    return int(i[np.argmax(s**2 / (i * (n - i)))])


def remove_levels(y, k):
    z = y.copy()
    z[:k] -= z[:k].mean()
    z[k:] -= z[k:].mean()
    return z


def refine(x, score):
    j = int(np.argmax(score))
    if j == 0 or j == len(x) - 1:
        return x[j]
    a, b, c = score[j - 1:j + 2]
    q = a - 2*b + c
    return x[j] if q == 0 else x[j] + (x[1] - x[0]) * (a - c) / (2*q)


@lru_cache(maxsize=64)
def search_grid(n, dt, band):
    # Нулевое дополнение уплотняет сетку без добавления наблюдений.
    size = 1 << (16*n - 1).bit_length()
    df = 1 / (size * dt)
    ix = np.arange(int(np.ceil(band[0]/df)), int(np.floor(band[1]/df)) + 1)
    if len(ix) < 3:
        raise ValueError('Слишком узкая полоса для выбранной длины.')
    f = ix * df
    w = np.pi * f * dt
    # При центрированном времени столбцы sin и cos ортогональны.
    # Из cos вычитаем среднее, устраняя свободный член регрессии.
    c1 = np.sin(n*w) / np.sin(w)
    c2 = np.sin(2*n*w) / np.sin(2*w)
    cc = (n+c2)/2 - c1**2/n
    ss = (n-c2)/2
    return size, ix, f, np.exp(1j*(n-1)*w), cc, ss


def spectra(y, dt, band):
    """Фурье и независимый поиск минимума по всей сетке профиля χ²."""
    size, ix, f, shift, cc, ss = search_grid(len(y), dt, band)
    d = np.fft.rfft(y - y.mean(), size)[ix] * shift
    # SSE = sum((y-mean)^2) - выигрыш от регрессии на cos и sin.
    gain = d.real**2/cc + d.imag**2/ss
    return refine(f, abs(d)**2), refine(f, gain)


def autocov(z):
    n = len(z)
    d = np.fft.rfft(z - z.mean(), 1 << (2*n - 1).bit_length())
    c = np.fft.irfft(abs(d)**2)[:n]
    return c / max(c[0], 1e-30)


def contrast(r, dt, band):
    # Сопоставляем максимумы на целых и минимумы на полуцелых периодах.
    # Все кандидаты используют одно число пар лагов. Лаг 0 исключён.
    n = len(r)
    m = max(1, int(0.50 * n * dt * band[0]))
    step = 1 / (8*n*dt)
    f = np.linspace(*band, max(81, int(np.ceil((band[1]-band[0])/step))+1))
    def interp(a):
        j = a.astype(int)
        return r[j] + (a-j)*(r[j+1]-r[j])
    score = np.zeros(len(f))
    for lo in range(0, len(f), 1024):
        freq = f[lo:lo+1024]
        p = 1/(freq[:, None]*dt)
        lag = p * np.arange(1, m+1)
        score[lo:lo+len(freq)] = (interp(lag)-interp(lag-0.5*p)).mean(axis=1)
    return f, score


def crossings(y, dt, band):
    """Полосовой фильтр с отражением краёв, линейная интерполяция переходов вверх."""
    n = len(y)
    pad = min(n-1, int(round(2/dt)))
    z = np.pad(y-y.mean(), pad, mode='reflect')
    size = 1 << (4*len(z)-1).bit_length()
    f = np.fft.rfftfreq(size, dt)
    v = np.fft.rfft(z, size)
    v[(f < band[0]) | (f > band[1])] = 0
    u = np.fft.irfft(v, size)[pad:pad+n]
    j = np.flatnonzero((u[:-1] <= 0) & (u[1:] > 0))
    times = dt*(j - u[j]/(u[j+1]-u[j]))
    if len(times) < 2:
        return np.nan, times, u
    return (len(times)-1)/(times[-1]-times[0]), times, u


def model(t, y, f, intervals=False):
    """При заданной f оцениваем B, sin, cos. Фаза относится к t=0 файла."""
    if not np.isfinite(f) or f <= 0:
        return dict.fromkeys(['T','A','phi','B','r2','sigma'], np.nan)
    u = 2*np.pi*f*t
    s, c = np.sin(u), np.cos(u)
    # Нормальные уравнения 2 x 2 для центрированных столбцов.
    yc, sc, cc = y-y.mean(), s-s.mean(), c-c.mean()
    H = np.array([[np.sum(sc*sc), np.sum(sc*cc)], [np.sum(sc*cc), np.sum(cc*cc)]])
    a, b = np.linalg.solve(H, [np.sum(sc*yc), np.sum(cc*yc)])
    B = y.mean()-a*s.mean()-b*c.mean()
    amp, phi = np.hypot(a,b), np.arctan2(b,a)
    e = y-(B+a*s+b*c)
    ss = np.sum(e**2)
    sig = np.sqrt(ss/(len(t)-4))
    out = dict(T=1/f, A=amp, phi=phi, B=B, r2=1-ss/max(1.e-30,np.sum(yc**2)), sigma=sig)
    if intervals:
        # Локальная ковариация нелинейного МНК по (T,A,phi,B).
        J = np.column_stack((-2*np.pi*t*f**2*(a*c-b*s), (a*s+b*c)/amp,
                             a*c-b*s, np.ones(len(t))))
        cov = sig**2*np.linalg.inv(J.T@J)
        for key, delta in zip(['T','A','phi','B'], 1.96*np.sqrt(np.diag(cov))):
            out[key+'_lo'], out[key+'_hi'] = out[key]-delta, out[key]+delta
    return out


def evaluate(t, y, dt, band=BAND, details=False):
    if band[0]*len(y)*dt < 1.4 or band[1]*dt >= .5:
        raise ValueError('Проверьте длину ряда и границы частот.')
    ff, fc = spectra(y, dt, band)
    f, g = contrast(autocov(y), dt, band)
    fz = crossings(y, dt, band)[0]
    fs = dict(fft=ff, acf=refine(f,g), cross=fz, chi2=fc)
    return {k:model(t,y,v,intervals=details and k=='chi2') for k,v in fs.items()}


def fold(z, dt, period, bins=32):
    """Накопительные фазовые средние. Только полные периоды."""
    cycles = int(np.floor(len(z)*dt/period + 1e-9))
    idx = np.floor(np.arange(len(z))*dt/period*bins).astype(int)
    stop = cycles*bins
    count = np.bincount(idx, minlength=stop)[:stop].reshape(-1,bins).cumsum(0)
    sums = np.bincount(idx, weights=z, minlength=stop)[:stop].reshape(-1,bins).cumsum(0)
    if np.any(count==0):
        raise ValueError('Уменьшите число фазовых интервалов.')
    curves = sums/count
    pv = np.ptp(curves,axis=1)
    peak = abs(curves).max(axis=1)
    harmonic = 4*abs(np.fft.rfft(curves,axis=1)[:,1])/bins
    return curves, pv, peak, harmonic


def interval_stats(lo, hi):
    """Сводка интервалов. Мода — все компоненты максимального покрытия."""
    lo,hi = np.asarray(lo),np.asarray(hi)
    x = np.unique(np.r_[lo,hi])
    pts = np.sort(np.r_[x, (x[1:]+x[:-1])/2])
    counts = ((pts[:,None] >= lo) & (pts[:,None] <= hi)).sum(axis=1)
    ids = np.flatnonzero(counts==counts.max())
    modes = [[float(pts[v[0]]),float(pts[v[-1]])]
             for v in np.split(ids,np.where(np.diff(ids)>1)[0]+1)]
    order = np.argsort(lo+hi)
    mid = order[(len(order)-1)//2:len(order)//2+1]
    return dict(intersection=[max(lo),min(hi)] if max(lo)<=min(hi) else None,
                med_bounds=[np.median(lo),np.median(hi)],
                med_center=[lo[mid].mean(),hi[mid].mean()],
                depth=int(counts.max()), modes=modes)
