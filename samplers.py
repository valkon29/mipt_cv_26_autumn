"""Этап 2: собственные реализации сэмплеров, расписаний и подбора уровней шума.

Всё считается в переменных EDM:  x̃ = x_t / α_t,  σ = σ_t / α_t.
В этих переменных probability-flow ODE имеет вид dx̃/dσ = (x̃ − D(x̃; σ)) / σ = ε̂,
а VP-состояние восстанавливается как x_t = α(σ)·x̃,  α(σ) = 1/√(1+σ²).

Расписание — убывающий массив из N ненулевых σ (точки вызова модели), к нему
всегда дописывается финальный σ = 0. Стоимость (NFE, вызовы модели на картинку):
  DDIM, DPM-Solver++(2M) — N;   Heun (EDM) — 2N − 1 (последний шаг в σ=0 — Эйлер).
"""
import math
import time

import numpy as np
import torch
from scipy.interpolate import PchipInterpolator


# ============================================================================ модель
class EpsilonNet:
    """Обвязка ε-модели google/ddpm-cifar10-32 (развитие класса этапа 1).

    * eps(x_vp, t)          — «сырой» вызов UNet (t может быть дробным);
    * t_of_sigma(σ)         — непрерывный t(σ): линейная интерполяция log σ по сетке
                              обучения (ровно как EulerDiscreteScheduler._sigma_to_t);
    * eps_edm(x̃, σ)         — ε̂ в EDM-переменных: UNet(α(σ)·x̃, t(σ));
    * D(x̃, σ)               — EDM-денойзер x̃ − σ·ε̂ (= прогноз x0).
    Счётчик self.nfe считает вызовы модели (на батч, т.е. на изображение).
    """

    def __init__(self, unet, alphas_cumprod, device, t_mode="interp"):
        self.unet, self.device = unet, device
        acp = alphas_cumprod.double().cpu()
        self.sigmas_train = ((1 - acp) / acp).sqrt()            # σ_t, возрастает по t
        self.log_sigmas = self.sigmas_train.log().numpy()
        self.sigma_min = float(self.sigmas_train[0])
        self.sigma_max = float(self.sigmas_train[-1])
        self.t_mode = t_mode     # "interp" | "round" (как DPMSolverMultistep с karras)
        self.nfe = 0

    def t_of_sigma(self, sigma):
        ls = np.log(max(float(sigma), 1e-10))
        t = float(np.interp(ls, self.log_sigmas, np.arange(len(self.log_sigmas))))
        return round(t) if self.t_mode == "round" else t

    @torch.no_grad()
    def eps_edm(self, x, sigma):
        sigma = float(sigma)
        t = self.t_of_sigma(sigma)
        a = 1.0 / math.sqrt(1.0 + sigma ** 2)
        tt = torch.full((x.shape[0],), t, device=x.device, dtype=torch.float32)
        self.nfe += 1
        return self.unet(a * x, tt).sample

    def D(self, x, sigma):
        return x - float(sigma) * self.eps_edm(x, sigma)


# ======================================================================= расписания
def _t_to_sigma(model, t):
    return model.sigmas_train[torch.as_tensor(t, dtype=torch.long)].numpy()


def schedule(name, n, model, rho=7.0):
    """N ненулевых σ по убыванию. Стандартные расписания:
    leading / linspace / trailing — равномерная сетка по t (как timestep_spacing в Diffusers),
    karras — EDM, равномерно по σ^{1/ρ};  logsnr — равномерно по log σ (= по λ, DPM-Solver)."""
    T = len(model.sigmas_train)
    smin, smax = model.sigma_min, model.sigma_max
    if name == "leading":
        t = (np.arange(n) * (T // n))[::-1]
    elif name == "linspace":
        t = np.linspace(0, T - 1, n).round()[::-1]
    elif name == "trailing":
        t = (np.arange(T, 0, -T / n).round() - 1)
    elif name == "karras":
        r = np.linspace(0, 1, n)
        return (smax ** (1 / rho) + r * (smin ** (1 / rho) - smax ** (1 / rho))) ** rho
    elif name == "logsnr":
        return np.exp(np.linspace(np.log(smax), np.log(smin), n))
    else:
        raise ValueError(name)
    return _t_to_sigma(model, t.astype(np.int64).copy())


STD_SCHEDULES = ["leading", "linspace", "trailing", "karras", "logsnr"]


def resample_schedule(sigmas, n):
    """Перенос расписания на другое число точек: монотонная PCHIP-интерполяция
    log σ как функции доли пути u ∈ [0,1] (концы сохраняются)."""
    s = np.asarray(sigmas, dtype=np.float64)
    if len(s) == n:
        return s.copy()
    f = PchipInterpolator(np.linspace(0, 1, len(s)), np.log(s))
    return np.exp(f(np.linspace(0, 1, n)))


# ========================================================================= сэмплеры
def _with_zero(sigmas):
    return list(map(float, sigmas)) + [0.0]


def init_x(noise, sigma0):
    """VP-шум x_T = noise при σ_0  ⇒  x̃ = noise·√(1+σ_0²) (как в DDIM/Heun Diffusers)."""
    return noise * math.sqrt(1.0 + float(sigma0) ** 2)


@torch.no_grad()
def ddim(model, noise, sigmas, clip_x0=False, return_traj=False):
    """DDIM (η=0) = Эйлер для dx̃/dσ = ε̂.  Шаг: x̃' = x̂0 + σ'·ε̂.
    clip_x0 — как clip_sample в DDIMScheduler (обрезается x̂0, ε̂ не пересчитывается)."""
    s = _with_zero(sigmas)
    x = init_x(noise, s[0])
    traj = [x]
    for i in range(len(s) - 1):
        eps = model.eps_edm(x, s[i])
        x0 = x - s[i] * eps
        if clip_x0:
            x0 = x0.clamp(-1, 1)
        x = x0 + s[i + 1] * eps
        traj.append(x)
    return (x, traj) if return_traj else x


@torch.no_grad()
def dpmpp_2m(model, noise, sigmas, return_traj=False):
    """Многошаговый DPM-Solver++(2M) в x0-параметризации, λ = −log σ.
    x̃' = (σ'/σ)·x̃ + (1 − σ'/σ)·D̂,  D̂ = (1 + 1/(2r))·D_i − 1/(2r)·D_{i−1},  r = h_{i−1}/h_i.
    Первый шаг — 1-го порядка (нет истории), последний (в σ=0) — тоже 1-го порядка
    (как final_sigmas_type="zero" в Diffusers): x̃' = D_i."""
    s = _with_zero(sigmas)
    x = init_x(noise, s[0])
    traj = [x]
    d_prev, h_prev = None, None
    for i in range(len(s) - 1):
        d = model.D(x, s[i])
        if s[i + 1] == 0:
            x = d
        else:
            h = math.log(s[i] / s[i + 1])
            if d_prev is None:
                dd = d
            else:
                r = h_prev / h
                dd = (1 + 1 / (2 * r)) * d - (1 / (2 * r)) * d_prev
            x = (s[i + 1] / s[i]) * x + (1 - s[i + 1] / s[i]) * dd
            h_prev = h
        d_prev = d
        traj.append(x)
    return (x, traj) if return_traj else x


@torch.no_grad()
def heun(model, noise, sigmas, return_traj=False):
    """Heun по EDM (Karras et al. 2022, Alg. 1, без stochastic churn).
    Предиктор (Эйлер) + корректор (трапеция): 2 вызова на шаг, последний шаг в σ=0 — Эйлер."""
    s = _with_zero(sigmas)
    x = init_x(noise, s[0])
    traj = [x]
    for i in range(len(s) - 1):
        d = (x - model.D(x, s[i])) / s[i]
        x_e = x + (s[i + 1] - s[i]) * d
        if s[i + 1] == 0:
            x = x_e
        else:
            d2 = (x_e - model.D(x_e, s[i + 1])) / s[i + 1]
            x = x + (s[i + 1] - s[i]) * 0.5 * (d + d2)
        traj.append(x)
    return (x, traj) if return_traj else x


SAMPLERS = {"ddim": ddim, "dpmpp2m": dpmpp_2m, "heun": heun}


def nfe_of(sampler, n_sigmas):
    return 2 * n_sigmas - 1 if sampler == "heun" else n_sigmas


def n_sigmas_for_budget(sampler, nfe):
    """Сколько точек расписания влезает в бюджет NFE (Heun: 2N−1 ≤ NFE)."""
    return (nfe + 1) // 2 if sampler == "heun" else nfe


# ======================================================================= генерация
def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def generate(model, sampler, noise, sigmas, batch_size=250, **kw):
    """Генерация на CPU-тензоре шумов. Возвращает (картинки [-1,1] float CPU, NFE/картинку, сек)."""
    fn = SAMPLERS[sampler] if isinstance(sampler, str) else sampler
    out, nfe = [], None
    sync(model.device)
    t0 = time.perf_counter()
    for i in range(0, len(noise), batch_size):
        model.nfe = 0
        x = fn(model, noise[i:i + batch_size].to(model.device), sigmas, **kw)
        out.append(x.float().cpu())
        nfe = model.nfe
    sync(model.device)
    dt = time.perf_counter() - t0
    free_cache(model.device)
    return torch.cat(out), nfe, dt


def free_cache(device):
    """Вернуть закэшированную аллокатором память GPU (на 16 ГБ unified memory MPS-кэш
    иначе разрастается до >10 ГБ и система уходит в своп)."""
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def to_uint8(imgs):
    return ((imgs.clamp(-1, 1) + 1) / 2 * 255).round().to(torch.uint8)


def mse_uint8(a, b, per_image=False):
    """MSE в шкале [0,1] между uint8-изображениями (как на этапе 1)."""
    d = (a.float() / 255 - b.float() / 255) ** 2
    return d.flatten(1).mean(1) if per_image else d.mean().item()


# ========================================================== подбор уровней шума
def tune_schedule(loss_fn, sigmas_init, sigma_max, sigma_min_bound=1e-3,
                  n_sweeps=3, n_golden=8, tol=1e-3, log=print):
    """Покоординатный подбор уровней шума (опорных точек расписания).

    Параметры — log σ_0 … log σ_{N−1} (σ_N = 0 дописывается). σ_0 ограничен сверху σ_max:
    стартовать ниже σ_max (как leading-расписания) допустимо — шум тогда трактуется как
    состояние VP-процесса на уровне σ_0. Точки по очереди двигаются в интервале между
    соседями (порядок сохраняется автоматически), для каждой — золотое сечение по log σ
    на [log σ_{i+1}, log σ_{i−1}] с сохранением лучшей найденной точки. Проходы повторяются, пока относительное
    улучшение за проход > tol.  loss_fn(sigmas) -> float (MSE к референсу).
    Возвращает (sigmas, history), history — список (eval#, loss, sigmas)."""
    s = np.array(sigmas_init, dtype=np.float64)
    assert s[0] <= sigma_max * (1 + 1e-9)
    cache = {}
    hist = []

    def f(arr):
        key = tuple(np.round(np.log(arr), 6))
        if key not in cache:
            cache[key] = float(loss_fn(arr))
            hist.append((len(cache), cache[key], arr.copy()))
        return cache[key]

    best = f(s)
    log(f"  init loss={best:.4e}")
    gr = (math.sqrt(5) - 1) / 2
    for sweep in range(n_sweeps):
        start = best
        for i in range(len(s)):
            hi = math.log(s[i - 1]) if i > 0 else math.log(sigma_max)
            lo = math.log(s[i + 1]) if i + 1 < len(s) else math.log(sigma_min_bound)
            eps_gap = 1e-3 * (hi - lo)               # строго внутри: порядок сохраняется
            a, b = lo + eps_gap, hi - eps_gap

            def g(v):
                t = s.copy(); t[i] = math.exp(v)
                return f(t)

            c, d = b - gr * (b - a), a + gr * (b - a)
            fc, fd = g(c), g(d)
            for _ in range(n_golden - 2):
                if fc < fd:
                    b, d, fd = d, c, fc
                    c = b - gr * (b - a); fc = g(c)
                else:
                    a, c, fc = c, d, fd
                    d = a + gr * (b - a); fd = g(d)
            v_best, f_best = (c, fc) if fc < fd else (d, fd)
            if f_best < best:
                s[i], best = math.exp(v_best), f_best
        log(f"  sweep {sweep + 1}: loss={best:.4e}  evals={len(cache)}  "
            f"sigmas={np.array2string(s, precision=3)}")
        if (start - best) / start < tol:
            break
    return s, hist
