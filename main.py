import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(1)

# ============================================================
# ΡΥΘΜΙΣΕΙΣ ΚΑΙ ΒΟΗΘΗΤΙΚΕΣ ΣΥΝΑΡΤΗΣΕΙΣ
# ============================================================
g   = 1.1
phi = np.deg2rad(10)

K1 = 0.5*(1 + g*np.exp(-1j*phi))          # eq. (6)
K2 = 0.5*(1 - g*np.exp(+1j*phi))
w_d = -K2/np.conj(K1)                      # eq. (9)

levels = np.array([-3, -1, 1, 3])

def make_x(L, snr_db, T=None):
    """16-QAM + θόρυβος + I/Q imbalance.
    T=None: διάνυσμα L δειγμάτων. Αλλιώς πίνακας (T, L), μία γραμμή ανά δοκιμή."""
    shape = (L,) if T is None else (T, L)
    s = (levels[rng.integers(0, 4, shape)] + 1j*levels[rng.integers(0, 4, shape)])/np.sqrt(10)
    sigma_n2 = 10**(-snr_db/10)
    n = np.sqrt(sigma_n2/2)*(rng.standard_normal(shape) + 1j*rng.standard_normal(shape))
    z = s + n
    return K1*z + K2*np.conj(z)

def f_of_w(w, m31, m22, m40):                 # eq. (16)
    a = abs(w)**2
    return ((1 + 3*a)*m31
            + 3*w*(1 + a)*m22
            + w**2*(3 + a)*np.conj(m31)
            + w**3*np.conj(m40)
            + np.conj(w)*m40)

def fprime_of_w(w, m31, m22, m40):            # eq. (17)
    a = abs(w)**2
    return (3*(1 + 2*a)*m22
            + 3*np.conj(w)*m31
            + 3*w*(2 + a)*np.conj(m31)
            + 3*w**2*np.conj(m40))

def newton_block(X, n_iter=10):
    """4ης τάξης: μία εκτίμηση w ανά γραμμή του X."""
    m31 = np.mean(X**3*np.conj(X), axis=1)    # eq. (18)
    m22 = np.mean(abs(X)**4, axis=1)
    m40 = np.mean(X**4, axis=1)
    w = np.zeros(X.shape[0], dtype=complex)   # w0 = 0
    for k in range(n_iter):
        w = w - f_of_w(w, m31, m22, m40)/fprime_of_w(w, m31, m22, m40)
    return w

def second_order_block(X):
    """2ης τάξης (από το [5])."""
    m20 = np.mean(X**2, axis=1)
    m11 = np.mean(abs(X)**2, axis=1)
    return -m20/(m11 + np.sqrt(m11**2 - abs(m20)**2))

def irr_db(w_all):                             # eq. (22), ακριβής υπολογισμός
    w_all = np.asarray(w_all)
    num = np.mean(abs(K1 + w_all*np.conj(K2))**2)
    den = np.mean(abs(K2 + w_all*np.conj(K1))**2)
    return 10*np.log10(num/den)

def run_block(L, snr_db, n_trials, max_elems=2_000_000):
    """Τρέχει n_trials δοκιμές σε κομμάτια. Επιστρέφει τα w (4ης, 2ης τάξης)."""
    chunk = max(1, max_elems//L)
    w4, w2 = [], []
    done = 0
    while done < n_trials:
        T = min(chunk, n_trials - done)
        X = make_x(L, snr_db, T=T)
        w4.append(newton_block(X))
        w2.append(second_order_block(X))
        done += T
    return np.concatenate(w4), np.concatenate(w2)

def smooth(v, k=5):
    """Κινητός μέσος k σημείων (μόνο για την εμφάνιση)."""
    vp = np.pad(v, (k//2, k - 1 - k//2), mode='edge')
    return np.convolve(vp, np.ones(k)/k, mode='valid')

# ============================================================
# ΕΛΕΓΧΟΙ ΟΡΘΟΤΗΤΑΣ (μόνο prints)
# ============================================================
print("IRR εισόδου (dB):", 10*np.log10(abs(K1)**2/abs(K2)**2))
print("w_d =", w_d, " |w_d| =", abs(w_d))

L = 1_000_000
s = (levels[rng.integers(0, 4, L)] + 1j*levels[rng.integers(0, 4, L)])/np.sqrt(10)
print("16-QAM: E[s^3 s*] =", np.mean(s**3*np.conj(s)))
print("16-QAM: E[s^4]/E[|s|^2]^2 =", np.mean(s**4)/np.mean(abs(s)**2)**2)
x = make_x(L, 20)
print("με imbalance: E[x^3 x*] =", np.mean(x**3*np.conj(x)))

x = make_x(100000, 20)
m31 = np.mean(x**3*np.conj(x)); m22 = np.mean(abs(x)**4); m40 = np.mean(x**4)
w_test = 0.07 - 0.03j
y = x + w_test*np.conj(x)
print("f(w) άμεσα :", np.mean(y**3*np.conj(y)))
print("f(w) τύπος :", f_of_w(w_test, m31, m22, m40))

# ============================================================
# FIG. 1 (QPSK, g = 1.2, phi = 20 deg)
# ============================================================
g1, phi1 = 1.2, np.deg2rad(20)
K1b = 0.5*(1 + g1*np.exp(-1j*phi1))
K2b = 0.5*(1 - g1*np.exp(+1j*phi1))

L = 1_000_000
s = (rng.choice([-1, 1], L) + 1j*rng.choice([-1, 1], L))/np.sqrt(2)
xq = K1b*s + K2b*np.conj(s)
m31 = np.mean(xq**3*np.conj(xq)); m22 = np.mean(abs(xq)**4); m40 = np.mean(xq**4)

wd_b     = -K2b/np.conj(K1b)
w_mirror = -K1b/np.conj(K2b)

print("f(w_d)    =", abs(f_of_w(wd_b,     m31, m22, m40)))
print("f(mirror) =", abs(f_of_w(w_mirror, m31, m22, m40)))
print("f(0)      =", abs(f_of_w(0j,       m31, m22, m40)))

re = np.linspace(-10, 10, 801)
im = np.linspace(-10, 10, 801)
Re, Im = np.meshgrid(re, im)
F = np.abs(f_of_w(Re + 1j*Im, m31, m22, m40))

plt.figure(figsize=(6, 5.5))
plt.imshow(np.log10(F + 1e-6), extent=[-10, 10, -10, 10], origin='lower', cmap='gray')
plt.plot(wd_b.real, wd_b.imag, 'r+', markersize=12, label='w_d')
plt.plot(w_mirror.real, w_mirror.imag, 'rx', markersize=10, label='mirror')
plt.xlabel('Re(w)'); plt.ylabel('Im(w)'); plt.legend()
plt.title('Fig. 1: log10 |m_y(3,1)|'); plt.colorbar()
plt.show()

# ============================================================
# FIG. 2 αριστερά (IRR vs L, SNR = 20 dB)
# ============================================================
L_values = [10**2, 10**3, 10**4, 10**5, 10**6]
n_trials = [20000, 5000, 2000, 400, 150]

irr4_L, irr2_L = [], []
for L, nt in zip(L_values, n_trials):
    w4, w2 = run_block(L, 20, nt)
    irr4_L.append(irr_db(w4))
    irr2_L.append(irr_db(w2))
    print("L =", L, " 4th:", irr4_L[-1], " 2nd:", irr2_L[-1])

plt.figure()
plt.semilogx(L_values, irr2_L, 'b-',  label='2nd order algorithm')
plt.semilogx(L_values, irr4_L, 'k--', label='4th order algorithm')
plt.xlabel('Estimation block length L'); plt.ylabel('IRR [dB]')
plt.title('Fig. 2 (left): SNR = 20 dB')
plt.ylim(20, 70); plt.grid(True); plt.legend()
plt.show()

# ============================================================
# FIG. 2 δεξιά (IRR vs SNR, L = 10000)
# ============================================================
snr_values = np.arange(0, 55, 5)
L = 10000
nt = 3000

irr4_snr, irr2_snr = [], []
for snr in snr_values:
    w4, w2 = run_block(L, snr, nt)
    irr4_snr.append(irr_db(w4))
    irr2_snr.append(irr_db(w2))

plt.figure()
plt.plot(snr_values, irr2_snr, 'b-',  label='2nd order algorithm')
plt.plot(snr_values, irr4_snr, 'k--', label='4th order algorithm')
plt.xlabel('SNR [dB]'); plt.ylabel('IRR [dB]')
plt.title('Fig. 2 (right): L = 10000')
plt.ylim(43, 49); plt.grid(True); plt.legend()
plt.show()

# ============================================================
# FIG. 3 (adaptive αλγόριθμοι)
# ============================================================
def run_adaptive(mu2, mu4, N=100000, R=1000, snr_db=20, step=100):
    sigma_n = np.sqrt(10**(-snr_db/10)/2)
    w2 = np.zeros(R, dtype=complex)
    w4 = np.zeros(R, dtype=complex)
    mse2, mse4 = [], []
    for n in range(N):
        s = (levels[rng.integers(0, 4, R)] + 1j*levels[rng.integers(0, 4, R)])/np.sqrt(10)
        noise = sigma_n*(rng.standard_normal(R) + 1j*rng.standard_normal(R))
        z = s + noise
        x = K1*z + K2*np.conj(z)

        y2 = x + w2*np.conj(x)
        w2 = w2 - mu2*y2**2                       # 2ης τάξης

        y4 = x + w4*np.conj(x)
        w4 = w4 - mu4*y4**3*np.conj(y4)           # 4ης τάξης, eq. (21)

        if n % step == 0:
            mse2.append(np.mean(abs(w2 - w_d)**2))
            mse4.append(np.mean(abs(w4 - w_d)**2))
    mse2 = smooth(np.array(mse2)); mse4 = smooth(np.array(mse4))
    return -10*np.log10(mse2), -10*np.log10(mse4)   # IRR ≈ 1/MSE, eq. (22)

ratio = 0.83
mu2_list = [0.3e-4, 1e-4, 3e-4, 10e-4]

plt.figure()
for mu2 in mu2_list:
    c2, c4 = run_adaptive(mu2, ratio*mu2)
    it = np.arange(len(c2))*100
    plt.plot(it, c2, 'b-')
    plt.plot(it, c4, 'k--')
    print("mu2 =", mu2, " τελικό IRR 2nd:", np.mean(c2[-50:]), " 4th:", np.mean(c4[-50:]))
plt.plot([], [], 'k--', label='4th order algorithm')
plt.plot([], [], 'b-',  label='2nd order algorithm')
plt.xlabel('Iteration number'); plt.ylabel('IRR [dB]')
plt.title('Fig. 3: ensemble-averaged IRR (SNR = 20 dB)')
plt.ylim(20, 55); plt.grid(True); plt.legend(loc='lower right')
plt.show()