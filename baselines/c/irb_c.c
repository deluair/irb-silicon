/*
 * Matched Scalar-C Baseline for BCBS CRE31 IRB / ASRF Credit Risk Engine.
 *
 * Compiled with: clang -O3 -fno-tree-vectorize -fno-slp-vectorize
 * Implements the EXACT same binary format (IRB1/IRBO/IRBM), validation & exit
 * codes (0..7), timer boundaries (CNTVCT_EL0/CNTFRQ_EL0 with portable fallback),
 * and Cody/Acklam-Halley FP64 math as dist/irb_arm64.
 */

#include <fcntl.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if !defined(__aarch64__)
#include <time.h>
#endif

#define MAGIC_IN    0x31425249u
#define MAGIC_OUT   0x4F425249u
#define MAGIC_PROBE 0x4D425249u
#define VERSION     1u
#define MAX_EXPOSURES 16000000ULL
#define MAX_SCENARIOS 1024u

static inline uint64_t read_ticks(void) {
#if defined(__aarch64__)
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v) :: "memory");
    return v;
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
#endif
}

static inline uint64_t read_freq(void) {
#if defined(__aarch64__)
    uint64_t f;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
#else
    return 1000000000ULL;
#endif
}

static inline int is_finite_f64(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return ((bits >> 52) & 0x7FFULL) != 0x7FFULL;
}

/* Exact matched Cody-Waite exp(x) */
static inline double s_exp(double x) {
    if (x < -708.3964185322641) return 0.0;
    const double LN2_HI = 0.693147180369123816490;
    const double LN2_LO = 1.90821492927058770002e-10;
    const double INV_LN2 = 1.44269504088896340736;
    double kf = rint(x * INV_LN2);
    double r = (x - kf * LN2_HI) - kf * LN2_LO;
    double p = 1.0 / 6227020800.0;
    p = fma(p, r, 1.0 / 479001600.0);
    p = fma(p, r, 1.0 / 39916800.0);
    p = fma(p, r, 1.0 / 3628800.0);
    p = fma(p, r, 1.0 / 362880.0);
    p = fma(p, r, 1.0 / 40320.0);
    p = fma(p, r, 1.0 / 5040.0);
    p = fma(p, r, 1.0 / 720.0);
    p = fma(p, r, 1.0 / 120.0);
    p = fma(p, r, 1.0 / 24.0);
    p = fma(p, r, 1.0 / 6.0);
    p = fma(p, r, 0.5);
    p = fma(p, r, 1.0);
    p = fma(p, r, 1.0);
    int64_t ki = (int64_t)kf;
    uint64_t sc_bits = (uint64_t)(ki + 1023) << 52;
    double sc;
    memcpy(&sc, &sc_bits, sizeof(sc));
    return p * sc;
}

/* Exact matched degree-19 odd polynomial ln(x) */
static inline double s_log(double x) {
    const double LN2_HI = 0.693147180369123816490;
    const double LN2_LO = 1.90821492927058770002e-10;
    const double SQRT2 = 1.41421356237309504880;
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    int64_t e = (int64_t)((bits >> 52) & 0x7FFULL) - 1023;
    uint64_t mb = (bits & 0x000FFFFFFFFFFFFFULL) | (1023ULL << 52);
    double m;
    memcpy(&m, &mb, sizeof(m));
    if (m >= SQRT2) {
        m *= 0.5;
        e += 1;
    }
    double u = (m - 1.0) / (m + 1.0);
    double u2 = u * u;
    double p = 1.0 / 19.0;
    p = fma(p, u2, 1.0 / 17.0);
    p = fma(p, u2, 1.0 / 15.0);
    p = fma(p, u2, 1.0 / 13.0);
    p = fma(p, u2, 1.0 / 11.0);
    p = fma(p, u2, 1.0 / 9.0);
    p = fma(p, u2, 1.0 / 7.0);
    p = fma(p, u2, 1.0 / 5.0);
    p = fma(p, u2, 1.0 / 3.0);
    p = fma(p, u2, 1.0);
    double ef = (double)e;
    return fma(ef, LN2_HI, fma(ef, LN2_LO, 2.0 * u * p));
}

static inline double s_erf_small(double x) {
    double x2 = x * x;
    double num = 1.85777706184603153e-01;
    num = fma(num, x2, 3.16112374387056560e00);
    num = fma(num, x2, 1.13864154151050156e02);
    num = fma(num, x2, 3.77485237685302021e02);
    num = fma(num, x2, 3.20937758913846947e03);
    double den = x2 + 2.36012909523441209e01;
    den = fma(den, x2, 2.44024637934444173e02);
    den = fma(den, x2, 1.28261652607737228e03);
    den = fma(den, x2, 2.84423683343917062e03);
    return x * (num / den);
}

static inline double s_erfc_pos(double x) {
    if (x <= 0.46875) {
        return 1.0 - s_erf_small(x);
    } else if (x <= 4.0) {
        double num = 2.15311535474403846e-08;
        num = fma(num, x, 5.64188496988670089e-01);
        num = fma(num, x, 8.88314979438837594e00);
        num = fma(num, x, 6.61191906371416295e01);
        num = fma(num, x, 2.98635138197400131e02);
        num = fma(num, x, 8.81952221241769090e02);
        num = fma(num, x, 1.71204761263407058e03);
        num = fma(num, x, 2.05107837782607147e03);
        num = fma(num, x, 1.23033935479799725e03);
        double den = x + 1.57449261107098347e01;
        den = fma(den, x, 1.17693950891312499e02);
        den = fma(den, x, 5.37181101862009858e02);
        den = fma(den, x, 1.62138957456669019e03);
        den = fma(den, x, 3.29079923573345963e03);
        den = fma(den, x, 4.36261909014324716e03);
        den = fma(den, x, 3.43936767414372164e03);
        den = fma(den, x, 1.23033935480374942e03);
        double ysq = trunc(x * 16.0) * 0.0625;
        double del_x = (x - ysq) * (x + ysq);
        return s_exp(-ysq * ysq) * s_exp(-del_x) * (num / den);
    } else {
        if (x > 26.5) return 0.0;
        double z = 1.0 / (x * x);
        double num = 1.63153871373020978e-02;
        num = fma(num, z, 3.05326634961232344e-01);
        num = fma(num, z, 3.60344899949804439e-01);
        num = fma(num, z, 1.25781726111229246e-01);
        num = fma(num, z, 1.60837851487422766e-02);
        num = fma(num, z, 6.58749161529837803e-04);
        double den = z + 2.56852019228982242e00;
        den = fma(den, z, 1.87295284992346047e00);
        den = fma(den, z, 5.27905102951428412e-01);
        den = fma(den, z, 6.05183413124413191e-02);
        den = fma(den, z, 2.33520497626869185e-03);
        double ysq = trunc(x * 16.0) * 0.0625;
        double del_x = (x - ysq) * (x + ysq);
        return s_exp(-ysq * ysq) * s_exp(-del_x) * (0.56418958354775628695 - z * (num / den)) / x;
    }
}

static inline double s_phi(double z) {
    const double INV_SQRT2 = 0.70710678118654752440;
    double x = fabs(z) * INV_SQRT2;
    if (x <= 0.46875) {
        return 0.5 + 0.5 * s_erf_small(z * INV_SQRT2);
    }
    double ec = s_erfc_pos(x);
    return z >= 0.0 ? (1.0 - 0.5 * ec) : (0.5 * ec);
}

static inline double s_phi_inv(double p) {
    const double INV_SQRT2 = 0.70710678118654752440;
    const double INV_SQRT2PI = 0.39894228040143267794;
    int flip = p > 0.5;
    double q = flip ? (1.0 - p) : p;
    double z;
    if (q < 0.02425) {
        double t = sqrt(-2.0 * s_log(q));
        double num = -7.784894002430293e-03;
        num = fma(num, t, -3.223964580411365e-01);
        num = fma(num, t, -2.400758277161838e+00);
        num = fma(num, t, -2.549732539343734e+00);
        num = fma(num, t,  4.374664141464968e+00);
        num = fma(num, t,  2.938163982698783e+00);
        double den = 7.784695709041462e-03;
        den = fma(den, t, 3.224671290700398e-01);
        den = fma(den, t, 2.445134137142996e+00);
        den = fma(den, t, 3.754408661907416e+00);
        den = fma(den, t, 1.0);
        z = num / den;
    } else {
        double r = q - 0.5;
        double r2 = r * r;
        double num = -3.969683028665376e+01;
        num = fma(num, r2,  2.209460984245205e+02);
        num = fma(num, r2, -2.759285104469687e+02);
        num = fma(num, r2,  1.383577518672690e+02);
        num = fma(num, r2, -3.066479806614716e+01);
        num = fma(num, r2,  2.506628277459239e+00);
        double den = -5.447609879822406e+01;
        den = fma(den, r2,  1.615858368580409e+02);
        den = fma(den, r2, -1.556989798598866e+02);
        den = fma(den, r2,  6.680131188771972e+01);
        den = fma(den, r2, -1.328068155288572e+01);
        den = fma(den, r2,  1.0);
        z = (num * r) / den;
    }
    double x_abs = -z * INV_SQRT2;
    double err = (x_abs <= 0.46875)
        ? (0.5 * s_erf_small(z * INV_SQRT2) - (q - 0.5))
        : (0.5 * s_erfc_pos(x_abs) - q);
    double z_hi = trunc(z * 16.0) * 0.0625;
    double z_lo = z - z_hi;
    double pdf = INV_SQRT2PI * s_exp(-0.5 * z_hi * z_hi) * s_exp(-0.5 * z_lo * (z + z_hi));
    double u = err / pdf;
    z = z - u / (1.0 + 0.5 * z * u);
    return flip ? -z : z;
}

static inline int open_output_safe(
    const char *out_path,
    const struct stat *st_in,
    size_t out_size,
    int *out_fd_p,
    uint8_t **out_base_p
) {
    int out_fd = open(out_path, O_RDWR | O_CREAT, 0644);
    if (out_fd < 0) return 7;
    struct stat st_out;
    if (fstat(out_fd, &st_out) != 0) {
        close(out_fd);
        return 7;
    }
    if (st_in->st_dev == st_out.st_dev && st_in->st_ino == st_out.st_ino) {
        close(out_fd);
        return 3;
    }
    if (ftruncate(out_fd, 0) != 0 || ftruncate(out_fd, (off_t)out_size) != 0) {
        close(out_fd);
        return 7;
    }
    uint8_t *out_base = mmap(NULL, out_size, PROT_READ | PROT_WRITE, MAP_SHARED, out_fd, 0);
    if (out_base == MAP_FAILED) {
        close(out_fd);
        return 7;
    }
    *out_fd_p = out_fd;
    *out_base_p = out_base;
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 3) return 1;

    int in_fd = open(argv[1], O_RDONLY);
    if (in_fd < 0) return 2;

    struct stat st_in;
    if (fstat(in_fd, &st_in) != 0) { close(in_fd); return 2; }
    if (st_in.st_size < 64) { close(in_fd); return 4; }

    size_t in_size = (size_t)st_in.st_size;
    const uint8_t *in_base = mmap(NULL, in_size, PROT_READ, MAP_PRIVATE, in_fd, 0);
    if (in_base == MAP_FAILED) { close(in_fd); return 2; }

    uint32_t magic, version;
    memcpy(&magic, in_base, 4);
    memcpy(&version, in_base + 4, 4);
    if (version != VERSION) return 4;

    if (magic == MAGIC_PROBE) {
        uint64_t n;
        memcpy(&n, in_base + 8, 8);
        if (n == 0 || n > MAX_EXPOSURES) return 4;
        if (64ULL + n * 32ULL != (uint64_t)in_size) return 4;
        const double *in_d = (const double *)(in_base + 64);
        for (uint64_t i = 0; i < 4 * n; i++) {
            if (!is_finite_f64(in_d[i])) return 5;
        }
        const double *z_in = in_d;
        const double *p_in = in_d + n;
        const double *xe_in = in_d + 2 * n;
        const double *xl_in = in_d + 3 * n;
        for (uint64_t i = 0; i < n; i++) {
            if (p_in[i] < DBL_MIN || p_in[i] >= 1.0 || xe_in[i] > 709.0 || xl_in[i] < DBL_MIN) return 6;
        }
        int out_fd = -1;
        uint8_t *out_base = NULL;
        int orc = open_output_safe(argv[2], &st_in, in_size, &out_fd, &out_base);
        if (orc != 0) {
            munmap((void *)in_base, in_size);
            close(in_fd);
            return orc;
        }
        double *out_d = (double *)(out_base + 64);
        double *o_phi = out_d, *o_pinv = out_d + n, *o_exp = out_d + 2 * n, *o_log = out_d + 3 * n;

        uint64_t t0 = read_ticks();
        for (uint64_t i = 0; i < n; i++) {
            o_phi[i] = s_phi(z_in[i]);
            o_pinv[i] = s_phi_inv(p_in[i]);
            o_exp[i] = s_exp(xe_in[i]);
            o_log[i] = s_log(xl_in[i]);
        }
        uint64_t t1 = read_ticks();
        uint64_t dt = t1 - t0, fq = read_freq();
        memset(out_base, 0, 64);
        memcpy(out_base, &magic, 4);
        memcpy(out_base + 4, &version, 4);
        memcpy(out_base + 8, &n, 8);
        memcpy(out_base + 16, &dt, 8);
        memcpy(out_base + 24, &fq, 8);
        munmap(out_base, in_size); close(out_fd);
        munmap((void *)in_base, in_size); close(in_fd);
        return 0;
    }

    if (magic != MAGIC_IN) return 4;

    uint64_t n;
    uint32_t s, flags;
    double confidence, floor_pct;
    memcpy(&n, in_base + 8, 8);
    memcpy(&s, in_base + 16, 4);
    memcpy(&flags, in_base + 20, 4);
    memcpy(&confidence, in_base + 24, 8);
    memcpy(&floor_pct, in_base + 32, 8);

    if (n == 0 || n > MAX_EXPOSURES) return 4;
    if (s == 0 || s > MAX_SCENARIOS) return 4;
    if ((flags & ~0xFu) != 0u) return 4;
    if ((flags & 0x2u) != 0u && (flags & 0x1u) == 0u) return 4;
    if (!is_finite_f64(confidence) || confidence < 0.5 || confidence >= 1.0) return 4;
    if (!is_finite_f64(floor_pct) || floor_pct < 0.0 || floor_pct > 1.0) return 4;
    uint64_t exp_in = 64ULL + (uint64_t)s * 24ULL + n * 56ULL;
    if (exp_in != (uint64_t)in_size) return 4;

    const double *all_d = (const double *)(in_base + 64);
    uint64_t total_d = 3ULL * s + 6ULL * n;
    for (uint64_t i = 0; i < total_d; i++) {
        if (!is_finite_f64(all_d[i])) return 5;
    }

    const double *pd_mult = all_d;
    const double *lgd_mult = pd_mult + s;
    const double *lgd_add = lgd_mult + s;
    for (uint32_t j = 0; j < s; j++) {
        if (pd_mult[j] <= 0.0 || lgd_mult[j] < 0.0 || lgd_add[j] < 0.0) return 6;
    }

    const double *pd_arr = lgd_add + s;
    const double *lgd_arr = pd_arr + n;
    const double *ead_arr = lgd_arr + n;
    const double *m_arr = ead_arr + n;
    const double *s_arr = m_arr + n;
    const double *sa_arr = s_arr + n;
    const uint64_t *cls_arr = (const uint64_t *)(sa_arr + n);

    for (uint64_t i = 0; i < n; i++) {
        if (pd_arr[i] <= 0.0 || pd_arr[i] >= 1.0) return 6;
        if (lgd_arr[i] < 0.0 || lgd_arr[i] > 1.0) return 6;
        if (ead_arr[i] < 0.0) return 6;
        if (m_arr[i] < 1.0 || m_arr[i] > 5.0) return 6;
        if (s_arr[i] < 0.0 || sa_arr[i] < 0.0) return 6;
        if (cls_arr[i] > 5ULL) return 6;
    }

    int summary_only = (flags & 0x8u) != 0;
    size_t out_size = (size_t)(64ULL + (uint64_t)s * 40ULL + (summary_only ? 0ULL : n * 32ULL));
    int out_fd = -1;
    uint8_t *out_base = NULL;
    int orc = open_output_safe(argv[2], &st_in, out_size, &out_fd, &out_base);
    if (orc != 0) {
        munmap((void *)in_base, in_size);
        close(in_fd);
        return orc;
    }

    double *scen_out = (double *)(out_base + 64);
    double *out_R = NULL, *out_K = NULL, *out_EL = NULL, *out_RWA = NULL;
    if (!summary_only) {
        out_R = (double *)(out_base + 64 + (size_t)s * 40);
        out_K = out_R + n;
        out_EL = out_K + n;
        out_RWA = out_EL + n;
    }

    const double INV_1ME50 = 1.0 / (1.0 - exp(-50.0));
    const double INV_1ME35 = 1.0 / (1.0 - exp(-35.0));
    const double scale_12_5 = (flags & 0x4u) ? (12.5 * 1.06) : 12.5;
    const int apply_floors = (flags & 0x1u) != 0;
    const int legacy_3bp = (flags & 0x2u) != 0;
    static const double LGD_FL[6] = {0.25, 0.25, 0.25, 0.05, 0.50, 0.30};

    uint64_t t0 = read_ticks();
    double phi_inv_a = s_phi_inv(confidence);

    double total_ead = 0.0, total_sa_rwa = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        total_ead += ead_arr[i];
        total_sa_rwa += ead_arr[i] * sa_arr[i];
    }

    int domain_err = 0;
    for (uint32_t si = 0; si < s; si++) {
        double pm = pd_mult[si], lm = lgd_mult[si], la = lgd_add[si];
        double tot_el = 0.0, tot_irb = 0.0;
        int write_exp = (si == 0 && !summary_only);

        for (uint64_t i = 0; i < n; i++) {
            uint64_t cls = cls_arr[i];
            double pd = pd_arr[i] * pm;
            if (pd > 1.0 - 1e-12) pd = 1.0 - 1e-12;
            double lgd = lgd_arr[i] * lm + la;
            if (lgd > 1.0) lgd = 1.0;

            if (apply_floors) {
                double pf = legacy_3bp ? 0.0003 : (cls == 4ULL ? 0.0010 : 0.0005);
                if (pd < pf) pd = pf;
                double lf = LGD_FL[cls];
                if (lgd < lf) lgd = lf;
            }
            if (pd < DBL_MIN) {
                domain_err = 1;
                pd = DBL_MIN;
            }

            double R, mat;
            if (cls <= 2ULL) {
                double f50 = (1.0 - s_exp(-50.0 * pd)) * INV_1ME50;
                R = 0.12 * f50 + 0.24 * (1.0 - f50);
                if (cls == 1ULL) {
                    double sv = s_arr[i];
                    if (sv < 5.0) sv = 5.0;
                    if (sv > 50.0) sv = 50.0;
                    R -= 0.04 * (1.0 - (sv - 5.0) / 45.0);
                } else if (cls == 2ULL) {
                    R *= 1.25;
                }
                double b = 0.11852 - 0.05478 * s_log(pd);
                b = b * b;
                double mat_den = 1.0 - 1.5 * b;
                if (!(mat_den > 0.0)) {
                    domain_err = 1;
                    mat = 1.0;
                } else {
                    mat = (1.0 + (m_arr[i] - 2.5) * b) / mat_den;
                }
            } else if (cls == 3ULL) {
                R = 0.15;
                mat = 1.0;
            } else if (cls == 4ULL) {
                R = 0.04;
                mat = 1.0;
            } else {
                double f35 = (1.0 - s_exp(-35.0 * pd)) * INV_1ME35;
                R = 0.03 * f35 + 0.16 * (1.0 - f35);
                mat = 1.0;
            }

            double z = (s_phi_inv(pd) + sqrt(R) * phi_inv_a) / sqrt(1.0 - R);
            double K = (lgd * s_phi(z) - pd * lgd) * mat;
            if (!(K >= 0.0 && K <= DBL_MAX)) {
                domain_err = 1;
            }
            double ead = ead_arr[i];
            double el = pd * lgd * ead;
            double rwa = scale_12_5 * K * ead;

            tot_el += el;
            tot_irb += rwa;
            if (write_exp) {
                out_R[i] = R;
                out_K[i] = K;
                out_EL[i] = el;
                out_RWA[i] = rwa;
            }
        }
        double floored = floor_pct * total_sa_rwa;
        if (tot_irb > floored) floored = tot_irb;
        if (domain_err ||
            !is_finite_f64(total_ead) || !is_finite_f64(tot_el) ||
            !is_finite_f64(tot_irb) || !is_finite_f64(total_sa_rwa) ||
            !is_finite_f64(floored)) {
            munmap(out_base, out_size); close(out_fd);
            munmap((void *)in_base, in_size); close(in_fd);
            return 6;
        }
        scen_out[si * 5 + 0] = total_ead;
        scen_out[si * 5 + 1] = tot_el;
        scen_out[si * 5 + 2] = tot_irb;
        scen_out[si * 5 + 3] = total_sa_rwa;
        scen_out[si * 5 + 4] = floored;
    }
    uint64_t t1 = read_ticks();
    uint64_t dt = t1 - t0, fq = read_freq();
    uint32_t out_magic = MAGIC_OUT;
    uint64_t per_exp = summary_only ? 0ULL : n;
    uint64_t zero = 0ULL;
    memcpy(out_base + 0, &out_magic, 4);
    memcpy(out_base + 4, &version, 4);
    memcpy(out_base + 8, &n, 8);
    memcpy(out_base + 16, &s, 4);
    memcpy(out_base + 20, &flags, 4);
    memcpy(out_base + 24, &dt, 8);
    memcpy(out_base + 32, &fq, 8);
    memcpy(out_base + 40, &phi_inv_a, 8);
    memcpy(out_base + 48, &per_exp, 8);
    memcpy(out_base + 56, &zero, 8);

    munmap(out_base, out_size); close(out_fd);
    munmap((void *)in_base, in_size); close(in_fd);
    return 0;
}
