/*
 * Matched NEON-C Baseline for BCBS CRE31 IRB / ASRF Credit Risk Engine.
 *
 * Compiled with: clang -O3 -mcpu=native
 * Uses explicit ARM64 NEON float64x2_t intrinsics implementing the EXACT same
 * binary format (IRB1/IRBO/IRBM), validation & exit codes (0..7), timer
 * boundaries (CNTVCT_EL0/CNTFRQ_EL0), and Cody/Acklam-Halley FP64 math as
 * dist/irb_arm64.
 */

#include <arm_neon.h>
#include <fcntl.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define MAGIC_IN    0x31425249u
#define MAGIC_OUT   0x4F425249u
#define MAGIC_PROBE 0x4D425249u
#define VERSION     1u
#define MAX_EXPOSURES 16000000ULL
#define MAX_SCENARIOS 1024u

static inline uint64_t read_ticks(void) {
    uint64_t v;
    __asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(v) :: "memory");
    return v;
}

static inline uint64_t read_freq(void) {
    uint64_t f;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(f));
    return f;
}

static inline int is_finite_f64(double x) {
    uint64_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return ((bits >> 52) & 0x7FFULL) != 0x7FFULL;
}

static inline float64x2_t v_exp(float64x2_t x) {
    const float64x2_t xmin = vdupq_n_f64(-708.3964185322641);
    uint64x2_t ok = vcgeq_f64(x, xmin);
    x = vmaxq_f64(x, xmin);
    float64x2_t k = vrndnq_f64(vmulq_f64(x, vdupq_n_f64(1.44269504088896340736)));
    float64x2_t r = vfmsq_f64(x, k, vdupq_n_f64(0.693147180369123816490));
    r = vfmsq_f64(r, k, vdupq_n_f64(1.90821492927058770002e-10));
    float64x2_t p = vdupq_n_f64(1.0 / 6227020800.0);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 479001600.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 39916800.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 3628800.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 362880.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 40320.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 5040.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 720.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 120.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 24.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 6.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(0.5), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0), p, r);
    p = vfmaq_f64(vdupq_n_f64(1.0), p, r);
    int64x2_t ki = vcvtq_s64_f64(k);
    uint64x2_t sc = vshlq_n_u64(vreinterpretq_u64_s64(vaddq_s64(ki, vdupq_n_s64(1023))), 52);
    float64x2_t res = vmulq_f64(p, vreinterpretq_f64_u64(sc));
    return vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(res), ok));
}

static inline float64x2_t v_log(float64x2_t x) {
    uint64x2_t xb = vreinterpretq_u64_f64(x);
    int64x2_t e = vsubq_s64(vreinterpretq_s64_u64(vshrq_n_u64(xb, 52)), vdupq_n_s64(1023));
    uint64x2_t mb = vorrq_u64(vandq_u64(xb, vdupq_n_u64(0x000FFFFFFFFFFFFFULL)),
                              vdupq_n_u64(1023ULL << 52));
    float64x2_t m = vreinterpretq_f64_u64(mb);
    uint64x2_t gt = vcgeq_f64(m, vdupq_n_f64(1.41421356237309504880));
    m = vbslq_f64(gt, vmulq_f64(m, vdupq_n_f64(0.5)), m);
    e = vsubq_s64(e, vreinterpretq_s64_u64(gt));
    float64x2_t one = vdupq_n_f64(1.0);
    float64x2_t u = vdivq_f64(vsubq_f64(m, one), vaddq_f64(m, one));
    float64x2_t u2 = vmulq_f64(u, u);
    float64x2_t p = vdupq_n_f64(1.0 / 19.0);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 17.0), p, u2);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 15.0), p, u2);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 13.0), p, u2);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 11.0), p, u2);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 9.0), p, u2);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 7.0), p, u2);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 5.0), p, u2);
    p = vfmaq_f64(vdupq_n_f64(1.0 / 3.0), p, u2);
    p = vfmaq_f64(one, p, u2);
    float64x2_t ef = vcvtq_f64_s64(e);
    float64x2_t res = vmulq_f64(vmulq_f64(u, vdupq_n_f64(2.0)), p);
    res = vfmaq_f64(res, ef, vdupq_n_f64(1.90821492927058770002e-10));
    res = vfmaq_f64(res, ef, vdupq_n_f64(0.693147180369123816490));
    return res;
}

static inline float64x2_t v_erf_small(float64x2_t x) {
    float64x2_t x2 = vmulq_f64(x, x);
    float64x2_t num = vdupq_n_f64(1.85777706184603153e-01);
    num = vfmaq_f64(vdupq_n_f64(3.16112374387056560e00), num, x2);
    num = vfmaq_f64(vdupq_n_f64(1.13864154151050156e02), num, x2);
    num = vfmaq_f64(vdupq_n_f64(3.77485237685302021e02), num, x2);
    num = vfmaq_f64(vdupq_n_f64(3.20937758913846947e03), num, x2);
    float64x2_t den = vaddq_f64(x2, vdupq_n_f64(2.36012909523441209e01));
    den = vfmaq_f64(vdupq_n_f64(2.44024637934444173e02), den, x2);
    den = vfmaq_f64(vdupq_n_f64(1.28261652607737228e03), den, x2);
    den = vfmaq_f64(vdupq_n_f64(2.84423683343917062e03), den, x2);
    return vmulq_f64(x, vdivq_f64(num, den));
}

static inline float64x2_t v_erfc_r2(float64x2_t x) {
    float64x2_t num = vdupq_n_f64(2.15311535474403846e-08);
    num = vfmaq_f64(vdupq_n_f64(5.64188496988670089e-01), num, x);
    num = vfmaq_f64(vdupq_n_f64(8.88314979438837594e00), num, x);
    num = vfmaq_f64(vdupq_n_f64(6.61191906371416295e01), num, x);
    num = vfmaq_f64(vdupq_n_f64(2.98635138197400131e02), num, x);
    num = vfmaq_f64(vdupq_n_f64(8.81952221241769090e02), num, x);
    num = vfmaq_f64(vdupq_n_f64(1.71204761263407058e03), num, x);
    num = vfmaq_f64(vdupq_n_f64(2.05107837782607147e03), num, x);
    num = vfmaq_f64(vdupq_n_f64(1.23033935479799725e03), num, x);
    float64x2_t den = vaddq_f64(x, vdupq_n_f64(1.57449261107098347e01));
    den = vfmaq_f64(vdupq_n_f64(1.17693950891312499e02), den, x);
    den = vfmaq_f64(vdupq_n_f64(5.37181101862009858e02), den, x);
    den = vfmaq_f64(vdupq_n_f64(1.62138957456669019e03), den, x);
    den = vfmaq_f64(vdupq_n_f64(3.29079923573345963e03), den, x);
    den = vfmaq_f64(vdupq_n_f64(4.36261909014324716e03), den, x);
    den = vfmaq_f64(vdupq_n_f64(3.43936767414372164e03), den, x);
    den = vfmaq_f64(vdupq_n_f64(1.23033935480374942e03), den, x);
    float64x2_t ysq = vmulq_f64(vrndq_f64(vmulq_f64(x, vdupq_n_f64(16.0))), vdupq_n_f64(0.0625));
    float64x2_t del_x = vmulq_f64(vsubq_f64(x, ysq), vaddq_f64(x, ysq));
    return vmulq_f64(vmulq_f64(v_exp(vnegq_f64(vmulq_f64(ysq, ysq))), v_exp(vnegq_f64(del_x))),
                     vdivq_f64(num, den));
}

static inline float64x2_t v_erfc_r3(float64x2_t x) {
    float64x2_t z = vdivq_f64(vdupq_n_f64(1.0), vmulq_f64(x, x));
    float64x2_t num = vdupq_n_f64(1.63153871373020978e-02);
    num = vfmaq_f64(vdupq_n_f64(3.05326634961232344e-01), num, z);
    num = vfmaq_f64(vdupq_n_f64(3.60344899949804439e-01), num, z);
    num = vfmaq_f64(vdupq_n_f64(1.25781726111229246e-01), num, z);
    num = vfmaq_f64(vdupq_n_f64(1.60837851487422766e-02), num, z);
    num = vfmaq_f64(vdupq_n_f64(6.58749161529837803e-04), num, z);
    float64x2_t den = vaddq_f64(z, vdupq_n_f64(2.56852019228982242e00));
    den = vfmaq_f64(vdupq_n_f64(1.87295284992346047e00), den, z);
    den = vfmaq_f64(vdupq_n_f64(5.27905102951428412e-01), den, z);
    den = vfmaq_f64(vdupq_n_f64(6.05183413124413191e-02), den, z);
    den = vfmaq_f64(vdupq_n_f64(2.33520497626869185e-03), den, z);
    float64x2_t base = vdivq_f64(vfmsq_f64(vdupq_n_f64(0.56418958354775628695), z, vdivq_f64(num, den)), x);
    uint64x2_t ok = vcleq_f64(x, vdupq_n_f64(26.5));
    base = vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(base), ok));
    float64x2_t ysq = vmulq_f64(vrndq_f64(vmulq_f64(x, vdupq_n_f64(16.0))), vdupq_n_f64(0.0625));
    float64x2_t del_x = vmulq_f64(vsubq_f64(x, ysq), vaddq_f64(x, ysq));
    return vmulq_f64(vmulq_f64(v_exp(vnegq_f64(vmulq_f64(ysq, ysq))), v_exp(vnegq_f64(del_x))), base);
}

static inline float64x2_t v_erfc_pos(float64x2_t x) {
    uint64x2_t m1 = vcleq_f64(x, vdupq_n_f64(0.46875));
    uint64x2_t m3 = vcgtq_f64(x, vdupq_n_f64(4.0));
    uint64x2_t m13 = vorrq_u64(m1, m3);
    if ((vgetq_lane_u64(m13, 0) | vgetq_lane_u64(m13, 1)) == 0) {
        return v_erfc_r2(x);
    }
    if ((vgetq_lane_u64(m1, 0) & vgetq_lane_u64(m1, 1)) != 0) {
        return vsubq_f64(vdupq_n_f64(1.0), v_erf_small(x));
    }
    float64x2_t res = vdupq_n_f64(0.0);
    if ((vgetq_lane_u64(m1, 0) | vgetq_lane_u64(m1, 1)) != 0) {
        res = vsubq_f64(vdupq_n_f64(1.0), v_erf_small(x));
    }
    if ((vgetq_lane_u64(m13, 0) & vgetq_lane_u64(m13, 1)) == 0) {
        res = vbslq_f64(m1, res, v_erfc_r2(x));
    }
    if ((vgetq_lane_u64(m3, 0) | vgetq_lane_u64(m3, 1)) != 0) {
        float64x2_t r3 = v_erfc_r3(vmaxq_f64(x, vdupq_n_f64(4.0)));
        res = vbslq_f64(m3, r3, res);
    }
    return res;
}

static inline float64x2_t v_phi(float64x2_t z) {
    float64x2_t xs = vmulq_f64(z, vdupq_n_f64(0.70710678118654752440));
    float64x2_t xa = vabsq_f64(xs);
    uint64x2_t m1 = vcleq_f64(xa, vdupq_n_f64(0.46875));
    if ((vgetq_lane_u64(m1, 0) & vgetq_lane_u64(m1, 1)) != 0) {
        return vfmaq_f64(vdupq_n_f64(0.5), v_erf_small(xs), vdupq_n_f64(0.5));
    }
    float64x2_t ec = vmulq_f64(v_erfc_pos(xa), vdupq_n_f64(0.5));
    uint64x2_t ge0 = vcgezq_f64(z);
    return vbslq_f64(ge0, vsubq_f64(vdupq_n_f64(1.0), ec), ec);
}

static inline float64x2_t v_phi_inv(float64x2_t p) {
    uint64x2_t flip = vcgtq_f64(p, vdupq_n_f64(0.5));
    float64x2_t q = vbslq_f64(flip, vsubq_f64(vdupq_n_f64(1.0), p), p);
    uint64x2_t m_tail = vcltq_f64(q, vdupq_n_f64(0.02425));
    uint64_t t0 = vgetq_lane_u64(m_tail, 0), t1 = vgetq_lane_u64(m_tail, 1);
    float64x2_t z;
    if ((t0 & t1) != 0) {
        float64x2_t t = vsqrtq_f64(vmulq_f64(v_log(q), vdupq_n_f64(-2.0)));
        float64x2_t num = vdupq_n_f64(-7.784894002430293e-03);
        num = vfmaq_f64(vdupq_n_f64(-3.223964580411365e-01), num, t);
        num = vfmaq_f64(vdupq_n_f64(-2.400758277161838e+00), num, t);
        num = vfmaq_f64(vdupq_n_f64(-2.549732539343734e+00), num, t);
        num = vfmaq_f64(vdupq_n_f64( 4.374664141464968e+00), num, t);
        num = vfmaq_f64(vdupq_n_f64( 2.938163982698783e+00), num, t);
        float64x2_t den = vdupq_n_f64(7.784695709041462e-03);
        den = vfmaq_f64(vdupq_n_f64(3.224671290700398e-01), den, t);
        den = vfmaq_f64(vdupq_n_f64(2.445134137142996e+00), den, t);
        den = vfmaq_f64(vdupq_n_f64(3.754408661907416e+00), den, t);
        den = vfmaq_f64(vdupq_n_f64(1.0), den, t);
        z = vdivq_f64(num, den);
    } else {
        float64x2_t r = vsubq_f64(q, vdupq_n_f64(0.5));
        float64x2_t r2 = vmulq_f64(r, r);
        float64x2_t num = vdupq_n_f64(-3.969683028665376e+01);
        num = vfmaq_f64(vdupq_n_f64( 2.209460984245205e+02), num, r2);
        num = vfmaq_f64(vdupq_n_f64(-2.759285104469687e+02), num, r2);
        num = vfmaq_f64(vdupq_n_f64( 1.383577518672690e+02), num, r2);
        num = vfmaq_f64(vdupq_n_f64(-3.066479806614716e+01), num, r2);
        num = vfmaq_f64(vdupq_n_f64( 2.506628277459239e+00), num, r2);
        float64x2_t den = vdupq_n_f64(-5.447609879822406e+01);
        den = vfmaq_f64(vdupq_n_f64( 1.615858368580409e+02), den, r2);
        den = vfmaq_f64(vdupq_n_f64(-1.556989798598866e+02), den, r2);
        den = vfmaq_f64(vdupq_n_f64( 6.680131188771972e+01), den, r2);
        den = vfmaq_f64(vdupq_n_f64(-1.328068155288572e+01), den, r2);
        den = vfmaq_f64(vdupq_n_f64( 1.0), den, r2);
        z = vdivq_f64(vmulq_f64(num, r), den);
        if ((t0 | t1) != 0) {
            float64x2_t t = vsqrtq_f64(vmulq_f64(v_log(q), vdupq_n_f64(-2.0)));
            float64x2_t tn = vdupq_n_f64(-7.784894002430293e-03);
            tn = vfmaq_f64(vdupq_n_f64(-3.223964580411365e-01), tn, t);
            tn = vfmaq_f64(vdupq_n_f64(-2.400758277161838e+00), tn, t);
            tn = vfmaq_f64(vdupq_n_f64(-2.549732539343734e+00), tn, t);
            tn = vfmaq_f64(vdupq_n_f64( 4.374664141464968e+00), tn, t);
            tn = vfmaq_f64(vdupq_n_f64( 2.938163982698783e+00), tn, t);
            float64x2_t td = vdupq_n_f64(7.784695709041462e-03);
            td = vfmaq_f64(vdupq_n_f64(3.224671290700398e-01), td, t);
            td = vfmaq_f64(vdupq_n_f64(2.445134137142996e+00), td, t);
            td = vfmaq_f64(vdupq_n_f64(3.754408661907416e+00), td, t);
            td = vfmaq_f64(vdupq_n_f64(1.0), td, t);
            z = vbslq_f64(m_tail, vdivq_f64(tn, td), z);
        }
    }
    float64x2_t xs = vmulq_f64(z, vdupq_n_f64(0.70710678118654752440));
    float64x2_t xa = vnegq_f64(xs);
    uint64x2_t mc = vcleq_f64(xa, vdupq_n_f64(0.46875));
    uint64_t c0 = vgetq_lane_u64(mc, 0), c1 = vgetq_lane_u64(mc, 1);
    float64x2_t err;
    if ((c0 | c1) == 0) {
        err = vsubq_f64(vmulq_f64(v_erfc_pos(xa), vdupq_n_f64(0.5)), q);
    } else {
        float64x2_t ec = vsubq_f64(vmulq_f64(v_erf_small(xs), vdupq_n_f64(0.5)),
                                   vsubq_f64(q, vdupq_n_f64(0.5)));
        if ((c0 & c1) != 0) {
            err = ec;
        } else {
            float64x2_t et = vsubq_f64(vmulq_f64(v_erfc_pos(xa), vdupq_n_f64(0.5)), q);
            err = vbslq_f64(mc, ec, et);
        }
    }
    float64x2_t z_hi = vmulq_f64(vrndq_f64(vmulq_f64(z, vdupq_n_f64(16.0))), vdupq_n_f64(0.0625));
    float64x2_t z_lo = vsubq_f64(z, z_hi);
    float64x2_t pdf = vmulq_f64(
        vmulq_f64(vdupq_n_f64(0.39894228040143267794),
                  v_exp(vmulq_f64(vdupq_n_f64(-0.5), vmulq_f64(z_hi, z_hi)))),
        v_exp(vmulq_f64(vdupq_n_f64(-0.5), vmulq_f64(z_lo, vaddq_f64(z, z_hi)))));
    float64x2_t u = vdivq_f64(err, pdf);
    z = vsubq_f64(z, vdivq_f64(u, vfmaq_f64(vdupq_n_f64(1.0), vmulq_f64(z, u), vdupq_n_f64(0.5))));
    return vbslq_f64(flip, vnegq_f64(z), z);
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
        const double *restrict z_in = in_d;
        const double *restrict p_in = in_d + n;
        const double *restrict xe_in = in_d + 2 * n;
        const double *restrict xl_in = in_d + 3 * n;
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
        double *restrict o_phi = out_d;
        double *restrict o_pinv = out_d + n;
        double *restrict o_exp = out_d + 2 * n;
        double *restrict o_log = out_d + 3 * n;

        uint64_t t0 = read_ticks();
        uint64_t i = 0;
        for (; i + 1 < n; i += 2) {
            vst1q_f64(o_phi + i, v_phi(vld1q_f64(z_in + i)));
            vst1q_f64(o_pinv + i, v_phi_inv(vld1q_f64(p_in + i)));
            vst1q_f64(o_exp + i, v_exp(vld1q_f64(xe_in + i)));
            vst1q_f64(o_log + i, v_log(vld1q_f64(xl_in + i)));
        }
        if (i < n) {
            o_phi[i] = vgetq_lane_f64(v_phi(vdupq_n_f64(z_in[i])), 0);
            o_pinv[i] = vgetq_lane_f64(v_phi_inv(vdupq_n_f64(p_in[i])), 0);
            o_exp[i] = vgetq_lane_f64(v_exp(vdupq_n_f64(xe_in[i])), 0);
            o_log[i] = vgetq_lane_f64(v_log(vdupq_n_f64(xl_in[i])), 0);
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
    if (64ULL + (uint64_t)s * 24ULL + n * 56ULL != (uint64_t)in_size) return 4;

    const double *all_d = (const double *)(in_base + 64);
    uint64_t total_d = 3ULL * s + 6ULL * n;
    for (uint64_t i = 0; i < total_d; i++) {
        if (!is_finite_f64(all_d[i])) return 5;
    }

    const double *restrict pd_mult = all_d;
    const double *restrict lgd_mult = pd_mult + s;
    const double *restrict lgd_add = lgd_mult + s;
    for (uint32_t j = 0; j < s; j++) {
        if (pd_mult[j] <= 0.0 || lgd_mult[j] < 0.0 || lgd_add[j] < 0.0) return 6;
    }
    const double *restrict pd_arr = lgd_add + s;
    const double *restrict lgd_arr = pd_arr + n;
    const double *restrict ead_arr = lgd_arr + n;
    const double *restrict m_arr = ead_arr + n;
    const double *restrict s_arr = m_arr + n;
    const double *restrict sa_arr = s_arr + n;
    const uint64_t *restrict cls_arr = (const uint64_t *)(sa_arr + n);

    for (uint64_t i = 0; i < n; i++) {
        if (pd_arr[i] <= 0.0 || pd_arr[i] >= 1.0) return 6;
        if (lgd_arr[i] < 0.0 || lgd_arr[i] > 1.0) return 6;
        if (ead_arr[i] < 0.0 || m_arr[i] < 1.0 || m_arr[i] > 5.0) return 6;
        if (s_arr[i] < 0.0 || sa_arr[i] < 0.0 || cls_arr[i] > 5ULL) return 6;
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

    double *restrict scen_out = (double *)(out_base + 64);
    double *restrict out_R = NULL;
    double *restrict out_K = NULL;
    double *restrict out_EL = NULL;
    double *restrict out_RWA = NULL;
    if (!summary_only) {
        out_R = (double *)(out_base + 64 + (size_t)s * 40);
        out_K = out_R + n;
        out_EL = out_K + n;
        out_RWA = out_EL + n;
    }

    const float64x2_t v_inv1me50 = vdupq_n_f64(1.0 / (1.0 - exp(-50.0)));
    const float64x2_t v_inv1me35 = vdupq_n_f64(1.0 / (1.0 - exp(-35.0)));
    const float64x2_t v_scale = vdupq_n_f64((flags & 0x4u) ? (12.5 * 1.06) : 12.5);
    const int apply_floors = (flags & 0x1u) != 0;
    const int legacy_3bp = (flags & 0x2u) != 0;

    uint64_t t0 = read_ticks();
    float64x2_t v_phi_inv_a = v_phi_inv(vdupq_n_f64(confidence));
    double phi_inv_a = vgetq_lane_f64(v_phi_inv_a, 0);

    float64x2_t acc_ead = vdupq_n_f64(0.0), acc_sa = vdupq_n_f64(0.0);
    uint64_t ie = 0;
    for (; ie + 1 < n; ie += 2) {
        float64x2_t ve = vld1q_f64(ead_arr + ie);
        acc_ead = vaddq_f64(acc_ead, ve);
        acc_sa = vfmaq_f64(acc_sa, ve, vld1q_f64(sa_arr + ie));
    }
    double total_ead = vaddvq_f64(acc_ead), total_sa_rwa = vaddvq_f64(acc_sa);
    if (ie < n) {
        total_ead += ead_arr[ie];
        total_sa_rwa += ead_arr[ie] * sa_arr[ie];
    }

    uint64_t valid_mask = ~0ULL;
    for (uint32_t si = 0; si < s; si++) {
        float64x2_t v_pm = vdupq_n_f64(pd_mult[si]);
        float64x2_t v_lm = vdupq_n_f64(lgd_mult[si]);
        float64x2_t v_la = vdupq_n_f64(lgd_add[si]);
        float64x2_t acc_el = vdupq_n_f64(0.0), acc_irb = vdupq_n_f64(0.0);
        int write_exp = (si == 0 && !summary_only);

#define CRE31_EVAL_PAIR()                                                                        \
        do {                                                                                     \
            v_pd = vminq_f64(vmulq_f64(v_pd, v_pm), vdupq_n_f64(1.0 - 1e-12));                   \
            v_lgd = vminq_f64(vfmaq_f64(v_la, v_lgd, v_lm), vdupq_n_f64(1.0));                   \
            if (apply_floors) {                                                                  \
                float64x2_t pf = legacy_3bp                                                      \
                    ? vdupq_n_f64(0.0003)                                                        \
                    : vbslq_f64(vceqq_u64(v_cls, vdupq_n_u64(4)),                                \
                                vdupq_n_f64(0.0010), vdupq_n_f64(0.0005));                       \
                v_pd = vmaxq_f64(v_pd, pf);                                                      \
                float64x2_t lf = vdupq_n_f64(0.25);                                              \
                lf = vbslq_f64(vceqq_u64(v_cls, vdupq_n_u64(3)), vdupq_n_f64(0.05), lf);         \
                lf = vbslq_f64(vceqq_u64(v_cls, vdupq_n_u64(4)), vdupq_n_f64(0.50), lf);         \
                lf = vbslq_f64(vceqq_u64(v_cls, vdupq_n_u64(5)), vdupq_n_f64(0.30), lf);         \
                v_lgd = vmaxq_f64(v_lgd, lf);                                                    \
            }                                                                                    \
            {                                                                                    \
                float64x2_t v_dmin = vdupq_n_f64(DBL_MIN);                                       \
                uint64x2_t pd_ok = vcgeq_f64(v_pd, v_dmin);                                      \
                valid_mask &= vgetq_lane_u64(pd_ok, 0) & vgetq_lane_u64(pd_ok, 1);               \
                v_pd = vmaxq_f64(v_pd, v_dmin);                                                  \
            }                                                                                    \
            uint64x2_t m_mort = vceqq_u64(v_cls, vdupq_n_u64(3));                                \
            uint64x2_t m_qrre = vceqq_u64(v_cls, vdupq_n_u64(4));                                \
            uint64x2_t m_oth = vceqq_u64(v_cls, vdupq_n_u64(5));                                 \
            uint64x2_t m_ret = vorrq_u64(vorrq_u64(m_mort, m_qrre), m_oth);                      \
            uint64_t r0 = vgetq_lane_u64(m_ret, 0), r1 = vgetq_lane_u64(m_ret, 1);               \
            v_R = vdupq_n_f64(0.15);                                                             \
            float64x2_t v_mat = vdupq_n_f64(1.0);                                                \
            if ((r0 & r1) == 0) {                                                                \
                float64x2_t f50 = vmulq_f64(                                                     \
                    vsubq_f64(vdupq_n_f64(1.0), v_exp(vmulq_f64(vdupq_n_f64(-50.0), v_pd))),     \
                    v_inv1me50);                                                                 \
                float64x2_t rc = vfmaq_f64(vmulq_f64(vdupq_n_f64(0.12), f50),                    \
                                           vdupq_n_f64(0.24), vsubq_f64(vdupq_n_f64(1.0), f50)); \
                float64x2_t sc = vminq_f64(vmaxq_f64(v_s, vdupq_n_f64(5.0)), vdupq_n_f64(50.0)); \
                float64x2_t sme_adj = vmulq_f64(vdupq_n_f64(0.04),                               \
                    vsubq_f64(vdupq_n_f64(1.0),                                                  \
                              vmulq_f64(vsubq_f64(sc, vdupq_n_f64(5.0)),                         \
                                        vdupq_n_f64(1.0 / 45.0))));                              \
                rc = vbslq_f64(vceqq_u64(v_cls, vdupq_n_u64(1)), vsubq_f64(rc, sme_adj), rc);    \
                rc = vbslq_f64(vceqq_u64(v_cls, vdupq_n_u64(2)), vmulq_f64(rc, vdupq_n_f64(1.25)), rc); \
                v_R = rc;                                                                        \
                float64x2_t b = vfmsq_f64(vdupq_n_f64(0.11852), vdupq_n_f64(0.05478), v_log(v_pd)); \
                b = vmulq_f64(b, b);                                                             \
                float64x2_t mat_den = vbslq_f64(m_ret, vdupq_n_f64(1.0),                         \
                                                vfmsq_f64(vdupq_n_f64(1.0), vdupq_n_f64(1.5), b)); \
                uint64x2_t md_ok = vcgtq_f64(mat_den, vdupq_n_f64(0.0));                         \
                valid_mask &= vgetq_lane_u64(md_ok, 0) & vgetq_lane_u64(md_ok, 1);               \
                float64x2_t mw = vdivq_f64(                                                      \
                    vfmaq_f64(vdupq_n_f64(1.0), vsubq_f64(v_m, vdupq_n_f64(2.5)), b),            \
                    mat_den);                                                                    \
                v_mat = vbslq_f64(m_ret, vdupq_n_f64(1.0), mw);                                  \
            }                                                                                    \
            v_R = vbslq_f64(m_mort, vdupq_n_f64(0.15), v_R);                                     \
            v_R = vbslq_f64(m_qrre, vdupq_n_f64(0.04), v_R);                                     \
            if ((vgetq_lane_u64(m_oth, 0) | vgetq_lane_u64(m_oth, 1)) != 0) {                    \
                float64x2_t f35 = vmulq_f64(                                                     \
                    vsubq_f64(vdupq_n_f64(1.0), v_exp(vmulq_f64(vdupq_n_f64(-35.0), v_pd))),     \
                    v_inv1me35);                                                                 \
                float64x2_t ro = vfmaq_f64(vmulq_f64(vdupq_n_f64(0.03), f35),                    \
                                           vdupq_n_f64(0.16), vsubq_f64(vdupq_n_f64(1.0), f35)); \
                v_R = vbslq_f64(m_oth, ro, v_R);                                                 \
            }                                                                                    \
            float64x2_t z = vdivq_f64(                                                           \
                vfmaq_f64(v_phi_inv(v_pd), vsqrtq_f64(v_R), v_phi_inv_a),                        \
                vsqrtq_f64(vsubq_f64(vdupq_n_f64(1.0), v_R)));                                   \
            v_K = vmulq_f64(vmulq_f64(vsubq_f64(v_phi(z), v_pd), v_lgd), v_mat);                 \
            {                                                                                    \
                uint64x2_t k_ok = vandq_u64(vcgezq_f64(v_K), vcleq_f64(v_K, vdupq_n_f64(DBL_MAX))); \
                valid_mask &= vgetq_lane_u64(k_ok, 0) & vgetq_lane_u64(k_ok, 1);                 \
            }                                                                                    \
            v_EL = vmulq_f64(vmulq_f64(v_pd, v_lgd), v_ead);                                     \
            v_RWA = vmulq_f64(vmulq_f64(v_K, v_scale), v_ead);                                   \
            acc_el = vaddq_f64(acc_el, v_EL);                                                    \
            acc_irb = vaddq_f64(acc_irb, v_RWA);                                                 \
        } while (0)

        uint64_t i = 0;
        for (; i + 1 < n; i += 2) {
            float64x2_t v_pd = vld1q_f64(pd_arr + i);
            float64x2_t v_lgd = vld1q_f64(lgd_arr + i);
            float64x2_t v_ead = vld1q_f64(ead_arr + i);
            float64x2_t v_m = vld1q_f64(m_arr + i);
            float64x2_t v_s = vld1q_f64(s_arr + i);
            uint64x2_t v_cls = vld1q_u64(cls_arr + i);
            float64x2_t v_R, v_K, v_EL, v_RWA;
            CRE31_EVAL_PAIR();
            if (write_exp) {
                vst1q_f64(out_R + i, v_R);
                vst1q_f64(out_K + i, v_K);
                vst1q_f64(out_EL + i, v_EL);
                vst1q_f64(out_RWA + i, v_RWA);
            }
        }
        if (i < n) {
            float64x2_t v_pd = vdupq_n_f64(pd_arr[i]);
            float64x2_t v_lgd = vdupq_n_f64(lgd_arr[i]);
            float64x2_t v_ead = (float64x2_t){ead_arr[i], 0.0};
            float64x2_t v_m = vdupq_n_f64(m_arr[i]);
            float64x2_t v_s = vdupq_n_f64(s_arr[i]);
            uint64x2_t v_cls = vdupq_n_u64(cls_arr[i]);
            float64x2_t v_R, v_K, v_EL, v_RWA;
            CRE31_EVAL_PAIR();
            if (write_exp) {
                out_R[i] = vgetq_lane_f64(v_R, 0);
                out_K[i] = vgetq_lane_f64(v_K, 0);
                out_EL[i] = vgetq_lane_f64(v_EL, 0);
                out_RWA[i] = vgetq_lane_f64(v_RWA, 0);
            }
        }
#undef CRE31_EVAL_PAIR

        double tot_el = vaddvq_f64(acc_el);
        double tot_irb = vaddvq_f64(acc_irb);
        double floored = floor_pct * total_sa_rwa;
        if (tot_irb > floored) floored = tot_irb;
        if (valid_mask != ~0ULL ||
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
