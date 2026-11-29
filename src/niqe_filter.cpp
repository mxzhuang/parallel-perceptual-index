#include "niqe_filter.h"

#include <algorithm>
#include <cmath>
#include <cstddef>

// A fused multiply-add is one instruction on every x86 CPU since 2013, but the default build
// targets older ones too, where std::fma is a library call. The loops below are therefore
// compiled twice and the version is picked when the program starts. Both give the same
// values: a fused multiply-add is correctly rounded however it is computed.
#if defined(__GNUC__) && defined(__x86_64__) && defined(__linux__) && !defined(PI_NO_FMA_CLONES)
#define PI_FMA_CLONES __attribute__((target_clones("fma", "default")))
#else
#define PI_FMA_CLONES
#endif

namespace niqe {

// Centre column of the NIQE window as MATLAB computes it,
//   w = fspecial('gaussian', 7, 7/6);  w = w / sum(sum(w));
// (identical to the centre row; R2026b). The values are given exactly because the factor is
// derived from them by a division, and a window that differs in the last place of one entry
// already changes the factor. mc::fspecial_gaussian reproduces w except for one unit in the
// last place of the centre entry.
const double* factor() {
    static const struct Factor {
        double h[kWin];
        Factor() {
            static const double w_centre[kWin] = {0x1.1a0917e5476acp-8, 0x1.ba83b9de5989ep-6, 0x1.4d06977d8ad64p-4,
                                                  0x1.e0db00311d7f2p-4, 0x1.4d06977d8ad64p-4, 0x1.ba83b9de5989ep-6,
                                                  0x1.1a0917e5476acp-8};
            const double root = std::sqrt(w_centre[kHalf]);
            for (int a = 0; a < kWin; ++a) h[a] = w_centre[a] / root;
        }
    } f;
    return f.h;
}

bool row_classes(int rows, std::vector<unsigned char>& cls) {
    constexpr int kChunk = 1018;  // rows that imfilter handles together; batches of 8 inside
    cls.assign(static_cast<size_t>(rows > 0 ? rows : 0), A);
    if (rows < 24 || rows % 8 != 0) return false;  // not measured; NIQE never filters such a height
    const int last = kChunk * ((rows - 1) / kChunk);  // first row of the last chunk
    // A full chunk ends with C, B if it is the first one and with B, B otherwise.
    for (int start = 0; start < last; start += kChunk) {
        cls[static_cast<size_t>(start) + kChunk - 2] = start == 0 ? C : B;
        cls[static_cast<size_t>(start) + kChunk - 1] = B;
    }
    // The last chunk, of n rows, ends with C and 7 x B when n is a multiple of 8, and with
    // n mod 8 rows of B when the remainder is 6 or 4. A remainder of 2 was not identified.
    const int n = rows - last, rem = n % 8;
    bool known = true;
    if (rem == 0) {
        cls[static_cast<size_t>(rows) - 8] = C;
        for (int k = 7; k >= 1; --k) cls[static_cast<size_t>(rows) - k] = B;
    } else if (rem == 6 || rem == 4) {
        for (int k = rem; k >= 1; --k) cls[static_cast<size_t>(rows) - k] = B;
    } else {
        known = false;
    }
    // Verified against MATLAB: every multiple of 8 up to 2036, and the multiples of 48 up to
    // 3024. Beyond that the rule above is known to fail for some heights.
    return known && (rows <= 2036 || (rows <= 3024 && rows % 48 == 0));
}

namespace {
inline int clampi(int v, int n) { return v < 0 ? 0 : (v >= n ? n - 1 : v); }

// h[o0] * v[o0], then one fused multiply-add per further tap
inline double chain(const double* h, const double* v, const int* order, int n) {
    double s = h[order[0]] * v[order[0]];
    for (int k = 1; k < n; ++k) s = std::fma(h[order[k]], v[order[k]], s);
    return s;
}
inline double append(double s, const double* h, const double* v, const int* order, int n) {
    for (int k = 0; k < n; ++k) s = std::fma(h[order[k]], v[order[k]], s);
    return s;
}
// Vertical sum for a row whose window leaves the image, or of class C or B.
double vertical_general(const double* h, const double* col, int r, int rows, unsigned char cls) {
    double v[kWin];
    for (int t = 0; t < kWin; ++t) v[t] = col[clampi(r + t - kHalf, rows)];
    // taps lo .. hi-1 lie inside the image
    const int lo = r < kHalf ? kHalf - r : 0;
    const int hi = r + kHalf >= rows ? rows + kHalf - r : kWin;
    int out[kWin], n_out = 0;
    for (int t = 0; t < kWin; ++t)
        if (t < lo || t >= hi) out[n_out++] = t;

    double s;
    if (cls == B) {
        int first[3], n_first = 0;  // taps 1..3 inside the image
        for (int t = lo; t < 3 && t < hi; ++t) first[n_first++] = t;
        // Taps 4..7 inside the image. With every tap inside, a fused chain 4,5,6,7. With 1, 2
        // or 3 taps below the image, a sum of plain products in the order 5,6,4 / 4,5 / 4.
        double second;
        const int below = kWin - hi;
        if (below == 0) {
            static const int o[4] = {3, 4, 5, 6};
            second = chain(h, v, o, 4);
        } else if (below == 1) {
            second = h[4] * v[4];
            second = second + h[5] * v[5];
            second = second + h[3] * v[3];
        } else if (below == 2) {
            second = h[3] * v[3];
            second = second + h[4] * v[4];
        } else {
            second = h[3] * v[3];
        }
        s = n_first ? chain(h, v, first, n_first) + second : second;
    } else {
        static const int order_a[kWin] = {6, 4, 5, 3, 2, 0, 1};
        static const int order_c[kWin] = {3, 4, 5, 6, 2, 0, 1};
        const int* order = cls == C ? order_c : order_a;
        int in[kWin], n_in = 0;
        for (int k = 0; k < kWin; ++k)
            if (order[k] >= lo && order[k] < hi) in[n_in++] = order[k];
        s = chain(h, v, in, n_in);
    }
    return append(s, h, v, out, n_out);
}

// Horizontal sum for a column whose window leaves the image. t[a] is the value of tap a.
double horizontal_border(const double* h, const double* t, int c, int cols) {
    const int lo = c < kHalf ? kHalf - c : 0;
    const int hi = c + kHalf >= cols ? cols + kHalf - c : kWin;
    int in[kWin], n_in = 0, out[kWin], n_out = 0;
    for (int a = 0; a < kWin; ++a) {
        if (a >= lo && a < hi) in[n_in++] = a;
        else out[n_out++] = a;
    }
    return append(chain(h, t, in, n_in), h, t, out, n_out);
}

// Sum down column `col` (rows values) for output row r.
inline double vertical(const double* h, const double* col, int r, int rows, unsigned char cls) {
    if (cls == A && r >= kHalf && r + kHalf < rows) {
        const double* v = col + (r - kHalf);
        double s = h[6] * v[6];
        s = std::fma(h[4], v[4], s);
        s = std::fma(h[5], v[5], s);
        s = std::fma(h[3], v[3], s);
        s = std::fma(h[2], v[2], s);
        s = std::fma(h[0], v[0], s);
        return std::fma(h[1], v[1], s);
    }
    return vertical_general(h, col, r, rows, cls);
}

// Sum along a row for output column c: t[a] is the vertical sum of column clamp(c + a - 3).
inline double horizontal(const double* h, const double* t, int c, int cols) {
    if (c >= kHalf && c + kHalf < cols) {
        double s = h[0] * t[0];
        for (int a = 1; a < kWin; ++a) s = std::fma(h[a], t[a], s);
        return s;
    }
    return horizontal_border(h, t, c, cols);
}
}  // namespace


PI_FMA_CLONES void column_sums(const Mat& x, const unsigned char* cls, long lo, long hi, Mat& tm, Mat& tq) {
    const int R = x.rows;
    const double* h = factor();
    Vec sq(static_cast<size_t>(R));  // the square of the current column
    for (long c = lo; c < hi; ++c) {
        const double* col = &x.d[static_cast<size_t>(c) * R];
        double* dm = &tm.d[static_cast<size_t>(c) * R];
        double* dq = &tq.d[static_cast<size_t>(c) * R];
        for (int r = 0; r < R; ++r) sq[r] = col[r] * col[r];
        for (int r = 0; r < R; ++r) {
            dm[r] = vertical(h, col, r, R, cls[r]);
            dq[r] = vertical(h, sq.data(), r, R, cls[r]);
        }
    }
}

PI_FMA_CLONES void normalize(const Mat& x, const Mat& tm, const Mat& tq, long lo, long hi, Mat& out) {
    const int R = x.rows, C = x.cols;
    const double* h = factor();
    const double* mcol[kWin];  // the seven source columns of the current output column
    const double* qcol[kWin];
    for (long c = lo; c < hi; ++c) {
        for (int a = 0; a < kWin; ++a) {
            const size_t ca = static_cast<size_t>(clampi(static_cast<int>(c) + a - kHalf, C));
            mcol[a] = &tm.d[ca * R];
            qcol[a] = &tq.d[ca * R];
        }
        const double* centre = &x.d[static_cast<size_t>(c) * R];
        double* dst = &out.d[static_cast<size_t>(c) * R];
        for (int r = 0; r < R; ++r) {
            double m[kWin], q[kWin];
            for (int a = 0; a < kWin; ++a) {
                m[a] = mcol[a][r];
                q[a] = qcol[a][r];
            }
            const double mu = horizontal(h, m, static_cast<int>(c), C);
            const double ex2 = horizontal(h, q, static_cast<int>(c), C);
            const double sigma = std::sqrt(std::fabs(ex2 - mu * mu));
            dst[r] = (centre[r] - mu) / (sigma + 1);
        }
    }
}

PI_FMA_CLONES Mat filter(const Mat& x, bool* verified) {
    const int R = x.rows, C = x.cols;
    const double* h = factor();
    std::vector<unsigned char> cls;
    const bool ok = row_classes(R, cls);
    if (verified) *verified = ok;
    Mat mid(R, C), out(R, C);
    for (int c = 0; c < C; ++c) {
        const double* col = &x.d[static_cast<size_t>(c) * R];
        double* dst = &mid.d[static_cast<size_t>(c) * R];
        for (int r = 0; r < R; ++r) dst[r] = vertical(h, col, r, R, cls[static_cast<size_t>(r)]);
    }
    for (int c = 0; c < C; ++c) {
        const double* src[kWin];
        for (int a = 0; a < kWin; ++a) src[a] = &mid.d[static_cast<size_t>(clampi(c + a - kHalf, C)) * R];
        double* dst = &out.d[static_cast<size_t>(c) * R];
        for (int r = 0; r < R; ++r) {
            double t[kWin];
            for (int a = 0; a < kWin; ++a) t[a] = src[a][r];
            dst[r] = horizontal(h, t, c, C);
        }
    }
    return out;
}

}  // namespace niqe
