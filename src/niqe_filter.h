// The local-mean filter of NIQE, imfilter(x, window, 'replicate') with the 7 x 7 Gaussian
// window, computed in the order of operations of MATLAB's imfilter.
//
// Why the order matters. NIQE fits an asymmetric generalized Gaussian to (x - mu) / (sigma + 1),
// and the official fit takes the samples below zero and the samples above zero: a sample that is
// exactly zero is in neither group. Where a window is flat or symmetric, x - mu is zero in exact
// arithmetic, and whether it is exactly zero or one unit in the last place off depends on the
// order in which the 49 products were added. With another order than MATLAB's, such samples
// move into or out of the fit, and NIQE of images with large flat areas (clipped highlights and
// shadows) changes in the first or second decimal. With MATLAB's order the samples are the same.
//
// The order was measured on MATLAB R2026b (Update 1) by black-box tests of imfilter (FPRev,
// arXiv:2411.00442, and comparison of candidates on real images), and it reproduces imfilter
// bit for bit on every image tested: Intel Xeon 6521P and AMD Ryzen 9 9950X, image heights that
// are multiples of 8 from 24 to 2036 and multiples of 48 up to 3024, any width. NIQE only filters
// heights that are multiples of 48. What was measured:
//   - The window has rank 1, and imfilter filters separably: down the columns first, then along
//     the rows, both with the factor h(a) = w(a, 4) / sqrt(w(4, 4)).
//   - A sum starts with a product and adds every further tap with a fused multiply-add.
//   - Taps outside the image (replicate boundary) are added after the taps inside it, in tap
//     order, each as a fused multiply-add with the edge pixel.
//   - Along the rows the taps are added in the order 1..7.
//   - Down the columns the order depends on the row: imfilter handles rows in chunks of 1018
//     and, inside a chunk, in batches of 8, and the last batch of a chunk uses other orders
//     (classes A, C and B below).
// For a height outside the verified range the rows follow the same rule as far as it is known;
// row_classes() then returns false and the caller reports it.
#pragma once

#include <vector>

#include "matrix.h"

namespace niqe {

constexpr int kWin = 7;          // side of the Gaussian window
constexpr int kHalf = kWin / 2;  // its centre tap

// The 1-D factor h of the window (the same for both directions; the window is symmetric).
const double* factor();

// Order of the taps of a vertical sum.
//   A  taps 7,5,6,4,3,1,2 (1-based)                    every row outside the last batch of a chunk
//   C  taps 4,5,6,7,3,1,2                              first row of the last batch
//   B  (1,2,3) + (4,5,6,7), the two parts added last   other rows of the last batch
enum RowClass : unsigned char { A = 0, C = 1, B = 2 };

// Class of every row of a column of `rows` rows. Returns true when the height is in the range
// that was verified against MATLAB.
bool row_classes(int rows, std::vector<unsigned char>& cls);

// The two passes of the filter over the columns [lo, hi), for callers that hand out column
// ranges to threads. A range writes only its own columns and reads data no thread modifies,
// and no sum is ever split, so the result does not depend on how the columns are divided.
//   column_sums  tm, tq = sums down the columns of x and of x^2
//   normalize    out = (x - mu) / (sigma + 1), with mu and E[x^2] the sums of tm and tq along
//                the rows and sigma = sqrt(|E[x^2] - mu^2|)
void column_sums(const Mat& x, const unsigned char* cls, long lo, long hi, Mat& tm, Mat& tq);
void normalize(const Mat& x, const Mat& tm, const Mat& tq, long lo, long hi, Mat& out);

// imfilter(x, window, 'replicate') as MATLAB computes it; sequential, with one intermediate map.
// `verified` (optional) receives the result of row_classes().
Mat filter(const Mat& x, bool* verified = nullptr);

}  // namespace niqe
