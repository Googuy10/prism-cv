#include "prism/matcher.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace prism {
namespace {

constexpr double kInf = std::numeric_limits<double>::infinity();

// Core primal-dual Hungarian algorithm for a cost matrix with n <= m.
//
// `p[j]` (1-based) holds the row matched to column j, or 0 when column j is
// unmatched. `u`/`v` are the row/column dual variables (potentials). The
// implementation follows the classic shortest augmenting-path formulation:
// for each row we grow an alternating tree until a free column is reached.
std::vector<std::size_t> kuhn_munkres(const double* a, std::size_t n, std::size_t m) {
    std::vector<double> u(n + 1, 0.0), v(m + 1, 0.0);
    std::vector<std::size_t> p(m + 1, 0), way(m + 1, 0);

    for (std::size_t i = 1; i <= n; ++i) {
        p[0] = i;
        std::size_t j0 = 0;
        std::vector<double> minv(m + 1, kInf);
        std::vector<bool> used(m + 1, false);

        do {
            used[j0] = true;
            const std::size_t i0 = p[j0];
            double delta = kInf;
            std::size_t j1 = 0;
            const double* row = a + (i0 - 1) * m;

            for (std::size_t j = 1; j <= m; ++j) {
                if (used[j]) continue;
                const double cur = row[j - 1] - u[i0] - v[j];
                if (cur < minv[j]) {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if (minv[j] < delta) {
                    delta = minv[j];
                    j1 = j;
                }
            }

            for (std::size_t j = 0; j <= m; ++j) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0);

        do {
            const std::size_t j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0);
    }
    return p;
}

}  // namespace

std::vector<Match> hungarian_match(const double* costs, std::size_t rows, std::size_t cols) {
    if (rows == 0 || cols == 0) return {};
    if (costs == nullptr) {
        throw std::invalid_argument("hungarian_match: null cost matrix");
    }

    const double* a = costs;
    std::size_t n = rows, m = cols;
    bool transposed = false;
    std::vector<double> buffer;

    if (rows > cols) {
        // The solver needs n <= m. Transpose the matrix (cost is symmetric
        // under transposition) and swap the interpretation of the result.
        buffer.resize(rows * cols);
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t c = 0; c < cols; ++c) {
                buffer[c * rows + r] = costs[r * cols + c];
            }
        }
        a = buffer.data();
        n = cols;
        m = rows;
        transposed = true;
    }

    const std::vector<std::size_t> p = kuhn_munkres(a, n, m);
    std::vector<Match> result;
    result.reserve(n);

    if (!transposed) {
        for (std::size_t c = 1; c <= m; ++c) {
            if (p[c] != 0) {
                const std::size_t r = p[c] - 1;
                result.push_back({r, c - 1, costs[r * cols + (c - 1)]});
            }
        }
    } else {
        for (std::size_t c = 1; c <= m; ++c) {
            if (p[c] != 0) {
                const std::size_t r = p[c] - 1;  // original column
                const std::size_t orig_row = c - 1;
                result.push_back({orig_row, r, costs[orig_row * cols + r]});
            }
        }
    }

    std::sort(result.begin(), result.end(), [](const Match& x, const Match& y) {
        if (x.row != y.row) return x.row < y.row;
        return x.col < y.col;
    });
    return result;
}

std::vector<std::pair<std::size_t, std::size_t>> hungarian_pairs(const double* costs,
                                                                 std::size_t rows,
                                                                 std::size_t cols) {
    const auto matches = hungarian_match(costs, rows, cols);
    std::vector<std::pair<std::size_t, std::size_t>> pairs;
    pairs.reserve(matches.size());
    for (const auto& m : matches) pairs.emplace_back(m.row, m.col);
    return pairs;
}

}  // namespace prism
