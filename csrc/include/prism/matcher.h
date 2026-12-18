#pragma once

#include <cstddef>
#include <utility>
#include <vector>

namespace prism {

/// A single assignment: row `row` is matched to column `col`.
struct Match {
    std::size_t row;
    std::size_t col;
    double cost;
};

/// Solve the minimum-cost bipartite assignment problem with the
/// Kuhn-Munkres (Jonker-Volgenant) algorithm in O(n^3) time.
///
/// The cost matrix is row-major with `rows` rows and `cols` columns.
/// Rectangular inputs are supported: exactly min(rows, cols) assignments
/// are returned and the surplus rows/columns are left unmatched. This is
/// precisely the semantics required by set-based detection, where the
/// number of proposals K is normally larger than the number of targets.
std::vector<Match> hungarian_match(const double* costs, std::size_t rows, std::size_t cols);

inline std::vector<Match> hungarian_match(const std::vector<double>& costs, std::size_t rows,
                                          std::size_t cols) {
    return hungarian_match(costs.data(), rows, cols);
}

/// Convenience wrapper that drops costs and returns only (row, col) pairs.
std::vector<std::pair<std::size_t, std::size_t>> hungarian_pairs(const double* costs,
                                                                 std::size_t rows,
                                                                 std::size_t cols);

}  // namespace prism
