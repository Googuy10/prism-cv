#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <cstddef>
#include <string>
#include <tuple>
#include <vector>

#include "prism/engine.h"
#include "prism/matcher.h"
#include "prism/ops.h"
#include "prism/tensor.h"
#include "prism/weights.h"

namespace py = pybind11;

namespace {

using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
using DoubleArray = py::array_t<double, py::array::c_style | py::array::forcecast>;

std::vector<std::tuple<std::size_t, std::size_t, double>> match_numpy(DoubleArray costs) {
    const auto view = costs.unchecked<2>();
    const std::size_t rows = view.shape(0), cols = view.shape(1);
    std::vector<double> flat(rows * cols);
    for (std::size_t i = 0; i < rows; ++i) {
        for (std::size_t j = 0; j < cols; ++j) flat[i * cols + j] = view(i, j);
    }
    const auto matches = prism::hungarian_match(flat.data(), rows, cols);
    std::vector<std::tuple<std::size_t, std::size_t, double>> out;
    out.reserve(matches.size());
    for (const auto& m : matches) out.emplace_back(m.row, m.col, m.cost);
    return out;
}

FloatArray iou_matrix_numpy(FloatArray a, FloatArray b, bool generalized) {
    const auto va = a.unchecked<2>();
    const auto vb = b.unchecked<2>();
    if (va.shape(1) != 4 || vb.shape(1) != 4) {
        throw std::invalid_argument("boxes must have shape (N, 4)");
    }
    const py::ssize_t na = va.shape(0), nb = vb.shape(0);
    py::array_t<float> result({na, nb});
    prism::iou_matrix(a.data(), static_cast<std::size_t>(na), b.data(),
                      static_cast<std::size_t>(nb), result.mutable_data(), generalized);
    return result;
}

std::vector<std::size_t> topk_numpy(FloatArray values, std::size_t k) {
    return prism::topk(values.data(), static_cast<std::size_t>(values.size()), k);
}

FloatArray softmax_numpy(FloatArray logits) {
    const auto view = logits.unchecked<2>();
    const py::ssize_t rows = view.shape(0), cols = view.shape(1);
    py::array_t<float> result({rows, cols});
    prism::softmax_rows(logits.data(), result.mutable_data(), static_cast<std::size_t>(rows),
                        static_cast<std::size_t>(cols));
    return result;
}

std::vector<std::size_t> nms_numpy(FloatArray boxes, FloatArray scores, float threshold) {
    if (boxes.ndim() != 2 || boxes.shape(1) != 4) {
        throw std::invalid_argument("boxes must have shape (N, 4)");
    }
    const std::size_t n = static_cast<std::size_t>(boxes.shape(0));
    return prism::nms(boxes.data(), scores.data(), n, threshold);
}

}  // namespace

PYBIND11_MODULE(_C, m) {
    m.doc() = "Native kernels for Prism: matching, SIMD ops and C++ engine";

    m.def("simd_backend", &prism::simd_backend,
          "Return the SIMD backend selected at compile time.");
    m.def("hungarian_match", &match_numpy,
          "Minimum-cost bipartite matching on a 2-D cost matrix. "
          "Returns a list of (row, col, cost) tuples.",
          py::arg("costs"));
    m.def(
        "iou", [](FloatArray a, FloatArray b) { return prism::iou(a.data(), b.data()); },
        "IoU of two xyxy boxes.", py::arg("a"), py::arg("b"));
    m.def(
        "giou", [](FloatArray a, FloatArray b) { return prism::giou(a.data(), b.data()); },
        "Generalized IoU of two xyxy boxes.", py::arg("a"), py::arg("b"));
    m.def("iou_matrix", &iou_matrix_numpy, "Pairwise box IoU/GIoU matrix.", py::arg("a"),
          py::arg("b"), py::arg("generalized") = false);
    m.def("topk", &topk_numpy, "Indices of the k largest values.", py::arg("values"), py::arg("k"));
    m.def("softmax_rows", &softmax_numpy, "Row-wise softmax.", py::arg("logits"));
    m.def("nms", &nms_numpy, "Greedy non-maximum suppression.", py::arg("boxes"), py::arg("scores"),
          py::arg("threshold"));

    py::class_<prism::Engine>(m, "Engine")
        .def(py::init<>())
        .def("load", &prism::Engine::load, py::arg("path"))
        .def(
            "predict",
            [](const prism::Engine& self, FloatArray input) {
                if (input.ndim() != 1) {
                    throw std::invalid_argument("input must be a flat CHW array");
                }
                const float* ptr = input.data();
                const std::vector<float> logits =
                    self.predict(std::vector<float>(ptr, ptr + input.size()));
                return py::array_t<float>(static_cast<py::ssize_t>(logits.size()), logits.data());
            },
            py::arg("chw"))
        .def("loaded", &prism::Engine::loaded)
        .def("parameter_names", &prism::Engine::parameter_names)
        .def("last_error", &prism::Engine::last_error);

    m.def(
        "save_weights",
        [](const std::string& path, py::dict tensors) {
            std::vector<prism::NamedTensor> out;
            for (const auto& item : tensors) {
                const auto arr = item.second.cast<FloatArray>();
                std::vector<std::size_t> dims;
                for (py::ssize_t axis = 0; axis < arr.ndim(); ++axis) {
                    dims.push_back(static_cast<std::size_t>(arr.shape(axis)));
                }
                out.push_back(
                    {py::cast<std::string>(item.first),
                     prism::Tensor(dims, std::vector<float>(arr.data(), arr.data() + arr.size()))});
            }
            prism::save_weights(path, out);
        },
        py::arg("path"), py::arg("tensors"));

    m.def(
        "load_weights",
        [](const std::string& path) {
            py::dict out;
            for (const auto& named : prism::load_weights(path)) {
                py::array_t<float> arr(named.tensor.shape());
                std::copy(named.tensor.data().begin(), named.tensor.data().end(),
                          arr.mutable_data());
                out[py::cast(named.name)] = arr;
            }
            return out;
        },
        py::arg("path"));

    m.def("describe_weights", &prism::describe_weights, py::arg("path"));
}
