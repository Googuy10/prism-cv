add_library(prism_core STATIC
    src/matcher.cpp
    src/ops.cpp
    src/tensor.cpp
    src/weights.cpp
    src/engine.cpp
)

target_include_directories(prism_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

if(PRISM_BUILD_PYBIND11)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_C src/bindings.cpp)
    target_link_libraries(_C PRIVATE prism_core)
    set_target_properties(_C PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}
    )
endif()
