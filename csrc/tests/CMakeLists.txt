add_executable(prism_core_tests test_core.cpp)
target_link_libraries(prism_core_tests PRIVATE prism_core)
add_test(NAME prism_core COMMAND prism_core_tests)
