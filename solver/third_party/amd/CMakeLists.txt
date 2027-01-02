# smf_amd: the vendored SuiteSparse AMD as a static library (../README.md).

# AMD's own flags, not smf's (/W4, /arch:AVX2, -march=native, ...).
set_property(DIRECTORY PROPERTY COMPILE_OPTIONS "")

add_library(smf_amd STATIC
    amd_1.c amd_2.c amd_aat.c amd_defaults.c amd_order.c
    amd_post_tree.c amd_postorder.c amd_preprocess.c amd_valid.c)
set_target_properties(smf_amd PROPERTIES
    POSITION_INDEPENDENT_CODE ON   # linked into libsmf_c and libsmf_ma97
    C_STANDARD 11
    C_STANDARD_REQUIRED ON
    C_EXTENSIONS OFF
    C_VISIBILITY_PRESET hidden)
if(MSVC)
    target_compile_options(smf_amd PRIVATE /W0)
else()
    target_compile_options(smf_amd PRIVATE -w)
    # Without a build type it would be built at -O0.
    if(NOT CMAKE_CONFIGURATION_TYPES AND NOT CMAKE_BUILD_TYPE)
        target_compile_options(smf_amd PRIVATE -O2)
    endif()
    target_link_libraries(smf_amd PUBLIC m)
endif()
