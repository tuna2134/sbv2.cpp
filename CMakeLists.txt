cmake_minimum_required(VERSION 3.20)

project(sbv2.cpp VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(SBV2_BUILD_CLI "Build the sbv2 CLI" ON)
option(SBV2_BUILD_TESTS "Build tests" ON)
option(SBV2_BUILD_EXAMPLES "Build example programs" ON)
option(SBV2_FETCH_GGML "Fetch ggml from GitHub when it is not provided" ON)
option(SBV2_FETCH_OPENJTALK "Fetch open_jtalk from GitHub when it is not provided" ON)

find_package(Threads REQUIRED)
include(FetchContent)

# ---------------------------------------------------------------------------
# ggml
# ---------------------------------------------------------------------------
set(GGML_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GGML_BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)

if(SBV2_FETCH_GGML)
    FetchContent_Declare(
        ggml
        GIT_REPOSITORY https://github.com/ggml-org/ggml.git
        GIT_TAG 1b7fc2e968acd728a254926a97e673ce375e0942
    )
    FetchContent_MakeAvailable(ggml)
else()
    find_package(ggml REQUIRED)
endif()

# ---------------------------------------------------------------------------
# open_jtalk (only the frontend library is needed; HTS synthesis is unused)
# ---------------------------------------------------------------------------
if(SBV2_FETCH_OPENJTALK)
    FetchContent_Declare(
        open_jtalk
        GIT_REPOSITORY https://github.com/r9y9/open_jtalk.git
        GIT_TAG 462fc38e7520aa89e4d32b2611749208528c901e
        SOURCE_SUBDIR src
    )
    FetchContent_MakeAvailable(open_jtalk)
    FetchContent_GetProperties(open_jtalk SOURCE_DIR OPENJTALK_SOURCE_DIR)
else()
    find_path(OPENJTALK_INCLUDE_DIR jpcommon.h PATH_SUFFIXES openjtalk)
    find_library(OPENJTALK_LIBRARY openjtalk)
    if(NOT OPENJTALK_INCLUDE_DIR OR NOT OPENJTALK_LIBRARY)
        message(FATAL_ERROR "open_jtalk not found; install it or set SBV2_FETCH_OPENJTALK=ON")
    endif()
endif()

# ---------------------------------------------------------------------------
# utf8proc (Unicode NFKC for the text normalizer)
# ---------------------------------------------------------------------------
add_library(sbv2_utf8proc STATIC
    third_party/utf8proc/utf8proc.c
)
target_include_directories(sbv2_utf8proc PUBLIC third_party/utf8proc)
set_target_properties(sbv2_utf8proc PROPERTIES POSITION_INDEPENDENT_CODE ON)

# ---------------------------------------------------------------------------
# sbv2 library
# ---------------------------------------------------------------------------
add_library(sbv2 STATIC
    src/gguf_model.cpp
    src/ggml_ops.cpp
    src/utf8_util.cpp
    src/spline.cpp
    src/normalizer.cpp
    src/tokenizer.cpp
    src/openjtalk_frontend.cpp
    src/japanese_g2p.cpp
    src/bert.cpp
    src/vits.cpp
    src/wav.cpp
    src/sbv2.cpp
)
target_include_directories(sbv2 PUBLIC src)
target_include_directories(sbv2 PRIVATE third_party/utf8proc)
target_link_libraries(sbv2 PUBLIC ggml sbv2_utf8proc Threads::Threads)

if(SBV2_FETCH_OPENJTALK)
    target_link_libraries(sbv2 PUBLIC openjtalk)
    target_include_directories(sbv2 PRIVATE
        ${OPENJTALK_SOURCE_DIR}/src/jpcommon
        ${OPENJTALK_SOURCE_DIR}/src/mecab/src
        ${OPENJTALK_SOURCE_DIR}/src/mecab2njd
        ${OPENJTALK_SOURCE_DIR}/src/njd
        ${OPENJTALK_SOURCE_DIR}/src/njd2jpcommon
        ${OPENJTALK_SOURCE_DIR}/src/njd_set_accent_phrase
        ${OPENJTALK_SOURCE_DIR}/src/njd_set_accent_type
        ${OPENJTALK_SOURCE_DIR}/src/njd_set_digit
        ${OPENJTALK_SOURCE_DIR}/src/njd_set_long_vowel
        ${OPENJTALK_SOURCE_DIR}/src/njd_set_pronunciation
        ${OPENJTALK_SOURCE_DIR}/src/njd_set_unvoiced_vowel
        ${OPENJTALK_SOURCE_DIR}/src/text2mecab
    )
    target_compile_definitions(sbv2 PRIVATE
        HAVE_CONFIG_H
        CHARSET_UTF_8
        MECAB_CHARSET=utf-8
        MECAB_UTF8_USE_ONLY
        DIC_VERSION=102
        MECAB_DEFAULT_RC="dummy"
        MECAB_WITHOUT_SHARE_DIC
        PACKAGE="open_jtalk"
        VERSION="1.11"
    )
else()
    target_link_libraries(sbv2 PUBLIC ${OPENJTALK_LIBRARY})
    target_include_directories(sbv2 PRIVATE ${OPENJTALK_INCLUDE_DIR})
endif()

if(SBV2_BUILD_CLI)
    add_executable(sbv2-cli src/main.cpp)
    target_link_libraries(sbv2-cli PRIVATE sbv2)
    target_compile_definitions(sbv2-cli PRIVATE SBV2_VERSION="${PROJECT_VERSION}")
endif()

if(SBV2_BUILD_TESTS)
    enable_testing()
    add_executable(sbv2_test_ops tests/test_ops.cpp)
    target_link_libraries(sbv2_test_ops PRIVATE sbv2)
    add_test(NAME ops COMMAND sbv2_test_ops)

    add_executable(sbv2_test_g2p tests/test_g2p.cpp)
    target_link_libraries(sbv2_test_g2p PRIVATE sbv2)

    add_executable(sbv2_test_bert tests/test_bert.cpp)
    target_link_libraries(sbv2_test_bert PRIVATE sbv2)

    add_executable(sbv2_test_vits tests/test_vits.cpp)
    target_link_libraries(sbv2_test_vits PRIVATE sbv2)

    add_executable(sbv2_test_spline tests/test_spline.cpp)
    target_link_libraries(sbv2_test_spline PRIVATE sbv2)
endif()

if(SBV2_BUILD_EXAMPLES)
    add_executable(sbv2-example-memory examples/load_from_memory.cpp)
    target_link_libraries(sbv2-example-memory PRIVATE sbv2)
endif()
