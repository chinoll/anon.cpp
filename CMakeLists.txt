cmake_minimum_required(VERSION 3.18)
project(anon LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

option(ANON_ENABLE_CUDA "Enable CUDA runtime utilities (Arena, Graphs, L2 Pin, cuBLASLt, lazy nvJPEG)" OFF)

set(ANON_SOURCES
    src/json.cpp
    src/config.cpp
    src/weights.cpp
    src/tokenizer.cpp
    src/media.cpp
    src/cuda_runtime.cpp
    src/batch_router.cpp
    src/kv_cache.cpp
    src/scheduler.cpp
    src/multi_gpu_pool.cpp
    src/http_server.cpp
    src/c_api.cpp
)

add_library(anon STATIC ${ANON_SOURCES})
target_include_directories(anon PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(anon PUBLIC pthread dl)

add_library(anon_shared SHARED ${ANON_SOURCES})
set_target_properties(anon_shared PROPERTIES OUTPUT_NAME anon)
target_include_directories(anon_shared PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(anon_shared PUBLIC pthread dl)

if(ANON_ENABLE_CUDA)
    find_package(CUDAToolkit REQUIRED)
    foreach(tgt anon anon_shared)
        target_compile_definitions(${tgt} PUBLIC ANON_ENABLE_CUDA)
        target_link_libraries(${tgt} PUBLIC CUDA::cudart CUDA::cublasLt CUDA::nvjpeg)
    endforeach()
endif()

add_executable(anon_server src/server_main.cpp)
target_link_libraries(anon_server PRIVATE anon)
set_target_properties(anon_server PROPERTIES ENABLE_EXPORTS ON)

enable_testing()
add_library(test_stub_plugin SHARED tests/stub_plugin.cpp)
target_include_directories(test_stub_plugin PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(test_framework tests/test_framework.cpp)
target_link_libraries(test_framework PRIVATE anon)
set_target_properties(test_framework PROPERTIES ENABLE_EXPORTS ON)
add_test(NAME framework_e2e COMMAND test_framework $<TARGET_FILE:test_stub_plugin>)
