cmake_minimum_required(VERSION 3.16)

project(stage_llama_api_demo LANGUAGES CXX)

# Prima di compilare questa demo, llama.cpp deve essere compilato e installato
# con CMake. La sua directory di installazione viene indicata tramite
# CMAKE_PREFIX_PATH.
find_package(Llama REQUIRED)

add_executable(
    stage-llama-demo
    src/main.cpp
    src/llm_engine.cpp
)

target_compile_features(stage-llama-demo PRIVATE cxx_std_17)
target_link_libraries(stage-llama-demo PRIVATE llama ggml::all)

# Crea un RPATH transitivo, cosi anche le dipendenze interne di libllama
# possono trovare le librerie GGML.
target_link_options(stage-llama-demo PRIVATE "-Wl,--disable-new-dtags")

# Permette all'eseguibile nella cartella build/ di trovare le librerie condivise
# installate insieme a llama.cpp.
set_target_properties(stage-llama-demo PROPERTIES
    BUILD_RPATH "$<TARGET_FILE_DIR:llama>"
)
