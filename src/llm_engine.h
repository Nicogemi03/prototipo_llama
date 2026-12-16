#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>

struct LLMEngineConfig {
    std::string model_path;
    std::string system_prompt;
    int n_predict = 128;
    int n_gpu_layers = 0;
    int n_ctx = 2048;
    int n_threads = 0;
    int top_k = 0;
    float top_p = 1.0f;
    float temperature = 0.0f;
    uint32_t seed = 0xFFFFFFFF;
    bool hide_thinking = false;
};

struct LLMEngineStats {
    double load_ms = 0.0;
    double prompt_ms = 0.0;
    double generation_ms = 0.0;
    int prompt_tokens = 0;
    int generated_tokens = 0;
};

struct LLMEngineModelInfo {
    std::string description;
    uint64_t parameter_count = 0;
    uint64_t size_bytes = 0;
};

class LLMEngine {
public:
    using TokenCallback = std::function<void(const std::string &)>;

    explicit LLMEngine(LLMEngineConfig config);
    ~LLMEngine();

    LLMEngine(const LLMEngine &) = delete;
    LLMEngine & operator=(const LLMEngine &) = delete;

    bool load(std::string & error);
    bool chat(const std::string & user_input, const TokenCallback & on_token,
              std::string & response, std::string & error);
    bool load_session(const std::string & path, std::string & error);
    bool save_session(const std::string & path, std::string & error) const;
    void reset();
    LLMEngineStats stats() const;
    LLMEngineModelInfo model_info() const;

private:
    struct Impl;

    LLMEngineConfig config_;
    std::unique_ptr<Impl> impl_;
};
