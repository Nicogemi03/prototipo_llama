#include "llm_engine.h"

#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <utility>
#include <vector>

namespace {

struct ChatMessage {
    std::string role;
    std::string content;
};

bool format_chat_prompt(const char * chat_template, const std::vector<ChatMessage> & messages,
                        bool add_assistant_prompt, std::string & formatted_prompt) {
    std::vector<llama_chat_message> api_messages;
    api_messages.reserve(messages.size());
    for (const ChatMessage & message : messages) {
        api_messages.push_back({message.role.c_str(), message.content.c_str()});
    }

    const int required_length = llama_chat_apply_template(
        chat_template, api_messages.data(), api_messages.size(), add_assistant_prompt, nullptr, 0);
    if (required_length < 0) {
        return false;
    }

    std::vector<char> buffer(required_length + 1);
    const int written_length = llama_chat_apply_template(
        chat_template, api_messages.data(), api_messages.size(), add_assistant_prompt,
        buffer.data(), buffer.size());
    if (written_length < 0 || written_length > static_cast<int>(buffer.size())) {
        return false;
    }

    formatted_prompt.assign(buffer.data(), written_length);
    return true;
}

bool token_to_piece(const llama_vocab * vocab, llama_token token, std::string & piece) {
    char buffer[256];
    const int size = llama_token_to_piece(vocab, token, buffer, sizeof(buffer), 0, true);
    if (size < 0) {
        return false;
    }

    piece.assign(buffer, size);
    return true;
}

class ThinkingFilter {
public:
    explicit ThinkingFilter(const LLMEngine::TokenCallback & callback) : callback_(callback) {
    }

    void consume(const std::string & piece) {
        for (const char character : piece) {
            pending_ += character;
            process_pending();
        }
    }

    void finish() {
        if (!inside_thinking_ && !pending_.empty()) {
            emit_visible(pending_);
        }
        pending_.clear();
    }

private:
    void process_pending() {
        const std::string & marker = inside_thinking_ ? end_marker_ : start_marker_;
        while (!pending_.empty()) {
            const bool is_marker_prefix = pending_.size() <= marker.size() &&
                marker.compare(0, pending_.size(), pending_) == 0;
            if (is_marker_prefix) {
                if (pending_ == marker) {
                    inside_thinking_ = !inside_thinking_;
                    if (!inside_thinking_) {
                        skip_leading_whitespace_ = true;
                    }
                    pending_.clear();
                }
                return;
            }

            if (!inside_thinking_) {
                emit_visible(pending_.substr(0, 1));
            }
            pending_.erase(0, 1);
        }
    }

    void emit_visible(const std::string & text) {
        for (const char character : text) {
            if (skip_leading_whitespace_ && std::isspace(static_cast<unsigned char>(character))) {
                continue;
            }
            skip_leading_whitespace_ = false;
            callback_(std::string(1, character));
        }
    }

    const LLMEngine::TokenCallback & callback_;
    bool inside_thinking_ = false;
    bool skip_leading_whitespace_ = false;
    std::string pending_;
    const std::string start_marker_ = "<think>";
    const std::string end_marker_ = "</think>";
};

} // namespace

struct LLMEngine::Impl {
    llama_model * model = nullptr;
    llama_context * context = nullptr;
    llama_sampler * sampler = nullptr;
    const llama_vocab * vocab = nullptr;
    const char * chat_template = nullptr;
    std::vector<ChatMessage> messages;
    std::size_t previous_formatted_length = 0;
    bool context_is_full = false;
    LLMEngineStats stats;
    LLMEngineModelInfo model_info;

    ~Impl() {
        if (sampler != nullptr) {
            llama_sampler_free(sampler);
        }
        if (context != nullptr) {
            llama_free(context);
        }
        if (model != nullptr) {
            llama_model_free(model);
        }
    }
};

LLMEngine::LLMEngine(LLMEngineConfig config) : config_(std::move(config)), impl_(std::make_unique<Impl>()) {
}

LLMEngine::~LLMEngine() = default;

bool LLMEngine::save_session(const std::string & path, std::string & error) const {
    std::ofstream output(path, std::ios::trunc);
    if (!output) {
        error = "Impossibile salvare la sessione: " + path;
        return false;
    }
    output << "STAGE_LLAMA_SESSION_V1\n";
    output << std::quoted(config_.model_path) << "\n";
    output << impl_->messages.size() << "\n";
    for (const ChatMessage & message : impl_->messages) {
        output << std::quoted(message.role) << " " << std::quoted(message.content) << "\n";
    }
    if (!output) {
        error = "Errore durante il salvataggio della sessione: " + path;
        return false;
    }
    return true;
}

bool LLMEngine::load_session(const std::string & path, std::string & error) {
    std::ifstream input(path);
    if (!input) {
        return true;
    }
    std::string header;
    std::getline(input, header);
    if (header != "STAGE_LLAMA_SESSION_V1") {
        error = "Il file della sessione non ha un formato supportato: " + path;
        return false;
    }
    std::string model_path;
    std::size_t message_count = 0;
    if (!(input >> std::quoted(model_path) >> message_count) || model_path != config_.model_path) {
        error = "La sessione non corrisponde al modello selezionato.";
        return false;
    }
    std::vector<ChatMessage> loaded_messages;
    loaded_messages.reserve(message_count);
    for (std::size_t i = 0; i < message_count; ++i) {
        ChatMessage message;
        if (!(input >> std::quoted(message.role) >> std::quoted(message.content)) ||
            (message.role != "system" && message.role != "user" && message.role != "assistant")) {
            error = "Il file della sessione contiene un messaggio non valido.";
            return false;
        }
        loaded_messages.push_back(std::move(message));
    }

    llama_memory_clear(llama_get_memory(impl_->context), false);
    llama_sampler_reset(impl_->sampler);
    impl_->messages = std::move(loaded_messages);
    impl_->previous_formatted_length = 0;
    impl_->context_is_full = false;
    config_.system_prompt.clear();
    if (!impl_->messages.empty() && impl_->messages.front().role == "system") {
        config_.system_prompt = impl_->messages.front().content;
    }
    if (impl_->messages.empty()) {
        return true;
    }

    std::string history;
    if (!format_chat_prompt(impl_->chat_template, impl_->messages, false, history)) {
        error = "Impossibile ripristinare il template della sessione.";
        return false;
    }
    const int n_tokens = -llama_tokenize(impl_->vocab, history.c_str(), history.size(), nullptr, 0, true, true);
    if (n_tokens <= 0) {
        error = "Impossibile tokenizzare la sessione salvata.";
        return false;
    }
    std::vector<llama_token> tokens(n_tokens);
    if (llama_tokenize(impl_->vocab, history.c_str(), history.size(), tokens.data(), tokens.size(), true, true) < 0) {
        error = "Impossibile tokenizzare la sessione salvata.";
        return false;
    }
    const uint32_t n_batch = llama_n_batch(impl_->context);
    for (std::size_t offset = 0; offset < tokens.size(); offset += n_batch) {
        const std::size_t count = std::min<std::size_t>(n_batch, tokens.size() - offset);
        const int used = llama_memory_seq_pos_max(llama_get_memory(impl_->context), 0) + 1;
        if (used + static_cast<int>(count) > llama_n_ctx(impl_->context)) {
            error = "La sessione salvata supera la dimensione del contesto.";
            return false;
        }
        if (llama_decode(impl_->context, llama_batch_get_one(tokens.data() + offset, count)) != 0) {
            error = "Impossibile ripristinare la sessione salvata.";
            return false;
        }
    }
    impl_->previous_formatted_length = history.size();
    return true;
}

bool LLMEngine::load(std::string & error) {
    const auto load_start = std::chrono::steady_clock::now();
    llama_log_set([](enum ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_ERROR) {
            std::fprintf(stderr, "%s", text);
        }
    }, nullptr);

    ggml_backend_load_all();

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = config_.n_gpu_layers;
    model_params.progress_callback = [](float, void *) { return true; };

    impl_->model = llama_model_load_from_file(config_.model_path.c_str(), model_params);
    if (impl_->model == nullptr) {
        error = "Impossibile caricare il modello GGUF: " + config_.model_path;
        return false;
    }

    impl_->vocab = llama_model_get_vocab(impl_->model);
    char description[256];
    if (llama_model_desc(impl_->model, description, sizeof(description)) >= 0) {
        impl_->model_info.description = description;
    }
    impl_->model_info.parameter_count = llama_model_n_params(impl_->model);
    impl_->model_info.size_bytes = llama_model_size(impl_->model);
    impl_->chat_template = llama_model_chat_template(impl_->model, nullptr);
    if (impl_->chat_template == nullptr) {
        error = "Il modello GGUF non contiene un chat template.";
        return false;
    }

    llama_context_params context_params = llama_context_default_params();
    context_params.n_ctx = config_.n_ctx;
    context_params.n_batch = config_.n_ctx;
    if (config_.n_threads > 0) {
        context_params.n_threads = config_.n_threads;
        context_params.n_threads_batch = config_.n_threads;
    }
    impl_->context = llama_init_from_model(impl_->model, context_params);
    if (impl_->context == nullptr) {
        error = "Impossibile creare il contesto di inferenza.";
        return false;
    }

    impl_->sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (config_.temperature == 0.0f) {
        llama_sampler_chain_add(impl_->sampler, llama_sampler_init_greedy());
    } else {
        if (config_.top_k > 0) {
            llama_sampler_chain_add(impl_->sampler, llama_sampler_init_top_k(config_.top_k));
        }
        if (config_.top_p < 1.0f) {
            llama_sampler_chain_add(impl_->sampler, llama_sampler_init_top_p(config_.top_p, 1));
        }
        llama_sampler_chain_add(impl_->sampler, llama_sampler_init_min_p(0.05f, 1));
        llama_sampler_chain_add(impl_->sampler, llama_sampler_init_temp(config_.temperature));
        llama_sampler_chain_add(impl_->sampler, llama_sampler_init_dist(config_.seed));
    }

    if (!config_.system_prompt.empty()) {
        impl_->messages.push_back({"system", config_.system_prompt});
    }

    const auto load_end = std::chrono::steady_clock::now();
    impl_->stats.load_ms = std::chrono::duration<double, std::milli>(load_end - load_start).count();

    return true;
}

bool LLMEngine::chat(const std::string & user_input, const TokenCallback & on_token,
                     std::string & response, std::string & error) {
    if (impl_->model == nullptr || impl_->context == nullptr || impl_->sampler == nullptr) {
        error = "Il modello non è stato caricato.";
        return false;
    }
    if (impl_->context_is_full) {
        error = "Il contesto ha raggiunto la dimensione massima.";
        return false;
    }

    impl_->messages.push_back({"user", user_input});
    std::string full_prompt;
    if (!format_chat_prompt(impl_->chat_template, impl_->messages, true, full_prompt) ||
        impl_->previous_formatted_length > full_prompt.size()) {
        error = "Impossibile applicare il chat template.";
        return false;
    }

    const std::string prompt = full_prompt.substr(impl_->previous_formatted_length);
    const bool add_bos = llama_memory_seq_pos_max(llama_get_memory(impl_->context), 0) == -1;
    const int n_prompt = -llama_tokenize(impl_->vocab, prompt.c_str(), prompt.size(), nullptr, 0, add_bos, true);
    if (n_prompt <= 0) {
        error = "Impossibile tokenizzare il prompt formattato.";
        return false;
    }

    std::vector<llama_token> prompt_tokens(n_prompt);
    if (llama_tokenize(impl_->vocab, prompt.c_str(), prompt.size(), prompt_tokens.data(),
                       prompt_tokens.size(), add_bos, true) < 0) {
        error = "Impossibile tokenizzare il prompt formattato.";
        return false;
    }

    response.clear();
    ThinkingFilter thinking_filter(on_token);
    const uint32_t n_batch = llama_n_batch(impl_->context);
    for (std::size_t offset = 0; offset < prompt_tokens.size(); offset += n_batch) {
        const std::size_t n_tokens = std::min<std::size_t>(n_batch, prompt_tokens.size() - offset);
        const int n_ctx_used = llama_memory_seq_pos_max(llama_get_memory(impl_->context), 0) + 1;
        if (n_ctx_used + static_cast<int>(n_tokens) > llama_n_ctx(impl_->context)) {
            impl_->context_is_full = true;
            error = "Il contesto ha raggiunto la dimensione massima.";
            return false;
        }
        llama_batch batch = llama_batch_get_one(prompt_tokens.data() + offset, n_tokens);
        const auto decode_start = std::chrono::steady_clock::now();
        if (llama_decode(impl_->context, batch) != 0) {
            error = "Impossibile elaborare il batch corrente.";
            return false;
        }
        const auto decode_end = std::chrono::steady_clock::now();
        const double decode_ms = std::chrono::duration<double, std::milli>(decode_end - decode_start).count();
        impl_->stats.prompt_ms += decode_ms;
        impl_->stats.prompt_tokens += batch.n_tokens;
    }

    for (int generated = 0; generated < config_.n_predict; ++generated) {
        llama_token next_token = llama_sampler_sample(impl_->sampler, impl_->context, -1);
        if (llama_vocab_is_eog(impl_->vocab, next_token)) {
            break;
        }

        std::string piece;
        if (!token_to_piece(impl_->vocab, next_token, piece)) {
            error = "Impossibile convertire un token in testo.";
            return false;
        }
        response += piece;
        impl_->stats.generated_tokens += 1;
        if (config_.hide_thinking) {
            thinking_filter.consume(piece);
        } else {
            on_token(piece);
        }

        const int n_ctx_used = llama_memory_seq_pos_max(llama_get_memory(impl_->context), 0) + 1;
        if (n_ctx_used + 1 > llama_n_ctx(impl_->context)) {
            impl_->context_is_full = true;
            break;
        }
        llama_batch batch = llama_batch_get_one(&next_token, 1);
        const auto decode_start = std::chrono::steady_clock::now();
        if (llama_decode(impl_->context, batch) != 0) {
            error = "Impossibile elaborare il batch corrente.";
            return false;
        }
        const auto decode_end = std::chrono::steady_clock::now();
        impl_->stats.generation_ms += std::chrono::duration<double, std::milli>(decode_end - decode_start).count();
    }

    if (config_.hide_thinking) {
        thinking_filter.finish();
    }

    impl_->messages.push_back({"assistant", response});
    std::string completed_history;
    if (!format_chat_prompt(impl_->chat_template, impl_->messages, false, completed_history)) {
        error = "Impossibile aggiornare la cronologia della chat.";
        return false;
    }
    impl_->previous_formatted_length = completed_history.size();
    return true;
}

void LLMEngine::reset() {
    if (impl_->context != nullptr) {
        llama_memory_clear(llama_get_memory(impl_->context), false);
    }
    if (impl_->sampler != nullptr) {
        llama_sampler_reset(impl_->sampler);
    }

    impl_->messages.clear();
    impl_->previous_formatted_length = 0;
    impl_->context_is_full = false;
    if (!config_.system_prompt.empty()) {
        impl_->messages.push_back({"system", config_.system_prompt});
    }
}

LLMEngineStats LLMEngine::stats() const {
    return impl_->stats;
}

LLMEngineModelInfo LLMEngine::model_info() const {
    return impl_->model_info;
}
