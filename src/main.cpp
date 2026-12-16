#include "llm_engine.h"

#include <cstdio>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>

namespace {

struct Options {
    LLMEngineConfig engine;
    std::string prompt;
    std::string prompt_file_path;
    std::string system_file_path;
    std::string session_path;
    std::string output_path;
    bool interactive = false;
    bool show_timings = false;
    bool show_help = false;
    bool show_info = false;
};

void print_usage(const char * program_name) {
    std::fprintf(stderr, "Uso: %s -m MODELLO.gguf [OPZIONI] [PROMPT]\n", program_name);
}

void print_help(const char * program_name) {
    print_usage(program_name);
    std::printf("\nOpzioni:\n");
    std::printf("  -m FILE.gguf          modello GGUF da caricare (obbligatorio)\n");
    std::printf("  --system TESTO        prompt di sistema\n");
    std::printf("  --system-file FILE    legge il prompt di sistema da un file\n");
    std::printf("  --prompt-file FILE    legge il prompt da un file di testo\n");
    std::printf("  -n N                  numero massimo di token (predefinito: 128)\n");
    std::printf("  -c N                  dimensione del contesto (predefinito: 2048)\n");
    std::printf("  -ngl N                livelli GPU (predefinito: 0)\n");
    std::printf("  --threads N           thread CPU per prompt e generazione\n");
    std::printf("  -t, --temp T          temperatura del sampling (predefinito: 0)\n");
    std::printf("  --seed N              seed del sampling\n");
    std::printf("  --top-k N             filtro top-k\n");
    std::printf("  --top-p P             filtro top-p\n");
    std::printf("  -i                    chat interattiva\n");
    std::printf("  --hide-thinking       nasconde il contenuto <think> di Qwen3\n");
    std::printf("  --output FILE         aggiunge il transcript della sessione a FILE\n");
    std::printf("  --session FILE        salva e ripristina la conversazione\n");
    std::printf("  --timings             mostra tempi di caricamento e generazione\n");
    std::printf("  --info                mostra metadati del modello e termina\n");
    std::printf("  -h, --help            mostra questa guida\n");
    std::printf("\nComandi interattivi:\n");
    std::printf("  /reset                avvia una nuova conversazione senza ricaricare il modello\n");
    std::printf("  /info                 mostra i metadati del modello caricato\n");
    std::printf("  /help                 mostra i comandi della chat interattiva\n");
}

bool parse_options(int argc, char ** argv, Options & options, std::string & error) {
    error = "Opzioni non valide o incomplete. Usa --help per visualizzare la guida.";
    int i = 1;
    for (; i < argc; ++i) {
        const bool option_requires_value =
            std::strcmp(argv[i], "-m") == 0 || std::strcmp(argv[i], "--system") == 0 ||
            std::strcmp(argv[i], "--system-file") == 0 ||
            std::strcmp(argv[i], "--prompt-file") == 0 || std::strcmp(argv[i], "--output") == 0 ||
            std::strcmp(argv[i], "--session") == 0 ||
            std::strcmp(argv[i], "-n") == 0 || std::strcmp(argv[i], "-c") == 0 ||
            std::strcmp(argv[i], "-ngl") == 0 || std::strcmp(argv[i], "--threads") == 0 ||
            std::strcmp(argv[i], "-t") == 0 || std::strcmp(argv[i], "--temp") == 0 ||
            std::strcmp(argv[i], "--seed") == 0 || std::strcmp(argv[i], "--top-k") == 0 ||
            std::strcmp(argv[i], "--top-p") == 0;
        if (option_requires_value && i + 1 >= argc) {
            error = std::string("Manca un valore per l'opzione: ") + argv[i];
            return false;
        }
        if (std::strcmp(argv[i], "-h") == 0 || std::strcmp(argv[i], "--help") == 0) {
            options.show_help = true;
        } else if (std::strcmp(argv[i], "--info") == 0) {
            options.show_info = true;
        } else if (std::strcmp(argv[i], "-m") == 0 && i + 1 < argc) {
            options.engine.model_path = argv[++i];
        } else if (std::strcmp(argv[i], "--system") == 0 && i + 1 < argc) {
            options.engine.system_prompt = argv[++i];
        } else if (std::strcmp(argv[i], "--system-file") == 0 && i + 1 < argc) {
            options.system_file_path = argv[++i];
        } else if (std::strcmp(argv[i], "--prompt-file") == 0 && i + 1 < argc) {
            options.prompt_file_path = argv[++i];
        } else if (std::strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
            options.output_path = argv[++i];
        } else if (std::strcmp(argv[i], "--session") == 0 && i + 1 < argc) {
            options.session_path = argv[++i];
        } else if (std::strcmp(argv[i], "--timings") == 0) {
            options.show_timings = true;
        } else if (std::strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            try { options.engine.n_predict = std::stoi(argv[++i]); } catch (...) { error = "Valore non valido per -n."; return false; }
        } else if (std::strcmp(argv[i], "-c") == 0 && i + 1 < argc) {
            try { options.engine.n_ctx = std::stoi(argv[++i]); } catch (...) { error = "Valore non valido per -c."; return false; }
        } else if (std::strcmp(argv[i], "-ngl") == 0 && i + 1 < argc) {
            try { options.engine.n_gpu_layers = std::stoi(argv[++i]); } catch (...) { error = "Valore non valido per -ngl."; return false; }
        } else if (std::strcmp(argv[i], "--threads") == 0 && i + 1 < argc) {
            try { options.engine.n_threads = std::stoi(argv[++i]); } catch (...) { error = "Valore non valido per --threads."; return false; }
        } else if ((std::strcmp(argv[i], "-t") == 0 || std::strcmp(argv[i], "--temp") == 0) && i + 1 < argc) {
            try { options.engine.temperature = std::stof(argv[++i]); } catch (...) { error = "Valore non valido per la temperatura."; return false; }
        } else if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            try {
                const unsigned long parsed_seed = std::stoul(argv[++i]);
                if (parsed_seed > std::numeric_limits<uint32_t>::max()) {
                    error = "Il seed deve essere compreso fra 0 e 4294967295.";
                    return false;
                }
                options.engine.seed = static_cast<uint32_t>(parsed_seed);
            } catch (...) { error = "Valore non valido per --seed."; return false; }
        } else if (std::strcmp(argv[i], "--top-k") == 0 && i + 1 < argc) {
            try { options.engine.top_k = std::stoi(argv[++i]); } catch (...) { error = "Valore non valido per --top-k."; return false; }
        } else if (std::strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            try { options.engine.top_p = std::stof(argv[++i]); } catch (...) { error = "Valore non valido per --top-p."; return false; }
        } else if (std::strcmp(argv[i], "--hide-thinking") == 0) {
            options.engine.hide_thinking = true;
        } else if (std::strcmp(argv[i], "-i") == 0) {
            options.interactive = true;
        } else if (argv[i][0] == '-') {
            error = std::string("Opzione non riconosciuta: ") + argv[i];
            return false;
        } else {
            break;
        }
    }

    if (options.show_help) {
        return true;
    }
    if (options.engine.model_path.empty()) {
        error = "Manca il percorso del modello: usa -m FILE.gguf.";
        return false;
    }
    if (options.engine.n_predict <= 0) {
        error = "-n deve essere maggiore di zero.";
        return false;
    }
    if (options.engine.n_ctx <= 0) {
        error = "-c deve essere maggiore di zero.";
        return false;
    }
    if (options.engine.n_threads < 0) {
        error = "--threads non pu\u00f2 essere negativo.";
        return false;
    }
    if (options.engine.top_k < 0) {
        error = "--top-k non pu\u00f2 essere negativo.";
        return false;
    }
    if (!std::isfinite(options.engine.top_p) || options.engine.top_p <= 0.0f || options.engine.top_p > 1.0f) {
        error = "--top-p deve essere maggiore di zero e non superiore a uno.";
        return false;
    }
    if (!std::isfinite(options.engine.temperature) || options.engine.temperature < 0.0f) {
        error = "La temperatura deve essere un numero maggiore o uguale a zero.";
        return false;
    }
    if (i < argc) {
        options.prompt = argv[i++];
        for (; i < argc; ++i) {
            options.prompt += " ";
            options.prompt += argv[i];
        }
    }
    return options.show_info || options.interactive || !options.prompt.empty() || !options.prompt_file_path.empty();
}

void print_timings(const LLMEngineStats & stats) {
    std::printf("\nTempi:\n");
    std::printf("  caricamento: %.2f ms\n", stats.load_ms);
    std::printf("  prompt: %d token in %.2f ms", stats.prompt_tokens, stats.prompt_ms);
    if (stats.prompt_ms > 0.0) {
        std::printf(" (%.2f token/s)", stats.prompt_tokens * 1000.0 / stats.prompt_ms);
    }
    std::printf("\n");
    std::printf("  generazione: %d token in %.2f ms", stats.generated_tokens, stats.generation_ms);
    if (stats.generation_ms > 0.0) {
        std::printf(" (%.2f token/s)", stats.generated_tokens * 1000.0 / stats.generation_ms);
    }
    std::printf("\n");
}

void write_session_header(std::ofstream & transcript, const LLMEngineConfig & config,
                          const LLMEngineModelInfo & model_info, const std::string & system_file_path,
                          const std::string & prompt_file_path) {
    transcript << "=== Stage Llama session ===\n";
    transcript << "model: " << config.model_path << "\n";
    transcript << "model_description: " << model_info.description << "\n";
    transcript << "model_parameters: " << model_info.parameter_count << "\n";
    transcript << "model_size_bytes: " << model_info.size_bytes << "\n";
    transcript << "context: " << config.n_ctx << "\n";
    if (config.n_threads > 0) {
        transcript << "threads: " << config.n_threads << "\n";
    } else {
        transcript << "threads: default\n";
    }
    transcript << "max_tokens: " << config.n_predict << "\n";
    transcript << "temperature: " << config.temperature << "\n";
    transcript << "top_k: " << config.top_k << "\n";
    transcript << "top_p: " << config.top_p << "\n";
    transcript << "seed: " << config.seed << "\n";
    transcript << "hide_thinking: " << (config.hide_thinking ? "true" : "false") << "\n";
    if (!config.system_prompt.empty()) {
        transcript << "system: " << config.system_prompt << "\n";
    }
    if (!system_file_path.empty()) {
        transcript << "system_file: " << system_file_path << "\n";
    }
    if (!prompt_file_path.empty()) {
        transcript << "prompt_file: " << prompt_file_path << "\n";
    }
    transcript << "\n";
}

void print_model_info(const LLMEngineModelInfo & model_info) {
    std::printf("Informazioni sul modello:\n");
    std::printf("  descrizione: %s\n", model_info.description.c_str());
    std::printf("  parametri: %llu\n", static_cast<unsigned long long>(model_info.parameter_count));
    std::printf("  dimensione: %llu byte\n", static_cast<unsigned long long>(model_info.size_bytes));
}

} // namespace

int main(int argc, char ** argv) {
    Options options;
    std::string error;
    if (!parse_options(argc, argv, options, error)) {
        print_usage(argv[0]);
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    if (options.show_help) {
        print_help(argv[0]);
        return 0;
    }
    if (!options.show_info && !options.system_file_path.empty()) {
        if (!options.engine.system_prompt.empty()) {
            std::fprintf(stderr, "--system-file non pu\u00f2 essere usato con --system.\n");
            return 1;
        }
        std::ifstream system_file(options.system_file_path);
        if (!system_file) {
            std::fprintf(stderr, "Impossibile aprire il file del prompt di sistema: %s\n", options.system_file_path.c_str());
            return 1;
        }
        std::ostringstream system_buffer;
        system_buffer << system_file.rdbuf();
        options.engine.system_prompt = system_buffer.str();
        if (options.engine.system_prompt.empty()) {
            std::fprintf(stderr, "Il file del prompt di sistema \u00e8 vuoto: %s\n", options.system_file_path.c_str());
            return 1;
        }
    }
    if (!options.show_info && !options.prompt_file_path.empty()) {
        if (options.interactive || !options.prompt.empty()) {
            std::fprintf(stderr, "--prompt-file non pu\u00f2 essere usato con -i o con un prompt nella riga di comando.\n");
            return 1;
        }
        std::ifstream prompt_file(options.prompt_file_path);
        if (!prompt_file) {
            std::fprintf(stderr, "Impossibile aprire il file del prompt: %s\n", options.prompt_file_path.c_str());
            return 1;
        }
        std::ostringstream prompt_buffer;
        prompt_buffer << prompt_file.rdbuf();
        options.prompt = prompt_buffer.str();
        if (options.prompt.empty()) {
            std::fprintf(stderr, "Il file del prompt \u00e8 vuoto: %s\n", options.prompt_file_path.c_str());
            return 1;
        }
    }

    LLMEngine engine(options.engine);
    if (!engine.load(error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    if (!options.session_path.empty() && !engine.load_session(options.session_path, error)) {
        std::fprintf(stderr, "%s\n", error.c_str());
        return 1;
    }
    if (options.show_info) {
        print_model_info(engine.model_info());
        return 0;
    }

    std::ofstream transcript;
    if (!options.output_path.empty()) {
        transcript.open(options.output_path, std::ios::app);
        if (!transcript) {
            std::fprintf(stderr, "Impossibile aprire il file di output: %s\n", options.output_path.c_str());
            return 1;
        }
        write_session_header(transcript, options.engine, engine.model_info(), options.system_file_path,
                             options.prompt_file_path);
        transcript.flush();
    }

    const auto process_turn = [&](const std::string & user_input) {
        if (!options.interactive) {
            std::printf("Utente: %s\n", user_input.c_str());
        }
        std::printf("Assistente: ");
        std::fflush(stdout);

        std::string response;
        std::string visible_response;
        if (!engine.chat(user_input, [&visible_response](const std::string & piece) {
                std::fwrite(piece.data(), 1, piece.size(), stdout);
                std::fflush(stdout);
                visible_response += piece;
            }, response, error)) {
            std::fprintf(stderr, "\n%s\n", error.c_str());
            return false;
        }
        std::printf("\n");

        if (transcript.is_open()) {
            transcript << "Utente: " << user_input << "\n";
            transcript << "Assistente: " << (options.engine.hide_thinking ? visible_response : response) << "\n\n";
            transcript.flush();
        }
        if (!options.session_path.empty() && !engine.save_session(options.session_path, error)) {
            std::fprintf(stderr, "\n%s\n", error.c_str());
            return false;
        }
        return true;
    };

    if (!options.interactive) {
        const int exit_code = process_turn(options.prompt) ? 0 : 1;
        if (options.show_timings) {
            print_timings(engine.stats());
        }
        return exit_code;
    }

    std::printf("Chat interattiva: premi Invio su una riga vuota per uscire; usa /help per i comandi.\n");
    std::string user_input;
    while (true) {
        std::printf("> ");
        if (!std::getline(std::cin, user_input) || user_input.empty()) {
            break;
        }
        if (user_input == "/help") {
            std::printf("Comandi: /reset azzera la conversazione; /info mostra i metadati del modello.\n");
            continue;
        }
        if (user_input == "/info") {
            print_model_info(engine.model_info());
            continue;
        }
        if (user_input == "/reset") {
            engine.reset();
            std::printf("Conversazione azzerata.\n");
            if (transcript.is_open()) {
                transcript << "--- Conversazione azzerata ---\n\n";
                transcript.flush();
            }
            if (!options.session_path.empty() && !engine.save_session(options.session_path, error)) {
                std::fprintf(stderr, "%s\n", error.c_str());
                return 1;
            }
            continue;
        }
        if (!process_turn(user_input)) {
            if (error == "Il contesto ha raggiunto la dimensione massima.") {
                std::fprintf(stderr, "Usa /reset per iniziare una nuova conversazione.\n");
                continue;
            }
            if (options.show_timings) {
                print_timings(engine.stats());
            }
            return 1;
        }
    }
    if (options.show_timings) {
        print_timings(engine.stats());
    }
    return 0;
}
