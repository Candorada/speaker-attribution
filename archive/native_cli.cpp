#include "SpeakerCore.h"
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
std::string read(const char *path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error(std::string("Cannot open ") + path);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}
}

int main(int argc, char **argv) {
    try {
        const std::string action = argc > 1 ? argv[1] : "";
        const bool infer = action == "infer";
        const int required = infer ? 6 : 5;
        if ((!infer && action != "features") || argc < required || argc > required + 1) {
            std::cerr << "speaker_cli infer CHAPTER.txt BOOK NUMBER MODEL [STATE.txt]\n"
                         "speaker_cli features CHAPTER.txt BOOK NUMBER [STATE.txt]\n";
            return 2;
        }
        const auto text = read(argv[2]);
        const auto state = argc > required ? read(argv[required]) : std::string();
        const char *prior = state.empty() ? nullptr : state.c_str();
        const int chapter = std::stoi(argv[4]);
        const auto model = infer ? read(argv[5]) : std::string();
        std::unique_ptr<char, decltype(&sa_free)> result(
            infer ? sa_infer_json(text.data(), text.size(), argv[3], chapter, prior, model.data(), model.size())
                  : sa_features_json(text.data(), text.size(), argv[3], chapter, prior), sa_free);
        if (!result) throw std::runtime_error("Native reader returned no result");
        std::cout << result.get() << '\n';
        return std::string_view(result.get()).find("{\"error\":") == 0 ? 1 : 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        return 2;
    }
}
