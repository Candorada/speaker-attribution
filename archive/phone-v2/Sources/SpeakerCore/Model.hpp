#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

class SAModel {
public:
    SAModel(const void* data, std::size_t size);
    std::array<float, 4> kind(const std::array<float, 32>& features) const;
    float source(const std::array<float, 64>& features, int kind,
                 const std::string& name, bool authorizedBook = true) const;
    float sequence(const std::array<float, 48>& features) const;
    bool hasSequence() const { return !sequenceTrees_.empty() && sequenceScale_>0.f; }

    float threshold;
    std::string book;
    std::vector<std::string> lexicon;

private:
    struct Node {
        std::uint16_t feature;
        std::uint16_t right;
        float value;
    };
    struct Tree {
        std::uint8_t output;
        std::vector<Node> nodes;
        float score(const float* features) const;
    };
    std::array<float, 5> bias_{};
    std::vector<Tree> kindTrees_, sourceTrees_, sequenceTrees_;
    bool blindSpeech_ = false;
    float sequenceScale_ = 0.f;
    std::unordered_map<std::string, std::array<float, 8>> priors_;
    std::array<float, 8> unseen_{};
};
