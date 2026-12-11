#include "Model.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace {
constexpr std::uint16_t leaf = 65535;

class Reader {
public:
    Reader(const void* bytes, std::size_t n)
        : p_(static_cast<const std::uint8_t*>(bytes)), remaining_(n) {
        if (!p_ || n > 8 * 1024 * 1024) throw std::invalid_argument("Invalid model size");
    }
    const std::uint8_t* take(std::size_t n) {
        if (n > remaining_) throw std::invalid_argument("Truncated model");
        const auto* start = p_;
        p_ += n;
        remaining_ -= n;
        return start;
    }
    std::uint16_t u16() {
        const auto* b = take(2);
        return static_cast<std::uint16_t>(b[0] | (std::uint16_t(b[1]) << 8));
    }
    float number() {
        const auto* b = take(4);
        const std::uint32_t bits = std::uint32_t(b[0]) | (std::uint32_t(b[1]) << 8) |
                                   (std::uint32_t(b[2]) << 16) | (std::uint32_t(b[3]) << 24);
        float f;
        static_assert(sizeof(f) == sizeof(bits), "Model requires IEEE binary32");
        std::memcpy(&f, &bits, sizeof(f));
        if (!std::isfinite(f)) throw std::invalid_argument("Non-finite model value");
        return f;
    }
    std::string string() {
        const auto n = u16();
        if (n > 512) throw std::invalid_argument("Model name too long");
        return std::string(reinterpret_cast<const char*>(take(n)), n);
    }
    bool done() const { return !remaining_; }
private:
    const std::uint8_t* p_;
    std::size_t remaining_;
};

std::string fold(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
    return s;
}
}

SAModel::SAModel(const void* data, std::size_t size) {
    Reader r(data, size);
    const auto* magic=r.take(8);
    bool second=!std::memcmp(magic,"SPKRT002",8);
    if (!second && std::memcmp(magic, "SPKRT001", 8)) throw std::invalid_argument("Unknown speaker model format");
    threshold = r.number();
    if (second) { blindSpeech_=*r.take(1)!=0; sequenceScale_=r.number(); }
    if (threshold < 0 || threshold > 1) throw std::invalid_argument("Invalid assignment threshold");
    book = r.string();
    for (auto& f : unseen_) f = r.number();
    const auto names = r.u16();
    if (names > 4096) throw std::invalid_argument("Invalid lexicon size");
    for (unsigned i = 0; i < names; ++i) {
        const auto name = r.string();
        std::array<float, 8> prior;
        for (auto& f : prior) f = r.number();
        if (!priors_.emplace(fold(name), prior).second) throw std::invalid_argument("Duplicate model name");
        if (!name.empty()) {
            lexicon.push_back(name);
            if (prior[3] > 0) lexicon.push_back("!system!" + name);
        }
    }
    for (auto& v : bias_) v = r.number();
    const auto treeCount = r.u16();
    if (!treeCount || treeCount > 4096) throw std::invalid_argument("Invalid tree count");
    for (unsigned t = 0; t < treeCount; ++t) {
        Tree tree;
        tree.output = *r.take(1);
        if (tree.output > (second ? 5 : 4)) throw std::invalid_argument("Invalid tree output");
        const auto count = r.u16();
        if (!count || count > 8191) throw std::invalid_argument("Invalid tree size");
        tree.nodes.reserve(count);
        for (unsigned i = 0; i < count; ++i) {
            Node node{r.u16(), r.u16(), r.number()};
            if (node.feature != leaf &&
                (node.feature >= (tree.output == 4 ? 76 : tree.output == 5 ? 48 : 32) || node.right <= i + 1 || node.right >= count))
                throw std::invalid_argument("Invalid tree branch");
            tree.nodes.push_back(node);
        }
        (tree.output == 4 ? sourceTrees_ : tree.output == 5 ? sequenceTrees_ : kindTrees_).push_back(std::move(tree));
    }
    if (!r.done()) throw std::invalid_argument("Unexpected model data");
}

float SAModel::Tree::score(const float* features) const {
    std::size_t i = 0;
    while (nodes[i].feature != leaf) {
        const auto& node = nodes[i];
        i = features[node.feature] <= node.value ? i + 1 : node.right;
    }
    return nodes[i].value;
}

std::array<float, 4> SAModel::kind(const std::array<float, 32>& features) const {
    std::array<float, 4> logits{bias_[0], bias_[1], bias_[2], bias_[3]};
    for (const auto& t : kindTrees_) logits[t.output] += t.score(features.data());
    return logits;
}

float SAModel::source(const std::array<float, 64>& features, int kind,
                      const std::string& name, bool authorizedBook) const {
    if (kind < 0 || kind > 3) throw std::invalid_argument("Invalid event kind");
    std::array<float, 76> augmented{};
    std::copy(features.begin(), features.end(), augmented.begin());
    augmented[64 + kind] = 1.f;
    if (blindSpeech_ && kind==0) augmented[18]=0.f;
    const auto match = authorizedBook && !(blindSpeech_ && kind==0) ? priors_.find(fold(name)) : priors_.end();
    const auto& prior = match == priors_.end() ? unseen_ : match->second;
    std::copy(prior.begin(), prior.end(), augmented.begin() + 68);
    float score = bias_[4];
    for (const auto& t : sourceTrees_) score += t.score(augmented.data());
    return score;
}

float SAModel::sequence(const std::array<float,48>& features) const {
    float result=0.f;
    for (const auto& t:sequenceTrees_) result+=t.score(features.data());
    return result*sequenceScale_;
}
