#pragma once
#include "Sequence.hpp"
#include <cmath>
#include <cstring>

namespace speaker {
// A release can carry two compact models with complementary discourse heads.
// The primary model determines event kind, and agreeing heads mix source probabilities.
struct MobileWeights {
    const unsigned char* primary;
    size_t primarySize;
    const unsigned char* previous = nullptr;
    size_t previousSize = 0;
    float previousWeight = 0.f;
    bool geometric = false;
    explicit MobileWeights(const void* data,size_t n)
        : primary(static_cast<const unsigned char*>(data)),primarySize(n) {
        if (!primary || n < 8 || std::memcmp(primary,"SPKENS01",8)!=0) return;
        if (n < 24 || n > 8*1024*1024) throw std::invalid_argument("Invalid ensemble size");
        auto u32 = [&](size_t i) {
            return uint32_t(primary[i]) | (uint32_t(primary[i+1])<<8) |
                   (uint32_t(primary[i+2])<<16) | (uint32_t(primary[i+3])<<24);
        };
        uint32_t scaleBits=u32(8);
        std::memcpy(&previousWeight,&scaleBits,4);
        primarySize=u32(12);
        previousSize=u32(16);
        const uint32_t method = u32(20);
        geometric = method == 1;
        if (!std::isfinite(previousWeight) || previousWeight < 0 || previousWeight > 1 ||
            method>1 || !primarySize || !previousSize || uint64_t(primarySize)+previousSize!=n-24)
            throw std::invalid_argument("Invalid ensemble parameters");
        primary+=24; previous=primary+primarySize;
    }
};

void legacyScoreSequence(const SAModel&,const Chapter&,std::vector<ScoredUnit>&);

inline void blendSources(std::vector<ScoredUnit>& newer,const std::vector<ScoredUnit>& older,const MobileWeights& weights) {
    for (size_t i=0; i<newer.size(); ++i) {
        auto& current=newer[i];
        const auto& prior=older[i];
        if (current.hard || current.kind!=prior.kind) continue;
        // Both readers receive the same enriched Chapter and hence candidate ordering.
        float total = 0.f;
        for (size_t k=0; k<current.probs.size(); ++k) {
            if (weights.geometric) {
                current.probs[k]=std::exp((1.f-weights.previousWeight)*std::log(std::max(1e-8f,current.probs[k]))+
                                          weights.previousWeight*std::log(std::max(1e-8f,prior.probs[k])));
                total += current.probs[k];
            } else {
                current.probs[k] += weights.previousWeight*(prior.probs[k]-current.probs[k]);
            }
        }
        if (weights.geometric)
            for (float& p : current.probs) p /= total;
    }
}
}
