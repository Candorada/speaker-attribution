#include "Sequence.hpp"
#include <cmath>

namespace speaker {
namespace {
using Probabilities = std::vector<std::vector<float>>;
using Positions = std::vector<std::vector<int>>;

// Sum over all possible neighboring speakers. An immediate reply usually changes
// owner; a distant utterance starts a new exchange. A missing candidate has zero mass.
Probabilities turnPass(const Chapter& chapter, const std::vector<ScoredUnit>& rows,
                       const Positions& positions, int direction) {
    Probabilities mass(rows.size());
    int last = -1;
    for (int i = direction > 0 ? 0 : int(rows.size()) - 1;
         i >= 0 && i < int(rows.size()); i += direction) {
        const auto& row = rows[i];
        mass[i] = row.probs;
        if (row.kind != 0) continue;
        if (last >= 0 && !row.hard) {
            const int gap = std::abs(chapter.units[last].line - chapter.units[i].line);
            const float discourageSame = gap == 0 ? -.35f : gap == 1 ? .97f :
                                         gap <= 3 ? .85f : gap <= 6 ? .50f : 0.f;
            float sum = mass[i][0];
            for (size_t k = 1; k < row.probs.size(); ++k) {
                int pos = positions[last][row.features.ids[k] + 1];
                if (pos >= 0) mass[i][k] *= 1.f - discourageSame * mass[last][pos];
                sum += mass[i][k];
            }
            for (float& p : mass[i]) p /= sum;
        }
        last = i;
    }
    return mass;
}
}

SequenceFrame sequenceInputs(const Chapter& chapter, const std::vector<ScoredUnit>& rows) {
    Positions positions(rows.size(), std::vector<int>(chapter.people.size() + 1, -1));
    for (size_t i = 0; i < rows.size(); ++i)
        for (size_t k = 0; k < rows[i].features.ids.size(); ++k)
            positions[i][rows[i].features.ids[k]+1] = int(k);
    auto forward = turnPass(chapter, rows, positions, 1);
    auto backward = turnPass(chapter, rows, positions, -1);
    SequenceFrame out(rows.size());
    for (int i = 0; i < int(rows.size()); ++i) {
        const auto& row = rows[i];
        const int line = chapter.units[i].line;
        std::array<int,4> neighbors{-1,-1,-1,-1};
        std::vector<float> support(row.probs.size(), 0.f), alternatives(row.probs.size(), 0.f);
        for (int direction : {-1,1}) {
            int seen = 0;
            for (int j = i + direction; j >= 0 && j < int(rows.size()) && std::abs(i-j) <= 12; j += direction) {
                const int gap = std::abs(chapter.units[j].line - line);
                if (gap > 24) break;
                const auto& other = rows[j];
                if (other.kind != 0) continue;
                if (seen < 2) neighbors[(direction < 0 ? 0 : 2) + seen] = j;
                ++seen;
                float leadProb = 0.f;
                if (chapter.lead >= 0) {
                    int lead = positions[j][chapter.lead+1];
                    if (lead >= 0) leadProb = other.probs[lead];
                }
                const float weight = 1.f / (1.f + .18f * gap + .20f * std::abs(i-j));
                for (size_t k = 0; k < row.probs.size(); ++k) {
                    int id = row.features.ids[k], pos = positions[j][id+1];
                    if (pos < 0) continue;
                    float p = other.probs[pos];
                    support[k] += weight * p;
                    alternatives[k] += weight * (id == chapter.lead ? p : std::min(1.f,p/std::max(.06f,1.f-leadProb)));
                }
            }
        }
        const float maxSupport = *std::max_element(support.begin(),support.end());
        const float maxAlt = *std::max_element(alternatives.begin(),alternatives.end());
        const float maximum = *std::max_element(row.probs.begin(),row.probs.end());
        float jointSum = 0.f;
        std::vector<float> joint(row.probs.size());
        for (size_t k = 0; k < joint.size(); ++k) {
            joint[k] = forward[i][k] * backward[i][k] / std::max(1e-8f,row.probs[k]);
            jointSum += joint[k];
        }
        for (size_t k = 0; k < row.probs.size(); ++k) {
            std::array<float,48> f{};
            int id = row.features.ids[k];
            const auto& own = row.features.fs[k];
            f[0] = joint[k]/std::max(1e-8f,jointSum);
            f[1] = forward[i][k]; f[2] = backward[i][k];
            f[3] = support[k]/std::max(.01f,maxSupport);
            f[4] = row.probs[k]; f[5] = row.probs[k]-maximum;
            f[6] = id < 0; f[7] = own[17];
            f[8] = alternatives[k]/std::max(.01f,maxAlt);
            f[9] = own[20]; f[10] = own[22]; f[11] = own[23]; f[12] = own[30]; f[13] = own[31];
            f[14] = own[35]; f[15] = own[39]; f[16] = own[42]; f[17] = own[46];
            f[18] = own[48]; f[19] = own[49]; f[20] = own[50]; f[21] = own[51];
            f[22] = own[54]; f[23] = own[55]; f[24] = own[56]; f[25] = own[57];
            f[26] = own[28]; f[27] = own[29];
            for (size_t h = 0; h < neighbors.size(); ++h) {
                int j = neighbors[h];
                if (j < 0) continue;
                size_t start = 28 + h*5;
                int gap = std::abs(chapter.units[j].line-line);
                f[start] = 1.f/(1+gap);
                int pos = positions[j][id+1];
                if (pos < 0) continue;
                const auto& near = rows[j];
                const auto& evidence = near.features.fs[pos];
                f[start+1] = near.probs[pos];
                // A character addressed by the preceding voice is a plausible next speaker.
                f[start+2] = evidence[30] + evidence[31] + evidence[33];
                f[start+3] = near.hard;
                f[start+4] = evidence[48] + evidence[49] + evidence[50];
            }
            out[i].push_back(f);
        }
    }
    return out;
}

void scoreSequence(const SAModel& model, const Chapter& chapter, std::vector<ScoredUnit>& rows) {
    if (!model.hasSequence()) return;
    auto inputs = sequenceInputs(chapter,rows);
    for (size_t i = 0; i < rows.size(); ++i) {
        auto& row = rows[i];
        if (row.hard || row.kind != 0) continue;
        for (size_t k = 0; k < row.probs.size(); ++k)
            row.probs[k] = std::log(std::max(1e-7f,row.probs[k])) + model.sequence(inputs[i][k]);
        const float highest = *std::max_element(row.probs.begin(),row.probs.end());
        float sum = 0.f;
        for (float& p : row.probs) { p=std::exp(p-highest); sum += p; }
        for (float& p : row.probs) p /= sum;
    }
}
}
