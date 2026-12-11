#include "ActionEvidence.hpp"
#include "Ensemble.hpp"
#include "SceneRoles.hpp"
#include "include/SpeakerCore.h"
#include "Features.hpp"
#include "Model.hpp"
#include "Scored.hpp"
#if __has_include("Sequence.hpp")
#include "Sequence.hpp"
#endif
#include <cstdlib>
#include <cstring>

namespace speaker {
inline string quoted(string_view value){
    constexpr char digits[]="0123456789abcdef";
    string out="\"";
    for(unsigned char c:value){
        if(c==34||c==92){out.push_back(92);out.push_back(c);}
        else if(c<32){out+="\\u00";out.push_back(digits[c>>4]);out.push_back(digits[c&15]);}
        else out.push_back(c);
    }
    out+="\"";return out;
}
inline string numeric(float value){
    // All values are finite and bounded. Fixed decimal encoding avoids locale and iOS float-to_chars availability.
    bool negative=value<0;
    int rounded=static_cast<int>(std::lround(std::abs(value)*1000000.));
    string out=negative?"-":"";
    out+=std::to_string(rounded/1000000);
    int rem=rounded%1000000;
    if(rem){auto frac=std::to_string(rem+1000000).substr(1);while(frac.back()=='0')frac.pop_back();out+="."+frac;}
    return out;
}
template<size_t N>string floats(const std::array<float,N>& a){
    string out="[";
    for(size_t i=0;i<N;++i){if(i)out+=",";out+=numeric(a[i]);}
    out+="]";return out;
}
inline string spansJson(const Unit& u){
    string out="[";
    for(size_t i=0;i<u.spans.size();++i){
        if(i)out+=",";
        out+="["+std::to_string(u.spans[i].first)+","+std::to_string(u.spans[i].second)+"]";
    }
    return out+"]";
}
inline const std::array<string,4> kinds={"speech","thought","system","mention"};
inline string features(const Chapter& c){
    string out="{\"state\":"+quoted(c.encodedState)+",\"units\":[";
    for(int i=0;i<int(c.units.size());++i){
        auto& u=c.units[i];
        auto tag=c.explicitTags[i];
        auto row=c.row(i);
        if(i)out+=",";
        out+="{\"spans\":"+spansJson(u)+",\"style\":"+quoted(u.style)+",\"u\":"+floats(row.x)+",\"explicit_speaker\":"+
            (tag.person>=0?quoted(c.people[tag.person].name):"null")+",\"explicit_kind\":"+(tag.kind>=0?quoted(kinds[tag.kind]):"null")+",\"candidates\":[";
        for(size_t k=0;k<row.ids.size();++k){
            if(k)out+=",";
            out+="{\"name\":"+(k?quoted(c.people[row.ids[k]].name):"null")+",\"f\":"+floats(row.fs[k])+"}";
        }
        out+="]}";
    }
    return out+"]}";
}
template<class C>int normalize(C& scores){
    auto best=std::max_element(scores.begin(),scores.end());
    int winner=int(best-scores.begin());
    float sum=0,max=*best;
    for(float& value:scores){value=std::exp(value-max);sum+=value;}
    for(float& value:scores)value/=sum;
    return winner;
}
inline vector<ScoredUnit> scoreUnits(const Chapter& c,const SAModel& model){
    vector<ScoredUnit> scores;
    scores.reserve(c.units.size());
    for(int i=0;i<int(c.units.size());++i){
        ScoredUnit s;
        s.features=c.row(i);
        const auto tag=c.explicitTags[i];
        s.kinds=model.kind(s.features.x);
        s.kind=normalize(s.kinds);
        s.hard=tag.person>=0;
        if(s.hard){s.kind=tag.kind;s.kinds.fill(0);s.kinds[s.kind]=1;}
        for(size_t k=0;k<s.features.ids.size();++k){
            int cand=s.features.ids[k];
            s.probs.push_back(s.hard?float(cand==tag.person):model.source(s.features.fs[k],s.kind,cand<0?"":c.people[cand].name,c.book==model.book));
        }
        if(!s.hard)normalize(s.probs);
        scores.push_back(std::move(s));
    }
    return scores;
}
inline string infer(const Chapter& c,const SAModel& model,const MobileWeights& weights){
    auto scores=scoreUnits(c,model);
#if __has_include("Sequence.hpp")
    scoreSequence(model,c,scores);
    if (weights.previous) {
        SAModel previous(weights.previous,weights.previousSize);
        auto previousScores=scoreUnits(c,previous);
        legacyScoreSequence(previous,c,previousScores);
        blendSources(scores,previousScores,weights);
    }
    applyActionEvidence(c,scores);
#endif
    string doc=sha256(c.text);
    string out="{\"schema\":\"speaker-attribution.mobile.v1\",\"book\":"+quoted(c.book)+",\"chapter\":"+std::to_string(c.chapter)+
               ",\"source_sha256\":"+quoted(doc)+",\"span_unit\":\"utf8-bytes-half-open\",\"state\":"+quoted(c.encodedState)+",\"quotes\":[";
    vector<string> ids;
    vector<bool> seen;
    for(const auto& person:c.people){
        ids.push_back("ch-"+sha256(c.book+string(1,'\0')+lower(person.name)).substr(0,24));
        seen.push_back(person.past||!person.refs.empty());
    }
    bool comma=false;
    for(int i=0;i<int(c.units.size());++i){
        const auto& s=scores[i];
        const auto& row=s.features;
        auto tag=c.explicitTags[i];
        int kind=s.kind;
        bool hard=s.hard;
        if(kind==3)continue;
        const auto& probabilities=s.probs;
        int winner=int(std::max_element(probabilities.begin(),probabilities.end())-probabilities.begin());
        float unknown=probabilities[0];
        float confidence=s.kinds[kind]*probabilities[winner];
        int id=row.ids[winner];
        if(hard){id=tag.person;confidence=1;unknown=0;}
        else if(id<0||confidence<model.threshold)id=-1;
        if(id>=0)seen[id]=true;
        if(comma)out+=",";
        comma=true;
        out+="{\"id\":"+quoted("q-"+std::to_string(c.chapter)+"-"+std::to_string(c.units[i].spans[0].first))+
            ",\"spans\":"+spansJson(c.units[i])+",\"kind\":"+quoted(kinds[kind])+",\"speaker_id\":"+(id<0?"null":quoted(ids[id]))+
            ",\"speaker_label\":"+(id<0?"null":quoted(c.people[id].name))+",\"status\":"+quoted(id<0?"unknown":"assigned")+
            ",\"confidence\":"+numeric(confidence)+",\"unknown_probability\":"+numeric(unknown)+",\"confidence_basis\":"+
            quoted(hard?"explicit-tag":"model-joint")+",\"candidates\":[";
        for(size_t k=0;k<row.ids.size();++k){
            if(k)out+=",";
            int cand=row.ids[k];
            out+="{\"id\":"+(cand<0?"null":quoted(ids[cand]))+",\"name\":"+(cand<0?"null":quoted(c.people[cand].name))+
                  ",\"probability\":"+numeric(hard?float(cand==id):probabilities[k])+"}";
            if(cand>=0)seen[cand]=true;
        }
        out+="]}";
    }
    out+="],\"cast\":[";
    comma=false;
    for(size_t i=0;i<c.people.size();++i){
        if(!seen[i])continue;
        if(comma)out+=",";
        comma=true;
        const auto& person=c.people[i];
        out+="{\"id\":"+quoted(ids[i])+",\"name\":"+quoted(person.name)+",\"voice_default\":\"neutral\",\"aliases\":[";
        bool first=true;
        for(const auto& a:c.aliases)if(lower(a.second)==lower(person.name)){
            if(!first)out+=",";
            first=false;out+=quoted(a.first);
        }
        out+="]}";
    }
    out+="],\"proposed_aliases\":[";
    comma=false;unsigned suggestions=0;
    for(const auto& claim:c.aliasClaims){
        if(!c.ambiguousAliases.count(claim.first))continue;
        auto alias=c.ids.find(claim.first);
        if(alias==c.ids.end()||!seen[alias->second])continue;
        vector<string> targets(claim.second.begin(),claim.second.end());
        std::sort(targets.begin(),targets.end());
        for(const auto& target:targets){
            auto cand=c.ids.find(lower(target));
            if(cand==c.ids.end()||!seen[cand->second]||suggestions>=128)continue;
            if(comma)out+=",";
            comma=true;++suggestions;
            out+="{\"alias_id\":"+quoted(ids[alias->second])+",\"alias\":"+quoted(c.people[alias->second].name)+
                 ",\"candidate_id\":"+quoted(ids[cand->second])+",\"reason\":\"Conflicting or previously independent nickname\",\"evidence\":\"nickname-claim\"}";
        }
    }
    for(size_t i=0;i<c.people.size()&&suggestions<128;++i){
        if(!seen[i])continue;
        string longer=lower(c.people[i].name);
        auto pos=longer.find(' ');
        if(pos==string::npos)continue;
        for(const auto& part:{longer.substr(0,pos),longer.substr(longer.rfind(' ')+1)}){
            auto candidate=c.ids.find(part);
            if(candidate==c.ids.end()||!seen[candidate->second]||candidate->second==int(i))continue;
            if(comma)out+=",";
            comma=true;++suggestions;
            out+="{\"alias_id\":"+quoted(ids[candidate->second])+",\"alias\":"+quoted(c.people[candidate->second].name)+
                  ",\"candidate_id\":"+quoted(ids[i])+",\"reason\":\"Shared name component\",\"evidence\":\"shared-name-component\"}";
        }
    }
    return out+"]}";
}
inline string_view bounded(const char* b,size_t max,const char* message){
    if(!b)return {};
    size_t i=0;while(i<=max&&b[i])++i;
    if(i>max)throw std::runtime_error(message);
    return string_view(b,i);
}
inline Chapter chapterOf(const char* text,size_t size,const char* book,int n,const char* state,const vector<string>& lex){
    if(size>262144)throw std::runtime_error("Chapter exceeds 256 KiB");
    if(size&&!text)throw std::runtime_error("Missing chapter text");
    string raw(text?text:"",size);
    validUtf(raw);
    Chapter chapter(std::move(raw),string(bounded(book,256,"Book exceeds 256 bytes")),n,bounded(state,65536,"State exceeds 64 KiB"),lex);
    enrichScene(chapter, lex);
    return chapter;
}
template<class F>char* wrap(F fn) noexcept {
    try {
        string out;
        try { out=fn(); }
        catch(const std::exception& e){out="{\"error\":"+quoted(e.what())+"}";}
        char* result=static_cast<char*>(std::malloc(out.size()+1));
        if(!result)return nullptr;
        std::memcpy(result,out.c_str(),out.size()+1);return result;
    }catch(...){return nullptr;}
}
}
using namespace speaker;
extern "C" char* sa_infer_json(const char* text,size_t size,const char* book,int n,const char* state,const void* model,size_t modelSize){
    return wrap([&]{
        if(!model||!modelSize)throw std::runtime_error("Missing speaker model");
        MobileWeights weights(model,modelSize);
        SAModel fitted(weights.primary,weights.primarySize);
        string_view label=bounded(book,256,"Book exceeds 256 bytes");
        vector<string> empty;
        auto c=chapterOf(text,size,book,n,state,label==fitted.book?fitted.lexicon:empty);
        return infer(c,fitted,weights);
    });
}
extern "C" char* sa_features_lex_json(const char* text,size_t size,const char* book,int n,const char* state,const char* names){
    return wrap([&]{
        string_view raw=bounded(names,65536,"Training lexicon exceeds 64 KiB");
        vector<string> lex;
        for(size_t a=0;a<raw.size();){
            size_t b=raw.find('\n',a);
            if(b==string::npos)b=raw.size();
            if(b>a){
                if(b-a>152||lex.size()>=1024)throw std::runtime_error("Invalid training lexicon");
                auto name=raw.substr(a,b-a);validUtf(name);lex.emplace_back(name);
            }
            a=b+1;
        }
        return features(chapterOf(text,size,book,n,state,lex));
    });
}
extern "C" char* sa_features_json(const char* text,size_t size,const char* book,int n,const char* state){
    return sa_features_lex_json(text,size,book,n,state,nullptr);
}
#if __has_include("Sequence.hpp")
extern "C" char* sa_sequence_features_json(const char* text,size_t size,const char* book,int n,const char* state,const void* model,size_t modelSize){
    return wrap([&]{
        if(!model||!modelSize)throw std::runtime_error("Missing speaker model");
        SAModel fitted(model,modelSize);
        vector<string> empty;
        auto c=chapterOf(text,size,book,n,state,bounded(book,256,"Book exceeds 256 bytes")==fitted.book?fitted.lexicon:empty);
        auto scores=scoreUnits(c,fitted);
        const auto inputs=sequenceInputs(c,scores);
        string out="{\"state\":"+quoted(c.encodedState)+",\"units\":[";
        for(size_t i=0;i<scores.size();++i){
            if(i)out+=",";
            out+="{\"kind\":"+quoted(kinds[scores[i].kind])+",\"spans\":"+spansJson(c.units[i])+",\"candidates\":[";
            for(size_t k=0;k<scores[i].features.ids.size();++k){
                if(k)out+=",";
                int id=scores[i].features.ids[k];
                out+="{\"name\":"+(id<0?"null":quoted(c.people[id].name))+",\"p0\":"+numeric(scores[i].probs[k])+",\"f\":"+floats(inputs[i][k])+"}";
            }
            out+="]}";
        }
        return out+"]}";
    });
}
#endif
extern "C" void sa_free(char* result){std::free(result);}
