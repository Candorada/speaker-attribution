#include "Sequence.hpp"
#include <cmath>

namespace speaker {
// A nearby exchange typically changes narrator between adjacent paragraphs. Send
// weak messages in both directions. The learned residual decides their weight.
static std::vector<std::vector<float>> turnMessages(const Chapter& c,const std::vector<ScoredUnit>& rows,int step){
    std::vector<std::vector<float>> out(rows.size());
    int last=-1;
    for (int i=step==1?0:int(rows.size())-1; i>=0&&i<int(rows.size()); i+=step){
        const auto& row=rows[i];
        out[i]=row.probs;
        if(row.kind!=0)continue;
        if(last>=0){
            int gap=std::abs(c.units[i].line-c.units[last].line);
            float attenuation=gap==1?.97f:gap<=3?.80f:gap<=7?.45f:0.f;
            if(attenuation&&!row.hard){
                for(size_t k=1;k<row.probs.size();++k){
                    const auto& ids=rows[last].features.ids;
                    auto match=std::find(ids.begin(),ids.end(),row.features.ids[k]);
                    if(match!=ids.end())out[i][k]*=1.f-attenuation*out[last][size_t(match-ids.begin())];
                }
                float sum=0.f;for(float p:out[i])sum+=p;
                for(float& p:out[i])p/=sum;
            }
        }
        last=i;
    }
    return out;
}
SequenceFrame legacySequenceInputs(const Chapter& chapter,const std::vector<ScoredUnit>& rows){
    SequenceFrame result(rows.size());
    const auto forwards=turnMessages(chapter,rows,1);
    const auto backwards=turnMessages(chapter,rows,-1);
    for (int i=0;i<int(rows.size());++i){
        const auto& r=rows[i];
        int para=chapter.units[i].line;
        std::array<int,4> neighbors{{-1,-1,-1,-1}};
        for(int dir: {-1,1}){
            int n=0;
            for(int j=i+dir;j>=0&&j<int(rows.size())&&std::abs(i-j)<=12&&n<2;j+=dir){
                if(std::abs(chapter.units[j].line-para)>24)break;
                if(rows[j].kind==r.kind)neighbors[(dir<0?0:2)+n++]=j;
            }
        }
        const auto& f=r.features;
        const float maximum=*std::max_element(r.probs.begin(),r.probs.end());
        for(size_t k=0;k<f.ids.size();++k){
            std::array<float,48> x{};
            int id=f.ids[k];
            x[0]=forwards[i][k];x[1]=backwards[i][k];
            // Estimate the other participant locally when a dominant viewpoint
            // character appears in most paragraphs but may only be listening.
            int nearby=0;
            for(int j=std::max(0,i-5);j<std::min(int(rows.size()),i+6);++j){
                if(j==i||rows[j].kind!=0||std::abs(chapter.units[j].line-para)>18)continue;
                ++nearby;
                const auto& nf=rows[j].features;
                auto pos=std::find(nf.ids.begin(),nf.ids.end(),id);
                if(pos==nf.ids.end())continue;
                float lead=0.f;
                for(size_t h=1;h<nf.ids.size();++h)if(nf.fs[h][17])lead=rows[j].probs[h];
                float probability=rows[j].probs[size_t(pos-nf.ids.begin())];
                x[2]+=probability;
                x[3]+=f.fs[k][17]?probability:std::min(1.f,probability/std::max(.04f,1.f-lead));
            }
            if(nearby){x[2]/=nearby;x[3]/=nearby;}
            x[4]=r.probs[k];x[5]=r.probs[k]-maximum;x[6]=id<0;
            x[7]=f.fs[k][17];
            const int indices[]={16,20,22,23,30,31,34,35,39,41,42,46,48,49,50,51,54,55,56,57};
            for(size_t h=0;h<20;++h)x[8+h]=f.fs[k][indices[h]];
            for(size_t h=0;h<neighbors.size();++h){
                int j=neighbors[h];if(j<0)continue;
                const auto& other=rows[j];
                int diff=std::abs(chapter.units[j].line-para);
                size_t start=28+h*5;
                x[start]=1.f/(1+diff);
                auto found=std::find(other.features.ids.begin(),other.features.ids.end(),id);
                if(found==other.features.ids.end())continue;
                size_t pos=size_t(found-other.features.ids.begin());
                x[start+1]=other.probs[pos];
                float high=*std::max_element(other.probs.begin(),other.probs.end());
                x[start+2]=other.probs[pos]-high;x[start+3]=high;
                x[start+4]=other.features.fs[pos][48]+other.features.fs[pos][49]+other.features.fs[pos][50];
            }
            result[i].push_back(x);
        }
    }
    return result;
}

void legacyScoreSequence(const SAModel& model,const Chapter& chapter,std::vector<ScoredUnit>& rows){
    if(!model.hasSequence())return;
    auto inputs=legacySequenceInputs(chapter,rows);
    for(size_t i=0;i<rows.size();++i){
        auto& r=rows[i];
        if(r.hard||r.kind!=0)continue;
        for(size_t k=0;k<r.probs.size();++k)
            r.probs[k]=std::log(std::max(1e-7f,r.probs[k]))+model.sequence(inputs[i][k]);
        const float max=*std::max_element(r.probs.begin(),r.probs.end());
        float sum=0.f;
        for(float& v:r.probs){v=std::exp(v-max);sum+=v;}
        for(float& v:r.probs)v/=sum;
    }
}
}
