#pragma once
#include "Chapter.hpp"

namespace speaker {
inline const Set labelContext=words("term terms phrase name names called named nickname title word words meaning meant means read reads written known alias referred refer expression description inscribed letters inscription thing concept meaning meaning of so-called");
inline const Set firstPerson=words("i me my mine myself i'm i've i'd i'll we us our ourselves");
inline const Set secondPerson=words("you your yours yourself yourselves you're you'll you'd");
inline const Set crowdWords=words("crowd spectators people audience voices spectators watchers commentator announcer");
inline float countFeature(int x,int cap=20){return float(std::min(x,cap))/cap;}
inline float proximity(int distance,int scale){return float(scale)/(scale+distance);}

inline Row Chapter::row(int index)const{
    const Unit& u=units[index];
    int p=u.line,a=u.spans.front().first,b=u.spans.back().second;
    const auto& line=lines[p];
    const auto& ws=line.words;
    Row out;
    auto& x=out.x;
    const std::array<string_view,7> styles={"double","single","bracket","field","inline-bracket","dash","unquoted-cue"};
    for(size_t i=0;i<styles.size();++i)x[i]=u.style==styles[i];
    int bytes=0;
    for(auto span:u.spans)bytes+=span.second-span.first;
    x[7]=countFeature(bytes,384);x[8]=a-line.a<=3;x[9]=line.b-b<=3;
    x[10]=u.spans.size()>1;x[11]=u.spans.size()==1&&bytes<32;
    x[12]=explicitTags[index].person>=0;x[13]=explicitTags[index].kind==1;
    x[14]=index&&p-units[index-1].line<=1;
    x[15]=index+1<int(units.size())&&units[index+1].line-p<=1;
    const auto first=std::lower_bound(ws.begin(),ws.end(),a,[](const Word& w,int pos){return w.a<pos;});
    const auto last=std::lower_bound(ws.begin(),ws.end(),b,[](const Word& w,int pos){return w.a<pos;});
    int begin=int(first-ws.begin()),end=int(last-ws.begin());
    int he=0,she=0;
    for(int j=std::max(0,begin-12);j<std::min(int(ws.size()),end+12);++j){
        const auto& w=ws[j];bool inside=j>=begin&&j<end&&w.inQuote;
        if(inside){
            x[16]=std::max(x[16],float(firstPerson.count(w.low)));
            x[17]=std::max(x[17],float(secondPerson.count(w.low)));
        }else{
            x[18]=std::max(x[18],float(reporting.count(w.low)));
            x[19]=std::max(x[19],float(mental.count(w.low)));
            x[20]=std::max(x[20],float(labelContext.count(w.low)));
            x[21]=std::max(x[21],float(systemWords.count(w.low)));
            he|=w.low=="he";she|=w.low=="she";
        }
    }
    for(int k=std::max(0,p-2);k<p;++k){
        const auto& prior=lines[k].words;
        for(auto it=prior.rbegin();it!=prior.rend()&&it-prior.rbegin()<80;++it){
            if(it->inQuote)continue;
            x[22]=std::max(x[22],float(reporting.count(it->low))/(p-k));
            x[23]=std::max(x[23],float(mental.count(it->low))/(p-k));
            x[24]=std::max(x[24],float(systemWords.count(it->low))/(p-k));
            x[25]=std::max(x[25],float(crowdWords.count(it->low))/(p-k));
        }
    }
    string_view snippet=string_view(text).substr(a,b-a);
    x[26]=snippet.find('?')!=string::npos;
    x[27]=snippet.find('!')!=string::npos;
    x[28]=snippet.find("…")!=string::npos||snippet.find("...")!=string::npos;
    x[29]=p&&text[lines[p-1].b-1]==':';
    x[30]=countFeature(end-begin,64);x[31]=countFeature(line.b-line.a,640);

    struct Ranked {int id;float score;std::array<float,64> f;};
    vector<Ranked> active;
    bool systemFrame=x[2]||x[3]||x[4]||x[6]||x[21]||x[24];
    for(int id=-1;id<int(people.size());++id){
        std::array<float,64> f{};
        f[0]=id<0;f[1]=x[1];f[2]=x[0];f[3]=x[2]||x[3]||x[4];f[4]=x[18];
        f[5]=x[19];f[6]=x[22];f[7]=x[23];f[8]=x[8]&&x[9];f[9]=systemFrame;
        f[10]=x[14];f[11]=x[15];f[12]=x[16];f[13]=x[17];f[14]=x[25];f[15]=x[20];
        if(id<0){out.ids.push_back(id);out.fs.push_back(f);continue;}
        const auto& c=people[id];
        bool seen=!c.refs.empty();
        if(!seen&&!c.past&&(!c.issuer||!systemFrame))continue;
        f[16]=id==explicitTags[index].person;f[17]=id==lead;f[18]=c.known;f[19]=c.issuer;
        f[20]=c.role;f[21]=countFeature(c.past);f[22]=float(c.refs.size())/maxCount;
        f[23]=countFeature(c.narration,32);f[24]=countFeature(c.actions);f[25]=countFeature(c.thoughts);
        f[26]=countFeature(c.tags);f[27]=seen;f[28]=(he&&(c.gender>0))||(she&&(c.gender<0));
        f[29]=(he&&(c.gender<0))||(she&&(c.gender>0));
        auto it=std::lower_bound(c.refs.begin(),c.refs.end(),a,[](const Ref& r,int pos){return r.a<pos;});
        auto endIt=std::lower_bound(it,c.refs.end(),b,[](const Ref& r,int pos){return r.a<pos;});
        if(it!=endIt){
            f[30]=1;
            f[31]=it->a-a<=8;
            f[32]=b-(endIt-1)->b<=4;
            f[33]=it->b<int(text.size())&&text[it->b]==',';
            for(auto q=it;q!=endIt;++q)if(!q->quoted){f[52]=q->tag;f[53]=q->subject;}
        }
        // Keep the windows independent so an addressee inside the quote never hides a named tag.
        auto inspect=[&](const Ref& r,bool prev){
            int delta=prev?p-r.p:r.p-p;
            int dist=std::max(0,prev?a-r.b:r.a-b);
            int off=prev?34:41;
            f[off]=std::max(f[off],proximity(dist,96));
            if(r.quoted)return;
            f[off+1]=std::max(f[off+1],proximity(dist,96));
            f[off+2]=std::max(f[off+2],proximity(delta,1));
            if(r.tag)f[off+3]=std::max(f[off+3],proximity(delta,1));
            if(r.mental)f[off+4]=std::max(f[off+4],proximity(delta,1));
            if(r.act)f[off+5]=std::max(f[off+5],proximity(delta,1));
            if(r.subject)f[off+6]=std::max(f[off+6],proximity(delta,1));
        };
        auto before=it;
        for(int k=0;k<8&&before!=c.refs.begin();++k)inspect(*--before,true);
        auto after=endIt;
        for(int k=0;k<8&&after!=c.refs.end();++k,++after)inspect(*after,false);
        f[48]=subjects[p]==id;
        for(int k=std::max(0,p-3);k<=std::min(int(lines.size())-1,p+1);++k)
            for(auto evidence:nominalEvidence[k])if(evidence.first==id)
                f[51]=std::max(f[51],evidence.second/(1+.3f*std::abs(p-k)));
        for(int k=1;k<=5;++k){
            if(p>=k&&subjects[p-k]==id)f[49]=std::max(f[49],1.f/k);
            if(p+k<int(lines.size())&&subjects[p+k]==id)f[50]=std::max(f[50],1.f/k);
        }
        for(int direction:{-1,1}){
            for(int d=1;d<=8;++d){
                int j=index+d*direction;
                if(j<0||j>=int(units.size())||std::abs(units[j].line-p)>12)break;
                if(explicitTags[j].person!=id)continue;
                int col=direction<0?54:56;
                f[col+d%2]=std::max(f[col+d%2],1.f/d);
            }
        }
        f[58]=countFeature(std::abs(c.gender),8);f[59]=float(c.gender>0)-float(c.gender<0);
        f[60]=x[29];f[61]=x[26];f[62]=x[27];f[63]=x[28];
        float priority=100*f[16]+22*(f[52]||f[53])+14*(c.issuer&&systemFrame)+10*f[17]+7*f[48]+6*f[49]+3*f[50]
                      +5*std::max(f[35],f[42])+3*std::max(f[37],f[44])+3*f[22]+1.5f*f[21]+1.5f*f[18]
                      +3*std::max({f[54],f[55],f[56],f[57]})+f[30];
        active.push_back({id,priority,f});
    }
    auto compare=[&](const Ranked& a,const Ranked& b){return a.score!=b.score?a.score>b.score:people[a.id].name<people[b.id].name;};
    size_t count=std::min<size_t>(18,active.size());
    std::partial_sort(active.begin(),active.begin()+count,active.end(),compare);
    out.fs[0][22]=countFeature(int(count),18);
    if(count){
        out.fs[0][23]=active[0].f[35];out.fs[0][24]=active[0].f[42];
        out.fs[0][25]=active[0].f[48];out.fs[0][26]=active[0].f[49];
    }
    for(size_t k=0;k<count;++k){out.ids.push_back(active[k].id);out.fs.push_back(active[k].f);}
    return out;
}
}
