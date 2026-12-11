#pragma once
#include "Hash.hpp"
#include "Text.hpp"
#include <charconv>
#include <limits>
#include <map>
#include <unordered_map>

namespace speaker {
struct Ref { int a,b,p; bool quoted,tag,mental,act,subject; };
struct Person {
    string name;
    vector<Ref> refs;
    int past=0,narration=0,actions=0,thoughts=0,tags=0,gender=0;
    bool known=false,issuer=false,role=false;
};
struct Past {int amount=0;string name;};
inline string unhex(string_view s){
    if(s.size()%2)throw std::runtime_error("Invalid state encoding");
    string out;
    auto value=[](char c){if(c>='0'&&c<='9')return c-'0';if(c>='a'&&c<='f')return c-'a'+10;throw std::runtime_error("Invalid state encoding");};
    for(size_t i=0;i<s.size();i+=2)out+=static_cast<char>(value(s[i])*16+value(s[i+1]));
    return out;
}
inline string hexText(const string& s){return hex(reinterpret_cast<const unsigned char*>(s.data()),s.size());}
inline void validUtf(string_view s){for(int i=0;i<static_cast<int>(s.size());)rune(s,i);}
inline int number(string_view s){
    int n=0;
    auto r=std::from_chars(s.data(),s.data()+s.size(),n);
    if(r.ec!=std::errc{}||r.ptr!=s.data()+s.size()||n<0)throw std::runtime_error("Invalid numeric state");
    return n;
}
struct Anchor {int person=-1,kind=-1;};
struct Row {std::array<float,32> x{};vector<int> ids;vector<std::array<float,64>> fs;};
inline string roleForm(const string& s){
    static const std::unordered_map<string,string> equivalents={
        {"crowd","crowd"},{"spectators","crowd"},{"audience","crowd"},{"mob","crowd"},{"onlookers","crowd"},
        {"guard","guard"},{"guards","guard"},{"jailer","guard"},{"gaoler","guard"},{"warden","guard"},
        {"sentinel","sentinel"},{"sentinels","sentinel"},{"officers","officer"},{"paramedics","paramedic"},
        {"spokesperson","spokesperson"},{"spokesman","spokesperson"},{"spokeswoman","spokesperson"},
        {"prison","prison"},{"prisoner","prison"},{"prisoners","prison"},{"cell","prison"},{"cells","prison"},{"jail","prison"},
        {"woman","female"},{"girl","female"},{"her","female"},{"she","female"},
        {"man","male"},{"boy","male"},{"his","male"},{"he","male"},{"blonde","blond"}};
    auto it=equivalents.find(s);return it==equivalents.end()?s:it->second;
}
inline const Set roleHeads=words("crowd guard sentinel officer paramedic spokesperson reporter commentator announcer archer prisoner soldier caretaker teacher host commander captain instructor");
inline const Set events=words("tournament trial auction concert festival rally wedding assembly ceremony parade");
struct Chapter {
    string text,book;
    int chapter;
    vector<Line> lines;
    vector<Unit> units;
    vector<Person> people;
    std::unordered_map<string,int> ids;
    std::map<string,string> aliases;
    std::map<string,Set> aliasClaims;
    Set ambiguousAliases;
    std::unordered_map<string,Past> past;
    vector<int> subjects,genders;
    vector<vector<std::pair<int,float>>> nominalEvidence;
    vector<Anchor> explicitTags;
    int lead=-1, maxCount=1;
    string encodedState;

    Chapter(string raw,string bookName,int n,string_view state,const vector<string>& lex):text(std::move(raw)),book(std::move(bookName)),chapter(n){
        if(book.empty()||book.size()>256||chapter<0)throw std::runtime_error("Invalid book or chapter");
        validUtf(book);
        restore(state);
        for(int p=0;p<static_cast<int>(text.size());){
            int end=p;
            while(end<int(text.size())&&text[end]!='\r'&&text[end]!='\n')++end;
            int a=p,b=end;while(a<b&&space(text[a]))++a;while(b>a&&space(text[b-1]))--b;
            if(a<b){
                if(lines.size()==4096)throw std::runtime_error("Chapter exceeds 4096 paragraphs");
                lines.push_back({a,b,{}});
                int idx=int(lines.size())-1;scanLine(text,lines.back(),idx,idx?&lines[idx-1]:nullptr,units);
                if(units.size()>2048)throw std::runtime_error("Chapter exceeds 2048 utterances");
            }
            p=end+1;
        }
        gather(lex);
        for(const auto& u:units)explicitTags.push_back(tag(u));
        encodedState=save();
    }

    void restore(string_view state){
        if(state.empty())return;
        if(state.size()>65536)throw std::runtime_error("Book state exceeds 64 KiB");
        size_t pos=0;
        auto item=[&](){size_t e=state.find('|',pos);if(e==string::npos)throw std::runtime_error("Invalid book state");auto t=state.substr(pos,e-pos);pos=e+1;return t;};
        if(item()!="SA1"||unhex(item())!=book)throw std::runtime_error("Book state belongs to another book or version");
        int previous=number(item());
        if(chapter<=previous)throw std::runtime_error("Book state must precede chapter");
        while(pos<state.size()){
            auto type=item();string name=unhex(item());
            if(name.empty()||name.size()>144)throw std::runtime_error("Invalid state name");
            validUtf(name);
            if(type=="p"){
                int count=number(item());if(count>1000||past.size()>=256)throw std::runtime_error("Invalid prior cast");
                if(previous==chapter-1)past[lower(name)]={count,name};
            }else if(type=="b"){
                if(ambiguousAliases.size()>=128)throw std::runtime_error("Invalid unresolved alias state");
                ambiguousAliases.insert(lower(name));
            }else if(type=="a"){
                string canonical=unhex(item());
                if(canonical.empty()||canonical.size()>144||aliases.size()>=128)throw std::runtime_error("Invalid alias state");
                validUtf(canonical);aliases[lower(name)]=canonical;
            }else throw std::runtime_error("Invalid state entry");
        }
    }
    string save()const{
        string out="SA1|"+hexText(book)+"|"+std::to_string(chapter)+"|";
        vector<std::pair<int,string>> counts;
        for(const auto& p:people){
            int count=std::min(1000,int(p.refs.size())+p.past/2);
            if(count)counts.emplace_back(count,p.name);
        }
        std::sort(counts.begin(),counts.end(),[](const auto& a,const auto& b){return a.first!=b.first?a.first>b.first:a.second<b.second;});
        for(size_t i=0;i<std::min<size_t>(64,counts.size());++i)
            out+="p|"+hexText(counts[i].second)+"|"+std::to_string(counts[i].first)+"|";
        for(const auto& a:aliases)out+="a|"+hexText(a.first)+"|"+hexText(a.second)+"|";
        vector<string> blocked(ambiguousAliases.begin(),ambiguousAliases.end());
        std::sort(blocked.begin(),blocked.end());
        for(const auto& key:blocked)out+="b|"+hexText(key)+"|";
        if(out.size()>65536)throw std::runtime_error("Alias state exceeds 64 KiB");
        return out;
    }
    int ensure(const string& surface){
        auto key=lower(surface);auto a=aliases.find(key);
        string name=a==aliases.end()?surface:a->second;key=lower(name);
        auto f=ids.find(key);if(f!=ids.end())return f->second;
        if(name.size()>144||name.empty())return -1;
        if(people.size()>=256)throw std::runtime_error("Chapter exceeds 256 distinct candidate identities");
        int id=int(people.size());ids[key]=id;
        people.push_back(Person{});auto& p=people.back();p.name=name;
        auto old=past.find(key);if(old!=past.end())p.past=old->second.amount;
        return id;
    }
    string canonicalWord(const Word& w)const{
        string n=text.substr(w.a,w.b-w.a);
        if(n.size()>2&&n.compare(n.size()-2,2,"'s")==0)n.resize(n.size()-2);
        if(n.size()>4&&n.compare(n.size()-4,4,"’s")==0)n.resize(n.size()-4);
        return n;
    }
    void gather(const vector<string>& lex){
        std::unordered_map<string,vector<string>> lookup;
        Set issuers;
        std::unordered_map<string,vector<std::pair<string,Set>>> descriptions;
        for(auto name:lex){
            if(name.rfind("!system!",0)==0){name.erase(0,8);issuers.insert(lower(name));}
            auto key=lower(name);lookup[key.substr(0,key.find(' '))].push_back(name);
            auto end=key.rfind(' ');if(end==string::npos)continue;
            string head=roleForm(key.substr(end+1));if(!roleHeads.count(head))continue;
            Set qualifiers;
            for(const auto& token:words(key.substr(0,end)))if(!stop.count(token)||roleAdj.count(token))qualifiers.insert(roleForm(token));
            if(!qualifiers.empty())descriptions[head].emplace_back(name,std::move(qualifiers));
        }
        Set chapterWords,eventWords;
        for(const auto& l:lines)for(const auto& w:l.words){
            chapterWords.insert(roleForm(w.low));
            if(events.count(w.low))eventWords.insert(w.low);
        }
        for(const auto& l:lines){
            const auto& ws=l.words;
            for(size_t j=0;j+2<ws.size();++j){
                if(!ws[j].cap||stop.count(ws[j].low)||titles.count(ws[j].low)||ws[j].inQuote)continue;
                size_t k=j+1;
                if(ws[k].low=="is"||ws[k].low=="was")++k;
                if(k<ws.size()&&ws[k].low=="also")++k;
                if(k+1<ws.size()&&ws[k].low=="known"&&ws[k+1].low=="as")k+=2;
                else if(k<ws.size()&&ws[k].low=="nicknamed")++k;
                else continue;
                if(k<ws.size()&&ws[k].cap&&!stop.count(ws[k].low)&&!titles.count(ws[k].low)&&ws[k].low!=ws[j].low&&ws[k].b-ws[j].a<110){
                    // This narrow linker handles a single-token name and a single-token nickname.
                    if((j&&ws[j-1].cap&&ws[j-1].b+1==ws[j].a&&!stop.count(ws[j-1].low))||
                       (k+1<ws.size()&&ws[k+1].cap&&ws[k+1].a==ws[k].b+1))continue;
                    string key=ws[k].low,canonical=canonicalWord(ws[j]);
                    if(canonical.size()<=144&&key.size()<=144)aliasClaims[key].insert(canonical);
                }
            }
        }
        Set claimedPeople;
        for(auto& claim:aliasClaims){
            const auto prior=aliases.find(claim.first);
            if(prior!=aliases.end())claim.second.insert(prior->second);
            for(const auto& canonical:claim.second)claimedPeople.insert(lower(canonical));
            // An established independent ID or two competing owners keeps the surface unresolved.
            if(past.count(claim.first)||claim.second.size()>1||ambiguousAliases.count(claim.first)){
                if(ambiguousAliases.size()>=128&&!ambiguousAliases.count(claim.first))throw std::runtime_error("Chapter exceeds 128 unresolved aliases");
                ambiguousAliases.insert(claim.first);aliases.erase(claim.first);
            }else if(!aliases.count(claim.first)&&aliases.size()<128)aliases.emplace(claim.first,*claim.second.begin());
        }
        struct Mention{int p,a,b,which;string name;bool lexical=false,role=false,whole=false;};
        vector<Mention> all;
        std::unordered_map<string,int> frequency;
        for(size_t p=0;p<lines.size();++p){
            const auto& l=lines[p];const auto& ws=l.words;
            for(size_t j=0;j<ws.size();++j){
                const auto& w=ws[j];string n=canonicalWord(w),key=lower(n);
                if(n.size()>144)continue;
                int end=w.b;
                bool lexical=false,role=false;
                string head=roleForm(key);
                if(!w.inQuote&&roleHeads.count(head)){
                    auto offer=[&](const string& name){
                        ++frequency[lower(name)];all.push_back({int(p),w.a,w.b,int(j),name,true,true});
                    };
                    auto options=descriptions.find(head);
                    if(options!=descriptions.end()){
                        Set nearby;
                        int j0=int(j);
                        for(int k=std::max(0,j0-9);k<std::min(int(ws.size()),j0+10);++k)if(!ws[k].inQuote)nearby.insert(roleForm(ws[k].low));
                        for(const auto& o:options->second){
                            bool supported=true,local=false;
                            for(const auto& q:o.second){
                                bool inWindow=nearby.count(q);
                                bool physical=q=="female"||q=="male"||q=="blond"||q=="masked"||q=="blind";
                                local|=inWindow;
                                supported&=inWindow||(!physical&&chapterWords.count(q));
                            }
                            if(supported&&(local||o.second.size()>=2))offer(o.first);
                        }
                    }
                    if(head=="crowd"&&eventWords.size()==1){
                        string name=*eventWords.begin()+" crowd";name.front()=char(std::toupper(static_cast<unsigned char>(name.front())));offer(name);
                    }
                }
                auto f=lookup.find(key);
                if(f!=lookup.end()){
                    size_t longest=0;
                    for(auto& k:f->second){
                        if(k.size()<=longest||w.a+int(k.size())>l.b||lower(string_view(text).substr(w.a,k.size()))!=lower(k))continue;
                        int stopAt=w.a+int(k.size());
                        if(stopAt<l.b&&asciiLetter(static_cast<unsigned char>(text[stopAt])))continue;
                        n=k;longest=k.size();end=stopAt;lexical=true;
                    }
                }
                // A descriptive epithet or a family name can contain multiple words. Keep the
                // complete surface separate from its components until the text links them.
                if(w.cap&&!w.inQuote&&!stop.count(key)&&!titles.count(key)&&
                   (!j||!ws[j-1].cap||stop.count(ws[j-1].low)||titles.count(ws[j-1].low)||ws[j-1].b+1<w.a)){
                    size_t last=j;
                    while(last+1<ws.size()&&last-j<3){
                        const auto& next=ws[last+1];
                        if(!next.cap||next.inQuote||stop.count(next.low)||titles.count(next.low)||next.a!=ws[last].b+1||text[next.a-1]!=' ')break;
                        ++last;
                    }
                    if(last>j&&ws[last].b-w.a<=144&&(!lexical||end<ws[last].b)){
                        string full=text.substr(w.a,ws[last].b-w.a);
                        ++frequency[lower(full)];all.push_back({int(p),w.a,ws[last].b,int(j),full,false,false,true});
                    }
                }
                if(!lexical){
                    if(j&&roleWords.count(key)&&(ws[j-1].low=="the"||ws[j-1].low=="a"||ws[j-1].low=="an"||roleAdj.count(ws[j-1].low))){
                        n=(roleAdj.count(ws[j-1].low)?ws[j-1].low+" ":"")+key;
                        n[0]=char(std::toupper(static_cast<unsigned char>(n[0])));role=true;
                    }else if(!w.cap||n.size()<2||stop.count(key)||titles.count(key)||reporting.count(key))continue;
                }
                // Honorifics alone never establish an identity. A literal multiword lexicon match does.
                string id=lower(n);++frequency[id];all.push_back({int(p),w.a,end,int(j),n,lexical,role});
            }
        }
        subjects.assign(lines.size(),-1);genders.assign(lines.size(),0);
        for(auto& m:all){
            const auto& ws=lines[m.p].words;int j=m.which;
            int next=j+1;while(next<int(ws.size())&&ws[next].a<m.b)++next;
            const string tail=next<int(ws.size())?ws[next].low:"";
            bool verb=reporting.count(tail),act=action(tail),ment=mental.count(tail);
            if(m.whole&&frequency[lower(m.name)]<2&&!verb&&!(j&&reporting.count(ws[j-1].low))&&!past.count(lower(m.name)))continue;
            if(next+1<int(ws.size())&&tail.size()>2&&tail.substr(tail.size()-2)=="ly"){
                verb=reporting.count(ws[next+1].low);act=act||verb;
            }
            static const Set objects=words("to for with from at toward towards beside behind of about saw watched heard thanked greeted followed");
            bool subj=!ws[j].inQuote&&(j==0||!objects.count(ws[j-1].low))&&(act||(!j&&frequency[lower(m.name)]>1));
            bool vocative=ws[j].inQuote&&m.b<int(text.size())&&text[m.b]==','&&
                          (!j||!ws[j-1].inQuote||ws[j-1].b+3<m.a);
            if(!m.lexical&&!m.role&&!vocative&&!claimedPeople.count(lower(m.name))&&frequency[lower(m.name)]<2&&!act&&!past.count(lower(m.name))&&
               (j==0||ws[j].inQuote)&&!(j&&reporting.count(ws[j-1].low)))continue;
            int id=ensure(m.name);if(id<0)continue;
            auto& person=people[id];person.known|=m.lexical;person.role|=m.role;
            person.refs.push_back({m.a,m.b,m.p,ws[j].inQuote,verb,ment,act,subj});
            if(!ws[j].inQuote){
                ++person.narration;person.actions+=act;person.thoughts+=ment;person.tags+=verb;
                if(subj&&subjects[m.p]<0)subjects[m.p]=id;
                for(int k=next;k<std::min(int(ws.size()),next+7);++k){
                    if(ws[k].cap||ws[k].inQuote)break;
                    if(ws[k].low=="his")++person.gender;
                    if(ws[k].low=="her")--person.gender;
                }
            }
        }
        // Previous context and learned display issuers are the only candidates without an in-chapter mention.
        vector<string> oldNames;for(const auto& pair:past)oldNames.push_back(pair.second.name);
        std::sort(oldNames.begin(),oldNames.end());
        for(const auto& n:oldNames)ensure(n);
        for(const auto& n:lex)if(n.rfind("!system!",0)==0){
            int id=ensure(n.substr(8));if(id>=0){people[id].issuer=true;people[id].known=true;}
        }
        int best=-1;
        for(int i=0;i<int(people.size());++i){
            auto& p=people[i];maxCount=std::max(maxCount,int(p.refs.size()));
            int score=2*p.narration+p.actions+3*p.thoughts;
            if(score>best&&p.narration){best=score;lead=i;}
        }
        vector<int> direct=subjects;
        nominalEvidence.resize(lines.size());
        static const Set feminine=words("she her woman girl lady mother sister daughter huntress female princess");
        static const Set masculine=words("he his man boy lord father brother son male prince");
        for(int p=0;p<int(lines.size());++p){
            const auto& ws=lines[p].words;
            if(ws.empty())continue;
            size_t start=0;
            while(start<ws.size()&&ws[start].inQuote)++start;
            if(start==ws.size())continue;
            int sex=0;
            for(size_t j=start;j<std::min(ws.size(),start+5);++j){
                if(feminine.count(ws[j].low)){sex=-1;break;}
                if(masculine.count(ws[j].low)){sex=1;break;}
                if(!roleAdj.count(ws[j].low)&&ws[j].low!="the"&&ws[j].low!="a"&&ws[j].low!="an"&&ws[j].low!="then")break;
            }
            genders[p]=sex;
            if(!sex||(subjects[p]>=0&&!people[subjects[p]].role))continue;
            float high=0;int bestId=-1;
            for(int k=p-1;k>=std::max(0,p-14);--k){
                int id=direct[k];if(id<0||people[id].role||people[id].gender*sex<0)continue;
                bool compatible=people[id].gender*sex>0;
                float strength=(compatible?1.f:.64f)/(1+.16f*(p-k-1));
                bool known=false;
                for(auto& prev:nominalEvidence[p])if(prev.first==id){prev.second=std::min(1.f,prev.second+strength*.1f);known=true;break;}
                if(!known)nominalEvidence[p].emplace_back(id,strength);
                if(strength>high){high=strength;bestId=id;}
            }
            if(subjects[p]<0&&bestId>=0)subjects[p]=bestId;
        }
    }
    int lookupName(const Word& w)const{
        string key=lower(canonicalWord(w));auto a=aliases.find(key);if(a!=aliases.end())key=lower(a->second);
        auto it=ids.find(key);return it==ids.end()?-1:it->second;
    }
    Anchor tag(const Unit& u)const{
        if(u.style!="single"&&u.style!="double")return {};
        int begin=u.spans.front().first,end=u.spans.back().second;
        const auto& ws=lines[u.line].words;
        auto found=std::lower_bound(ws.begin(),ws.end(),end,[](const Word& w,int pos){return w.a<pos;});
        int j=int(found-ws.begin());
        auto pair=[&](int first,int last,int verbAt)->Anchor{
            if(first<0||verbAt<0||last>=int(ws.size())||verbAt>=int(ws.size())||!reporting.count(ws[verbAt].low)||ws[verbAt].inQuote)return {};
            while(first<last&&titles.count(ws[first].low))++first;
            for(int t=first;t<=last;++t)if(!ws[t].cap||ws[t].inQuote||(t>first&&ws[t].a!=ws[t-1].b+1))return {};
            int id=-1;
            if(first==last)id=lookupName(ws[first]);
            else{
                string key=lower(string_view(text).substr(ws[first].a,ws[last].b-ws[first].a));
                auto got=ids.find(key);if(got!=ids.end())id=got->second;
            }
            if(id<0)return {};
            const auto& verb=ws[verbAt].low;
            return {id,int(verb=="thought"||verb=="thinks"||verb=="wondered"||verb=="mused"||verb=="reflected")};
        };
        Anchor result;
        bool conflict=false;
        auto consider=[&](Anchor e){
            if(e.person<0)return;
            if(result.person>=0&&(e.person!=result.person||e.kind!=result.kind))conflict=true;
            result=e;
        };
        auto after=[&](int j,int stopAt){
            if(j+1>=int(ws.size())||ws[j+1].b>stopAt)return;
            for(int n=std::min(j+4,int(ws.size())-1);n>j;--n){
                if(ws[n].b>stopAt)continue;
                auto a=pair(j,n-1,n);
                if(a.person<0)a=pair(j+1,n,j);
                if(a.person>=0){consider(a);break;}
            }
        };
        if(j<int(ws.size())&&ws[j].a-end<=12)after(j,lines[u.line].b);
        for(size_t s=1;s<u.spans.size();++s){
            int bridge=u.spans[s-1].second;
            auto w=std::lower_bound(ws.begin(),ws.end(),bridge,[](const Word& word,int pos){return word.a<pos;});
            if(w!=ws.end()&&w->a-bridge<=12)after(int(w-ws.begin()),u.spans[s].first);
        }
        auto pre=std::lower_bound(ws.begin(),ws.end(),begin,[](const Word& w,int pos){return w.a<pos;});
        j=int(pre-ws.begin())-1;
        if(j>=1&&begin-ws[j].b<=12){
            string_view join=string_view(text).substr(ws[j].b,begin-ws[j].b);
            if(join.find_first_of(":,")!=string::npos){
                for(int n=std::max(0,j-4);n<j;++n){
                    auto a=pair(n,j-1,j);
                    if(a.person>=0){consider(a);break;}
                }
            }
        }
        return conflict?Anchor{}:result;
    }
    Row row(int index)const;
};
}
