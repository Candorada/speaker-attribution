#pragma once
#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace speaker {
using std::string;
using std::string_view;
using std::vector;
using Set=std::unordered_set<string>;
using Span=std::pair<int,int>;
inline bool space(char c){return static_cast<unsigned char>(c)<=32;}
inline bool asciiLetter(unsigned c){return (c>='a'&&c<='z')||(c>='A'&&c<='Z');}
inline string lower(string_view s){
    string out(s);
    for(char &c:out) if(c>='A'&&c<='Z') c=static_cast<char>(c+32);
    return out;
}
inline Set words(string_view s){
    Set out;
    for(size_t p=0;p<s.size();){
        while(p<s.size()&&space(s[p]))++p;
        size_t e=p;while(e<s.size()&&!space(s[e]))++e;
        if(e>p)out.emplace(s.substr(p,e-p));
        p=e;
    }
    return out;
}
inline const Set reporting=words("said says say asked asks answered answers replied replies cried cries shouted whispered whispers called calls exclaimed added adds continued remarked murmured muttered mumbled demanded suggested declared insisted interrupted repeated responded inquired enquired pleaded protested explained agreed admitted yelled screamed growled snapped told thought thinks wondered mused reflected spoke uttered hissed warned barked ordered announced voiced retorted rasped");
inline const Set mental=words("thought thinks wondered mused reflected noticed realized realised felt heard saw remembered watched sensed expected looked observed imagined knew considered understood decided hoped worried assumed wanted doubted");
inline const Set actions=words("stood sat put shook took nodded frowned smiled opened turned raised stared held gave looked began glanced walked stepped sighed grinned blinked sneered coughed shrugged scowled fell gazed listened spoke");
inline const Set roleWords=words("woman man girl boy prince princess soldier captain instructor professor teacher coach guard sentinel archer huntress officer knight lady master saint doctor healer crowd announcer commentator reporter prisoner warden caretaker merchant server host commander stranger nurse");
inline const Set roleAdj=words("blind female male young other beautiful charming strange tall familiar armed elderly blond noble old red-haired masked pale slender");
inline const Set systemWords=words("system terminal console computer interface announcer voice screen oracle spell notification intercom display panel menu machine announcement message description attribute enchantment ability abilities memory memories status");
inline const Set titles=words("mr mrs miss ms dr sir lady lord master captain professor doctor officer saint lieutenant colonel general prince princess queen king ascended awakened");
inline const Set stop=words("a about above absolutely actually after again ah alack alas all almost already also although always am an and another any anybody anyone anything are aren't around as at away ay aye back bad be because been before being besides best better blessed bless both bring but by bye call came can can't cannot certainly chapter come comes coming could couldn't curse damn dare dear dearest did didn't do does doesn't doing don't done down during each either else enough even ever every everybody everyone everything exactly except excellent far few finally fine first for fortunately fortunately from further get gets getting go goes going gone good gosh got great had hadn't half has hasn't have haven't having he he'd he'll he's head hear heard hello help hence her here here's herself hey hi him himself his hm hmm how however huh hundred i i'd i'll i'm i've if imagine in indeed instead into is isn't it it's its itself just keep knew know last later least left less let let's like little look looked looking lord made make many may maybe me meanwhile might mine more most mostly mother much must my myself nearly need neither never next nice no nobody none nor normal normally not nothing now nowhere obviously of off often oh okay old on once one one's only onto or other others ought our ours ourselves out outside over own perhaps please pretty probably quite rather ready really remember right same saw say second see seemed seems several shall she she'd she'll she's should shouldn't since so some somebody someone something sometimes somewhere soon sorry still stop such suddenly sure take taken tell ten than thank thanks that that's the their theirs them themselves then there there's therefore these they they'd they'll they're they've thing things think third this those though thought thousand three through throughout thus time to today together told tomorrow too took towards tried true try two uh ultimately um under until upon us usually very wait want wanted was wasn't way we we'd we'll we're we've well went were weren't what what's whatever when whenever where whereas whether which while who who's whoever whom whose why will wish with without won't wonderful would wouldn't wrong year yes yesterday yet you you'd you'll you're you've your yours yourself yourselves silence said cried asked answered thought end rich good sir miss sir");
inline bool action(const string& s){return actions.count(s)||reporting.count(s)||mental.count(s)||(s.size()>3&&s.compare(s.size()-2,2,"ed")==0);}
inline uint32_t rune(string_view s,int &i){
    auto b=[&](){return static_cast<unsigned char>(s[i++]);};
    unsigned c=b();if(c<128)return c;
    int n=c>=0xc2&&c<=0xdf?1:c>=0xe0&&c<=0xef?2:c>=0xf0&&c<=0xf4?3:0;
    if(!n||i+n>static_cast<int>(s.size()))throw std::runtime_error("Invalid UTF-8");
    uint32_t u=c&(0x7f>>(n+1));
    for(int j=0;j<n;++j){c=b();if((c&192)!=128)throw std::runtime_error("Invalid UTF-8");u=(u<<6)|(c&63);}
    if((n==2&&u<0x800)||(n==3&&u<0x10000)||(u>=0xd800&&u<=0xdfff)||u>0x10ffff)throw std::runtime_error("Invalid UTF-8");
    return u;
}
inline bool letter(uint32_t c){return asciiLetter(c)||(c>=0xc0&&c<=0x2af&&c!=0xd7&&c!=0xf7);}
inline bool upper(uint32_t c){return (c>='A'&&c<='Z')||(c>=0xc0&&c<=0xde&&c!=0xd7);}
inline bool apost(uint32_t c){return c==39||c==0x2018||c==0x2019;}
inline bool quotesign(uint32_t c){return apost(c)||c==34||c==0x201c||c==0x201d;}
inline bool opener(uint32_t c){return c==34||c==39||c==0x2018||c==0x201c;}
struct Word{int a,b;string low;bool cap=false;bool inQuote=false;};
struct Line{int a,b;vector<Word> words;};
struct Unit{int line;string style;vector<Span> spans;};
struct Mark{int a,b;uint32_t c,before,after;};
inline bool hasWord(const vector<Word>& ws,const Set& lex){
    for(const auto& w:ws)if(lex.count(w.low))return true;
    return false;
}
inline bool hasWord(const vector<Word>& ws,string_view word){
    for(const auto& w:ws)if(w.low==word)return true;
    return false;
}
inline bool blank(string_view s){return std::all_of(s.begin(),s.end(),space);}
inline bool field(string_view s){
    size_t n=s.find(':');if(n==string::npos||n==0||n>105||blank(s.substr(n+1)))return false;
    auto label=s.substr(0,n);
    bool bracket=false;int count=0;string item;
    for(size_t i=0;i<=label.size();i++){
        char c=i<label.size()?label[i]:' ';
        if(c=='['&&!bracket){bracket=true;item+=c;continue;}
        if(c==']'&&bracket){bracket=false;item+=c;continue;}
        if(bracket){item+=c;continue;}
        if(space(c)){
            if(item.empty())continue;
            if(i<label.size()&&!std::isupper(static_cast<unsigned char>(item[0]))&&item[0]!='[')return false;
            if(++count>6)return false;
            item.clear();
        }else if(asciiLetter(static_cast<unsigned char>(c))||c=='-'||c=='\''||static_cast<unsigned char>(c)>=128)item+=c;
        else return false;
    }
    return !bracket&&count;
}
inline void scanLine(const string& text,Line& line,int p,const Line* prev,vector<Unit>& output){
    string_view entire=text,s=entire.substr(line.a,line.b-line.a);
    vector<Mark> marks;vector<Span> brackets;vector<Unit> groups;
    int wordBegin=-1,bracket=-1;uint32_t before=0;
    for(int i=line.a;i<line.b;){
        int at=i;uint32_t c=rune(entire,i);
        int next=i;uint32_t after=i<line.b?rune(entire,next):0;
        bool between=letter(before)&&letter(after);
        if(letter(c)||((apost(c)||c=='-')&&between)){
            if(wordBegin<0)wordBegin=at;
        }else if(wordBegin>=0){
            int t=wordBegin;line.words.push_back({t,at,lower(entire.substr(t,at-t)),upper(rune(entire,t))});wordBegin=-1;
        }
        if(quotesign(c)&&!(apost(c)&&between))marks.push_back({at,i,c,before,after});
        if(c=='[')bracket=i;
        if(c==']'&&bracket>=0){
            if(at>bracket&&!blank(entire.substr(bracket,at-bracket)))brackets.emplace_back(bracket,at);
            bracket=-1;
        }
        if(marks.size()>4096||brackets.size()>2048||line.words.size()>8192)
            throw std::runtime_error("Paragraph exceeds delimiter or token limit");
        before=c;
    }
    if(wordBegin>=0){int t=wordBegin;line.words.push_back({wordBegin,line.b,lower(entire.substr(wordBegin,line.b-wordBegin)),upper(rune(entire,t))});}
    if(field(s))groups.push_back({p,"field",{{line.a,line.b}}});
    else if(brackets.size()==1&&brackets.front()==Span{line.a+1,line.b-1})groups.push_back({p,"bracket",brackets});
    else{
        int start=-1;uint32_t endMark=0;string style;
        auto add=[&](int a,int b){
            if(b<=a||blank(entire.substr(a,b-a)))return;
            if(!groups.empty()&&groups.back().style==style){
                int left=groups.back().spans.back().second+1;
                if(a>left&&a-left<168){
                    bool namedVerb=false;
                    auto startWord=std::lower_bound(line.words.begin(),line.words.end(),left,[](const Word& w,int pos){return w.a<pos;});
                    for(auto it=startWord;it!=line.words.end()&&it->b<=a;++it)if(reporting.count(it->low)){namedVerb=true;break;}
                    if(namedVerb){groups.back().spans.emplace_back(a,b);return;}
                }
            }
            if(groups.size()+output.size()>=2048)throw std::runtime_error("Chapter exceeds 2048 utterances");
            groups.push_back({p,style,{{a,b}}});
        };
        for(const auto& m:marks){
            if(start<0){
                if(!opener(m.c)||letter(m.before)||(m.before>='0'&&m.before<='9')||m.after<=32)continue;
                start=m.b;endMark=m.c==0x2018?0x2019:m.c==0x201c?0x201d:m.c;
                style=apost(m.c)?"single":"double";
            }else if(m.c==endMark||m.b==line.b){
                if(m.a<=start)continue;
                if(apost(m.c)&&(m.before=='s'||m.before=='S')&&m.after==32&&m.b+1<line.b&&text[m.b+1]>='a'&&text[m.b+1]<='z'){
                    // A plural possessive before a noun can also look like the closing single mark.
                    auto next=std::lower_bound(line.words.begin(),line.words.end(),m.b,[](const Word& w,int b){return w.a<b;});
                    if(next!=line.words.end()&&!reporting.count(next->low)&&next->low!="he"&&next->low!="she"&&s.find(text.substr(m.a,m.b-m.a),m.b-line.a)!=string::npos)continue;
                }
                add(start,m.a);start=-1;
            }
        }
        if(start>=0)add(start,line.b);
        vector<Span> marked;
        for(const auto& g:groups)marked.insert(marked.end(),g.spans.begin(),g.spans.end());
        size_t k=0;
        for(auto span:brackets){
            while(k<marked.size()&&marked[k].second<=span.first)++k;
            bool inside=k<marked.size()&&marked[k].first<=span.first&&span.second<=marked[k].second;
            if(!inside){
                if(groups.size()+output.size()>=2048)throw std::runtime_error("Chapter exceeds 2048 utterances");
                groups.push_back({p,"inline-bracket",{span}});
            }
        }
        if(groups.empty()&&prev&&text[prev->b-1]==':'&&s.size()<650&&(hasWord(prev->words,reporting)||hasWord(prev->words,systemWords)||hasWord(prev->words,"words")||hasWord(prev->words,"reply")))
            groups.push_back({p,"unquoted-cue",{{line.a,line.b}}});
        if(groups.empty()&&(s.substr(0,3)=="—"||s.substr(0,3)=="–")&&s.size()>3&&s.substr(3,3)!="—"&&s.substr(3,3)!="–"){
            int a=line.a+3;while(a<line.b&&space(text[a]))++a;
            if(a<line.b)groups.push_back({p,"dash",{{a,line.b}}});
        }
    }
    std::sort(groups.begin(),groups.end(),[](const Unit& a,const Unit& b){return a.spans.front()<b.spans.front();});
    vector<Span> spans;
    for(auto& g:groups){for(auto range:g.spans)spans.push_back(range);output.push_back(std::move(g));}
    std::sort(spans.begin(),spans.end());
    size_t i=0;
    for(auto& w:line.words){
        while(i<spans.size()&&spans[i].second<=w.a)++i;
        w.inQuote=i<spans.size()&&w.a>=spans[i].first&&w.b<=spans[i].second;
    }
}
}
