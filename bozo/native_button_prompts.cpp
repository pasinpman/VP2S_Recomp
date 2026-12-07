#include "native_button_prompts.h"
#include <algorithm>
#include <cstdlib>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
namespace vp2s {
namespace {
std::optional<ButtonPrompts> parse(std::string_view v){
    std::string s(v);std::transform(s.begin(),s.end(),s.begin(),[](unsigned char c){return char(std::tolower(c));});
    if(s=="xbox")return ButtonPrompts::Xbox;
    if(s=="playstation" || s=="ps" || s=="ps2")return ButtonPrompts::PlayStation;
    return std::nullopt;
}
ButtonPrompts fromEnvironment(){
    const char *v=std::getenv("VP2S_BUTTON_PROMPTS");const auto s=v?parse(v):std::nullopt;
    return s.value_or(ButtonPrompts::PlayStation);
}
std::atomic<ButtonPrompts> style{fromEnvironment()};
std::mutex fileLock;
std::filesystem::path settingsFile;

// Pictures are RGBA8 with R in the low byte and the console's 0x80-scale alpha.
struct Rgb{float r=0,g=0,b=0;};
Rgb unpack(uint32_t v){return {float(v&255),float((v>>8)&255),float((v>>16)&255)};}
uint32_t pack(Rgb c,uint32_t alpha){
    const auto q=[](float f){return uint32_t(std::clamp(std::lround(f),0l,255l));};
    return q(c.r)|q(c.g)<<8|q(c.b)<<16|alpha<<24;
}
float maxOf(Rgb c){return std::max({c.r,c.g,c.b});}
float saturation(Rgb c){const float hi=maxOf(c),lo=std::min({c.r,c.g,c.b});return hi<=0?0:(hi-lo)/hi;}
float luma(Rgb c){return 0.3f*c.r+0.59f*c.g+0.11f*c.b;}
Rgb mix(Rgb a,Rgb b,float t){return {a.r+(b.r-a.r)*t,a.g+(b.g-a.g)*t,a.b+(b.b-a.b)*t};}
Rgb scale(Rgb a,float k){return {a.r*k,a.g*k,a.b*k};}

// Letters as strokes in a unit box (x right, y down), drawn with round ends.
struct Segment{float x0,y0,x1,y1;};
enum class Letter{A,B,X,Y,T};
std::vector<Segment> strokes(Letter l){
    switch(l){
    case Letter::A:return {{0,1,0.5f,0},{0.5f,0,1,1},{0.21f,0.64f,0.79f,0.64f}};
    case Letter::B:return {{0,0,0,1},{0,0,0.6f,0},{0.6f,0,0.86f,0.12f},{0.86f,0.12f,0.86f,0.35f},{0.86f,0.35f,0.6f,0.48f},
                           {0,0.48f,0.64f,0.48f},{0.64f,0.48f,0.96f,0.61f},{0.96f,0.61f,0.96f,0.86f},{0.96f,0.86f,0.66f,1},{0.66f,1,0,1}};
    case Letter::X:return {{0,0,1,1},{1,0,0,1}};
    case Letter::Y:return {{0,0,0.5f,0.52f},{1,0,0.5f,0.52f},{0.5f,0.52f,0.5f,1}};
    case Letter::T:return {{0,0,1,0},{0.5f,0,0.5f,1}};}
    return {};
}
float segmentDistance(float px,float py,const Segment &s){
    const float dx=s.x1-s.x0,dy=s.y1-s.y0,len=dx*dx+dy*dy;
    const float t=len>0?std::clamp(((px-s.x0)*dx+(py-s.y0)*dy)/len,0.0f,1.0f):0.0f;
    const float ex=s.x0+t*dx-px,ey=s.y0+t*dy-py;return std::sqrt(ex*ex+ey*ey);
}
// Coverage of a letter in the box (left, top, width, height; picture pixels) at pixel (x, y), 4 x 4 samples.
float coverage(Letter l,float left,float top,float w,float h,float stroke,int x,int y){
    static thread_local std::vector<Segment> cache;static thread_local int cached=-1;
    if(cached!=int(l)){cache=strokes(l);cached=int(l);}
    int inside=0;
    for(int sy=0;sy<4;++sy)for(int sx=0;sx<4;++sx){
        const float px=float(x)+(float(sx)+0.5f)/4,py=float(y)+(float(sy)+0.5f)/4;
        for(const auto &s:cache){
            const Segment p{left+s.x0*w,top+s.y0*h,left+s.x1*w,top+s.y1*h};
            if(segmentDistance(px,py,p)<=stroke/2){++inside;break;}
        }
    }
    return float(inside)/16;
}

// The Xbox face buttons' colours.
constexpr Rgb kGreen{100,200,60},kRed{232,62,52},kBlue{62,128,240},kYellow{246,204,40};
struct Face{float cx,cy;Letter letter;Rgb colour;};
// Erase [x0,x1) x [y0,y1), then the letter in its box, in the colour of the plate's own letter at (inkX, inkY).
struct Plate{int x0,y0,x1,y1;float left,top,w,h;Letter letter;int inkX,inkY;};
struct Image{uint32_t tag,index;float radius;std::vector<Face> faces;std::vector<Plate> plates;};
// Disc centres in picture coordinates (a disc covering pixels x0..x0+23 is centred at x0 + 12).
const std::vector<Image> &images(){
    static const std::vector<Image> table{
        // The system sheet: the round buttons Circle, Cross, Triangle, Square at (160..183, 184..207) on, 24 apart; the
        // shoulder plates L1 / R1 (208..231) and L2 / R2 (232..255), 48 apart, their digit at x 185..200.
        {0x00494853,0x41,8.5f,
         {{172,196,Letter::B,kRed},{196,196,Letter::A,kGreen},{220,196,Letter::Y,kYellow},{244,196,Letter::X,kBlue}},
         {{185,212,201,227,188.6f,213.4f,8.2f,10.8f,Letter::B,171,218},{233,212,249,227,236.6f,213.4f,8.2f,10.8f,Letter::B,218,218},
          {185,236,201,251,187.6f,237.4f,9.6f,10.8f,Letter::T,171,242},{233,236,249,251,235.6f,237.4f,9.6f,10.8f,Letter::T,218,242}}},
        // The battle HUD's party slots: Square, Cross, Triangle, Circle, 24-pixel discs at (3 + 26 k, 2).
        {0x6972756b,0x11c,8.5f,
         {{15,14,Letter::X,kBlue},{41,14,Letter::A,kGreen},{67,14,Letter::Y,kYellow},{93,14,Letter::B,kRed}},{}},
    };
    return table;
}
const Image *find(uint32_t tag,uint32_t index){
    const uint32_t plain=(index&0x80000000u)?index&0xffff:index;   // a copy's synthetic key keeps the index low
    for(const auto &i:images())if(i.tag==tag && i.index==plain)return &i;
    return nullptr;
}

void drawFace(const Face &f,float radius,uint32_t width,uint32_t height,std::vector<uint32_t> &rgba){
    // The body inside `radius`; a square's corners reach further, into the bezel, where only colour marks the symbol.
    const float outer=radius+2;
    const int x0=std::max(0,int(f.cx-outer-1)),x1=std::min(int(width),int(f.cx+outer+2));
    const int y0=std::max(0,int(f.cy-outer-1)),y1=std::min(int(height),int(f.cy+outer+2));
    if(x0>=x1 || y0>=y1)return;
    const auto within=[&](int x,int y,float r){const float dx=float(x)+0.5f-f.cx,dy=float(y)+0.5f-f.cy;return dx*dx+dy*dy<=r*r;};
    const auto inside=[&](int x,int y){return within(x,y,outer);};
    // The symbol: saturated, or much brighter than the plain body (a grey palette part draws it light on dark).
    std::vector<float> plain;
    for(int y=y0;y<y1;++y)for(int x=x0;x<x1;++x)
        if(within(x,y,radius)){const auto c=unpack(rgba[size_t(y)*width+x]);if(saturation(c)<0.28f)plain.push_back(luma(c));}
    if(plain.empty())return;
    std::nth_element(plain.begin(),plain.begin()+plain.size()/2,plain.end());const float body=plain[plain.size()/2];
    int sx=0,sy=0;   // the pixel being classified, for the brightness test's radius
    const auto symbol=[&](Rgb c){return (saturation(c)>=0.28f && maxOf(c)>40) || (within(sx,sy,radius) && luma(c)>body+40);};
    Rgb mark{},rest{};float marks=0,rests=0;
    // Classify once, on the original picture.
    const int cw=x1-x0;std::vector<uint8_t> marked(size_t(cw)*(y1-y0));
    for(int y=y0;y<y1;++y)for(int x=x0;x<x1;++x){
        if(!inside(x,y))continue;const auto c=unpack(rgba[size_t(y)*width+x]);sx=x;sy=y;
        if(symbol(c)){marked[size_t(y-y0)*cw+(x-x0)]=1;mark.r+=c.r;mark.g+=c.g;mark.b+=c.b;++marks;}
        else{rest.r+=c.r;rest.g+=c.g;rest.b+=c.b;++rests;}
    }
    if(!rests)return;
    const auto isMarked=[&](int x,int y){return marked[size_t(y-y0)*cw+(x-x0)]!=0;};
    const auto distance=[&](int x,int y){const float dx=float(x)+0.5f-f.cx,dy=float(y)+0.5f-f.cy;return std::sqrt(dx*dx+dy*dy);};
    rest=scale(rest,1/rests);
    // The letter's colour: the Xbox colour for a coloured symbol (as bright as it was drawn), grey for a grey one.
    Rgb letter=f.colour;
    if(marks){mark=scale(mark,1/marks);
        if(saturation(mark)>=0.25f)letter=scale(f.colour,std::clamp(maxOf(mark)/200.0f,0.5f,1.0f));
        else{const float l=std::max(luma(mark),120.0f);letter={l,l,l};}}
    // The body without the symbol: where it was, the plain pixels nearby at the same distance from the centre (the
    // disc's shading is round), else the plain pixels of its row.
    const std::vector<uint32_t> before(rgba);
    for(int y=y0;y<y1;++y)for(int x=x0;x<x1;++x){
        if(!inside(x,y) || !isMarked(x,y))continue;
        const float r=distance(x,y);Rgb sum{};float n=0;
        for(int span=2;span<=6 && !n;span+=2)
            for(int v=std::max(y0,y-span);v<std::min(y1,y+span+1);++v)for(int u=std::max(x0,x-span);u<std::min(x1,x+span+1);++u)
                if(inside(u,v) && !isMarked(u,v) && std::abs(distance(u,v)-r)<1.0f){const auto c=unpack(before[size_t(v)*width+u]);sum.r+=c.r;sum.g+=c.g;sum.b+=c.b;++n;}
        if(!n)for(int u=x0;u<x1;++u)if(inside(u,y) && !isMarked(u,y)){const auto c=unpack(before[size_t(y)*width+u]);sum.r+=c.r;sum.g+=c.g;sum.b+=c.b;++n;}
        auto &p=rgba[size_t(y)*width+x];p=pack(n?scale(sum,1/n):rest,p>>24);
    }
    // The letter, centred, a little narrower than tall.
    const float h=radius*1.25f,w=f.letter==Letter::B?h*0.7f:h*0.82f,stroke=std::max(1.6f,h*0.2f);
    const float left=f.cx-w/2,top=f.cy-h/2;
    for(int y=y0;y<y1;++y)for(int x=x0;x<x1;++x){
        if(!inside(x,y))continue;
        const float k=coverage(f.letter,left,top,w,h,stroke,x,y);if(k<=0)continue;
        auto &p=rgba[size_t(y)*width+x];p=pack(mix(unpack(p),letter,k),p>>24);
    }
}
void drawPlate(const Plate &p,uint32_t width,uint32_t height,std::vector<uint32_t> &rgba){
    if(p.x0<1 || p.y0<0 || uint32_t(p.x1)>=width || uint32_t(p.y1)>height)return;
    if(uint32_t(p.inkX)>=width || uint32_t(p.inkY)>=height)return;
    const Rgb ink=unpack(rgba[size_t(p.inkY)*width+p.inkX]);
    // The plate's shading across the digit: each row from the pixel left of it to the pixel right of it.
    for(int y=p.y0;y<p.y1;++y){
        const auto a=unpack(rgba[size_t(y)*width+p.x0-1]),b=unpack(rgba[size_t(y)*width+p.x1]);
        for(int x=p.x0;x<p.x1;++x){auto &q=rgba[size_t(y)*width+x];q=pack(mix(a,b,float(x-p.x0+1)/float(p.x1-p.x0+1)),q>>24);}
    }
    for(int y=p.y0;y<p.y1;++y)for(int x=p.x0;x<p.x1;++x){
        const float k=coverage(p.letter,p.left,p.top,p.w,p.h,2.0f,x,y);if(k<=0)continue;
        auto &q=rgba[size_t(y)*width+x];q=pack(mix(unpack(q),ink,k),q>>24);
    }
}
}

ButtonPrompts buttonPrompts(){return style.load(std::memory_order_relaxed);}
void setButtonPrompts(ButtonPrompts s){
    style.store(s,std::memory_order_relaxed);
    std::lock_guard l(fileLock);
    if(settingsFile.empty())return;
    std::ofstream out(settingsFile,std::ios::trunc);
    out<<"; Valkyrie Profile 2: Silmeria button prompts: playstation or xbox\nprompts="<<(s==ButtonPrompts::Xbox?"xbox":"playstation")<<"\n";
    std::fprintf(stderr,"[vp2s:settings] Button prompts: %s\n",s==ButtonPrompts::Xbox?"Xbox":"PlayStation");
}
void loadButtonPrompts(const std::filesystem::path &file){
    {std::lock_guard l(fileLock);settingsFile=file;}
    std::ifstream in(file);std::string line;
    while(std::getline(in,line)){
        if(!line.empty() && line.back()=='\r')line.pop_back();
        if(line.rfind("prompts=",0)==0)if(const auto s=parse(std::string_view(line).substr(8)))style.store(*s);
    }
    if(const char *v=std::getenv("VP2S_BUTTON_PROMPTS"))if(const auto s=parse(v))style.store(*s);
}
bool xboxPromptImage(uint32_t tag,uint32_t index){return find(tag,index)!=nullptr;}
void drawXboxPrompts(uint32_t tag,uint32_t index,uint32_t width,uint32_t height,std::vector<uint32_t> &rgba){
    const auto *image=find(tag,index);
    if(!image || rgba.size()!=size_t(width)*height)return;
    for(const auto &f:image->faces)drawFace(f,image->radius,width,height,rgba);
    for(const auto &p:image->plates)drawPlate(p,width,height,rgba);
}
}
