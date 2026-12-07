#include "native_glyphs.h"
#include "native_picture_source.h"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <format>
#include <fstream>
#include <sstream>
#include <stdexcept>
namespace vp2s {
namespace {
std::atomic<uint64_t> serial{1};
uint32_t word(Runtime *rt,uint32_t address){
    address=NativeAssets::address(address);
    if(!rt || address<0x100000 || address>0x2000000-4)throw std::runtime_error("native glyph metadata outside EE RAM");
    uint32_t result;std::memcpy(&result,rt->memory.hostPointer(address,4),4);return result;
}
uint32_t cellSize(uint32_t n){uint32_t result=1;while(result<n)result*=2;return result;}
}
// `part` is the palette part (1 or 2), plus a minimum picture width << 8: a glyph drawn with a UV span past its image
// gets a picture padded with transparent texels to the power of two holding that span (nothing follows a glyph natively).
std::shared_ptr<const bozo::render::Texture> NativeGlyphFont::picture(uint32_t glyph,uint32_t part)const{
    const uint32_t palettePart=part&0xff,minimum=part>>8;
    if(glyph>=count || palettePart<1 || palettePart>2 || minimum>1024)throw std::runtime_error("native glyph index/palette part outside converted font");
    uint32_t width=cellWidth;while(width<minimum)width*=2;
    const uint32_t stored=palettePart|(width>cellWidth?width<<8:0u);
    const uint64_t key=uint64_t(stored)<<16|glyph;
    if(auto it=pictures.find(key);it!=pictures.end())if(auto held=it->second.lock())return held;
    auto texture=std::make_shared<bozo::render::Texture>();texture->width=width;texture->height=cellHeight;
    texture->key=(uint64_t(1)<<63)|(identity<<36)|key;texture->version=identity;
    const size_t pixels=size_t(cellWidth)*cellHeight,first=(size_t(palettePart-1)*count+glyph)*pixels;
    if(first>rgba.size() || pixels>rgba.size()-first)throw std::runtime_error("native glyph pixels outside converted font");
    texture->rgba.assign(size_t(width)*cellHeight,0);
    for(uint32_t y=0;y<cellHeight;++y)std::copy_n(rgba.begin()+first+size_t(y)*cellWidth,cellWidth,texture->rgba.begin()+size_t(y)*width);
    pictures[key]=texture;
    notePicture(texture,PictureSource{.kind=PictureSource::Kind::Glyph,.font=this->key,.index=glyph,.part=stored});return texture;
}
NativeGlyphs::NativeGlyphs(std::filesystem::path directory):root(std::move(directory)){
    if(root.empty())return;
    std::ifstream input(root/"manifest.txt");std::string line;
    // A manifest written on Windows ends its lines CRLF: drop the CR where text mode does not (Android).
    const auto next=[&]{if(!std::getline(input,line))return false;if(!line.empty() && line.back()=='\r')line.pop_back();return true;};
    if(!next() || line!="VPGFM1")throw std::runtime_error("native glyph manifest unavailable/version mismatch");
    while(next()){
        if(line.empty())continue;std::istringstream row(line);GlyphFontKey key;std::string name,extra;
        if(!(row>>std::hex>>key.disc>>key.part>>key.offset>>name) || row>>extra || name.size()!=46 ||
           name.substr(0,2)!="g_" || name.substr(42)!=".vpg" || name.find_first_not_of("0123456789abcdef",2)<42 ||
           !files.emplace(key,name).second)throw std::runtime_error("invalid/duplicate native glyph manifest entry");
    }
    if(!input.eof())throw std::runtime_error("native glyph manifest read failed");
}
std::shared_ptr<const NativeGlyphFont> NativeGlyphs::load(GlyphFontKey key){
    const auto found=files.find(key);if(found==files.end())throw std::runtime_error(std::format("font provenance requires offline glyph conversion ({:x}/{:x}+{:x})",key.disc,key.part,key.offset));
    if(auto it=loaded.find(found->second);it!=loaded.end())return it->second;
    std::ifstream input(root/found->second,std::ios::binary);char magic[8];uint32_t h[9];
    if(!input.read(magic,8) || std::memcmp(magic,"VPGF0001",8) || !input.read(reinterpret_cast<char *>(h),sizeof(h)))
        throw std::runtime_error("invalid/truncated native glyph pack");
    if(!h[0] || h[0]>256 || !h[1] || h[1]>256 || !h[2] || h[2]>16384 || h[3]<(h[0]*h[1]+1)/2 ||
       h[4]!=cellSize(h[0]) || h[5]!=cellSize(h[1]) || h[6]>16 || !h[7] || h[7]>h[1] || h[8]!=2)
        throw std::runtime_error("invalid native glyph pack dimensions/metrics");
    const uint64_t words=uint64_t(h[2])*h[4]*h[5]*2;
    if(words>128*1024*1024/4)throw std::runtime_error("native glyph pack exceeds converted size bound");
    auto font=std::make_shared<NativeGlyphFont>();font->width=h[0];font->height=h[1];font->count=h[2];font->stride=h[3];
    font->cellWidth=h[4];font->cellHeight=h[5];font->border=h[6];font->lineHeight=h[7];font->identity=serial.fetch_add(1);font->key=key;
    font->rgba.resize(words);
    if(!input.read(reinterpret_cast<char *>(font->rgba.data()),words*4) || input.peek()!=std::char_traits<char>::eof())
        throw std::runtime_error("native glyph pack payload size mismatch");
    loaded.emplace(found->second,font);return font;
}
std::shared_ptr<const NativeGlyphFont> NativeGlyphs::font(Runtime *rt,const NativeAssets &assets,uint32_t object){
    const auto pixels=word(rt,object+0x10),base=word(rt,object);
    const auto origin=assets.origin(pixels),source=assets.origin(base);
    if(!origin || !source || origin->kind!=AssetOrigin::Kind::Part || source->kind!=AssetOrigin::Kind::Part ||
       source->disc!=origin->disc || source->part!=origin->part ||
       // A font embedded in a larger decompressed file (e.g. a model container)
       // starts at a 16-byte boundary with its own header: pixels at base+[+30].
       (source->offset && ((source->offset&15) || std::memcmp(rt->memory.hostPointer(base,8),"mcps2lib",8) ||
                           origin->offset!=source->offset+word(rt,base+0x30))))
    {
        const auto describe=[](const std::optional<AssetOrigin> &o){if(!o)return std::string("none");
            return std::format("{} disc={:x} part={:x} offset={:x}",o->kind==AssetOrigin::Kind::Part?"part":"disc",o->disc,o->part,o->offset);};
        throw std::runtime_error(std::format("native glyph font has no complete decompressed-file provenance: object={:x} base={:x} ({}) pixels={:x} ({})",
            object,base,describe(source),pixels,describe(origin)));
    }
    std::shared_ptr<const NativeGlyphFont> result;
    try{result=load({origin->disc,origin->part,origin->offset});}
    catch(const std::runtime_error &e){throw std::runtime_error(std::format("{}: font at {:x} (part offset {:x}), pixels at {:x}",e.what(),base,source->offset,pixels));}
    if(word(rt,object+0x14)!=result->lineHeight || word(rt,object+0x18)!=result->count || word(rt,object+0x20)!=result->stride ||
       word(rt,object+0x24)!=result->width || word(rt,object+0x28)!=result->height || word(rt,object+0x2c)!=result->border)
        throw std::runtime_error("native font metrics differ from converted provenance");
    return result;
}
}
