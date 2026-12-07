#include "native_cast.h"
#include "native_env.h"
#include "native_scene.h"
#include "native_widescreen.h"
#include "native_frustum.h"
#include "bozo/ee/dispatcher.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <format>
#include <cmath>
#include <bit>
namespace vp2s {
namespace {
uint8_t *record(Runtime *rt,uint32_t at,uint32_t bytes){
    if(!rt || at<0x100000 || at>=0x2000000 || bytes>0x2000000-at)
        throw std::runtime_error("native camera metadata outside EE RAM");
    return rt->memory.hostPointer(at,bytes);
}
uint32_t word(Runtime *rt,uint32_t at){uint32_t v;std::memcpy(&v,record(rt,at,4),4);return v;}
template<class T>T value(const uint8_t *r,uint32_t at){T v;std::memcpy(&v,r+at,sizeof(v));return v;}
}
namespace {
NativeFrameTarget sourceTarget(Runtime *rt,uint32_t object){
    const auto *r=record(rt,object,0x3e88);
    // Initial ordinary source-target path only. Secondary copies, extra layers
    // and the alternate direct-display path need their own native producers.
    if(!r[0x3c76] || value<uint32_t>(r,0x3dd8) || r[0x3e48] || value<int16_t>(r,0x3e78))
        throw std::runtime_error("unported secondary native frame composition");
    // Startup configures two complementary field views of the same source,
    // not two scene layers. Their source/size contract is checked below.
    if(r[0x31d0] || r[0x3c40] || r[0x1cf0]!=1 || r[0x2760]!=1 ||
       r[0x1cf2]>1 || r[0x2762]!=(r[0x1cf2]^1))
        throw std::runtime_error("unported native display layer composition");
    const auto videoMode=*record(rt,0x1c8d00+0xcc84,1);
    if(videoMode>1)throw std::runtime_error("unported alternate native frame alignment");
    // Logical game dimensions/scales before field division and physical
    // buffer alignment in the original source-target constructor.
    const auto baseWidth=value<int16_t>(r,0x3c68),baseHeight=value<int16_t>(r,0x3c6a);
    const unsigned fieldFactor=videoMode?2:1;
    if(baseWidth<1 || baseWidth>2048 || baseHeight<1 || baseHeight>2048 || baseHeight%fieldFactor)
        throw std::runtime_error("invalid native display dimensions");
    const float width=baseWidth*value<float>(r,0x3c60);
    const float height=baseHeight*value<float>(r,0x3c64);
    if(!std::isfinite(width) || !std::isfinite(height) || width<1 || width>2048 || height<1 || height>2048)
        throw std::runtime_error(std::format("invalid native source frame dimensions {}x{}",width,height));
    for(unsigned i=0;i<2;++i){const auto *layer=r+i*0xa70;
        if(layer[0x1cf3] || layer[0x1cf4] || layer[0x1cf5]!=1 ||
           value<int16_t>(layer,0x1cfa)!=baseWidth || value<int16_t>(layer,0x1cfc)*fieldFactor!=baseHeight)
            throw std::runtime_error(std::format("unported native source field view: layer={} target={}x{} base={}x{} mode={} field={}x{} flags={},{},{}",i,width,height,baseWidth,baseHeight,videoMode,value<int16_t>(layer,0x1cfa),value<int16_t>(layer,0x1cfc),layer[0x1cf3],layer[0x1cf4],layer[0x1cf5]));
    }
    // 0x117b00 changes source scales without resizing the display fields.
    // The native Screen maps these source coordinates to the output viewport;
    // no physical field-copy surface or transfer needs to be reconstructed.
    // The frame drawn is the physical one (+3c6c x +3c6e, what the frame switch centres and scissors): the logical size
    // can miss it by a fraction (the field's 224 x 2.29 = 512.96 for 512), and that sliver had no full-frame pass over
    // it (an untinted last row in the Lost Forest).
    const auto snap=[](float logical,int16_t physical){return physical>0 && std::fabs(logical-physical)<1.f?float(physical):logical;};
    return {.object=object,.width=snap(width,value<int16_t>(r,0x3c6c)),.height=snap(height,value<int16_t>(r,0x3c6e)),.clearColour=value<uint32_t>(r,0x3e74)};
}
}
void NativeScene::serialize(bozo::state::Archive &a,Runtime *rt){
    // Saved: each open composition's stack and object, the frame's object, the camera's object (0: none).
    std::map<uint32_t,uint32_t> open;uint32_t frame=0,cameraObject=0;
    // The open texture-manager frames: stack, scene, manager, entered, left.
    std::map<uint32_t,std::array<uint32_t,4>> managers;
    if(!a.loading()){
        for(const auto &[stack,m]:textureManagerFrames)managers[stack]={m.scene,m.manager,m.entered,m.left};
        for(const auto &[stack,layout]:compositions)open[stack]=layout.object;
        frame=target?target->object:0;cameraObject=selectedCamera?selectedCamera->object:0;
    }
    const bool saved=!a.loading() || !a.atEnd();
    if(saved)bozo::state::fields(a,open,frame,cameraObject,managers);
    if(!a.loading())return;
    textureManagerFrames.clear();adoptTextureManagerFrame.reset();visibilityInputs.clear();
    for(const auto &[stack,m]:managers)textureManagerFrames.emplace(stack,NativeTextureManagerFrame{m[0],m[1],m[2]!=0,m[3]!=0});
    // Loaded: what the running game had is another moment's (or nothing, at start-up).
    const auto built=[&](uint32_t object){
        NativeFrameTarget layout=sourceTarget(rt,object);layout.picture=++pictures;
        layout.wideWidth=widescreenRequested()?2*std::ceil(layout.width*kWideFactor/2):layout.width;return layout;};
    compositions.clear();target.reset();selectedCamera.reset();offscreen.reset();
    for(const auto &[stack,object]:open)compositions.emplace(stack,built(object));
    if(!saved){
        // Older state: the game's current source, and its field camera (0x1ca090: the camera the field's frames select,
        // c773c0 in the forest), if that is a camera with its transport.
        frame=word(rt,0x35d980);
        const uint32_t field=word(rt,0x1ca090);
        if(field>=0x100000 && field<0x2000000-0x8e4 && word(rt,field+0x220)==0x153120){
            const uint32_t job=word(rt,field+0x8e0);
            if(job>=0x100000 && job<0x2000000-4 && word(rt,job)==0x153140)cameraObject=field;}
        // A draw thread saved inside its texture-manager frame (221260: entered, its manager in place at scene +40e8):
        // its record is taken by the first lookup (the frame's stack is not known here).
        const uint32_t current=word(rt,0x35ddf8),manager=word(rt,0x35de38);
        if(current>=0x100000 && current<0x2000000-0x40ec && manager && word(rt,current+0x40e8)==manager)
            adoptTextureManagerFrame=NativeTextureManagerFrame{current,manager,true,false};
    }
    if(frame)target=std::make_shared<NativeFrameTarget>(built(frame));
    if(cameraObject)selectCamera(rt,cameraObject);
    if(VP2S_ENV("VP2S_STATE_TRACE"))std::fprintf(stderr,"[state] vp2s scene: %zu compositions, frame %x, camera %x%s\n",
        compositions.size(),frame,cameraObject,saved?"":" (older state: frame from the game's source)");
}
NativeFrameTarget NativeScene::beginComposition(Runtime *rt,uint32_t stack,uint32_t object){
    if(!compositions.empty())throw std::runtime_error("native frame composition already active");
    NativeFrameTarget layout=sourceTarget(rt,object);layout.picture=++pictures;layout.wideWidth=widescreenRequested()?2*std::ceil(layout.width*kWideFactor/2):layout.width;compositions.emplace(stack,layout);
    target=std::make_shared<NativeFrameTarget>(layout);
    if(VP2S_ENV("VP2S_BOZO_TRACE_QUEUES"))std::fprintf(stderr,"[vp2s:scene] native full-height target=%x %.0fx%.0f clear=%08x\n",object,layout.width,layout.height,layout.clearColour);
    return layout;
}
const NativeFrameTarget &NativeScene::composition(uint32_t stack)const{
    auto it=compositions.find(stack);if(it==compositions.end())throw std::runtime_error("native frame composition has no invocation");return it->second;
}
void NativeScene::finishComposition(uint32_t stack){
    if(compositions.erase(stack)!=1)throw std::runtime_error("native frame return has no invocation");
}
bool nativeFrameSwitchSelectsMain(Runtime *rt,uint32_t object,uint32_t source){
    const auto q=[&](uint32_t at){uint64_t v;std::memcpy(&v,record(rt,at,8),8);return v;};
    if(word(rt,object)!=0x1537e0 || q(object+0xe0)>>32==0 || uint32_t(q(object+0xe0))!=0x30000006u)return false;
    const uint32_t ref=uint32_t(q(object+0xe0)>>32);
    const int64_t width=int16_t(word(rt,source+0x3c6c)),height=int16_t(word(rt,source+0x3c6e));
    if(width<1 || width>2048 || height<1 || height>2048)return false;
    const uint64_t xy=uint64_t((2048-width/2)*16)|(uint64_t((2048-height/2)*16)<<32);
    const uint64_t scissor=uint64_t(width-1)<<16|uint64_t(height-1)<<48;
    const uint64_t head[4]={0x0000000011000000ull,0x5100000500000000ull,0x1000000000008004ull,0xe};
    for(unsigned i=0;i<4;++i)if(q(ref+8*i)!=head[i])return false;
    if(q(ref+0x20)!=word(rt,source+0x1e0) || q(ref+0x28)!=0x4c || q(ref+0x38)!=0x4e ||
       q(ref+0x40)!=xy || q(ref+0x48)!=0x18 || q(ref+0x50)!=scissor || q(ref+0x58)!=0x40)return false;
    // +f0 CNT 3 (its VIF half NOP), +100 NOP x3 + DIRECTHL 2, +110 GIF A+D x1, +120 TEXFLUSH, +130 END.
    const uint64_t tail[9]={0x10000003,0,0,0x5100000200000000ull,0x1000000000008001ull,0xe,0,0x3f,0x70000000};
    for(unsigned i=0;i<9;++i)if(q(object+0xf0+8*i)!=tail[i])return false;
    return true;
}
NativeDrawTarget nativeOffscreenTarget(Runtime *rt,uint32_t object){
    const auto q=[&](uint32_t at){uint64_t v;std::memcpy(&v,record(rt,at,8),8);return v;};
    const auto fail=[&](const char *what){return std::runtime_error(std::format("unported native offscreen target (object {:x}): {}",object,what));};
    const auto scene=word(rt,0x35ddf8);const uint32_t n=*record(rt,object+0x68,1);
    if(word(rt,object)!=0x153880 || word(rt,object+0x10)!=scene || n<1 || n>16)throw fail("class, scene or target index");
    const uint32_t ref=scene+0xe320+(n-1)*0x60,clear=scene+0xc320+(n-1)*0x100;
    if(q(object+0xe0)!=(uint64_t(ref)<<32|0x30000006u) || q(object+0xf0)!=(uint64_t(clear)<<32|0x10u))throw fail("chain (REF 6, REFE 16)");
    const uint64_t head[4]={0x0000000011000000ull,0x5100000500000000ull,0x1000000000008004ull,0xe};
    for(unsigned i=0;i<4;++i)if(q(ref+8*i)!=head[i])throw fail("register packet header");
    if(q(ref+0x28)!=0x4c || q(ref+0x38)!=0x4e || q(ref+0x48)!=0x18 || q(ref+0x58)!=0x40)throw fail("register packet registers");
    NativeDrawTarget t;t.object=object;
    const uint64_t frame=q(ref+0x20),zbuf=q(ref+0x30),xy=q(ref+0x40),scissor=q(ref+0x50);
    if(frame>>32)throw fail("FRAME mask");
    t.frame=uint32_t(frame);t.depthBuffer=uint32_t(zbuf);
    if((zbuf>>32)&1)throw fail("ZBUF without writes");
    if((scissor&0x7ff) || ((scissor>>32)&0x7ff))throw fail("SCISSOR origin");
    t.width=int32_t((scissor>>16)&0x7ff)+1;t.height=int32_t((scissor>>48)&0x7ff)+1;
    if(t.width<2 || t.height<2 || t.width>1024 || t.height>1024 || (t.width&1) || (t.height&1) || uint32_t(t.width)>t.bufferWidth()*64)
        throw fail("size");
    const int32_t left=2048-t.width/2,top=2048-t.height/2;
    if(xy!=(uint64_t(left*16)|uint64_t(top*16)<<32))throw fail("XYOFFSET not centred");
    // The clear: VIF FLUSH + DIRECTHL 15, GIF A+D x 14.
    if(q(clear)!=0 || q(clear+8)!=0x5100000f11000000ull || q(clear+16)!=0x100000000000800eull || q(clear+24)!=0xe)throw fail("clear header");
    const auto pair=[&](unsigned i,uint64_t reg){if(q(clear+32+16*i+8)!=reg)throw fail("clear register");return q(clear+32+16*i);};
    if(pair(0,0x47)!=0x30000 || pair(1,0x4a)!=0 || pair(2,0)!=6)throw fail("clear TEST / SCANMSK / PRIM");
    t.clearColour=uint32_t(pair(3,1));
    // Four sprites, full height, columns left to right without gaps, one Z.
    int32_t x=left*16;
    for(unsigned s=0;s<4;++s){const auto a=pair(4+2*s,5),b=pair(5+2*s,5);
        const int32_t ax=int32_t(a&0xffff),ay=int32_t((a>>16)&0xffff),bx=int32_t(b&0xffff),by=int32_t((b>>16)&0xffff);
        if(s==0)t.clearDepth=uint32_t(a>>32);
        if(uint32_t(a>>32)!=t.clearDepth || uint32_t(b>>32)!=t.clearDepth)throw fail("clear depth differs");
        if(ay!=top*16 || by!=(top+t.height)*16 || ax!=x || bx<=ax)throw fail("clear sprite");
        x=bx;}
    if(x!=(left+t.width)*16)throw fail("clear does not cover the target");
    if(pair(12,0x47)!=0x50000)throw fail("TEST after the clear");
    const auto inset=pair(13,0x40);
    t.clip={int32_t(inset&0x7ff),int32_t((inset>>32)&0x7ff),int32_t((inset>>16)&0x7ff),int32_t((inset>>48)&0x7ff)};
    if(t.clip[0]>t.clip[2] || t.clip[1]>t.clip[3] || t.clip[2]>=t.width || t.clip[3]>=t.height)throw fail("SCISSOR inset");
    return t;
}
std::optional<bool> nativeFrameSwitchInstruction(R5900Context *c,Runtime *rt,uint32_t pc){
    if((pc!=0x21d8a0 && pc!=0x21db30) || !rt)return std::nullopt;
    // The kernel's patched enqueues: 21d89c / 21db2c call the completions 21d860 / 21daf0 (RAM keeps the original words).
    const uint32_t entry=pc==0x21d8a0?0x21d880:0x21db10;
    if(word(rt,entry)!=0x27bdfff0u || word(rt,pc-4)!=0x0c0807c8u || word(rt,pc)!=0x8c24dde0u)return std::nullopt;
    auto *d=vp2s::nativeCast<bozo::ee::Dispatcher>(rt->services);
    auto *owner=d?vp2s::nativeCast<SceneOwner>(&d->host()):nullptr;
    if(!c || !owner)throw std::runtime_error("native frame switch has no CPU record or scene owner");
    const auto object=c->r[4].uw[0];
    if(pc==0x21db30){
        const auto target=nativeOffscreenTarget(rt,object);
        if(VP2S_ENV("VP2S_BOZO_TRACE_QUEUES"))std::fprintf(stderr,"[vp2s:scene] native offscreen target object=%x frame=%x %dx%d\n",object,target.frame,target.width,target.height);
        owner->beginNativeDrawTarget(target);return false;}
    if(!nativeFrameSwitchSelectsMain(rt,object,word(rt,0x35de60)))
        throw std::runtime_error(std::format("unported native frame switch to another target (object {:x} class {:x})",object,word(rt,object)));
    if(VP2S_ENV("VP2S_BOZO_TRACE_QUEUES"))std::fprintf(stderr,"[vp2s:scene] native main target object=%x\n",object);
    if(owner->nativeScene().offscreenTarget())owner->endNativeDrawTarget();
    return false;
}
std::optional<bool> nativeCompositionInstruction(uint8_t *,R5900Context *c,Runtime *rt,uint32_t pc){
    if(pc!=0x114550 && pc!=0x1145bc && pc!=0x114da0 && pc!=0x1145f8 && pc!=0x114634 && pc!=0x114714 && pc!=0x114a78 && pc!=0x114774 && pc!=0x1147ac)return std::nullopt;
    auto *d=rt?vp2s::nativeCast<bozo::ee::Dispatcher>(rt->services):nullptr;
    auto *owner=d?vp2s::nativeCast<SceneOwner>(&d->host()):nullptr;
    if(!owner || !c)throw std::runtime_error("native composition requires a scene owner");
    auto &scene=owner->nativeScene();const uint32_t sp=c->r[29].uw[0];
    if(pc==0x114550){scene.beginComposition(rt,sp-0xa0,c->r[4].uw[0]);return false;}
    const uint32_t object=scene.composition(sp).object;
    const auto current=sourceTarget(rt,object);
    if(current.width!=scene.composition(sp).width || current.height!=scene.composition(sp).height)
        throw std::runtime_error("native frame dimensions changed during composition");
    const uint32_t expectedObject=object+(pc==0x114da0?4*0xa70:0);
    if(c->r[22].uw[0]!=expectedObject)throw std::runtime_error("native frame source object changed during composition");
    // The previous frame's original wait must finish before resetting the
    // native renderer's building list. This point is reached once on resume.
    if(pc==0x1145bc){
        // The display copy (113c60 -> 115030 -> 115830, rebuilt whenever the context changes): with the context's +3e6c
        // set it blends the finished frame into both display buffers with ALPHA 0x44 and vertex alpha a = cvt.w.s(128 *
        // +3e70) (truncated), so the picture shown is previous + (new - previous) a / 128: an afterimage (the battle
        // intro's camera sweep, mod027 35f9a0 while its +58 * +5c < 1; PCSX2 GS dump: alpha 0x6e, PRIM ABE). Read as the
        // frame is finished, before the next one starts.
        uint8_t persistence=0x80;
        if(record(rt,object+0x3e6c,1)[0]){
            uint32_t bits=word(rt,object+0x3e70);const float f=std::bit_cast<float>(bits)*128.0f;
            if(!std::isfinite(f) || f<0 || f>=float(0x80))persistence=0x80;else persistence=uint8_t(int32_t(f));}
        owner->setNativeDisplayPersistence(persistence);
        owner->beginNativeFrame(scene.composition(sp));return false;}
    if(pc==0x114da0){scene.finishComposition(sp);return false;}
    if(pc==0x1145f8 || pc==0x114a78){
        if(c->r[5].uw[0]!=4 || c->r[7].uw[0]!=object+(pc==0x1145f8?0x660:0x150))
            throw std::runtime_error("unowned native source-target environment");
    }else if(pc==0x114634){
        if(c->r[5].uw[0]!=2)throw std::runtime_error("unowned native field-copy producer");
    }else if(pc==0x114774 || pc==0x1147ac){
        const uint32_t layer=c->r[17].uw[0];
        if(layer!=object && layer!=object+0xa70)throw std::runtime_error("unowned native field view");
        if(c->r[5].uw[0]!=(pc==0x114774?4:2))throw std::runtime_error("unowned native field-view copy");
    }
    return false; // Original scalar delay-slot argument/load remains compiled.
}
void NativeScene::publishCamera(Runtime *rt,uint32_t object){
    auto *source=record(rt,object,0x8e4);const uint32_t job=word(rt,object+0x8e0);
    if(word(rt,job)!=0x153140)throw std::runtime_error(std::format("unowned camera transport type {:x} job={:x} camera={:x}",word(rt,job),job,object));
    auto view=std::make_shared<NativeCamera>();view->object=object;
    view->fogColour=word(rt,object+0x5a0)&0xffffff;
    std::memcpy(view->view.data(),source+0x2f0,64);std::memcpy(view->screen.data(),source+0x330,64);
    std::memcpy(view->guard.data(),source+0x370,64);std::memcpy(view->viewport.data(),source+0x260,16);
    std::memcpy(view->centre.data(),source+0x244,8);std::memcpy(view->fog.data(),source+0x5a8,8);
    cameras[object]=std::move(view);++cameraPublications;
    if(VP2S_ENV("VP2S_BOZO_TRACE_QUEUES"))std::fprintf(stderr,"[vp2s:scene] native camera=%x fog=%06x\n",object,cameras[object]->fogColour);
}
std::shared_ptr<const NativeCamera> NativeScene::camera(uint32_t object)const{
    auto it=cameras.find(object);return it==cameras.end()?nullptr:it->second;
}
void NativeScene::selectCamera(Runtime *rt,uint32_t object){
    if(word(rt,object+0x220)!=0x153120)throw std::runtime_error(std::format("unowned native camera draw producer type={:x}",word(rt,object+0x220)));
    publishCamera(rt,object);selectedCamera=camera(object);
}
bool nativeSceneInstruction(uint8_t *,R5900Context *c,Runtime *rt,uint32_t pc){
    if(pc==0x2cb490){
        auto *d=rt?vp2s::nativeCast<bozo::ee::Dispatcher>(rt->services):nullptr;
        auto *owner=d?vp2s::nativeCast<SceneOwner>(&d->host()):nullptr;
        if(!owner || !c || c->pc!=0x2cb470 || c->r[5].uw[0]<0x90)
            throw std::runtime_error("native brightness requires its complete draw producer");
        const auto object=c->r[5].uw[0]-0x90,scene=word(rt,0x35ddf8);
        const auto &frame=owner->nativeScene().textureManagerFrame(c->r[30].uw[0]);
        if(frame.scene!=scene || !frame.entered || frame.left || word(rt,scene+0x4444)!=object || word(rt,scene+0x40a8)!=object)
            throw std::runtime_error("native brightness escaped its scene draw lifetime");
        const auto brightness=nativeBrightness(rt,object);
        owner->drawNativeBrightness(brightness); // Copies semantic inputs before original completion can release them.
        c->r[4].sd[0]=static_cast<int32_t>(object);
        return true; // The patched call runs the real compiled completion after successful native submission.
    }
    const bool profileStart=pc==0x221698 || pc==0x22169c;
    const bool profileFirst=pc==0x21c9dc || pc==0x21c9e0 || pc==0x21c9e8 || pc==0x21c9ec;
    const bool profileSecond=pc==0x21ca1c || pc==0x21ca20 || pc==0x21ca24 || pc==0x21ca28;
    if(profileStart || profileFirst || profileSecond){
        auto *d=rt?vp2s::nativeCast<bozo::ee::Dispatcher>(rt->services):nullptr;
        auto *owner=d?vp2s::nativeCast<SceneOwner>(&d->host()):nullptr;
        if(!owner || !c)throw std::runtime_error("native scene profiling has no owner");
        const auto scene=c->r[profileSecond?6:16].uw[0];record(rt,scene,0x40ec);
        if(profileStart){
            const auto &frame=owner->nativeScene().textureManagerFrame(c->r[30].uw[0]);
            if(frame.scene!=scene || !frame.entered || frame.left || c->r[1].uw[0]!=0x10000000)
                throw std::runtime_error("unowned scene profiling producer");
        }else if(c->pc!=0x21c9a0 || word(rt,0x35ddf8)!=scene)
            throw std::runtime_error("unowned scene profiling consumer");
        // Only the unused profiling pair retires. Original pending flags,
        // object callbacks and the completion event remain compiled.
        return true;
    }
    if(pc==0x29e43c || pc==0x29e444){
        // Private write-only profiling stamp: its temporary is overwritten by
        // the next compiled helper. Retire both producer and store; no count
        // is returned, and the initialized task field remains untouched.
        if(!c)throw std::runtime_error("render-task profiling stamp has no context");
        const auto object=c->r[16].uw[0],type=word(rt,object);
        if(c->r[1].uw[0]!=0x10000000 || type!=0x1591f0)
            throw std::runtime_error(std::format("unowned render-task profiling stamp pc={:x} object={:x} type={:x} source={:x}",pc,object,type,c->r[1].uw[0]));
        return true;
    }
    if(pc==0x22106c){
        // This sample is dead before the first software completion-flag load.
        // Retain every real wait and both original final record resets.
        if(!c || c->r[1].uw[0]!=0x10000000)throw std::runtime_error("unowned scene-wait profiling sample");
        record(rt,c->r[4].uw[0],0x40e0);return true;
    }
    const bool frustumSite=(!(pc&3) && pc>=0x207cc8 && pc<=0x207d64) || pc==0x207d6c;
    if(pc!=0x208a94 && pc!=0x2088f0 && pc!=0x2085c4 && !frustumSite)return false;
    auto *dispatcher=rt?vp2s::nativeCast<bozo::ee::Dispatcher>(rt->services):nullptr;
    auto *owner=dispatcher?vp2s::nativeCast<SceneOwner>(&dispatcher->host()):nullptr;
    if(!owner || !c)throw std::runtime_error("native camera publication requires a scene owner");
    if(pc==0x2085c4){
        // 2085a0 copies the fog colour (+5a0, FOGCOL) into the job's record and queues the
        // same camera job again: the native camera is published again instead.
        const auto camera=c->r[4].uw[0];
        if(c->pc!=0x2085a0 || !camera || c->r[5].uw[0]!=word(rt,camera+0x8e0))throw std::runtime_error("native camera resubmission requires its complete owner");
        owner->nativeScene().publishCamera(rt,camera);
        c->r[4].sd[0]=static_cast<int32_t>(word(rt,0x35dde0));return true; // Retain the original scalar delay-slot load.
    }
    if(pc==0x2088f0){
        const auto camera=c->r[4].uw[0];
        if(c->pc!=0x2088d0 || !camera || c->r[5].uw[0]!=camera+0x220)throw std::runtime_error("native camera draw producer requires its complete owner");
        owner->nativeScene().selectCamera(rt,camera);
        c->r[4].sd[0]=static_cast<int32_t>(word(rt,0x35dde0));return true; // Retain the original scalar delay-slot load.
    }
    if(frustumSite){
        if(c->pc!=0x207cc0)throw std::runtime_error("native frustum publication requires its complete owner");
        if(pc==0x207cc8){
            const auto camera=c->r[4].uw[0];
            if(c->r[5].uw[0]!=camera+0x460 || c->r[3].uw[0]!=camera+0x500)
                throw std::runtime_error("native frustum source changed during publication");
            owner->nativeScene().publishFrustum(rt,camera);
        }
        return true;
    }
    const uint32_t camera=c->r[17].uw[0];owner->nativeScene().publishCamera(rt,camera);
    // Retain the original scalar delay-slot load. The camera-only transport
    // enqueue was retired before a job exists; its completion method is empty.
    c->r[5].sd[0]=static_cast<int32_t>(word(rt,camera+0x8e0));return true;
}
NativeBrightness nativeBrightness(Runtime *rt,uint32_t object){
    const auto *source=record(rt,object,0x110);
    if(value<uint32_t>(source,0)!=0x159d10 || value<uint32_t>(source,0x90)!=0x159d8c || source[0xa4]>1)
        throw std::runtime_error("unowned native brightness object");
    NativeBrightness result{.object=object,.enabled=source[0xa4]!=0};
    if(!result.enabled)return result;
    if(value<uint32_t>(source,0xa8)!=1)throw std::runtime_error("unported native brightness tone-band mode");
    const auto high=value<uint32_t>(source,0xac),low=value<uint32_t>(source,0xb0);
    for(unsigned i=0;i<3;++i){
        result.gain[i]=value<float>(source,0xc0+i*4);
        if(!std::isfinite(result.gain[i]) || result.gain[i]<0)throw std::runtime_error("invalid native brightness gain");
        result.high[i]=float((high>>(i*8))&255)/255;
        result.low[i]=float((low>>(i*8))&255)/255;
    }
    return result;
}
void NativeScene::publishFrustum(Runtime *rt,uint32_t object){
    const auto *source=record(rt,object,0x5a0);
    auto view=std::make_shared<NativeCameraFrustum>();view->object=object;
    std::memcpy(view->points.data(),source+0x460,160);
    std::memcpy(view->normals.data(),source+0x500,160);
    activeFrustum=std::move(view);++frustumPublications;
}
void NativeScene::beginVisibility(uint32_t stack,uint32_t object){
    if(!visibilityInputs.emplace(stack,NativeVisibilityInputs{.scene=object}).second)
        throw std::runtime_error("native visibility invocation already active");
}
const NativeVisibilityInputs &NativeScene::visibility(uint32_t stack)const{
    auto it=visibilityInputs.find(stack);if(it==visibilityInputs.end())throw std::runtime_error("native visibility has no invocation");return it->second;
}
void NativeScene::visibilityClip(Runtime *rt,uint32_t stack,uint32_t camera){
    auto next=visibility(stack);
    if(next.camera || !activeFrustum || activeFrustum->object!=camera)
        throw std::runtime_error("native visibility clip has no matching frustum or repeats");
    std::memcpy(next.clip.data(),record(rt,camera,0x430)+0x3f0,64);
    next.camera=camera;next.frustum=activeFrustum;visibilityInputs.at(stack)=std::move(next);
}
void NativeScene::visibilityView(Runtime *rt,uint32_t stack,uint32_t camera){
    auto next=visibility(stack);
    if(next.camera!=camera || next.viewReady)throw std::runtime_error("native visibility view has no matching clip or repeats");
    std::memcpy(next.view.data(),record(rt,camera,0x330)+0x2f0,64);next.viewReady=true;visibilityInputs.at(stack)=std::move(next);
}
void NativeScene::visibilityCamera(Runtime *rt,uint32_t stack,uint32_t camera){
    auto next=visibility(stack);
    if(!next.viewReady || !activeFrustum || activeFrustum->object!=camera)
        throw std::runtime_error("native visibility camera switch has no matching frustum");
    const auto *record_=record(rt,camera,0x430);
    std::memcpy(next.view.data(),record_+0x2f0,64);std::memcpy(next.clip.data(),record_+0x3f0,64);
    next.camera=camera;next.frustum=activeFrustum;visibilityInputs.at(stack)=std::move(next);
}
void NativeScene::visibilitySphere(Runtime *rt,uint32_t stack,uint32_t object,uint32_t source){
    const auto &inputs=visibility(stack);
    if(!inputs.viewReady || !inputs.frustum || inputs.frustum->object!=inputs.camera)
        throw std::runtime_error("native sphere visibility has no completed camera/frustum inputs");
    __m128 sphere;math::Matrix clip;FrustumResult planes;
    std::memcpy(&sphere,record(rt,source,16),16);std::memcpy(clip.data(),inputs.clip.data(),64);
    std::memcpy(planes.points.data(),inputs.frustum->points.data(),160);std::memcpy(planes.normals.data(),inputs.frustum->normals.data(),160);
    NativeSphereVisibility result;
    // A sphere its object has not set yet (user decision 2026-11-25, map 408: class 172b40's +7f0 is read by this pass
    // before its setter, method +128, writes it; the bytes are an earlier file buffer's): a lane with exponent 255 or a
    // negative radius means "not visible until set". The pass sees it outside the frustum, not intersecting, and the
    // projected point stored at object +70 (220bb4, in the branch's delay slot) keeps the value already there.
    uint32_t lanes[4];std::memcpy(lanes,&sphere,16);float radius;std::memcpy(&radius,&lanes[3],4);
    if(std::any_of(lanes,lanes+4,[](uint32_t v){return (v&0x7f800000u)==0x7f800000u;}) || radius<0){
        result.outside=true;result.intersects=false;std::memcpy(result.input.data(),lanes,16);
        std::memcpy(result.projected.data(),record(rt,object+0x70,16),16);
        result.object=object;result.source=source;visibilityInputs.at(stack).sphere=std::move(result);return;
    }
    try{result=sphereVisibility(clip,planes,sphere);}
    catch(const std::runtime_error &e){
        float v[4];std::memcpy(v,&sphere,16);
        throw std::runtime_error(std::format("{} (object {:x}, sphere {:x} = {} {} {} r {}, camera {:x}, clip z column {} {} {} {})",e.what(),object,source,v[0],v[1],v[2],v[3],
            inputs.camera,float(clip[0][2]),float(clip[1][2]),float(clip[2][2]),float(clip[3][2])));
    }
    result.object=object;result.source=source;
    visibilityInputs.at(stack).sphere=std::move(result);
}
const NativeSphereVisibility &NativeScene::visibilitySphere(uint32_t stack,uint32_t object,uint32_t source)const{
    const auto &inputs=visibility(stack);
    if(!inputs.sphere || inputs.sphere->object!=object || inputs.sphere->source!=source)
        throw std::runtime_error("native sphere visibility escaped its object/input snapshot");
    return *inputs.sphere;
}
void NativeScene::visibilityAngle(uint32_t stack,uint32_t object,uint32_t source){
    const auto &sphere=visibilitySphere(stack,object,source);const auto &inputs=visibility(stack);
    if(sphere.angle || sphere.outside || sphere.intersects || !inputs.frustum)
        throw std::runtime_error("native angle visibility escaped its sphere branch/lifetime");
    FrustumResult planes;__m128 input;std::memcpy(&input,sphere.input.data(),16);
    std::memcpy(planes.points.data(),inputs.frustum->points.data(),160);std::memcpy(planes.normals.data(),inputs.frustum->normals.data(),160);
    const auto result=sphereAngleVisibility(planes,input);visibilityInputs.at(stack).sphere->angle=result;
}
void NativeScene::finishVisibility(uint32_t stack,uint32_t object){
    const auto &inputs=visibility(stack);
    if(inputs.scene!=object || (inputs.facing && !inputs.facing->published))throw std::runtime_error("native visibility scene changed or has incomplete facing output");
    visibilityInputs.erase(stack);
}
void NativeScene::beginFacing(Runtime *rt,uint32_t stack,uint32_t object,uint32_t source){
    const auto &inputs=visibility(stack);
    if(!inputs.viewReady || (inputs.facing && !inputs.facing->published) || !object || (source&15))throw std::runtime_error("native object-facing has no completed camera/call lifetime");
    NativeFacingVisibility next;next.object=object;next.source=source;std::memcpy(next.world.data(),record(rt,source,64),64);visibilityInputs.at(stack).facing=next;
}
const NativeFacingVisibility &NativeScene::facing(uint32_t stack,uint32_t object)const{
    const auto &inputs=visibility(stack);if(!inputs.facing || inputs.facing->object!=object)throw std::runtime_error("native object-facing has no matching object snapshot");return *inputs.facing;
}
void NativeScene::calculateFacing(Runtime *rt,uint32_t stack,uint32_t object){
    const auto &state=facing(stack,object);if(state.ready || state.published)throw std::runtime_error("native object-facing calculation repeats");
    std::array<float,4> position,direction;auto *frame=rt->memory.hostPointer(stack,0x130);if(!frame)throw std::runtime_error("native object-facing frame outside owned memory");
    std::memcpy(position.data(),frame+0x100,16);std::memcpy(direction.data(),frame+0x110,16);
    const auto result=objectFacing(visibility(stack).view,state.world,position,direction);auto &next=*visibilityInputs.at(stack).facing;next.result=result;next.ready=true;
}
void NativeScene::publishFacing(Runtime *rt,uint32_t stack,uint32_t object){
    const auto &state=facing(stack,object);auto *output=rt->memory.hostPointer(stack+0xd0,16);
    if(!state.ready || state.published || !output)throw std::runtime_error("native object-facing publication lacks completed calculation");
    std::memcpy(output,state.result.data(),16);visibilityInputs.at(stack).facing->published=true;
}
std::optional<bool> nativeVisibilityInstruction(R5900Context *c,Runtime *rt,uint32_t pc){
    const bool clip=pc==0x220624 || pc==0x220628 || pc==0x22062c || pc==0x220630;
    const bool view=pc==0x2206b8 || pc==0x2206bc || pc==0x2206c0 || pc==0x2206c4 ||
                    pc==0x2206d0 || pc==0x2206d4 || pc==0x2206d8 || pc==0x2206dc || pc==0x2206e0;
    const bool sphere=pc==0x220b74 || pc==0x220b80 || pc==0x220ba4 || pc==0x220ba8 || pc==0x220bb4 || pc==0x220bdc || pc==0x220ca0 || pc==0x220c30 || pc==0x220c74;
    const bool facing=pc==0x220a20 || pc==0x220a24 || pc==0x220a28 || pc==0x220a2c || pc==0x220a38 || pc==0x220a60 || pc==0x220a68 || pc==0x220a74 || pc==0x220a8c || pc==0x220a94;
    // An object with its own camera (object+80 -> +94, frame 75120 of battle 0x18): 220918 switches the pass to
    // it (s6) after 207cc0 published its frustum, 220978 back to the scene's (s4): LQC2 vf5..vf8 = camera+2f0,
    // VCALLMS 1f0, vf1..vf4 = vf20..vf23 (the view), LQC2 vf24..vf27 = camera+3f0 (the clip). The two words
    // after each fourth load are nops; the native state takes the view and clip as the main block does.
    const bool cameraSwitch=!(pc&3) && ((pc>=0x220918 && pc<=0x220950) || (pc>=0x220978 && pc<=0x2209b0)) &&
                            pc!=0x220928 && pc!=0x22092c && pc!=0x220988 && pc!=0x22098c;
    if(pc!=0x2205c0 && pc!=0x220ce0 && !clip && !view && !sphere && !facing && !cameraSwitch)return std::nullopt;
    auto *d=rt?vp2s::nativeCast<bozo::ee::Dispatcher>(rt->services):nullptr;
    auto *owner=d?vp2s::nativeCast<SceneOwner>(&d->host()):nullptr;
    if(!owner || !c)throw std::runtime_error("native visibility requires a scene owner");
    auto &scene=owner->nativeScene();const auto sp=c->r[29].uw[0];
    if(pc==0x2205c0){
        if((sp&15) || sp<0x130 || !rt->memory.hostPointer(sp-0x130,0x130))throw std::runtime_error("native visibility stack outside owned memory");
        scene.beginVisibility(sp-0x130,c->r[4].uw[0]);return false;
    }
    if(pc==0x220ce0){scene.finishVisibility(sp,c->r[21].uw[0]);return false;}
    if(scene.visibility(sp).scene!=c->r[21].uw[0])throw std::runtime_error("native visibility scene changed before capture");
    if(cameraSwitch){
        const unsigned at=(pc-(pc<0x220978?0x220918:0x220978))/4;const auto camera=c->r[pc<0x220978?22:20].uw[0];
        const auto base=at<4?c->r[2].uw[0]:at>=11?c->r[3].uw[0]:0u;
        if((at<4 && base!=camera+0x2f0) || (at>=11 && base!=camera+0x3f0))throw std::runtime_error("native visibility camera switch lost its camera record");
        if(at==0)scene.visibilityCamera(rt,sp,camera);
        return true;
    }
    if(facing){
        const auto object=c->r[17].uw[0];if(pc==0x220a20)scene.beginFacing(rt,sp,object,c->r[2].uw[0]);
        const auto &state=scene.facing(sp,object);
        if((pc==0x220a24 || pc==0x220a28 || pc==0x220a2c || pc==0x220a38) && c->r[2].uw[0]!=state.source)throw std::runtime_error("native object-facing matrix pointer changed");
        if(pc==0x220a60 && c->r[5].uw[0]!=sp+0x100)throw std::runtime_error("native object-facing position pointer mismatch");
        if(pc==0x220a68 && c->r[3].uw[0]!=sp+0x110)throw std::runtime_error("native object-facing direction pointer mismatch");
        if(pc==0x220a74)scene.calculateFacing(rt,sp,object);
        if(pc==0x220a8c){if(!state.ready || state.published)throw std::runtime_error("native object-facing constant has no completed calculation");c->r[9].ud[0]=0;} // Original VI0 is constant zero.
        if(pc==0x220a94){if(c->r[3].uw[0]!=sp+0xd0)throw std::runtime_error("native object-facing output pointer mismatch");scene.publishFacing(rt,sp,object);}
        return true;
    }
    if(sphere){
        const auto object=c->r[17].uw[0],source=c->r[22].uw[0];
        if(pc==0x220b74)scene.visibilitySphere(rt,sp,object,source);
        if(pc==0x220c30)scene.visibilityAngle(sp,object,source);
        const auto &result=scene.visibilitySphere(sp,object,source);
        if(pc==0x220ba4)c->r[5].ud[0]=result.outside?1:0;
        else if(pc==0x220ba8)c->r[4].ud[0]=result.intersects?1:0;
        else if(pc==0x220c74){
            if(!result.angle)throw std::runtime_error("native angle result has no completed owner");
            c->r[5].ud[0]=*result.angle;
        }
        else if(pc==0x220bb4 || pc==0x220bdc || pc==0x220ca0){
            const auto expected=pc==0x220bb4?object+0x70:pc==0x220bdc?sp+0xe0:sp+0xf0;
            auto *destination=rt->memory.hostPointer(expected,16);
            if(c->r[3].uw[0]!=expected || !destination)throw std::runtime_error("native visibility result escaped its original CPU record");
            const auto &value=pc==0x220bb4?result.projected:pc==0x220bdc?result.nearPoint:result.farPoint;
            std::memcpy(destination,value.data(),16);
        }
        return true;
    }
    if(pc==0x220624)scene.visibilityClip(rt,sp,c->r[20].uw[0]);
    if(pc==0x2206b8)scene.visibilityView(rt,sp,c->r[20].uw[0]);
    return true;
}
void NativeScene::beginTextureManagerFrame(Runtime *rt,uint32_t stack,uint32_t scene,uint32_t manager){
    if(!textureManagerFrames.empty())throw std::runtime_error("native texture-manager frame already active");
    record(rt,manager,0x2910);record(rt,scene,0x40ec);
    if((manager&15) || word(rt,0x35de38)!=manager)throw std::runtime_error("native texture-manager frame has no canonical EE record");
    if(manager<scene+0x40ec && scene<manager+0x2910)throw std::runtime_error("unqualified texture-manager/scene record overlap");
    for(uint32_t global:{0x35ddc8u,0x35ddd0u}){
        const auto queue=word(rt,global);record(rt,queue,0x1011);
        if(word(rt,queue+0x1000))throw std::runtime_error("native texture-manager frame has outstanding legacy work");
    }
    textureManagerFrames.emplace(stack,NativeTextureManagerFrame{scene,manager});
}
const NativeTextureManagerFrame &NativeScene::textureManagerFrame(uint32_t stack)const{
    auto it=textureManagerFrames.find(stack);
    if(it==textureManagerFrames.end() && adoptTextureManagerFrame){
        it=textureManagerFrames.emplace(stack,*adoptTextureManagerFrame).first;adoptTextureManagerFrame.reset();}
    if(it==textureManagerFrames.end())throw std::runtime_error("native texture-manager frame has no invocation");return it->second;
}
void NativeScene::textureManagerBoundary(Runtime *rt,uint32_t stack,uint32_t scene,uint32_t source,uint32_t destination,bool leaving){
    auto state=textureManagerFrame(stack);
    if(state.scene!=scene || source!=state.manager || destination!=state.manager || word(rt,0x35de38)!=state.manager || word(rt,scene+0x40e8)!=state.manager)
        throw std::runtime_error("native texture manager escaped its in-place record");
    if(leaving){if(!state.entered || state.left)throw std::runtime_error("native texture-manager leave is out of order");state.left=true;}
    else{if(state.entered)throw std::runtime_error("native texture-manager enter repeats");state.entered=true;}
    textureManagerFrames.at(stack)=state;
}
void NativeScene::finishTextureManagerFrame(Runtime *rt,uint32_t stack,uint32_t scene){
    const auto &state=textureManagerFrame(stack);
    if(state.scene!=scene || !state.entered || word(rt,0x35de38)!=state.manager)
        throw std::runtime_error("native texture-manager frame changed before return");
    textureManagerFrames.erase(stack);
}
std::optional<bool> nativeTextureManagerInstruction(R5900Context *c,Runtime *rt,uint32_t pc){
    if(pc!=0x221294 && pc!=0x221308 && pc!=0x221540 && pc!=0x221704 && pc!=0x221718 && pc!=0x221748)return std::nullopt;
    auto *d=rt?vp2s::nativeCast<bozo::ee::Dispatcher>(rt->services):nullptr;
    auto *owner=d?vp2s::nativeCast<SceneOwner>(&d->host()):nullptr;
    if(!owner || !c)throw std::runtime_error("native texture-manager frame requires a scene owner");
    auto &scene=owner->nativeScene();const auto stack=c->r[30].uw[0];
    if(pc==0x221294){
        if(c->pc!=0x221260 || stack!=c->r[29].uw[0])throw std::runtime_error("native texture manager requires its complete frame owner");
        const auto manager=word(rt,0x35de38);scene.beginTextureManagerFrame(rt,stack,c->r[4].uw[0],manager);
        c->r[17].ud[0]=manager;return true; // The game keeps using its canonical EE record, never a scratch copy.
    }
    const auto object=c->r[16].uw[0];
    if(pc==0x221308 || pc==0x221704)scene.textureManagerBoundary(rt,stack,object,c->r[4].uw[0],c->r[5].uw[0],pc==0x221704);
    if(pc==0x221540){const auto &state=scene.textureManagerFrame(stack);
        if(state.scene!=object || !state.entered || state.left || word(rt,0x35de38)!=state.manager)throw std::runtime_error("unowned retired texture-manager enter wait");}
    if(pc==0x221718){const auto &state=scene.textureManagerFrame(stack);
        if(state.scene!=object || !state.left || word(rt,0x35de38)!=state.manager)throw std::runtime_error("unowned retired texture-manager transfer wait");}
    if(pc==0x221748)scene.finishTextureManagerFrame(rt,stack,object);
    return false; // Retain every scalar store, argument and frame restoration.
}
}
