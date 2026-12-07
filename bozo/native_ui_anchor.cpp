#include "native_ui_anchor.h"
#include "native_env.h"
#include <algorithm>
#include <numeric>
#include <cstdio>
#include <cstdlib>
namespace vp2s {
namespace {
constexpr float kTouch=4.f;
bool overlap(const UiBox &a,const UiBox &b){return a.x0<=b.x1+kTouch && b.x0<=a.x1+kTouch && a.y0<=b.y1+kTouch && b.y0<=a.y1+kTouch;}
float area(const UiBox &a,const UiBox &b){
    return std::max(0.f,std::min(a.x1,b.x1)-std::max(a.x0,b.x0)+1)*std::max(0.f,std::min(a.y1,b.y1)-std::max(a.y0,b.y0)+1);}
}
void UiBox::add(float x,float y){
    if(empty()){x0=x1=x;y0=y1=y;return;}
    x0=std::min(x0,x);x1=std::max(x1,x);y0=std::min(y0,y);y1=std::max(y1,y);
}
UiAnchors &uiAnchors(){static UiAnchors anchors;return anchors;}
std::vector<UiPlace> UiAnchors::shifts(const std::vector<UiBox> &input,float gameWidth,float displayWidth){
    std::vector<UiPlace> out(input.size());auto boxes=input;
    const float origin=2048.f-gameWidth/2;
    const float gain=(displayWidth-gameWidth)/2;if(gain<=0.5f){current.clear();return out;}
    // Backdrops: from edge to edge (2 % slack), stretched; out of the clusters.
    for(size_t i=0;i<boxes.size();++i)if(!boxes[i].empty() && boxes[i].x0-origin<=gameWidth*0.02f && boxes[i].x1-origin>=gameWidth*0.98f){
        out[i].scale=displayWidth/gameWidth;boxes[i]={};}
    // Clusters: pieces whose boxes overlap (or nearly touch) belong together.
    std::vector<size_t> parent(boxes.size());std::iota(parent.begin(),parent.end(),0);
    const auto root=[&](size_t i){while(parent[i]!=i)i=parent[i]=parent[parent[i]];return i;};
    for(size_t i=0;i<boxes.size();++i)if(!boxes[i].empty())for(size_t j=0;j<i;++j)if(!boxes[j].empty() && overlap(boxes[i],boxes[j]))parent[root(i)]=root(j);
    std::vector<UiBox> cluster(boxes.size());
    for(size_t i=0;i<boxes.size();++i)if(!boxes[i].empty()){auto &c=cluster[root(i)];c.add(boxes[i].x0,boxes[i].y0);c.add(boxes[i].x1,boxes[i].y1);}
    for(size_t r=0;r<boxes.size();++r){if(root(r)!=r || cluster[r].empty())continue;const auto &c=cluster[r];
        // A backdrop drawn in strips (the battle's black-out before a tutorial window: 64-pixel columns side by side, user
        // 2026-12-06 "a large black box in the middle of the screen ... whenever a text box was popping up"): pieces that
        // each reach the cluster's full height, together from edge to edge, are stretched as one backdrop.
        // The tutorial's spotlight (user 2026-12-07, "when the tutorial was spotlighting something") draws the same strips
        // plus a lit piece around the thing it points at: the strips stretch, the other pieces keep their place.
        if(c.x0-origin<=gameWidth*0.02f && c.x1-origin>=gameWidth*0.98f && c.y1-c.y0>=gameWidth*0.5f){
            const auto column=[&](size_t i){return !boxes[i].empty() && root(i)==r && boxes[i].y1-boxes[i].y0>=(c.y1-c.y0)*0.9f;};
            UiBox strips;
            for(size_t i=0;i<boxes.size();++i)if(column(i)){strips.add(boxes[i].x0,boxes[i].y0);strips.add(boxes[i].x1,boxes[i].y1);}
            if(!strips.empty() && strips.x0-origin<=gameWidth*0.02f && strips.x1-origin>=gameWidth*0.98f){
                for(size_t i=0;i<boxes.size();++i)if(column(i)){out[i].scale=displayWidth/gameWidth;boxes[i]={};}
                bool rest=false;
                for(size_t i=0;i<boxes.size();++i)if(!boxes[i].empty() && root(i)==r)rest=true;
                if(!rest)continue;
            }
        }
        // A cluster already placed this frame that it overlaps most decides; else its own place:
        // in frame pixels, starting in the left 12 % (centre left of 40 %) or ending in the right 12 % (centre right of 60 %).
        float shift=0,best=0;bool placed=false;
        // Over it means its centre inside that cluster: a box that only touches one at an edge (the Data page's file list
        // beside the left panel) is not drawn on it and keeps its own place.
        const float cx=(c.x0+c.x1)/2,cy=(c.y0+c.y1)/2;
        for(const auto &[box,s]:current)if(overlap(c,box) && cx>=box.x0-kTouch && cx<=box.x1+kTouch && cy>=box.y0-kTouch && cy<=box.y1+kTouch){
            const float a=area(c,box);if(!placed || a>best){best=a;shift=s;placed=true;}}
        if(!placed){const float x0=c.x0-origin,x1=c.x1-origin,mid=(x0+x1)/2;
            if(x1-x0>gameWidth*0.6f){}   // a cluster across most of the frame (a dialog, a menu's body) stays
            else if(x0<gameWidth*0.12f && mid<gameWidth*0.4f)shift=-gain;else if(x1>gameWidth*0.88f && mid>gameWidth*0.6f)shift=gain;}
        current.push_back({c,shift});
        static const bool trace=VP2S_ENV("VP2S_WS_TRACE")!=nullptr;
        if(trace)std::fprintf(stderr,"[ws:ui] cluster %.0f,%.0f..%.0f,%.0f placed=%d shift=%.0f\n",c.x0-origin,c.y0-(2048.f-224),c.x1-origin,c.y1-(2048.f-224),int(placed),shift);
        for(size_t i=0;i<boxes.size();++i)if(!boxes[i].empty() && root(i)==r)out[i].dx=shift;
    }
    return out;
}
UiBox uiBox(const bozo::render::Vertex *vertices,size_t count,UiBox box){
    for(size_t i=0;i<count;++i)box.add(vertices[i].x,vertices[i].y);
    return box;
}
std::array<float,16> uiShift(const UiPlace &p){return {p.scale,0,0,0,0,1,0,0,0,0,1,0,2048.f*(1-p.scale)+p.dx,0,0,1};}
}
