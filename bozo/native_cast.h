#pragma once
#include <cstddef>
#include <cstdint>
namespace vp2s {
// dynamic_cast<To *>(from), cached per dynamic type. The native site handlers find their owners with
// cross-casts on every call (the dispatcher from rt->services, an owner interface from its host), and
// __dynamic_cast walked the class graph each time. A cast's result is a fixed offset (or null) for a given
// dynamic type, which the object's vtable pointer names, so the last type seen and its offset are kept per
// (To, From) pair and thread. Same results as dynamic_cast for every object, including nullptr.
template<class To,class From>To *nativeCast(From *from){
    if(!from)return nullptr;
    // One thread_local record, not three: in a shared library (Android's libmain.so) each thread_local is its own
    // call to the TLS resolver, and the three were 4% of the game thread in a busy battle on the Odin.
    struct Last{const void *type=nullptr;std::ptrdiff_t delta=0;bool found=false;};
    thread_local Last last;auto &l=last;
    const void *type=*reinterpret_cast<const void *const *>(from);
    if(type!=l.type){To *to=dynamic_cast<To *>(from);l.found=to!=nullptr;
        l.delta=l.found?reinterpret_cast<const char *>(to)-reinterpret_cast<const char *>(from):0;l.type=type;}
    return l.found?reinterpret_cast<To *>(reinterpret_cast<char *>(from)+l.delta):nullptr;
}
}
