#pragma once
#include "bozo/runtime.h"
#include <array>
#include <atomic>
// Cheats (the F2 panel's Cheats tab, bozo/main.cpp). They change values only the way the game itself does: through
// its own setters, so its anti-cheat checksums (party records +14/+18/+34, docs/BOZO_MIGRATION.md) stay valid.
namespace vp2s {
struct NativeCheats {
    std::atomic<bool> infiniteHealth{false};   // party HP held at its maximum in battle
    std::atomic<bool> weakEnemies{false};      // live enemies in battle held at 1 HP (one hit wins)
    // Test sweeps only (VP2S_CHEAT_STRONG_PARTY=<hp>, no menu entry): live party members' battle records get this base
    // and max HP and are held full, so a late battle can be run with an early save's party (0: off).
    std::atomic<uint32_t> strongParty{0};
    // Test sweeps only (VP2S_CHEAT_UNDYING=1, no menu entry): party battle records lose the incapacitating flags
    // 0x0002 / 0x0800 (statuses, battles 0x63 / 0xcb) and 0x0020 (fallen) each frame and get their HP back, so a battle runs on.
    std::atomic<bool> undying{false};
    // Test sweeps only (VP2S_CHEAT_DEFEAT_ENEMIES=1, no menu entry): live enemies drop to 0 HP under their checksum, so
    // the game's own death check and victory flow run without the party having to reach them.
    std::atomic<bool> defeatEnemies{false};
    // VP2S_CHEAT_DEFEAT_ENEMIES=2 also marks them fallen (flag 0x0020 under the flags checksum, as undying clears it): VP2
    // runs an enemy's death on a hit, which a sweep's pad script may never land.
    std::atomic<bool> fellEnemies{false};
    // The camp menu's Cheats entry (bozo/native_camp_cheats.cpp): on in the window, VP2S_CHEAT_MENU=1 for tests.
    std::atomic<bool> campEntry{false};
    std::atomic<int64_t> setMoney{-1};          // a request: the party's money (OTH) becomes this, then -1
    std::atomic<int64_t> money{-1};             // the money last read (-1: not known yet)
    std::atomic<int64_t> setCrystals{-1};       // a request: the magic crystals (orb storage) become this, then -1
    std::atomic<int64_t> crystals{-1};          // the magic crystals last read (-1: not known yet)
    // EXP: each enemy's EXP reward is multiplied by this during the battle (1: off), so the victory grants it.
    std::atomic<int> expMultiplier{1};
    // Items: a request (id, count; -1 none) and, read each frame, the count held of every item id.
    static constexpr unsigned kItems=0x2ef;
    std::atomic<int> giveItem{-1},giveCount{0};
    std::atomic<bool> inventoryKnown{false};
    std::array<std::atomic<uint8_t>,kItems> counts{};
};
NativeCheats &nativeCheats();
// Party record layout (persistent records [1d3694] + i*0x140; battle copies 0x160 apart), its XOR keys.
namespace party {
constexpr uint32_t kHpKey=0x1c6f7603,kMaxHpKey=0x7db9fc97,kBaseMaxHpKey=0x358ff46b,kFlagsKey=0xa9c3;
constexpr uint8_t kLevelKey=0xb9,kKindKey=0x65;
constexpr uint32_t kMoneyKey=0x37ce67a3,kMoneyMax=99999999;
// Magic crystals (the menu's crystal count): the general record's +78, bits 14..30, hold the count + 18 935 (the setter
// at 2c0ad0, the menu's reader at 4608fc sign-extends those 17 bits), under the record's hash +18 like the money. The
// setter allows 99 999, but above 46 600 the field's top bit is set and the menu reads it negative: the cheat stops there.
constexpr uint32_t kCrystalsShift=14,kCrystalsMask=0x1ffffu<<kCrystalsShift,kCrystalsBias=18935,kCrystalsMax=46600;
// Inventory: [35ec18] -> one u32 per item id, (flag 1 << 24) | (count << 16) | id, unencoded. Item table: [35ec08],
// 0x38 bytes per item, +30 its stack limit (99 for most).
constexpr uint32_t kExpKey=0x6cdf397e;   // +04, under the flags checksum +14
constexpr uint32_t kInventory=0x35ec18,kItemTable=0x35ec08;
// Battle combatants: the scene [1d366c] holds a pointer to the battle (class 16f7a0) at +cb88 when started from map 79,
// but a variable-length block earlier in the scene moves it (+cb28 from a dungeon map: field encounters), so it is
// found by its class in +c000..+d800 (seen at +cb28, +cb88 and +cd68). Party units +34..+40, enemy units +44..+60 of the battle, each unit's record at
// +818; the party's battle records also sit in four slots 0x44 after the battle pointer.
constexpr uint32_t kBattleClass=0x16f7a0,kBattleSearchFrom=0xc000,kBattleSearchTo=0xd800,kPartySlots=0x44,kUnitRecord=0x818;
}
// At each frame's end (the game's thread, between frames): live party members in battle back to full HP, and a
// money request applied.
void applyNativeCheats(Runtime *);
}
