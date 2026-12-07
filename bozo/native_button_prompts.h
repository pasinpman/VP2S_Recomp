#pragma once
#include <cstdint>
#include <filesystem>
#include <vector>
// Button prompt style (user 2026-12-06: "Can there be an option added for xbox button prompts"). The game draws its
// PlayStation face buttons from a few images: the system sheet 00494853:41 (text icons, tutorial and menu prompts) and
// the battle HUD's party slots, 6972756b:11c. With the Xbox style those images' pictures are drawn again with the
// buttons the pad's positions map to (input_bindings: Cross = South = A, Circle = East = B, Square = West = X,
// Triangle = North = Y) and their colours, and the shoulder buttons' L1 / R1 / L2 / R2 read LB / RB / LT / RT. The
// assets are unchanged: only their expanded pictures differ, so the style switches live.
namespace vp2s {
enum class ButtonPrompts:uint8_t{PlayStation,Xbox};
ButtonPrompts buttonPrompts();
// Set the style; with a file loaded (loadButtonPrompts), save it there.
void setButtonPrompts(ButtonPrompts);
// The player's choice, `prompts=xbox` or `prompts=playstation` in `file` (buttons.ini in the user folder);
// VP2S_BUTTON_PROMPTS=xbox|playstation wins over it.
void loadButtonPrompts(const std::filesystem::path &file);
// True when an image (tag, index; a copy's synthetic index too) has Xbox prompts drawn over it.
bool xboxPromptImage(uint32_t tag,uint32_t index);
// Draw the Xbox prompts over an expanded picture of that image (RGBA8, 0x80-scale alpha, width x height).
void drawXboxPrompts(uint32_t tag,uint32_t index,uint32_t width,uint32_t height,std::vector<uint32_t> &rgba);
}
