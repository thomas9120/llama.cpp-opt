The goal of this fork of llama.cpp is optimization for AMD's Strix Halo platform - GFX1151 with ROCm/HIP. Primary target is windows but linux should not be incompatible. Vulkan is not a target at this time, do not build for it. Disable any CI tests that are irrelevant to the target architecture and systems.


Similar forks to gather optimizations specific to unified memory systems like GFX1151 - Strix Halo. Write optimization findings to a new md file in the llama.cpp fork's directory. 


https://github.com/rulith-dev/rulith-inference  --
https://github.com/gufo-org/gufo -  not llama.cpp but uses some similar architecture - this is a strix halo focused inference engine (mistral 5 nano decode ~55 tok/s, prefill 1500-1900 tok/s)
https://github.com/halo-box/strix-llama.cpp -- primarily linux targeted but still compatible with windows.
Current target model is Mistral 5 Nano  - model files is in "C:\Users\pegas\Documents\Llama\LLama-GUI\models\unsloth_NemoChonk-Nano-95B-A7B-Preview-GGUF"


Secondary objective will be to clean up the documentation (agents.md, other md files, etc) that target anything but this architecture - GFX1151.



This system - Windows 11 - AMD AI Max 395+ with 128gb unified memory - 96gb allocated to VRAM the rest to RAM.






Future target models


Qwen4-35b a3b - Unsloth Q6

