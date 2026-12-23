// The extension owns one synchronous instance. Blood receives disjoint slices;
// keep the decoded weights across calls and return a stable output pointer.
#include "data.h"
static float weights[386608], output[256];
static float scratch[8192];
static unsigned long long keys[4096];
static unsigned short order[8192];
static unsigned length, initialized;
extern unsigned char __heap_base;
extern unsigned nano_encode(const unsigned char *, unsigned, const unsigned char *, unsigned,
                            const unsigned char *, unsigned, float *, unsigned,
                            float *, unsigned, unsigned, float *, unsigned,
                            unsigned long long *, unsigned, unsigned short *, unsigned, unsigned);

unsigned width(void) { return 256; }

unsigned char *reserve(unsigned n) {
    // No heap allocations in the encoder. Use the free tail for the input.
    unsigned base = (unsigned)&__heap_base;
    if (n > ~base) __builtin_trap();
    unsigned pages = ((base + n - 1) >> 16) + 1;
    unsigned current = __builtin_wasm_memory_size(0);
    if (pages > current && __builtin_wasm_memory_grow(0, pages - current) == ~0u)
        __builtin_trap();
    length = n;
    return &__heap_base;
}

static float *run(unsigned post_only) {
    unsigned ok = nano_encode(&__heap_base, length, model, sizeof(model), lexicon, sizeof(lexicon),
                              weights, sizeof(weights)/sizeof(float), output, 256, initialized,
                              scratch, 8192, keys, 4096, order, 8192, post_only);
    initialized = 1;
    return ok ? output : 0;
}

float *embed(void) { return run(0); }
float *embed_post(void) { return run(1); }
