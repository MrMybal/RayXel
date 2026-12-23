// SPDX-License-Identifier: MIT
// CPU-only model of QualitySelect + QualityPrepare. No scene, GPU or training.
// Counts the roles of the slots chosen for replay, before masking invalid labels.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>

namespace {
using U = std::uint32_t;
constexpr U slots = 512;
using Counts = std::array<U, 10>;
U hashPixel(U v) {
    v ^= v >> 16;
    v *= 0x7feb352du;
    v ^= v >> 15;
    v *= 0x846ca68bu;
    return v ^ (v >> 16);
}
void check(bool valid) {
    if (!valid)
        throw std::runtime_error("Replay selection invariant failed");
}
U bucketStart(U b, U points, U save) {
    return (b * points + save - 1) / save;
}
// Candidate only. Stagger the phases of the strata, then visit each slot
// exactly once per complete cycle of a stratum of constant size.
bool staggered(U i, U frame, U points, U save, U& bucket) {
    bucket = i * save / points;
    const U first = bucketStart(bucket, points, save);
    const U span = bucketStart(bucket + 1, points, save) - first;
    const U phase = hashPixel(bucket ^ ((frame / span) * 0x9e3779b9u)) % span;
    return i == first + (phase + frame % span) % span;
}
bool current(U i, U frame, U points, U save, U& bucket) {
    const U rotated = (i + frame % points) % points;
    bucket = rotated * save / points;
    return rotated == bucketStart(bucket, points, save);
}
void run(U points, U seed, bool candidate, bool report) {
    const U save = std::min(points, slots);
    Counts stored{}, live{};
    std::array<U, 16384> visits{};
    check(points > 0 && points <= visits.size());
    // Both counters start at 0. Frames 0..15 prepare the model. The next
    // 128 stationary frames fill 65536 storage slots at 512 writes/frame.
    for (U frame = 16; frame < 144; ++frame) {
        std::array<bool, slots> written{};
        const U selectionFrame = frame + seed * 1664525u;
        for (U i = 0; i < points; ++i) {
            const U role = (i + selectionFrame) % 10;
            ++live[role];
            U b{};
            if (!(candidate ? staggered : current)(i, frame, points, save, b))
                continue;
            check(b < save && !written[b]);
            written[b] = true;
            ++visits[i];
            ++stored[role];
        }
        check(std::all_of(written.begin(), written.begin() + save, [](bool x) { return x; }));
    }
    if (points == 8192) {
        for (U i = 0; i < points; ++i)
            check(visits[i] == 8);
        for (U r = 0; r < 10; ++r) {
            if (candidate)
                check(stored[r] > 6000 && stored[r] < 7100);
            else
                check((stored[r] == 0) == ((r & 1u) != (seed & 1u)));
        }
    }
    if (report) {
        std::cout << (candidate ? "staggered" : "current") << ',' << points << ',' << seed;
        for (U n : stored)
            std::cout << ',' << n;
        std::cout << '\n';
        if (!candidate) {
            std::cout << "live," << points << ',' << seed;
            for (U n : live)
                std::cout << ',' << n;
            std::cout << '\n';
        }
    }
}
} // namespace

int main() {
    std::cout << "policy,points,seed,uniform0,uniform1,uniform2,uniform3,uniform4,uniform5,"
                 "smooth_or_transmission,metal_or_glossy,residual,disocclusion\n";
    for (U points : {1u, 127u, 512u, 513u, 1001u, 2048u, 4096u, 8191u, 8192u, 16384u})
        for (U seed : {17u, 42u, 97u})
            for (bool candidate : {false, true})
                run(points, seed, candidate, points == 2048 || points == 4096 || points == 8192);
}
