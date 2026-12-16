#include <cyndof/core/optics.hpp>
#include <iostream>
using namespace cyndof;
#define CHECK(v)                                                                                             \
    do {                                                                                                     \
        if (!(v))                                                                                            \
            throw std::runtime_error(#v);                                                                    \
    } while (false)
void closeEnough(float x, float y) { CHECK(std::abs(x - y) < .00001f); }
int main() {
    LensParams l;
    closeEnough(l.coc(1, 1000), -5);
    closeEnough(l.coc(2, 1000), 0);
    closeEnough(l.coc(4, 1000), 2.5f);
    closeEnough(l.coc(INFINITY, 1000), 5);
    l.aperture = 0;
    closeEnough(l.coc(1, 1000), 0);
    for (float x : {-1.f, 1.f})
        for (float y : {-1.f, 1.f})
            closeEnough(axial(2 * std::sqrt(3.f), x, y), 2);
    closeEnough(axial(2, 0, 0), 2);
    closeEnough(l.sample(.25f, 1).y, -l.sample(.75f, 1).y);
    l.blades = 4;
    closeEnough(l.support(0), .70710678f);
    l.rotation = .78539816f;
    closeEnough(l.support(0), 1);
    auto c = thinLens(200, 50, 2, 32);
    closeEnough(c.coc(reversedZ(.025f, 10), 1080), 1080 / .024f * .0125f * .05f * .5f / 1.95f);
    std::cout << "optics OK\n";
}
