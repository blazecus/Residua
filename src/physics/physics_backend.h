#pragma once

struct PhysicsWorld;

class PhysicsBackend {
public:
    virtual ~PhysicsBackend() = default;

    virtual void step(PhysicsWorld& world, float dt) = 0;

    virtual void reset() = 0;
};
