#pragma once

#include <src/physics/physics_engine.h>
#include <src/physics/joint.h>
#include <src/physics/body_image.h>
#include <array>
#include <optional>
#include <string>
#include <unordered_map>
#include "character_config.h"

class ResiduaEngine;

class RagdollController {
public:
    enum class Limb : uint32_t {
        Torso = 0, Head,
        UpperArmL, ForearmL, HandL,
        UpperArmR, ForearmR, HandR,
        ThighL, LowerLegL, FootL,
        ThighR, LowerLegR, FootR,
        Count
    };

    enum class Joint : uint32_t {
        Neck = 0,
        ShoulderL, ElbowL, WristL,
        ShoulderR, ElbowR, WristR,
        HipL, KneeL, AnkleL,
        HipR, KneeR, AnkleR,
        Count
    };

    struct Gait {
        float speed;      
        float cycle;      
        float duty;        
        float hip_height;   
        float foot_lift;   
        float bob;          
        float lean;       
    };

    struct Params {
        Gait walk {  34.f, 22.f, 0.62f, 14.4f, 2.5f, 0.4f, 0.03f };
        Gait run  { 200.f, 114.f, 0.17f, 13.f, 7.5f, 2.5f, 0.22f };

        float follow_through   { 1.4f };    

        // running
        float front_reach      { 0.88f };  
        float extend_by        { 0.75f };    
        float front_extend     { 1.f };    
        float back_hold        { 0.08f };  
        float back_bend        { 0.6f };  
        float back_bend_down   { 0.9f };   

        // general movement 
        float leg_accel        { 2600.f };  
        float foot_grip        { 2.2f };   
        float jump_max_accel   { 6000.f };  
        float downhill_jump    { 0.5f };    
        float push_height      { 5.f };    
        float drive_gain       { 24.f };  
        float backward_scale   { 0.65f };  

        // body alignment
        float stand_hip_height { 15.f };
        float ride_hertz       { 5.f };
        float ride_damping     { 0.9f };
        float ride_max_accel   { 2400.f };
        float ride_grip        { 12.f };    
        float upright_hertz    { 7.f };
        float upright_damping  { 1.f };
        float upright_max_accel{ 700.f };  
        float air_upright_scale{ 0.35f };

        // up and down slopes (might have to generalize) 
        float uphill_slowdown  { 0.45f };
        float downhill_slowdown{ 0.1f };
        float slope_lean       { 0.25f };  
        float slope_crouch     { 5.f };    
        float slope_stride     { 0.35f };  
        float downhill_reach   { 3.5f };   

        // Bounding downhill
        float bound_time       { 0.28f };  
        float bound_fall       { 300.f };   
        float bound_min_slope  { 0.15f };  

        // Falling
        float brace_time       { 0.22f };  
        float land_crouch      { 0.022f }; 
        float land_crouch_max  { 6.f };
        float land_recover     { 14.f };    
        float edge_shuffle     { 18.f };    

        // Muscles
        float leg_hertz        { 14.f };
        float leg_max_accel    { 2500.f };  
        float arm_hertz        { 9.f };
        float arm_max_accel    { 1500.f };
        float neck_hertz       { 8.f };
        float muscle_damping   { 0.9f };

        // Footing
        float step_max_rise    { 9.f };
        float max_slope        { 1.1f };
        float stand_foot_gap   { 2.5f };    
        float stand_tolerance  { 3.f };     
        float stand_step_time  { 0.18f };

        // Arms
        float hold_offset      { 0.f };    
        float pump_forward     { 0.9f };
        float pump_back        { 1.1f };
        float pump_elbow       { 1.6f };
        float hold_max_speed   { 50.f };   
        float pump_min_speed   { 85.f };  
        float turn_deadzone    { 2.f };
    } params;

    RagdollController() { limbs.fill(INVALID); }

    void load_assets(const char* config_path = "../assets/animations/player.json");
    void spawn  (PhysicsEngine& physics, ResiduaEngine& re, glm::vec2 position);
    void despawn();

    void apply_inputs(float move_dir, bool walk, glm::vec2 aim_pos);
    void update(float dt, bool apply_controls = true);
    void draw_ui();

    bool      is_valid() const { return pe && limb_ok(Limb::Torso); }
    glm::vec2 position() const;
    glm::vec2 velocity() const;            
    float     facing()   const { return facing_dir; }
    bool      grounded() const { return support.has_value(); }
    uint32_t  body(Limb l) const { return limbs[(size_t)l]; }

private:
    static constexpr uint32_t INVALID      = ~0u;
    static constexpr uint32_t PLAYER_LAYER = 0x00000002u;
    static constexpr uint32_t PLAYER_MASK  = ~PLAYER_LAYER;
    static constexpr size_t   LIMB_COUNT   = (size_t)Limb::Count;
    static constexpr size_t   JOINT_COUNT  = (size_t)Joint::Count;

    struct Muscle {
        JointId hinge  {};
        JointId spring {};
        Limb    parent {}, child {};
        bool    limited { false };
        float   limit_min { 0.f }, limit_max { 0.f };   
        float   limb_inertia { 0.f };  
        float   target { 0.f };
        float   rate   { 0.f };     
        bool    fresh  { true };
    };

    struct GroundPoint {
        uint32_t  body       { INVALID };
        uint32_t  generation { 0 };
        glm::vec2 local {};
        glm::vec2 local_normal {};
    };

    struct Leg {
        bool        planted  { false };
        GroundPoint plant    {};
        glm::vec2   lift_off {};        
        float       swing    { 0.f };  
        bool        stepping { false };
        float       jam      { 0.f };   
        bool        ghost    { false }; 
        glm::vec2   foothold {};      
        JointId     pin {};            
    };

    struct LegAngles { float thigh, lower; };

    PhysicsEngine* pe { nullptr };
    CharacterConfig config;
    std::unordered_map<std::string, LoadedBodyImage> images;

    std::array<uint32_t, LIMB_COUNT> limbs {};
    std::array<uint32_t, LIMB_COUNT> limb_generation {};
    std::array<Muscle, JOINT_COUNT>  muscles {};
    JointId upright {};

    float     move_input { 0.f };
    bool      walk_input { false };
    glm::vec2 aim_pos    {};

    float facing_dir { 1.f };
    float phase      { 0.f };   
    bool  moving     { false };
    float travel_dir { 1.f };
    float lean       { 0.f };
    float speed      { 0.f };  
    Gait  gait       {};

    float slope      { 0.f };   
    float air_time   { 0.f };
    float fall_speed { 0.f };
    float crouch     { 0.f }; 
    float brace      { 0.f };  
    bool  bounding     { false };   
    bool  bound_left   { false };  
    float reach      { 1.f };     
    float wait_time  { 0.f };     
    float running    { 0.f };     
    float pace       { 200.f };   
    float hips       { 14.f };    
    float stance     { 1.f };     
    float bounce     { 0.f };      
    float grade      { 0.f };    
    float ground_y   { 0.f };    
    bool  air_stride { false };  
    bool  air_left   { false };  
    float air_pose   { 0.f };    
    bool  bound_landed { false };
    float bound_age  { 0.f };    
    float swing_rate { 1.f };    
    float edge_dir   { 0.f };   

    std::optional<RaycastHit> support;
    glm::vec2 support_vel {};

    GroundPoint hold {};      

    std::array<Leg, 2> legs {};

    bool      limb_ok(Limb l) const;
    glm::vec2 limb_point(Limb l, glm::vec2 local) const;
    float     angle_of(Limb l) const;
    glm::vec2 anchor(Joint j, bool on_child = false) const;
    float     total_mass() const;
    glm::vec2 leg_push {};   

    void turn(float dir);
    void set_muscle(Joint j, float parent_angle, float child_angle, float dt);
    void tune_muscles();

    std::optional<RaycastHit> ground_below(glm::vec2 from, float max_dist) const;
    std::optional<RaycastHit> foothold_at(float x, glm::vec2 hip) const;
    GroundPoint attach(const RaycastHit& hit) const;
    bool        resolve(const GroundPoint& g, glm::vec2& point, glm::vec2& normal) const;

    std::optional<RaycastHit> foothold_near(float x, glm::vec2 hip) const;
    void find_support();
    void track_air(float dt);
    glm::vec2 air_foot(bool left, glm::vec2 hip) const;
    void drive_body(float dt, bool controls);
    void update_gait(float dt);
    void begin_bound(bool lead_left);
    float bound_length() const;      
    std::optional<glm::vec2> terrain_line() const;   
    std::optional<GroundPoint> foot_touch(bool left, float tolerance) const;   
    void  touch_down(bool left);    
    float land_distance() const;    
    bool ground_ahead(bool left) const;
    void update_bound(float dt);
    float     jump_swing_rate() const;
    float     take_off_speed() const;  
    glm::vec3 stride_curve() const; 
    glm::vec3 bound_curve() const;  
    void update_leg(bool left, float dt);
    void free_jammed_leg(bool left, float dt);
    bool leg_pushing(bool left) const;
    void sync_pins();
    void push_with_legs();
    void pose_leg(bool left, glm::vec2 ankle_target, float foot_angle, bool foot_follows_shin, float dt);
    void update_arms(float dt);
};
