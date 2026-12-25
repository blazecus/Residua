#pragma once

#include <src/physics/physics_engine.h>
#include <src/physics/joint.h>
#include <src/physics/body_image.h>
#include <array>
#include <optional>
#include <limits>
#include <unordered_map>
#include "character_config.h"

class ResiduaEngine;

enum class Limb : uint32_t {
    Torso = 0,
    Head,
    UpperArmL, ForearmL, HandL,
    UpperArmR, ForearmR, HandR,
    ThighL,    LowerLegL, FootL,
    ThighR,    LowerLegR, FootR,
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

static constexpr uint32_t JOINT_COUNT = (uint32_t)Joint::Count;

enum class AnimationState : uint32_t {
    Standing = 0,
    Walking,
    Running,
    JumpSquat,
    Jumping,
    Airborne,
    Falling,    
    Landing,
    Climbing   
};

struct LegPose {
    float thigh { 0.f };
    float lower { 0.f };
};

enum class RunPhase : uint32_t {
    Drive = 0,
    Flight,
    Reach,
    Neutral     
};

struct PlayerCharacter {
    static constexpr uint32_t INVALID      = ~0u;
    static constexpr uint32_t PLAYER_LAYER = 0x00000002u;
    static constexpr uint32_t PLAYER_MASK  = ~PLAYER_LAYER;

    std::array<uint32_t,       (size_t)Limb::Count>  limbs;
    std::array<JointId,  (size_t)Joint::Count> joint_ids;

    PhysicsEngine* pe { nullptr };

    JointId torso_anchor {};

    bool      foot_anchored_l      { false };
    bool      foot_anchored_r      { false };
    bool      foot_pinned_l        { false };
    bool      foot_pinned_r        { false };
    float     foot_dyn_mass_l{}, foot_dyn_inertia_l{};
    float     foot_dyn_mass_r{}, foot_dyn_inertia_r{};
    float     foot_friction_l{}, foot_friction_r{};
    float     foot_pin_break_force { 5e8f };
    float     foot_pin_snap_dist   { 2.f };
    float     foot_ground_dist     { 0.5f };

    JointId   foot_pin_joint_l {};
    JointId   foot_pin_joint_r {};
    glm::vec2 foot_pin_normal_l {};   
    glm::vec2 foot_pin_normal_r {};
    float     pin_min_mass_ratio   { 0.25f };  
    float     pin_land_sep_speed   { 20.f };   
    float     pin_max_tension      { 0.25f }; 
    float     pin_friction         { 1.5f }; 
    float     pin_friction_slack   { 0.5f }; 
    float     pin_max_slope        { 1.309f }; 

    void anchor_foot   (bool left);
    void release_anchor(bool left);
    void sync_foot_pin  (bool left);
    bool snap_foot_to_ground(bool left);
    bool foot_grounded(bool left) const;
    std::optional<float> sole_clearance(bool left, float max_dist, RaycastHit* hit_out = nullptr) const;

    PlayerCharacter() { limbs.fill(INVALID); joint_ids.fill({}); }

    CharacterConfig char_config;
    std::unordered_map<std::string, LoadedBodyImage> limb_images;
    std::array<bool,  JOINT_COUNT> joint_animatable{};
    std::array<bool,  JOINT_COUNT> joint_limited{};   
    std::array<float, JOINT_COUNT> joint_angle_min{};
    std::array<float, JOINT_COUNT> joint_angle_max{};

    void load_assets(const char* config_path = "../assets/animations/player.json");
    void spawn   (PhysicsEngine& physics, ResiduaEngine& re, glm::vec2 position);
    void despawn ();

    // ── Movement ────────────────────────────────
    float move_dir            { 0.f };
    bool  walking             { false };
    bool  jump                { false };
    float max_leg_angle_speed { 13.0f };
    float walk_leg_angle_speed { 15.0f };  

    float step_period         { 0.6f };
    float backward_step_period { 0.4f };   
    float backward_run_step_period     { 0.25f };  
    float backward_run_leg_angle_speed { 15.f };  

    // ── Gait cycle tuning ──────
    float feet_gap                  { 5.0f };  
    float swing_search_offset_x     { 5.f };
    float swing_search_back         { 3.f };   
    float recovery_bend_angle       { 1.0f };
    float swing_thigh_forward_angle { 1.0f };

    float step_up_min_rise          { 1.5f };   
    float step_up_full_rise         { 5.f };    
    float step_up_thigh_angle       { 1.6f };   
    float step_up_calf_angle        { 0.8f };   
    float step_up_tuck_end          { 0.2f };   
    float step_up_extend_start      { 0.6f };  
    float step_up_clearance         { 3.f };   
    float step_up_max_thigh_angle   { 2.0f };   
    float step_down_tuck_calf_angle { 1.9f };   

    float foot_land_dist            { 4.f };   
    float standing_origin_y         { 3.f };  
    float standing_settle_speed     { 5.f };
    float standing_hip_height       { 15.f };   
    float settle_tolerance          { 1.f };   
    float settle_step_lift          { 0.75f }; 
    float settle_max_thigh_angle    { 0.5f };  
    float settle_step_time          { 0.3f }; 
    // Walking: the stance hip is driven along a steady path and the leg is solved from it
    float walk_stride               { 14.f };   // hip travel per forward step (speed = stride / step period)
    float backward_stride           { 12.f };   // hip travel per backward step
    float walk_hip_height           { 14.f };   // hip above the stance ankle at foot contact
    float backward_hip_height       { 13.f };   // lower hip -> bent knees when backing up
    float walk_hip_bob              { 1.f };    // extra hip rise at mid-stance
    float step_land_window          { 0.8f };   // fraction of a step before which a touchdown doesn't end it
    float backward_swing_knee_bend  { 2.5f };  
    float backward_swing_lift_angle { 0.4f };  
    float run_speed_target          { 150.f };
    float run_speed_kp              { 10.f };
    float run_speed_kd              { 0.5f };
    float run_max_accel             { 600.f };
    float run_release_angle         { 0.45f };
    float run_drive_lead            { 3.f };   
    float run_drive_lift            { 1.f };  
    float run_swing_thigh_angle     { 1.745f };
    float run_tuck_knee_bend        { 1.656f };
    float run_lift_speed            { 12.0f };
    float run_flight_delay          { 0.075f };
    float run_step_ahead            { 10.f };
    float run_stop_speed            { 15.f };
    float run_stop_decel            { 300.f };
    float run_lead_in_speed_scale   { 0.6f };   
    float run_lead_in_max_accel     { 300.f }; 
    float transition_pin_timeout    { 0.25f };
    float neutral_step_offset       { 3.f };   
    float neutral_step_lift         { 1.f };  
    float neutral_brake_decel       { 600.f }; 
    float run_airborne_delay        { 1.0f };  
    float run_air_jump_window       { 0.3f };  
    float run_foot_point_angle      { 0.7f };  
    float run_trailing_foot_angle   { 0.7f };
    float run_torso_lean_angle      { 0.2f }; 
    float foot_angle_speed          { 40.f };
    float jump_impulse              { 100000.f };
    float jump_max_charge_time      { 0.25f };  
    float jump_min_power            { 0.15f }; 
    float jump_squat_time           { 0.f };    
    float jump_squat_thigh_angle    { 1.0f };
    float jump_squat_knee_bend      { 2.0f };
    float jump_squat_sink_speed     { 30.f };  
    float jump_squat_min_hip_height { 10.f }; 
    float jump_rise_thigh_l         { 1.75f };
    float jump_rise_thigh_r         { 2.1f };
    float jump_rise_knee_bend       { 1.775f };
    float jump_fall_thigh_l         { 0.3f };
    float jump_fall_thigh_r         { 0.6f };
    float jump_fall_knee_bend       { 0.8f };   
    float air_leg_angle_speed       { 4.f };
    float standing_leg_ease_rate    { 8.f };    
    float standing_leg_angle_speed  { 4.f };   
    float torso_upright_ease_rate   { 6.f };   
    float torso_upright_speed       { 3.f };   
    float jump_fall_delay           { 0.5f };
    float step_commit_time          { 0.1f }; 
    float fall_reach_margin         { 2.f }; 
    float step_down_sink_speed      { 60.f }; 
    float step_down_min_hip_height  { 6.f };    
    float step_max_slope            { 1.2217f };
    float step_max_rise             { 8.f };    

    float climb_enter_angle         { 0.35f };  
    float climb_exit_angle          { 0.2f };   
    float climb_probe_dist          { 8.f };    
    float climb_goal_below_torso    { 18.f };  
    float climb_goal_hysteresis     { 3.f };    
    float climb_switch_window       { 0.1f };   
    float climb_step_period         { 0.35f };  
    float climb_run_step_period     { 0.22f };  
    float climb_lift_end            { 0.45f }; 
    float climb_thigh_angle         { 2.0f };   
    float climb_max_thigh_angle     { 2.5f };  
    float climb_knee_bend           { 2.5f };   
    float climb_clearance           { 3.f };    
    float climb_stance_lean_angle   { 0.4f };   
    float climb_search_offset_x     { 4.f };    
    float climb_leg_angle_speed     { 30.f };   
    float climb_run_leg_angle_speed { 45.f };   
    float climb_max_speed           { 40.f };   
    float climb_run_max_speed       { 90.f };   
    float climb_brake_decel         { 400.f };  
    float step_down_min_drop        { 3.f };    
    float fall_step_off_speed       { 30.f };   
    float fall_min_time             { 0.15f };  
    float fall_front_thigh_angle    { 0.5f };
    float fall_back_thigh_angle     { 0.1f };
    float fall_knee_bend            { 0.5f };
    float fall_step_off_pose_time   { 0.15f };  
    std::array<float, JOINT_COUNT> joint_goal_angle{};
    float arm_angle_speed           { 30.f };
    float support_arm_offset_angle  { 1.309f };
    bool  support_arm_hold          { false };  
    bool  support_arm_hold_walk_stand { true };
    float arm_swing_walk            { 0.8f }; 
    float arm_swing_run             { 0.46f };
    float arm_swing_back_scale      { 1.75f };
    float arm_swing_elbow_stand     { 0.1f }; 
    float arm_swing_elbow_walk      { 0.8f };
    float arm_swing_elbow_run       { 1.4f };
    float turn_deadzone             { 1.f };   

    glm::vec2 aim_pos {};

    float          facing()          const { return facing_dir; }


    float    joint_bend_hz            { 1500.f }; 
    float    joint_bend_damping_ratio { 1.f };   
    float    joint_bend_max_accel     { 1e8f };

    void animate_left_arm();
    void swing_left_arm();
    void hold_support_arm();
    void animate_right_arm();

    void apply_inputs(float move_dir, bool walking, bool jump, glm::vec2 aim_pos);
    void apply_joint_goals();
    void update(float dt, bool apply_controls = true);

    bool      is_valid()                   const { return limbs[(size_t)Limb::Torso] != INVALID; }
    glm::vec2 position() const;
    glm::vec2 velocity() const;
    float     rotation() const;

    void draw_debug_ui() const;

private:
    glm::vec2 right_step_target  {};
    glm::vec2 left_step_target   {};

    float facing_dir    { 1.f };
    float torso_goal    { 0.f };  

    float arm_shoulder_rest { 0.f };
    float arm_elbow_rest    { 0.f };
    float arm_wrist_rest    { 0.f };
    float arm_shoulder_rest_r { 0.f };
    float arm_elbow_rest_r    { 0.f };
    float arm_wrist_rest_r    { 0.f };

    LegPose leg_angle_l {};
    LegPose leg_angle_r {};
    float   foot_angle_l {};  
    float   foot_angle_r {};
    LegPose leg_target_l {};  
    LegPose leg_target_r {};

    bool grounded_l { false };  
    bool grounded_r { false };

    float gait_timer   { 0.f };
    float gait_elapsed { 0.f };  
    bool  stance_left  { true };
    float stance_hip_x  { 0.f };  
    float stance_hip_y0 { 0.f }; 

    static constexpr size_t STEP_HISTORY = 8;
    std::array<float, STEP_HISTORY> step_history_time   {};
    std::array<float, STEP_HISTORY> step_history_length {};
    uint32_t                        step_history_count  { 0 };

    LegPose stance_phase_start {};
    LegPose swing_phase_start  {};

    float jump_timer { 0.0f };
    float jump_dir_timer { 0.0f };
    bool will_jump { false };
    bool jump_launched { false };

    AnimationState anim_state { AnimationState::Standing };
    float          state_time { 0.f };
    float          air_time   { 0.f };
    float          fall_time  { 0.f };
    float          unpinned_time { 0.f };    

    RunPhase run_phase      { RunPhase::Drive };
    float    run_phase_time { 0.f };
    float    run_prev_vel_x { 0.f };
    float    input_move_dir  { 0.f };    
    float    step_commit_dir { 0.f };    
    bool     swing_lifted    { false };  
    float    gait_dir        { 0.f };    
    bool     last_step_left  { false };  
    bool     no_foothold     { false };  
    bool     foothold_too_low { false }; 
    bool     stepping_down    { false }; 
    float    step_up_blend    { 0.f };   
    float    trail_lift_blend { 0.f };    
    float    swing_start_y    { 0.f };   
    float    climb_angle_ahead { 0.f };  
    float    climb_goal_below  { 1e9f }; 
    bool     squat_from_run  { false };  
    bool     run_jump_air    { false };  
    float    fall_dir        { 1.f };
    bool     fall_lead_left  { true };
    bool     fall_stepped_off { false };
    bool     run_lead_in    { false };
    bool     run_neutral_ready { false };  
    float    neutral_x      { 0.f };     
    float    neutral_travel { 1.f }; 
    float    squat_vel_x    { 0.f };
    bool     squat_moving   { false }; 
    bool     squat_left     { true };  

    float standing_center_x { 0.f };
    bool  standing_front_left { false };   
    bool      settle_active { false };    
    bool      settle_left   { false };    
    float     settle_t      { 0.f };    
    glm::vec2 settle_from   {};     
    float arm_elbow_side { 1.f };

    // ── Left/right accessors ──
    uint32_t   foot_id(bool left)       const { return limbs[(size_t)(left ? Limb::FootL : Limb::FootR)]; }
    bool       foot_anchored(bool left) const { return left ? foot_anchored_l : foot_anchored_r; }
    bool       foot_pinned(bool left)   const { return left ? foot_pinned_l   : foot_pinned_r;   }
    bool       grounded(bool left)      const { return left ? grounded_l : grounded_r; }
    glm::vec2& step_target(bool left)         { return left ? left_step_target : right_step_target; }
    LegPose&   leg_angle(bool left)           { return left ? leg_angle_l : leg_angle_r; }
    float&     foot_angle(bool left)          { return left ? foot_angle_l : foot_angle_r; }
    LegPose&   leg_target(bool left)          { return left ? leg_target_l : leg_target_r; }

    float     side_x(bool left) const { return (left ? -1.f : 1.f) * facing_dir; }
    glm::vec2 hip_position(bool left) const;
    glm::vec2 squat_hip_goal(float dt) const;
    glm::vec2 ankle_position(bool left) const;   // world-space ankle joint anchor on the foot
    bool      walking_backward() const { return move_dir * facing_dir < 0.f; }
    bool      running_backward() const { return walking_backward() && !walking; }
    bool      wants_turn()       const { return (aim_pos.x - position().x) * facing_dir < -turn_deadzone; }
    bool      run_stopping()     const { return anim_state == AnimationState::Running &&
                                                (move_dir * facing_dir <= 0.f || wants_turn() ||
                                                 velocity().x * facing_dir < -run_stop_speed); }
    float     run_travel_dir()   const;
    float     run_stop_scale()   const;

    JointId&  foot_pin_joint(bool left)       { return left ? foot_pin_joint_l : foot_pin_joint_r; }
    glm::vec2&      foot_pin_normal(bool left)      { return left ? foot_pin_normal_l : foot_pin_normal_r; }
    bool      foot_pin_alive(bool left) const;
    bool      pin_to_dynamic(bool left, const RaycastHit& hit);
    bool      dynamic_pin_should_release(bool left);
    void      rebase_dynamic_pin(bool left);
    bool      movable_limb(uint32_t id) const;
    float     player_mass() const;
    glm::vec2 support_velocity() const;
    void      push_supports(glm::vec2 impulse);

    uint32_t  step_target_body_l { INVALID };
    uint32_t  step_target_body_r { INVALID };
    glm::vec2 step_target_local_l {};
    glm::vec2 step_target_local_r {};
    float     step_target_angle_l {};  
    float     step_target_angle_r {};
    void      set_step_target(bool left, const RaycastHit& hit);
    void      track_step_targets();

    void update_facing();
    float com_velocity_x() const;
    void  add_velocity_x(float dv);
    void set_facing(float dir);

    // ── animation helpers ──
    bool    scan_step_target(bool left, float x_from, float x_to, bool limit = false);
    std::optional<RaycastHit> cast_ground(glm::vec2 origin) const;
    bool    foot_near_step_target(bool left);
    float   step_rise(bool swing_left) const;
    LegPose reach_step_target(glm::vec2 hip, bool left);
    float   standing_spot_x(bool left) const;
    LegPose standing_leg_pose(bool left);
    void    begin_standing();
    LegPose walking_stance_pose(float t, float dt, float travel, float stride, float period, float hip_height);
    LegPose walking_swing_pose(bool swing_left, float t);
    LegPose climb_stance_pose(float t) const;
    LegPose climb_swing_pose(bool swing_left, float t);
    void    measure_climb_ahead();
    bool    at_step_boundary() const;
    LegPose backward_bent_pose(float thigh, float knee_bend) const;
    LegPose backward_swing_pose(bool swing_left, float t);
    LegPose crouch_pose() const;
    LegPose air_pose(bool left) const;
    LegPose fall_pose(bool left) const;
    void    find_swing_foothold(bool swing_left, float search_x, float search_to);
    void    aim_swing_ahead(bool swing_left, float search_x);
    void    begin_gait_phase();

    // ── update() stages ──
    AnimationState next_animation_state() const;
    void update_animation_state(float dt);
    bool on_ground_gait() const;
    bool any_foot_pinned() const { return foot_pinned_l || foot_pinned_r; }
    bool can_transition()  const { return any_foot_pinned() || unpinned_time >= transition_pin_timeout; }
    void enter_animation_state(AnimationState next);
    void set_animation_goals(float dt);
    void anchor_grounded_feet();
    void update_standing_anchors();
    void update_standing(float dt);
    void update_walking(float dt);
    void update_climbing(float dt);
    void begin_run_cycle();
    void begin_run_jump();
    bool run_wants_change() const;
    void begin_neutral_step();
    void update_neutral_step(float dt);
    void update_running(float dt);
    void enter_run_phase(RunPhase phase);
    void run_speed_control(float dt);
    float leg_over_foot_angle(bool left, float dir) const;
    void drive_legs(float dt);
    void handle_jump(float dt);
    void launch_jump();
    void launch_run_stride_jump();

    uint32_t spawn_limb(ResiduaEngine& re,
                        const LoadedBodyImage& img, glm::vec2 world_pos,
                        float density = 0.f);

    void add_joint(Joint jnt, Limb parent, Limb child,
                   glm::vec2 rA_local, glm::vec2 rB_local,
                   float bend_stiffness = -1.f,
                   float max_torque     = std::numeric_limits<float>::infinity());

    void set_rest_angle(Joint jnt, float parent_angle, float child_angle);

    std::pair<float,float> solve_arm_ik(glm::vec2 shoulder, glm::vec2 target, float& elbow_side);

    void animate_leg_fk(Joint hip, Joint knee, Joint ankle,
                        float parent_angle,
                        float thigh_angle, float lower_angle, float foot_angle);
};
