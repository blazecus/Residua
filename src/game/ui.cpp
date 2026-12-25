#include "ui.h"
#include "scenes.h"
#include "debug_draw.h"
#include "imgui.h"
#include <src/physics/physics_engine.h>
#include <src/physics/box2d/box2d_backend.h>
#include <src/renderer/residua_engine.h>

void UIManager::init(SceneManager* sc, PhysicsEngine* phys, ResiduaEngine* eng) {
    scenes = sc; physics = phys; engine = eng;
}

void UIManager::draw() {
    PhysicsWorld& w = physics->world;

    ImGui::Begin("Physics");

    ImGui::SeparatorText("Scene");
    for (int i = 0; i < NUM_SCENES; i++) {
        bool active = (scenes->current_scene == i);
        if (active) ImGui::BeginDisabled();
        if (ImGui::Button(SCENE_LIST[i].name)) scenes->load(i);
        if (active) ImGui::EndDisabled();
        if (i + 1 < NUM_SCENES) ImGui::SameLine();
    }

    ImGui::SeparatorText("Character");
    bool use_ragdoll = scenes->use_ragdoll;
    if (ImGui::Checkbox("Ragdoll controller", &use_ragdoll)) scenes->set_use_ragdoll(use_ragdoll);

    ImGui::SeparatorText("World");
    ImGui::SliderFloat("Gravity", &w.gravity, 0.f, 500.f);
    ImGui::SliderInt("Substeps", &physics->box2d->substeps, 1, 32);

    ImGui::SeparatorText("Stats");
    const PhysicsStats& s = w.stats;
    ImGui::Text("Frametime: %.2f ms", engine->stats.frametime);
    ImGui::Text("Bodies:    %u", s.num_bodies);
    ImGui::Text("Joints:    %u", s.num_joints);
    ImGui::Text("Contacts:  %u", s.num_contacts);
    ImGui::Text("Step:      %.2f ms", s.step_ms);

    ImGui::SeparatorText("GPU");
    ImGui::Text("Particles: %u / %u", physics->particle_sim.particle_count(), MAX_PARTICLES);

    ImGui::End();

    if (scenes->ragdoll.is_valid()) {
        ImGui::Begin("Ragdoll");
        scenes->ragdoll.draw_ui();
        ImGui::End();
    }

    PlayerCharacter& player = scenes->player;
    if (player.is_valid()) {
        ImGui::Begin("Player");
        if (ImGui::CollapsingHeader("State", ImGuiTreeNodeFlags_DefaultOpen))
            player.draw_debug_ui();
        if (ImGui::CollapsingHeader("Body / joints")) {
            ImGui::SliderFloat("Step period",      &player.step_period,         0.1f,  3.f);
            ImGui::SliderFloat("Leg angle speed",  &player.max_leg_angle_speed,  1.f,  50.f);
            ImGui::Checkbox   ("Free arm holds pointing arm", &player.support_arm_hold);            ImGui::SliderFloat("Support arm offset angle", &player.support_arm_offset_angle, -3.14f, 3.14f);
            ImGui::SliderFloat("Arm swing (walk)",         &player.arm_swing_walk,           0.f,   2.f);
            ImGui::SliderFloat("Arm swing (run)",          &player.arm_swing_run,            0.f,   2.f);
            ImGui::SliderFloat("Arm backswing scale",      &player.arm_swing_back_scale,     0.f,   3.f);
            ImGui::SliderFloat("Arm swing elbow (stand)",  &player.arm_swing_elbow_stand,    0.f,   2.7f);
            ImGui::SliderFloat("Arm swing elbow (walk)",   &player.arm_swing_elbow_walk,     0.f,   2.7f);
            ImGui::SliderFloat("Arm swing elbow (run)",    &player.arm_swing_elbow_run,      0.f,   2.7f);
            ImGui::SliderFloat("Foot pin break force", &player.foot_pin_break_force, 1.f, 1e9f,
                                "%.0f", ImGuiSliderFlags_Logarithmic);
            ImGui::SliderFloat("Bend frequency (Hz)", &player.joint_bend_hz,            0.1f, 3000.f,
                                "%.2f", ImGuiSliderFlags_Logarithmic);
            ImGui::SliderFloat("Bend damping ratio",  &player.joint_bend_damping_ratio, 0.f,  3.f);
            ImGui::SliderFloat("Bend max accel",      &player.joint_bend_max_accel,     1.f,  1e8f,
                                "%.0f", ImGuiSliderFlags_Logarithmic);
            ImGui::Text("(Torso upright anchor shares the Bend sliders above -- see torso_anchor)");
        }
        if (ImGui::CollapsingHeader("Walk")) {
            ImGui::SliderFloat("Walk leg angle speed",      &player.walk_leg_angle_speed,      1.f, 50.f);
            ImGui::SliderFloat("Walk back step period",     &player.backward_step_period,      0.1f,  3.f);
            ImGui::SliderFloat("Run back step period",      &player.backward_run_step_period,  0.1f,  3.f);
            ImGui::SliderFloat("Run back leg angle speed",  &player.backward_run_leg_angle_speed, 1.f, 50.f);
            ImGui::SliderFloat("Walk swing knee bend",      &player.recovery_bend_angle,       0.f,  3.14f);
            ImGui::SliderFloat("Walk back swing knee bend", &player.backward_swing_knee_bend,  0.f,  3.14f);
            ImGui::SliderFloat("Walk stride",               &player.walk_stride,               1.f, 30.f);
            ImGui::SliderFloat("Walk back stride",          &player.backward_stride,           1.f, 30.f);
            ImGui::SliderFloat("Walk hip height",           &player.walk_hip_height,           8.f, 16.f);
            ImGui::SliderFloat("Walk back hip height",      &player.backward_hip_height,       8.f, 16.f);
            ImGui::SliderFloat("Walk hip bob",              &player.walk_hip_bob,              0.f,  3.f);
            ImGui::SliderFloat("Step land window",          &player.step_land_window,          0.f,  1.f);
            ImGui::SliderFloat("Climb probe reach (walk)",  &player.swing_search_offset_x,     0.f, 30.f);
            ImGui::SliderFloat("Swing search back",         &player.swing_search_back,         0.f, 30.f);
            ImGui::SliderFloat("Swing thigh forward angle", &player.swing_thigh_forward_angle, 0.f,  3.14f);
            ImGui::SliderFloat("Foot land dist",            &player.foot_land_dist,            0.f, 20.f);
        }
        if (ImGui::CollapsingHeader("Standing")) {
            ImGui::SliderFloat("Feet gap (standing)",       &player.feet_gap,                  0.f, 30.f);
            ImGui::SliderFloat("Standing hip height",       &player.standing_hip_height,       8.f, 16.f);
            ImGui::SliderFloat("Standing origin Y",         &player.standing_origin_y,       -20.f, 20.f);
            ImGui::SliderFloat("Standing settle speed",     &player.standing_settle_speed,     0.f, 50.f);
            ImGui::SliderFloat("Settle tolerance",          &player.settle_tolerance,          0.f, 5.f);
            ImGui::SliderFloat("Settle step lift",          &player.settle_step_lift,          0.f, 8.f);
        }
        if (ImGui::CollapsingHeader("Footholds")) {
            ImGui::SliderFloat("Step max slope",            &player.step_max_slope,            0.f,  1.5708f);
            ImGui::SliderFloat("Step max rise",             &player.step_max_rise,             0.f, 16.f);
        }
        if (ImGui::CollapsingHeader("Step up")) {
            ImGui::SliderFloat("Step up min rise",          &player.step_up_min_rise,          0.f, 10.f);
            ImGui::SliderFloat("Step up full rise",         &player.step_up_full_rise,         0.f, 16.f);
            ImGui::SliderFloat("Step up thigh angle",       &player.step_up_thigh_angle,       0.f,  2.5f);
            ImGui::SliderFloat("Step up calf angle",        &player.step_up_calf_angle,       -1.f,  2.5f);
            ImGui::SliderFloat("Step up tuck end",          &player.step_up_tuck_end,          0.05f, 1.f);
            ImGui::SliderFloat("Step up extend start",      &player.step_up_extend_start,      0.05f, 1.f);
            ImGui::SliderFloat("Step up clearance",         &player.step_up_clearance,         0.f, 10.f);
            ImGui::SliderFloat("Step up max thigh angle",   &player.step_up_max_thigh_angle,   0.f,  2.7f);
        }
        if (ImGui::CollapsingHeader("Step down")) {
            ImGui::SliderFloat("Step down min drop",        &player.step_down_min_drop,        0.f, 16.f);
            ImGui::SliderFloat("Step down sink speed",      &player.step_down_sink_speed,      0.f, 300.f);
            ImGui::SliderFloat("Step down min hip height",  &player.step_down_min_hip_height,  0.f, 16.f);
            ImGui::SliderFloat("Step down reach margin",    &player.fall_reach_margin,        -8.f, 8.f);
            ImGui::SliderFloat("Step down tuck calf angle", &player.step_down_tuck_calf_angle, 0.f,  2.7f);
        }
        if (ImGui::CollapsingHeader("Climb")) {
            ImGui::SliderFloat("Climb enter angle",         &player.climb_enter_angle,         0.f,  1.5708f);
            ImGui::SliderFloat("Climb exit angle",          &player.climb_exit_angle,          0.f,  1.5708f);
            ImGui::SliderFloat("Climb probe dist",          &player.climb_probe_dist,          1.f, 30.f);
            ImGui::SliderFloat("Climb goal below torso",    &player.climb_goal_below_torso,    0.f, 40.f);
            ImGui::SliderFloat("Climb goal hysteresis",     &player.climb_goal_hysteresis,     0.f, 10.f);
            ImGui::SliderFloat("Climb switch window",       &player.climb_switch_window,       0.f,  0.5f);
            ImGui::SliderFloat("Climb step period",         &player.climb_step_period,         0.1f,  2.f);
            ImGui::SliderFloat("Climb run step period",     &player.climb_run_step_period,     0.05f, 2.f);
            ImGui::SliderFloat("Climb lift end",            &player.climb_lift_end,            0.05f, 0.95f);
            ImGui::SliderFloat("Climb thigh angle",         &player.climb_thigh_angle,         0.f,  3.f);
            ImGui::SliderFloat("Climb max thigh angle",     &player.climb_max_thigh_angle,     0.f,  3.f);
            ImGui::SliderFloat("Climb knee bend",           &player.climb_knee_bend,           0.f,  3.f);
            ImGui::SliderFloat("Climb clearance",           &player.climb_clearance,           0.f, 10.f);
            ImGui::SliderFloat("Climb stance lean",         &player.climb_stance_lean_angle,  -1.f,  1.5f);
            ImGui::SliderFloat("Climb search offset X",     &player.climb_search_offset_x,     0.f, 20.f);
            ImGui::SliderFloat("Climb leg angle speed",     &player.climb_leg_angle_speed,     1.f, 100.f);
            ImGui::SliderFloat("Climb run leg angle speed", &player.climb_run_leg_angle_speed, 1.f, 100.f);
            ImGui::SliderFloat("Climb max speed",           &player.climb_max_speed,           0.f, 300.f);
            ImGui::SliderFloat("Climb run max speed",       &player.climb_run_max_speed,       0.f, 300.f);
            ImGui::SliderFloat("Climb brake decel",         &player.climb_brake_decel,         0.f, 3000.f);
        }
        if (ImGui::CollapsingHeader("Run")) {
            ImGui::SliderFloat("Run speed target",          &player.run_speed_target,          0.f, 300.f);
            ImGui::SliderFloat("Run speed Kp",              &player.run_speed_kp,              0.f,  50.f);
            ImGui::SliderFloat("Run speed Kd",              &player.run_speed_kd,              0.f,   5.f);
            ImGui::SliderFloat("Run max accel",             &player.run_max_accel,             0.f, 3000.f);
            ImGui::SliderFloat("Run release angle",         &player.run_release_angle,         0.f,   1.5708f);
            ImGui::SliderFloat("Run drive lead",            &player.run_drive_lead,            0.f,  20.f);
            ImGui::SliderFloat("Run drive lift",            &player.run_drive_lift,            0.f,  10.f);
            ImGui::SliderFloat("Run swing thigh angle",     &player.run_swing_thigh_angle,     0.f,   2.3562f);
            ImGui::SliderFloat("Run tuck knee bend",        &player.run_tuck_knee_bend,        0.f,   2.7489f);
            ImGui::SliderFloat("Run lift speed",            &player.run_lift_speed,            0.f, 200.f);
            ImGui::SliderFloat("Run flight delay",          &player.run_flight_delay,          0.f,   0.3f);
            ImGui::SliderFloat("Run step ahead",            &player.run_step_ahead,            0.f,  40.f);
            ImGui::SliderFloat("Run stop speed",            &player.run_stop_speed,            0.f, 100.f);
            ImGui::SliderFloat("Run stop decel",            &player.run_stop_decel,            0.f, 3000.f);
            ImGui::SliderFloat("Run airborne delay",        &player.run_airborne_delay,        0.f,   1.f);
            ImGui::SliderFloat("Run air jump window",       &player.run_air_jump_window,       0.f,   1.f);
            ImGui::SliderFloat("Run foot point angle",      &player.run_foot_point_angle,     -1.5708f, 2.0f);
            ImGui::SliderFloat("Run trailing foot angle",   &player.run_trailing_foot_angle,  -1.5708f, 2.0f);
            ImGui::SliderFloat("Run torso lean",            &player.run_torso_lean_angle,     -0.5f,   1.0f);
        }
        if (ImGui::CollapsingHeader("Jump")) {
            ImGui::SliderFloat("Jump impulse",              &player.jump_impulse,              0.f, 200000.f);
            ImGui::SliderFloat("Jump max charge time",      &player.jump_max_charge_time,      0.01f, 1.f);
            ImGui::SliderFloat("Jump min power",            &player.jump_min_power,            0.f,   1.f);
            ImGui::SliderFloat("Jump squat time",           &player.jump_squat_time,           0.f,   1.f);
            ImGui::SliderFloat("Jump squat sink speed",     &player.jump_squat_sink_speed,     0.f, 200.f);
            ImGui::SliderFloat("Jump squat min hip height", &player.jump_squat_min_hip_height, 0.f, 16.f);
        }
        if (ImGui::CollapsingHeader("Air")) {
            ImGui::SliderFloat("Foot angle speed",          &player.foot_angle_speed,          1.f, 100.f);
            ImGui::SliderFloat("Air leg angle speed",       &player.air_leg_angle_speed,       0.5f, 30.f);
            ImGui::SliderFloat("Rise thigh L",              &player.jump_rise_thigh_l,         0.f,  2.5f);
            ImGui::SliderFloat("Rise thigh R",              &player.jump_rise_thigh_r,         0.f,  2.5f);
            ImGui::SliderFloat("Rise knee bend",            &player.jump_rise_knee_bend,       0.f,  2.7f);
            ImGui::SliderFloat("Fall thigh L",              &player.jump_fall_thigh_l,        -1.f,  2.5f);
            ImGui::SliderFloat("Fall thigh R",              &player.jump_fall_thigh_r,        -1.f,  2.5f);
            ImGui::SliderFloat("Fall knee bend",            &player.jump_fall_knee_bend,       0.f,  2.7f);
            ImGui::SliderFloat("Fall pose delay",           &player.jump_fall_delay,           0.f,  2.f);
        }
        ImGui::End();
    }

    float sx = float(engine->_windowExtent.width)  / float(PHYSICS_WIDTH);
    float sy = float(engine->_windowExtent.height) / float(PHYSICS_HEIGHT);
    DebugDraw::get().render(sx, sy, scenes->camera_offset);
}
