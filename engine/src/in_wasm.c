#include "quakedef.h"
#include "webgpu_bridge.h"

static float g_mouse_x = 0.0f;
static float g_mouse_y = 0.0f;

void WGPU_MouseAccumulate(float dx, float dy) {
    g_mouse_x += dx;
    g_mouse_y += dy;
}

void IN_Init(void) {
    g_mouse_x = 0.0f;
    g_mouse_y = 0.0f;
}

void IN_Shutdown(void) {
}

void IN_Commands(void) {
}

void IN_Move(usercmd_t *cmd) {
    float mx = g_mouse_x * sensitivity.value;
    float my = g_mouse_y * sensitivity.value;
    g_mouse_x = 0.0f;
    g_mouse_y = 0.0f;

    if (mx == 0.0f && my == 0.0f)
        return;

    if ((in_strafe.state & 1) || (lookstrafe.value && (in_mlook.state & 1))) {
        cmd->sidemove += m_side.value * mx;
    } else {
        cl.viewangles[YAW] -= m_yaw.value * mx;
    }

    if (in_mlook.state & 1) {
        if (mx != 0.0f || my != 0.0f)
            V_StopPitchDrift();
    }

    if ((in_mlook.state & 1) && !(in_strafe.state & 1)) {
        cl.viewangles[PITCH] += m_pitch.value * my;
        if (cl.viewangles[PITCH] > 80.0f)
            cl.viewangles[PITCH] = 80.0f;
        if (cl.viewangles[PITCH] < -70.0f)
            cl.viewangles[PITCH] = -70.0f;
    } else {
        if ((in_strafe.state & 1) && noclip_anglehack)
            cmd->upmove -= m_forward.value * my;
        else
            cmd->forwardmove -= m_forward.value * my;
    }
}
