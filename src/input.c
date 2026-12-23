/*
 * Alien Breed 3D I - PC Port
 * input.c - SDL2 input backend
 *
 * Maps SDL2 keyboard scancodes to Amiga raw keycodes that the
 * game's key_map[] array expects.
 */

#include "input.h"
#ifdef AB3D_DOS
#include "platform_dos.h"
#endif
#include "display.h"
#include "game_state.h"
#include <SDL.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>

/* -----------------------------------------------------------------------
 * Amiga rawkey codes used by the game (from player.c default_keys
 * and game_loop.c KEY_ESC, ControlLoop.s).
 * ----------------------------------------------------------------------- */
#define AMIGA_KEY_ESC       0x45
#define AMIGA_KEY_RETURN    0x44
#define AMIGA_KEY_SPACE     0x40
#define AMIGA_KEY_UP        0x4C
#define AMIGA_KEY_DOWN      0x4D
#define AMIGA_KEY_LEFT      0x4F
#define AMIGA_KEY_RIGHT     0x4E
#define AMIGA_KEY_RSHIFT    0x61
#define AMIGA_KEY_RALT      0x65
#define AMIGA_KEY_RAMIGA    0x67
#define AMIGA_KEY_D         0x22
#define AMIGA_KEY_L         0x28
#define AMIGA_KEY_PERIOD    0x39   /* . > */
#define AMIGA_KEY_SLASH     0x3A   /* / ? */
#define AMIGA_KEY_P         0x19   /* Pause */
#define AMIGA_KEY_1         0x01
#define AMIGA_KEY_2         0x02
#define AMIGA_KEY_3         0x03
#define AMIGA_KEY_4         0x04
#define AMIGA_KEY_5         0x05
#define AMIGA_KEY_6         0x06
#define AMIGA_KEY_7         0x07
#define AMIGA_KEY_8         0x08

/* Controller tuning */
#define PAD_MOVE_DEADZONE           8000
#define PAD_MOVE_KEY_THRESHOLD      7000
#define PAD_RUN_AXIS_THRESHOLD      22000
#define PAD_LOOK_DEADZONE           7000
#define PAD_LOOK_AXIS_TO_MOUSE_DIV  1500
#define PAD_LOOK_MIN_DELTA_AXIS     12000
#define PAD_TRIGGER_DEADZONE        6000
#define PAD_TRIGGER_FIRE_THRESHOLD  12000
#define PAD_TRIGGER_USE_THRESHOLD   12000
#define PAD_MENU_AXIS_DEADZONE      14000

/* -----------------------------------------------------------------------
 * SDL scancode -> Amiga rawkey mapping
 * ----------------------------------------------------------------------- */
static uint8_t sdl_to_amiga(SDL_Scancode sc)
{
    switch (sc) {
    case SDL_SCANCODE_ESCAPE:   return AMIGA_KEY_ESC;
    case SDL_SCANCODE_RETURN:   return AMIGA_KEY_RETURN;
    case SDL_SCANCODE_KP_ENTER: return AMIGA_KEY_RETURN;
    case SDL_SCANCODE_SPACE:    return AMIGA_KEY_SPACE;
    case SDL_SCANCODE_UP:       return AMIGA_KEY_UP;
    case SDL_SCANCODE_W:        return AMIGA_KEY_UP;       /* WASD: W = forward */
    case SDL_SCANCODE_DOWN:     return AMIGA_KEY_DOWN;
    case SDL_SCANCODE_S:        return AMIGA_KEY_DOWN;     /* WASD: S = backward */
    case SDL_SCANCODE_LEFT:     return AMIGA_KEY_LEFT;
    case SDL_SCANCODE_RIGHT:    return AMIGA_KEY_RIGHT;
    case SDL_SCANCODE_A:        return AMIGA_KEY_PERIOD;   /* WASD: A = strafe left */
    case SDL_SCANCODE_D:        return AMIGA_KEY_SLASH;    /* WASD: D = strafe right -- override duck */
    case SDL_SCANCODE_LSHIFT:   return AMIGA_KEY_RSHIFT;   /* Shift = run/walk modifier */
    case SDL_SCANCODE_RSHIFT:   return AMIGA_KEY_RSHIFT;
    case SDL_SCANCODE_LALT:     return AMIGA_KEY_RALT;     /* Alt = fire */
    case SDL_SCANCODE_RALT:     return AMIGA_KEY_RALT;
    case SDL_SCANCODE_LCTRL:    return AMIGA_KEY_RALT;     /* Ctrl = fire too */
    case SDL_SCANCODE_RCTRL:    return AMIGA_KEY_RALT;
    case SDL_SCANCODE_PERIOD:   return AMIGA_KEY_PERIOD;   /* . = strafe left */
    case SDL_SCANCODE_SLASH:    return AMIGA_KEY_SLASH;    /* / = strafe right */
    case SDL_SCANCODE_C:        return AMIGA_KEY_D;        /* C = duck (original D) */
    case SDL_SCANCODE_L:        return AMIGA_KEY_L;        /* L = look behind */
    case SDL_SCANCODE_P:        return AMIGA_KEY_P;        /* P = pause */
    case SDL_SCANCODE_1:        return AMIGA_KEY_1;
    case SDL_SCANCODE_2:        return AMIGA_KEY_2;
    case SDL_SCANCODE_3:        return AMIGA_KEY_3;
    case SDL_SCANCODE_4:        return AMIGA_KEY_4;
    case SDL_SCANCODE_5:        return AMIGA_KEY_5;
    case SDL_SCANCODE_6:        return AMIGA_KEY_6;
    case SDL_SCANCODE_7:        return AMIGA_KEY_7;
    case SDL_SCANCODE_8:        return AMIGA_KEY_8;
    case SDL_SCANCODE_KP_1:     return AMIGA_KEY_1;
    case SDL_SCANCODE_KP_2:     return AMIGA_KEY_2;
    case SDL_SCANCODE_KP_3:     return AMIGA_KEY_3;
    case SDL_SCANCODE_KP_4:     return AMIGA_KEY_4;
    case SDL_SCANCODE_KP_5:     return AMIGA_KEY_5;
    case SDL_SCANCODE_KP_6:     return AMIGA_KEY_6;
    case SDL_SCANCODE_KP_7:     return AMIGA_KEY_7;
    case SDL_SCANCODE_KP_8:     return AMIGA_KEY_8;
    default:                    return 0xFF; /* unmapped */
    }
}

static int input_abs_i32(int v)
{
    return (v < 0) ? -v : v;
}

static void input_set_key_state(uint8_t *map, uint8_t keycode, bool down)
{
    if (!map || keycode >= 128) return;
    map[keycode] = down ? 1u : 0u;
}

static int16_t input_axis_with_deadzone(Sint16 raw, int deadzone)
{
    int v = (int)raw;
    int sign = (v < 0) ? -1 : 1;
    int mag = (v < 0) ? -v : v;
    int scaled;
    int range;

    if (mag > 32767) mag = 32767;
    if (mag <= deadzone) return 0;

    range = 32767 - deadzone;
    if (range <= 0) return 0;

    scaled = ((mag - deadzone) * 32767) / range;
    if (scaled > 32767) scaled = 32767;

    return (int16_t)(scaled * sign);
}

static int input_axis_to_mouse_delta(int16_t axis, int speed_percent)
{
    int mag = input_abs_i32((int)axis);
    int shaped;
    int delta;

    if (mag <= 0) return 0;
    if (speed_percent < 1) speed_percent = 100;

    /* Blend linear + quadratic response:
     * near center = precise, near edge = quick turn. */
    shaped = (mag + ((mag * mag) / 32767)) / 2;
    delta = (int)(((int64_t)shaped * (int64_t)speed_percent) /
                  ((int64_t)PAD_LOOK_AXIS_TO_MOUSE_DIV * 100));
    if (delta == 0 && mag >= PAD_LOOK_MIN_DELTA_AXIS) {
        delta = 1;
    }
    if (axis < 0) delta = -delta;
    return delta;
}

static int input_axis_to_menu_dir(int16_t axis)
{
    if (axis <= -PAD_MENU_AXIS_DEADZONE) return -1;
    if (axis >= PAD_MENU_AXIS_DEADZONE) return 1;
    return 0;
}

/* -----------------------------------------------------------------------
 * Mouse state
 * ----------------------------------------------------------------------- */
static MouseState g_mouse = {0};
#ifdef AB3D_DOS
/* Keep a short press until the next control update consumes mouse input. */
static uint8_t g_mouse_presses;
#endif
static MenuMouseState g_menu_mouse = {0};
static bool g_menu_mouse_active = false;
static JoyState g_joy1 = {0};
static JoyState g_joy2 = {0};
static bool g_quit_requested = false;
static bool g_f5_save_requested = false;
static bool g_f9_load_requested = false;
static bool g_f6_gouraud_visualize_requested = false;
static bool g_f7_spill_visualize_requested = false;
static bool g_f2_pick_log_requested = false;
static bool g_automap_toggle_requested = false;
static bool g_automap_pgup_requested = false;
static bool g_automap_pgdn_requested = false;
static bool g_fullscreen_toggle_requested = false;
/* Several physical keys map to the same original control, for example W
 * and cursor up. Track each physical key and count the held aliases. */
#ifdef AB3D_DOS
static uint8_t g_keyboard_scancodes[SDL_SCANCODE_COUNT];
#else
static uint8_t g_keyboard_scancodes[SDL_NUM_SCANCODES];
#endif
static uint8_t g_keyboard_keys[128];
static uint8_t g_keyboard_pressed[128];
static uint8_t g_mouse_keys[128];
static uint8_t g_gamepad_keys[128];

static SDL_GameController *g_gamepad = NULL;
static SDL_JoystickID g_gamepad_instance = -1;
static uint8_t g_gamepad_prev_buttons[SDL_CONTROLLER_BUTTON_MAX];
static bool g_gamecontroller_subsystem_inited = false;
static uint8_t g_gamepad_duck_toggle_queue = 0;
static int16_t g_gamepad_weapon_cycle_steps = 0;
static int16_t g_gamepad_mouse_dx = 0;
static int16_t g_gamepad_mouse_dy = 0;
static int g_mouse_sensitivity_remainder_x;
static int g_mouse_sensitivity_remainder_y;
static int8_t g_gamepad_menu_axis_x = 0;
static int8_t g_gamepad_menu_axis_y = 0;
static bool g_gamepad_fire_held = false;

static void input_queue_key_press(uint8_t keycode, uint8_t *last_pressed)
{
    if (keycode >= 128) return;
    g_keyboard_pressed[keycode] = 1;
    if (last_pressed) *last_pressed = keycode;
}

/* True after we successfully enable relative mode (click-to-play). The browser may
 * exit pointer lock before SDL_KEYDOWN(Escape) is delivered, so SDL_GetRelativeMouseMode()
 * can already be false when handling Esc — we still must clear keys and show the cursor. */
static SDL_bool g_input_capture_active = SDL_FALSE;

static int16_t input_add_i16_clamped(int16_t base, int delta)
{
    if (delta > INT16_MAX - (int)base) return INT16_MAX;
    if (delta < INT16_MIN - (int)base) return INT16_MIN;
    return (int16_t)(base + delta);
}

static int input_scale_mouse_delta(int delta, int sensitivity, int *remainder)
{
    if (sensitivity == MOUSE_SENSITIVITY_PERCENT_DEFAULT) {
        *remainder = 0;
        return delta;
    }

    /* An unusually large coalesced motion saturates the input accumulator
     * even at minimum sensitivity. Keep the normal hardware path 32-bit. */
    const int limit = INT_MAX / MOUSE_SENSITIVITY_PERCENT_MAX - 1;
    if (delta > limit || delta < -limit) {
        *remainder = 0;
        return delta;
    }
    int scaled = delta * sensitivity + *remainder;
    int whole = scaled / MOUSE_SENSITIVITY_PERCENT_DEFAULT;
    *remainder = scaled % MOUSE_SENSITIVITY_PERCENT_DEFAULT;
    return whole;
}

/* Relative mouse counts use the same game units at every display size.
 * Gamepad motion is already in those units and is added separately. */
static void input_accumulate_mouse_motion(int dx, int dy)
{
    int sensitivity = g_state.cfg_mouse_sensitivity;
    g_mouse.dx = input_add_i16_clamped(g_mouse.dx,
        input_scale_mouse_delta(dx, sensitivity, &g_mouse_sensitivity_remainder_x));
    g_mouse.dy = input_add_i16_clamped(g_mouse.dy,
        input_scale_mouse_delta(dy, sensitivity, &g_mouse_sensitivity_remainder_y));
}

#if defined(__EMSCRIPTEN__)
#include <emscripten.h>
EM_JS(void, input_emscripten_canvas_cursor_default, (void), {
    var c = Module['canvas'];
    if (c) c.style.cursor = 'default';
});
/* SDL's Emscripten backend scales locked movement by canvas/client size.
 * Collect the browser's relative counts before that transform. SDL still
 * handles pointer capture, buttons, the wheel and absolute menu coordinates. */
EM_JS(void, input_emscripten_install_pointer_lock_listener, (void), {
    Module['ab3dPointerLockLost'] = 0;
    var motion = Module['ab3dLockedMouseMotion'];
    if (!motion) {
        motion = Module['ab3dLockedMouseMotion'] = { x: 0, y: 0 };
        document.addEventListener('pointerlockchange', function() {
            motion.x = motion.y = 0;
            if (document.pointerLockElement !== Module['canvas']) {
                Module['ab3dPointerLockLost'] = 1;
            }
        });
        document.addEventListener('mousemove', function(event) {
            if (!Module['canvas'] || document.pointerLockElement !== Module['canvas']) return;
            if (Number.isFinite(event.movementX)) motion.x += event.movementX;
            if (Number.isFinite(event.movementY)) motion.y += event.movementY;
        }, true);
    }
    motion.x = motion.y = 0;
});
EM_JS(void, input_emscripten_clear_mouse_motion, (void), {
    var motion = Module['ab3dLockedMouseMotion'];
    if (motion) motion.x = motion.y = 0;
});
EM_JS(void, input_emscripten_take_mouse_motion, (int *dx, int *dy), {
    var motion = Module['ab3dLockedMouseMotion'];
    var x = 0, y = 0;
    if (motion) {
        if (Module['canvas'] && document.pointerLockElement === Module['canvas']) {
            x = Math.trunc(motion.x);
            y = Math.trunc(motion.y);
            motion.x -= x;
            motion.y -= y;
        } else {
            motion.x = motion.y = 0;
        }
    }
    HEAP32[dx >> 2] = Math.max(-2147483648, Math.min(2147483647, x));
    HEAP32[dy >> 2] = Math.max(-2147483648, Math.min(2147483647, y));
});
#else
static void input_emscripten_canvas_cursor_default(void) { }
static void input_emscripten_install_pointer_lock_listener(void) { }
static void input_emscripten_clear_mouse_motion(void) { }
#endif

/* Unwind SDL's cursor hide stack (ShowCursor is reference-counted). */
static void input_force_cursor_visible(void)
{
    int n = 0;
    while (SDL_ShowCursor(SDL_QUERY) == SDL_DISABLE && n++ < 16) {
        SDL_ShowCursor(SDL_ENABLE);
    }
}

static void input_merge_key_sources(uint8_t *key_map)
{
    if (!key_map) return;
    for (int i = 0; i < 128; i++) {
        key_map[i] = (uint8_t)(g_keyboard_keys[i] || g_mouse_keys[i] || g_gamepad_keys[i]);
    }
#ifdef AB3D_DOS
    if (g_mouse_presses & 1) key_map[AMIGA_KEY_RALT] = 1;
    if (g_mouse_presses & 2) key_map[AMIGA_KEY_SPACE] = 1;
#endif
}

static void input_clear_key_sources(void)
{
    memset(g_keyboard_scancodes, 0, sizeof(g_keyboard_scancodes));
    memset(g_keyboard_keys, 0, sizeof(g_keyboard_keys));
    memset(g_keyboard_pressed, 0, sizeof(g_keyboard_pressed));
    memset(g_mouse_keys, 0, sizeof(g_mouse_keys));
#ifdef AB3D_DOS
    g_mouse_presses = 0;
#endif
    memset(g_gamepad_keys, 0, sizeof(g_gamepad_keys));
}

static void input_set_keyboard_state(SDL_Scancode scancode, uint8_t raw_key, bool down)
{
    if (g_keyboard_scancodes[scancode] == down) return;
    g_keyboard_scancodes[scancode] = down;
    if (down) ++g_keyboard_keys[raw_key];
    else --g_keyboard_keys[raw_key];
}

static void input_close_gamepad(void)
{
    if (g_gamepad) {
        const char *name = SDL_GameControllerName(g_gamepad);
        printf("[INPUT] Gamepad disconnected: %s\n", name ? name : "Unknown");
        SDL_GameControllerClose(g_gamepad);
        g_gamepad = NULL;
    }
    g_gamepad_instance = -1;
    memset(g_gamepad_prev_buttons, 0, sizeof(g_gamepad_prev_buttons));
    memset(g_gamepad_keys, 0, sizeof(g_gamepad_keys));
    memset(&g_joy1, 0, sizeof(g_joy1));
    memset(&g_joy2, 0, sizeof(g_joy2));
    g_gamepad_duck_toggle_queue = 0;
    g_gamepad_weapon_cycle_steps = 0;
    g_gamepad_mouse_dx = 0;
    g_gamepad_mouse_dy = 0;
    g_gamepad_menu_axis_x = 0;
    g_gamepad_menu_axis_y = 0;
    g_gamepad_fire_held = false;
}

static void input_try_open_gamepad(int device_index)
{
    SDL_GameController *pad;
    SDL_Joystick *joy;
    const char *name;

    if (g_gamepad) return;
    if (device_index < 0 || device_index >= SDL_NumJoysticks()) return;
    if (!SDL_IsGameController(device_index)) return;

    pad = SDL_GameControllerOpen(device_index);
    if (!pad) {
        printf("[INPUT] SDL_GameControllerOpen(%d) failed: %s\n",
               device_index, SDL_GetError());
        return;
    }

    joy = SDL_GameControllerGetJoystick(pad);
    if (!joy) {
        SDL_GameControllerClose(pad);
        return;
    }

    g_gamepad = pad;
    g_gamepad_instance = SDL_JoystickInstanceID(joy);
    memset(g_gamepad_prev_buttons, 0, sizeof(g_gamepad_prev_buttons));
    name = SDL_GameControllerName(pad);
    printf("[INPUT] Gamepad connected: %s\n", name ? name : "Unknown");
}

static void input_try_open_first_gamepad(void)
{
    int num = SDL_NumJoysticks();
    for (int i = 0; i < num && !g_gamepad; i++) {
        input_try_open_gamepad(i);
    }
}

static void input_update_gamepad(uint8_t *last_pressed)
{
    uint8_t buttons[SDL_CONTROLLER_BUTTON_MAX];
    int16_t lx;
    int16_t ly;
    int16_t rx;
    int16_t ry;
    int16_t lt;
    int16_t rt;
    int move_mag;
    bool run_held;
    bool fire_held;
    bool use_held;
    bool look_behind_held;
    bool menu_active;
    int menu_x;
    int menu_y;

    memset(g_gamepad_keys, 0, sizeof(g_gamepad_keys));
    memset(&g_joy1, 0, sizeof(g_joy1));
    memset(&g_joy2, 0, sizeof(g_joy2));

    g_gamepad_mouse_dx = 0;
    g_gamepad_mouse_dy = 0;
    g_gamepad_fire_held = false;
    if (!g_gamepad) return;
    menu_active = g_menu_mouse_active;

    lx = input_axis_with_deadzone(
        SDL_GameControllerGetAxis(g_gamepad, SDL_CONTROLLER_AXIS_LEFTX),
        PAD_MOVE_DEADZONE);
    ly = input_axis_with_deadzone(
        SDL_GameControllerGetAxis(g_gamepad, SDL_CONTROLLER_AXIS_LEFTY),
        PAD_MOVE_DEADZONE);
    rx = input_axis_with_deadzone(
        SDL_GameControllerGetAxis(g_gamepad, SDL_CONTROLLER_AXIS_RIGHTX),
        PAD_LOOK_DEADZONE);
    ry = input_axis_with_deadzone(
        SDL_GameControllerGetAxis(g_gamepad, SDL_CONTROLLER_AXIS_RIGHTY),
        PAD_LOOK_DEADZONE);
    lt = input_axis_with_deadzone(
        SDL_GameControllerGetAxis(g_gamepad, SDL_CONTROLLER_AXIS_TRIGGERLEFT),
        PAD_TRIGGER_DEADZONE);
    rt = input_axis_with_deadzone(
        SDL_GameControllerGetAxis(g_gamepad, SDL_CONTROLLER_AXIS_TRIGGERRIGHT),
        PAD_TRIGGER_DEADZONE);

    for (int b = 0; b < SDL_CONTROLLER_BUTTON_MAX; b++) {
        buttons[b] = (uint8_t)SDL_GameControllerGetButton(g_gamepad, (SDL_GameControllerButton)b);
    }

    if (menu_active) {
        menu_x = input_axis_to_menu_dir(lx);
        menu_y = input_axis_to_menu_dir(ly);

        if ((buttons[SDL_CONTROLLER_BUTTON_DPAD_UP] &&
             !g_gamepad_prev_buttons[SDL_CONTROLLER_BUTTON_DPAD_UP]) ||
            (menu_y < 0 && g_gamepad_menu_axis_y >= 0)) {
            input_queue_key_press(AMIGA_KEY_UP, last_pressed);
        }
        if ((buttons[SDL_CONTROLLER_BUTTON_DPAD_DOWN] &&
             !g_gamepad_prev_buttons[SDL_CONTROLLER_BUTTON_DPAD_DOWN]) ||
            (menu_y > 0 && g_gamepad_menu_axis_y <= 0)) {
            input_queue_key_press(AMIGA_KEY_DOWN, last_pressed);
        }
        if ((buttons[SDL_CONTROLLER_BUTTON_DPAD_LEFT] &&
             !g_gamepad_prev_buttons[SDL_CONTROLLER_BUTTON_DPAD_LEFT]) ||
            (menu_x < 0 && g_gamepad_menu_axis_x >= 0)) {
            input_queue_key_press(AMIGA_KEY_LEFT, last_pressed);
        }
        if ((buttons[SDL_CONTROLLER_BUTTON_DPAD_RIGHT] &&
             !g_gamepad_prev_buttons[SDL_CONTROLLER_BUTTON_DPAD_RIGHT]) ||
            (menu_x > 0 && g_gamepad_menu_axis_x <= 0)) {
            input_queue_key_press(AMIGA_KEY_RIGHT, last_pressed);
        }
        if ((buttons[SDL_CONTROLLER_BUTTON_A] &&
             !g_gamepad_prev_buttons[SDL_CONTROLLER_BUTTON_A]) ||
            (buttons[SDL_CONTROLLER_BUTTON_START] &&
             !g_gamepad_prev_buttons[SDL_CONTROLLER_BUTTON_START])) {
            input_queue_key_press(AMIGA_KEY_SPACE, last_pressed);
        }
        if ((buttons[SDL_CONTROLLER_BUTTON_B] &&
             !g_gamepad_prev_buttons[SDL_CONTROLLER_BUTTON_B]) ||
            (buttons[SDL_CONTROLLER_BUTTON_BACK] &&
             !g_gamepad_prev_buttons[SDL_CONTROLLER_BUTTON_BACK])) {
            input_queue_key_press(AMIGA_KEY_ESC, last_pressed);
        }

        g_gamepad_menu_axis_x = (int8_t)menu_x;
        g_gamepad_menu_axis_y = (int8_t)menu_y;
        memcpy(g_gamepad_prev_buttons, buttons, sizeof(g_gamepad_prev_buttons));
        return;
    }

    g_gamepad_menu_axis_x = 0;
    g_gamepad_menu_axis_y = 0;

    g_joy1.dx = (int16_t)(lx / 256);
    g_joy1.dy = (int16_t)(ly / 256);
    g_joy1.fire = (rt >= PAD_TRIGGER_FIRE_THRESHOLD);

    if (ly < -PAD_MOVE_KEY_THRESHOLD) input_set_key_state(g_gamepad_keys, AMIGA_KEY_UP, true);
    if (ly > PAD_MOVE_KEY_THRESHOLD) input_set_key_state(g_gamepad_keys, AMIGA_KEY_DOWN, true);
    if (lx < -PAD_MOVE_KEY_THRESHOLD) input_set_key_state(g_gamepad_keys, AMIGA_KEY_PERIOD, true);
    if (lx > PAD_MOVE_KEY_THRESHOLD) input_set_key_state(g_gamepad_keys, AMIGA_KEY_SLASH, true);

    move_mag = input_abs_i32((int)lx);
    if (input_abs_i32((int)ly) > move_mag) move_mag = input_abs_i32((int)ly);
    run_held = SDL_GameControllerGetButton(g_gamepad, SDL_CONTROLLER_BUTTON_LEFTSTICK) != 0 ||
               (!g_state.cfg_run_default && move_mag >= PAD_RUN_AXIS_THRESHOLD);
    if (run_held) input_set_key_state(g_gamepad_keys, AMIGA_KEY_RSHIFT, true);

    fire_held = (rt >= PAD_TRIGGER_FIRE_THRESHOLD);
    g_gamepad_fire_held = fire_held;
    if (fire_held) input_set_key_state(g_gamepad_keys, AMIGA_KEY_RALT, true);

    use_held = (lt >= PAD_TRIGGER_USE_THRESHOLD) ||
               (SDL_GameControllerGetButton(g_gamepad, SDL_CONTROLLER_BUTTON_A) != 0);
    if (use_held) input_set_key_state(g_gamepad_keys, AMIGA_KEY_SPACE, true);

    look_behind_held = (SDL_GameControllerGetButton(g_gamepad, SDL_CONTROLLER_BUTTON_RIGHTSTICK) != 0) ||
                       (SDL_GameControllerGetButton(g_gamepad, SDL_CONTROLLER_BUTTON_Y) != 0);
    if (look_behind_held) input_set_key_state(g_gamepad_keys, AMIGA_KEY_L, true);

    g_gamepad_mouse_dx =
        (int16_t)input_axis_to_mouse_delta(rx, g_state.cfg_gamepad_look_speed);
    if (g_state.cfg_mouse_look) {
        g_gamepad_mouse_dy =
            (int16_t)input_axis_to_mouse_delta(ry, g_state.cfg_gamepad_look_speed);
    }

    /* Edge-triggered actions */
    if (buttons[SDL_CONTROLLER_BUTTON_START] &&
        !g_gamepad_prev_buttons[SDL_CONTROLLER_BUTTON_START]) {
        input_queue_key_press(AMIGA_KEY_ESC, last_pressed);
    }
    if (buttons[SDL_CONTROLLER_BUTTON_B] && !g_gamepad_prev_buttons[SDL_CONTROLLER_BUTTON_B]) {
        if (g_gamepad_duck_toggle_queue < 255) g_gamepad_duck_toggle_queue++;
    }
    if (buttons[SDL_CONTROLLER_BUTTON_LEFTSHOULDER] &&
        !g_gamepad_prev_buttons[SDL_CONTROLLER_BUTTON_LEFTSHOULDER]) {
        if (g_gamepad_weapon_cycle_steps < 1024) g_gamepad_weapon_cycle_steps++;
    }
    if (buttons[SDL_CONTROLLER_BUTTON_RIGHTSHOULDER] &&
        !g_gamepad_prev_buttons[SDL_CONTROLLER_BUTTON_RIGHTSHOULDER]) {
        if (g_gamepad_weapon_cycle_steps > -1024) g_gamepad_weapon_cycle_steps--;
    }
    if (buttons[SDL_CONTROLLER_BUTTON_BACK] &&
        !g_gamepad_prev_buttons[SDL_CONTROLLER_BUTTON_BACK]) {
        g_automap_toggle_requested = true;
    }
    if (buttons[SDL_CONTROLLER_BUTTON_DPAD_UP] &&
        !g_gamepad_prev_buttons[SDL_CONTROLLER_BUTTON_DPAD_UP]) {
        g_automap_pgup_requested = true;
    }
    if (buttons[SDL_CONTROLLER_BUTTON_DPAD_DOWN] &&
        !g_gamepad_prev_buttons[SDL_CONTROLLER_BUTTON_DPAD_DOWN]) {
        g_automap_pgdn_requested = true;
    }

    memcpy(g_gamepad_prev_buttons, buttons, sizeof(g_gamepad_prev_buttons));
}

/* Relative mode hides the OS cursor; when not captured, keep the pointer visible.
 * Releasing capture clears mouse state and the full key_map (if provided) so movement
 * and fire keys do not stay latched after Esc or focus loss. */
static void input_apply_relative_mouse(SDL_bool want_capture, uint8_t *key_map)
{
    if (SDL_SetRelativeMouseMode(want_capture) != 0 && want_capture) {
        static int logged_fail = 0;
        if (!logged_fail) {
            printf("[INPUT] SDL_SetRelativeMouseMode(1) failed: %s\n", SDL_GetError());
            logged_fail = 1;
        }
        want_capture = SDL_FALSE;
    }
    if (!want_capture) {
        g_mouse.left_button = false;
        g_mouse.right_button = false;
        g_mouse.wheel_y = 0;
        g_mouse.dx = 0;
        g_mouse.dy = 0;
        g_mouse_sensitivity_remainder_x = 0;
        g_mouse_sensitivity_remainder_y = 0;
        input_emscripten_clear_mouse_motion();
        g_gamepad_mouse_dx = 0;
        g_gamepad_mouse_dy = 0;
        input_clear_key_sources();
        if (key_map) {
            input_merge_key_sources(key_map);
        }
        SDL_CaptureMouse(SDL_FALSE);
        g_input_capture_active = SDL_FALSE;
        SDL_ShowCursor(SDL_ENABLE);
        input_force_cursor_visible();
        input_emscripten_canvas_cursor_default();
    } else {
#ifdef AB3D_DOS
        if(!g_input_capture_active)printf("[DOS MOUSE] gameplay capture active\n");
#endif
        g_input_capture_active = SDL_TRUE;
        SDL_ShowCursor(SDL_DISABLE);
    }
}

void input_set_menu_mouse_active(bool active, uint8_t *key_map)
{
    g_menu_mouse.left_pressed = false;
    g_menu_mouse.right_pressed = false;
    g_menu_mouse.wheel_y = 0;
    g_menu_mouse.moved = false;

    if (active) {
        int x = 0;
        int y = 0;
        input_apply_relative_mouse(SDL_FALSE, key_map);
        SDL_GetMouseState(&x, &y);
        g_menu_mouse.x = x;
        g_menu_mouse.y = y;
        g_menu_mouse.valid = true;
        g_menu_mouse_active = true;
        if (g_gamepad) {
            g_gamepad_menu_axis_x = (int8_t)input_axis_to_menu_dir(
                input_axis_with_deadzone(
                    SDL_GameControllerGetAxis(g_gamepad, SDL_CONTROLLER_AXIS_LEFTX),
                    PAD_MOVE_DEADZONE));
            g_gamepad_menu_axis_y = (int8_t)input_axis_to_menu_dir(
                input_axis_with_deadzone(
                    SDL_GameControllerGetAxis(g_gamepad, SDL_CONTROLLER_AXIS_LEFTY),
                    PAD_MOVE_DEADZONE));
        } else {
            g_gamepad_menu_axis_x = 0;
            g_gamepad_menu_axis_y = 0;
        }
    } else {
        g_menu_mouse.valid = false;
        g_menu_mouse_active = false;
        g_gamepad_menu_axis_x = 0;
        g_gamepad_menu_axis_y = 0;
#ifdef AB3D_DOS
        if(SDL_GetHintBoolean("SDL_DOS_SKIP_MOUSE_PUMP",true)==false)
            input_apply_relative_mouse(SDL_TRUE,key_map);
#endif
    }
}

/* -----------------------------------------------------------------------
 * Lifecycle
 * ----------------------------------------------------------------------- */
void input_init(void)
{
    printf("[INPUT] SDL2 input init\n");
    input_clear_key_sources();
    memset(&g_menu_mouse, 0, sizeof(g_menu_mouse));
    g_menu_mouse_active = false;
    memset(g_gamepad_prev_buttons, 0, sizeof(g_gamepad_prev_buttons));
    memset(&g_joy1, 0, sizeof(g_joy1));
    memset(&g_joy2, 0, sizeof(g_joy2));
    g_gamepad_duck_toggle_queue = 0;
    g_gamepad_weapon_cycle_steps = 0;
    g_gamepad_mouse_dx = 0;
    g_gamepad_mouse_dy = 0;
    g_gamepad_menu_axis_x = 0;
    g_gamepad_menu_axis_y = 0;
    g_gamepad_fire_held = false;
    g_quit_requested = false;
    g_f7_spill_visualize_requested = false;
    g_f2_pick_log_requested = false;
#ifndef AB3D_DOS
    if (SDL_InitSubSystem(SDL_INIT_GAMECONTROLLER) == 0) {
        g_gamecontroller_subsystem_inited = true;
        SDL_GameControllerEventState(SDL_ENABLE);
        input_try_open_first_gamepad();
    } else {
        printf("[INPUT] SDL_InitSubSystem GAMECONTROLLER failed: %s\n", SDL_GetError());
    }
#endif
    /* Pointer visible until user clicks in the window to capture (fullscreen or windowed). */
    input_apply_relative_mouse(SDL_FALSE, NULL);
    input_emscripten_install_pointer_lock_listener();
}

void input_shutdown(void)
{
    input_apply_relative_mouse(SDL_FALSE, NULL);
    input_close_gamepad();
    if (g_gamecontroller_subsystem_inited) {
        SDL_QuitSubSystem(SDL_INIT_GAMECONTROLLER);
        g_gamecontroller_subsystem_inited = false;
    }
    printf("[INPUT] SDL2 input shutdown\n");
}

/* -----------------------------------------------------------------------
 * Per-frame polling
 * ----------------------------------------------------------------------- */
static void input_update_impl(uint8_t *key_map, uint8_t *last_pressed)
{
#if defined(__EMSCRIPTEN__)
    /* Pointer lock often ends here before SDL gets KEYDOWN(Escape). */
    {
        int lost = EM_ASM_INT({
            var v = Module['ab3dPointerLockLost'] | 0;
            Module['ab3dPointerLockLost'] = 0;
            return v;
        });
        if (lost) {
            SDL_bool had_capture = g_input_capture_active || SDL_GetRelativeMouseMode();
            input_apply_relative_mouse(SDL_FALSE, key_map);
            if (had_capture) {
                g_keyboard_pressed[AMIGA_KEY_ESC] = 1;
                if (last_pressed) *last_pressed = AMIGA_KEY_ESC;
            }
        }
    }
#endif

    SDL_Event ev;
    while (SDL_PollEvent(&ev)) {
        switch (ev.type) {
        case SDL_QUIT:
            g_quit_requested = true;
            /* Map to ESC so the game exits cleanly */
            input_set_key_state(g_keyboard_keys, AMIGA_KEY_ESC, true);
            break;

        case SDL_KEYDOWN:
        {
            if (ev.key.repeat) {
                break;
            }
            if (ev.key.keysym.scancode == SDL_SCANCODE_ESCAPE) {
                /* One Esc always: release relative mode, clear keyboard, show pointer.
                 * (Browser often drops pointer lock before SDL_GetRelativeMouseMode() is
                 * false here — do not branch on that.) */
                SDL_bool had_capture = g_input_capture_active || SDL_GetRelativeMouseMode();
                input_apply_relative_mouse(SDL_FALSE, key_map);
                g_keyboard_pressed[AMIGA_KEY_ESC] = 1;
                if (last_pressed) *last_pressed = AMIGA_KEY_ESC;
                /* Quit to menu only when Esc was not releasing in-game capture */
                if (!had_capture) {
                    input_set_key_state(g_keyboard_keys, AMIGA_KEY_ESC, true);
                }
                break;
            }
            if (ev.key.keysym.scancode == SDL_SCANCODE_F5) {
                g_f5_save_requested = true;
            } else if (ev.key.keysym.scancode == SDL_SCANCODE_F9) {
                g_f9_load_requested = true;
#ifndef AB3D_DOS
            } else if (ev.key.keysym.scancode == SDL_SCANCODE_F2) {
                g_f2_pick_log_requested = true;
            } else if (ev.key.keysym.scancode == SDL_SCANCODE_F6) {
                g_f6_gouraud_visualize_requested = true;
            } else if (ev.key.keysym.scancode == SDL_SCANCODE_F7) {
                g_f7_spill_visualize_requested = true;
#endif
#if !defined(__EMSCRIPTEN__)
            } else if (ev.key.keysym.scancode == SDL_SCANCODE_F11 ||
                       ev.key.keysym.scancode == SDL_SCANCODE_F12) {
                /* Browser: F11 is handled in display.c (Fullscreen API); SDL often never sees it. */
                g_fullscreen_toggle_requested = true;
#endif
            } else if (ev.key.keysym.scancode == SDL_SCANCODE_TAB) {
                g_automap_toggle_requested = true;
            } else if (ev.key.keysym.scancode == SDL_SCANCODE_PAGEUP) {
                g_automap_pgup_requested = true;
            } else if (ev.key.keysym.scancode == SDL_SCANCODE_PAGEDOWN) {
                g_automap_pgdn_requested = true;
            }
            uint8_t raw_key = sdl_to_amiga(ev.key.keysym.scancode);
            if (raw_key != 0xFF) {
                input_set_keyboard_state(ev.key.keysym.scancode, raw_key, true);
                g_keyboard_pressed[raw_key] = 1;
                if (last_pressed) *last_pressed = raw_key;
            }
            break;
        }

        case SDL_KEYUP:
        {
            /* Same PollEvent batch often has KEYDOWN(Esc) then KEYUP(Esc); clearing ESC here
             * undoes quit in one frame. Release-capture path memset on KEYDOWN; never need
             * KEYUP to clear Esc in key_map. */
            if (ev.key.keysym.scancode == SDL_SCANCODE_ESCAPE) {
                break;
            }
            uint8_t raw_key = sdl_to_amiga(ev.key.keysym.scancode);
            if (raw_key != 0xFF) {
                input_set_keyboard_state(ev.key.keysym.scancode, raw_key, false);
            }
            break;
        }

        case SDL_MOUSEMOTION:
            if (g_menu_mouse_active) {
                if (SDL_GetRelativeMouseMode()) {
                    input_apply_relative_mouse(SDL_FALSE, key_map);
                }
                g_menu_mouse.x = ev.motion.x;
                g_menu_mouse.y = ev.motion.y;
                g_menu_mouse.valid = true;
                g_menu_mouse.moved = true;
                break;
            }
#if !defined(__EMSCRIPTEN__)
            /* Browser pointer-lock motion is collected before SDL scaling. */
            if (SDL_GetRelativeMouseMode()) {
                input_accumulate_mouse_motion(ev.motion.xrel, ev.motion.yrel);
            }
#endif
            break;

        case SDL_MOUSEBUTTONDOWN:
            if (g_menu_mouse_active) {
                if (SDL_GetRelativeMouseMode()) {
                    input_apply_relative_mouse(SDL_FALSE, key_map);
                }
                g_menu_mouse.x = ev.button.x;
                g_menu_mouse.y = ev.button.y;
                g_menu_mouse.valid = true;
                if (ev.button.button == SDL_BUTTON_LEFT)
                    g_menu_mouse.left_pressed = true;
                if (ev.button.button == SDL_BUTTON_RIGHT)
                    g_menu_mouse.right_pressed = true;
                break;
            }
            /* First left-click captures; that click is not treated as fire/jump */
            if (!SDL_GetRelativeMouseMode()) {
                if (ev.button.button == SDL_BUTTON_LEFT) {
                    input_apply_relative_mouse(SDL_TRUE, NULL);
                }
                break;
            }
            /* Mouse buttons only affect gameplay while captured */
            if (ev.button.button == SDL_BUTTON_LEFT) {
                g_mouse.left_button = true;
#ifdef AB3D_DOS
                g_mouse_presses |= 1;
#endif
                input_set_key_state(g_mouse_keys, AMIGA_KEY_RALT, true);
            }
            if (ev.button.button == SDL_BUTTON_RIGHT) {
                g_mouse.right_button = true;
#ifdef AB3D_DOS
                g_mouse_presses |= 2;
#endif
                input_set_key_state(g_mouse_keys, AMIGA_KEY_SPACE, true);
            }
            break;

        case SDL_MOUSEBUTTONUP:
            if (g_menu_mouse_active) {
                if (SDL_GetRelativeMouseMode()) {
                    input_apply_relative_mouse(SDL_FALSE, key_map);
                }
                g_menu_mouse.x = ev.button.x;
                g_menu_mouse.y = ev.button.y;
                g_menu_mouse.valid = true;
                break;
            }
            if (ev.button.button == SDL_BUTTON_LEFT) {
                g_mouse.left_button = false;
                if (SDL_GetRelativeMouseMode()) input_set_key_state(g_mouse_keys, AMIGA_KEY_RALT, false);
            }
            if (ev.button.button == SDL_BUTTON_RIGHT) {
                g_mouse.right_button = false;
                if (SDL_GetRelativeMouseMode()) input_set_key_state(g_mouse_keys, AMIGA_KEY_SPACE, false);
            }
            break;

        case SDL_MOUSEWHEEL: {
            int wheel_y = ev.wheel.y;
            if (ev.wheel.direction == SDL_MOUSEWHEEL_FLIPPED) {
                wheel_y = wheel_y == INT_MIN ? INT_MAX : -wheel_y;
            }
            if (g_menu_mouse_active) {
                g_menu_mouse.wheel_y = input_add_i16_clamped(g_menu_mouse.wheel_y, wheel_y);
            } else if (SDL_GetRelativeMouseMode()) {
                g_mouse.wheel_y = input_add_i16_clamped(g_mouse.wheel_y, wheel_y);
            }
            break;
        }

        case SDL_WINDOWEVENT:
            switch (ev.window.event) {
            case SDL_WINDOWEVENT_RESIZED:
                display_handle_resize();  /* use renderer output size, not window logical size */
                break;
            case SDL_WINDOWEVENT_FOCUS_LOST:
                /* Same as Esc: always sync release (lock may already be gone). */
                input_apply_relative_mouse(SDL_FALSE, key_map);
                break;
            default:
                break;
            }
            break;

        case SDL_CONTROLLERDEVICEADDED:
            input_try_open_gamepad((int)ev.cdevice.which);
            break;

        case SDL_CONTROLLERDEVICEREMOVED:
            if (g_gamepad && ev.cdevice.which == g_gamepad_instance) {
                input_close_gamepad();
                input_try_open_first_gamepad();
            }
            break;
        }
    }

    input_update_gamepad(last_pressed);

    /* Pointer lock can drop before SDL_KEYDOWN(Escape); sync state next frame. */
    if (g_input_capture_active && !SDL_GetRelativeMouseMode()) {
        input_apply_relative_mouse(SDL_FALSE, key_map);
    }
#if defined(__EMSCRIPTEN__)
    if (g_input_capture_active && SDL_GetRelativeMouseMode() && !g_menu_mouse_active) {
        int dx, dy;
        input_emscripten_take_mouse_motion(&dx, &dy);
        input_accumulate_mouse_motion(dx, dy);
    } else {
        input_emscripten_clear_mouse_motion();
    }
#endif
    /* No gameplay from mouse while uncaptured (belt-and-suspenders vs stale buttons). */
    if (!SDL_GetRelativeMouseMode()) {
        g_mouse.left_button = false;
        g_mouse.right_button = false;
        input_set_key_state(g_mouse_keys, AMIGA_KEY_RALT, false);
        input_set_key_state(g_mouse_keys, AMIGA_KEY_SPACE, false);
    }
    input_merge_key_sources(key_map);
}

bool input_quit_requested(void)
{
    return g_quit_requested;
}

void input_read_mouse(MouseState *out)
{
    if (out) {
        *out = g_mouse;
#ifdef AB3D_DOS
        out->left_button |= (g_mouse_presses & 1) != 0;
        out->right_button |= (g_mouse_presses & 2) != 0;
#endif
        out->dx = input_add_i16_clamped(out->dx, g_gamepad_mouse_dx);
        out->dy = input_add_i16_clamped(out->dy, g_gamepad_mouse_dy);
    }
}

void input_read_menu_mouse(MenuMouseState *out)
{
    if (out) *out = g_menu_mouse;
}

void input_consume_menu_mouse_events(void)
{
    g_menu_mouse.left_pressed = false;
    g_menu_mouse.right_pressed = false;
    g_menu_mouse.wheel_y = 0;
    g_menu_mouse.moved = false;
}

void input_consume_mouse_deltas(void)
{
#ifdef AB3D_DOS
    g_mouse_presses = 0;
#endif
    g_mouse.dx = 0;
    g_mouse.dy = 0;
    g_mouse.wheel_y = 0;
    g_gamepad_mouse_dx = 0;
    g_gamepad_mouse_dy = 0;
}

void input_read_joy1(JoyState *out)
{
    if (out) *out = g_joy1;
}

void input_read_joy2(JoyState *out)
{
    if (out) *out = g_joy2;
}

bool input_gamepad_fire_held(void)
{
    return g_gamepad_fire_held;
}

bool input_gamepad_duck_toggle_requested(void)
{
    if (g_gamepad_duck_toggle_queue == 0) return false;
    g_gamepad_duck_toggle_queue--;
    return true;
}

bool input_consume_key_press(uint8_t keycode)
{
    if (keycode >= 128 || !g_keyboard_pressed[keycode]) return false;
    g_keyboard_pressed[keycode] = 0;
    return true;
}

int16_t input_consume_gamepad_weapon_cycle_steps(void)
{
    int16_t steps = g_gamepad_weapon_cycle_steps;
    g_gamepad_weapon_cycle_steps = 0;
    return steps;
}

bool input_key_pressed(const uint8_t *key_map, uint8_t keycode)
{
    if (!key_map || keycode >= 128) return false;
    return key_map[keycode] != 0;
}

void input_clear_keyboard(uint8_t *key_map)
{
    input_clear_key_sources();
    if (key_map) input_merge_key_sources(key_map);
}

bool input_f5_save_requested(void)
{
    if (!g_f5_save_requested) return false;
    g_f5_save_requested = false;
    return true;
}

bool input_f9_load_requested(void)
{
    if (!g_f9_load_requested) return false;
    g_f9_load_requested = false;
    return true;
}

bool input_f6_gouraud_visualize_requested(void)
{
    if (!g_f6_gouraud_visualize_requested) return false;
    g_f6_gouraud_visualize_requested = false;
    return true;
}

bool input_f7_spill_visualize_requested(void)
{
    if (!g_f7_spill_visualize_requested) return false;
    g_f7_spill_visualize_requested = false;
    return true;
}

bool input_f2_pick_log_requested(void)
{
    if (!g_f2_pick_log_requested) return false;
    g_f2_pick_log_requested = false;
    return true;
}

bool input_automap_toggle_requested(void)
{
    if (!g_automap_toggle_requested) return false;
    g_automap_toggle_requested = false;
    return true;
}

bool input_automap_pgup_requested(void)
{
    if (!g_automap_pgup_requested) return false;
    g_automap_pgup_requested = false;
    return true;
}

bool input_automap_pgdn_requested(void)
{
    if (!g_automap_pgdn_requested) return false;
    g_automap_pgdn_requested = false;
    return true;
}

bool input_fullscreen_toggle_requested(void)
{
    if (!g_fullscreen_toggle_requested) return false;
    g_fullscreen_toggle_requested = false;
    return true;
}

void input_update(uint8_t *key_map, uint8_t *last_pressed) {
#ifdef AB3D_DOS
    dos_profile_begin(DOS_INPUT);
    audio_dos_pump();
#endif
    input_update_impl(key_map,last_pressed);
#ifdef AB3D_DOS
    dos_profile_end();
#endif
}
